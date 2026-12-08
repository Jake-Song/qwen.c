#include "flash_attention.hpp"
#include "kernels.cuh"
#include "delta_chunk.cuh"
#include "moe_gemm.cuh"
#include "mtp.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

using namespace kernels;

namespace {
void check(cudaError_t e, const char* operation) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(e));
}
void check(cublasStatus_t e, const char* operation) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(e));
}
#define CUDA(x) check((x), #x)
int ceildiv(int n, int d) {
    return n / d + (n % d != 0);
}

template <class T>
struct Device {
    T* p = nullptr;
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& other) noexcept : p(std::exchange(other.p, nullptr)) {}
    Device& operator=(Device&& other) noexcept {
        std::swap(p, other.p);
        return *this;
    }
    ~Device() {
        if (p)
            cudaFree(p);
    }
    void allocate(size_t n) {
        if (n && (p || n > SIZE_MAX / sizeof(T)))
            throw std::runtime_error("invalid device allocation");
        if (n)
            CUDA(cudaMalloc(&p, n * sizeof(T)));
    }
    void upload(const T* host, size_t n) {
        if (n)
            CUDA(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice));
    }
};

// cuBLAS on the engine's stream with a workspace of its own, so that captured graphs never
// allocate and replay the algorithms the same calls choose outside a capture.
struct Blas {
    static constexpr size_t workspace_bytes = 4 << 20; // cuBLAS's default pool below SM90
    cublasHandle_t handle = nullptr;
    Device<char> workspace;
    explicit Blas(cudaStream_t stream) {
        CUDA(cublasCreate(&handle));
        workspace.allocate(workspace_bytes);
        CUDA(cublasSetStream(handle, stream)); // resets the workspace, so it goes first
        CUDA(cublasSetWorkspace(handle, workspace.p, workspace_bytes));
    }
    ~Blas() {
        if (handle)
            cublasDestroy(handle);
    }
    void linear(const B* x, const B* w, B* y, int rows, int in, int out) {
        const float one = 1, zero = 0;
        CUDA(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, w, CUDA_R_16BF, in,
                          x, CUDA_R_16BF, in, &zero, y, CUDA_R_16BF, out, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT));
    }
};

class Reader {
    const Checkpoint& model;
    std::map<std::filesystem::path, std::ifstream> files;
    std::vector<char> staging = std::vector<char>(8 << 20);
    std::ifstream& seek(const Tensor& t) {
        auto it = files.try_emplace(t.file, t.file, std::ios::binary).first;
        auto& file = it->second;

        if (!file.seekg(t.offset))
            throw std::runtime_error("seek failed: " + t.file.string());

        return file;
    }

public:
    explicit Reader(const Checkpoint& m) : model(m) {}
    Device<B> matrices(const std::vector<std::string>& names, size_t padding = 0) {
        size_t elements = padding;

        for (const auto& name : names)
            elements += model.tensors.at(name).bytes / 2;

        Device<B> result;
        result.allocate(elements);
        char* dest = reinterpret_cast<char*>(result.p);

        for (const auto& name : names) {
            const auto& t = model.tensors.at(name);
            auto& file = seek(t);

            for (size_t at = 0; at < t.bytes;) {
                size_t n = std::min<size_t>(t.bytes - at, staging.size());

                if (!file.read(staging.data(), n))
                    throw std::runtime_error("truncated tensor: " + name);

                CUDA(cudaMemcpy(dest, staging.data(), n, cudaMemcpyHostToDevice));
                at += n;
                dest += n;
            }
        }

        if (padding)
            CUDA(cudaMemset(dest, 0, padding * sizeof(B)));

        return result;
    }
    Device<float> vector(const std::string& name) {
        const auto& t = model.tensors.at(name);
        auto& file = seek(t);
        size_t n = t.bytes / (t.fp32 ? 4 : 2);
        std::vector<float> values(n);

        if (t.fp32) {
            if (!file.read(reinterpret_cast<char*>(values.data()), t.bytes))
                throw std::runtime_error("short read: " + name);
        } else {
            std::vector<uint16_t> bits(n);

            if (!file.read(reinterpret_cast<char*>(bits.data()), t.bytes))
                throw std::runtime_error("short read: " + name);

            for (size_t i = 0; i < n; ++i) {
                uint32_t word = uint32_t(bits[i]) << 16;
                std::memcpy(&values[i], &word, 4);
            }
        }

        Device<float> result;
        result.allocate(n);
        result.upload(values.data(), n);
        return result;
    }
};

struct Layer {
    Device<float> input_norm, post_norm, q_norm, k_norm, alog, bias, gated_norm_weight, state;
    Device<B> input_proj, output_proj, conv, history, kv;
    Device<B> router_shared, shared_down, expert_up, expert_down, conv_journal;
    Device<float> state_changes, state_factors;
};

int tile_bound(int rows, int top, int experts, int tile_rows) {
    return std::min(rows * top, ceildiv(rows * top, tile_rows) + experts - 1);
}

class Event {
    cudaEvent_t handle;

public:
    Event() { CUDA(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(cudaStream_t stream) { CUDA(cudaEventRecord(handle, stream)); }
    float until(const Event& end) const {
        float ms;
        CUDA(cudaEventElapsedTime(&ms, handle, end.handle));
        return ms;
    }
};
using ExpertEvents = std::array<Event, 4>;

struct Stream {
    cudaStream_t handle = nullptr;
    // Blocking, so the synchronous uploads and readbacks on the legacy stream stay ordered with it.
    Stream() { CUDA(cudaStreamCreate(&handle)); }
    ~Stream() {
        if (handle)
            cudaStreamDestroy(handle);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

// Instantiated CUDA graphs by launch key. A key's first step runs directly and its second is
// captured, so shapes that occur once never pay for a capture; the least recently used graph
// goes when the cache is full.
class GraphCache {
public:
    struct Bucket {
        std::vector<cudaGraphExec_t> fragments;
        uint64_t used = 0;
    };

private:
    std::map<std::vector<long long>, Bucket> ready;
    std::set<std::vector<long long>> seen;
    uint64_t clock = 0;
    size_t limit;

    static void release(const Bucket& bucket) {
        for (auto exec : bucket.fragments)
            if (exec)
                cudaGraphExecDestroy(exec);
    }

public:
    size_t captures = 0, replays = 0, direct = 0, evictions = 0;
    double capture_seconds = 0;
    explicit GraphCache(size_t limit) : limit(limit) {}
    ~GraphCache() {
        for (auto& entry : ready)
            release(entry.second);
    }
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;
    bool enabled() const { return limit != 0; }
    size_t size() const { return ready.size(); }

    Bucket* select(const std::vector<long long>& key) {
        if (!limit)
            return nullptr;

        auto it = ready.find(key);
        if (it == ready.end()) {
            if (seen.size() > 16 * limit)
                seen.clear();

            if (seen.insert(key).second)
                return nullptr;

            if (ready.size() >= limit) {
                auto oldest = std::min_element(ready.begin(), ready.end(), [](auto& a, auto& b) {
                    return a.second.used < b.second.used;
                });
                release(oldest->second);
                ready.erase(oldest);
                ++evictions;
            }
            it = ready.try_emplace(key).first;
        }
        it->second.used = ++clock;
        return &it->second;
    }

    template <class Issue>
    void run(cudaStream_t stream, Bucket* bucket, size_t fragment, Issue&& issue) {
        if (!bucket) {
            ++direct;
            issue();
            return;
        }
        if (bucket->fragments.size() <= fragment)
            bucket->fragments.resize(fragment + 1, nullptr);
        auto& exec = bucket->fragments[fragment];

        if (!exec) {
            const auto capture_start = std::chrono::steady_clock::now();
            cudaGraph_t graph = nullptr;
            CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

            try {
                issue();
            } catch (...) {
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph)
                    cudaGraphDestroy(graph);

                throw;
            }

            CUDA(cudaStreamEndCapture(stream, &graph));
            const cudaError_t made = cudaGraphInstantiate(&exec, graph, 0);
            cudaGraphDestroy(graph);
            CUDA(made);
            capture_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                             capture_start)
                                   .count();

            ++captures;
        } else {
            ++replays;
        }

        CUDA(cudaGraphLaunch(exec, stream));
    }

    template <class Issue>
    void run(cudaStream_t stream, const std::vector<long long>& key, Issue&& issue) {
        run(stream, select(key), 0, std::forward<Issue>(issue));
    }

    GraphStats stats() const {
        return {captures, replays, direct, size(), evictions, capture_seconds};
    }
};

using AttentionKernel = void (*)(const B*, const B*, const Row*, const QueryTile*, const int*,
                                 const B*, B*, float*, float2*, int, int, int, int);
// Kernels for single-row and multi-row query tiles, and their dynamic shared memory.
struct AttentionKernels {
    AttentionKernel single, multi;
    int single_smem, multi_smem;
};
template <int D>
AttentionKernels attention_kernels() {
    return {attention<D, true>, attention<D, false>, attention_smem_bytes<D, true>(),
            attention_smem_bytes<D, false>()};
}
AttentionKernels attention_kernel(int head_dim) {
    switch (head_dim) {
    case 32:
        return attention_kernels<32>();
    case 64:
        return attention_kernels<64>();
    case 128:
        return attention_kernels<128>();
    case 256:
        return attention_kernels<256>();
    }

    throw std::runtime_error("full attention supports head_dim 32, 64, 128 or 256");
}
} // namespace

struct Engine::Impl {
    Config c;
    Stream engine_stream;
    cudaStream_t stream = engine_stream.handle;
    Blas blas{stream};
    GraphCache graphs;
    // Separate shape limits prevent variable FlashAttention layouts from evicting MoE graphs.
    GraphCache mixed_rows, mixed_attention, mixed_head;
    int max_rows, max_seqs, page_stride, page_count, ff_pitch, draft_depth;
    Device<B> embedding, head;
    Device<float> final_norm;
    std::vector<Layer> layers;
    Layer mtp_layer;
    Device<B> mtp_fc, mtp_input, mtp_hidden, target_hidden;
    Device<float> mtp_enorm, mtp_hnorm, mtp_norm;
    Device<int> mtp_source;
    Device<Row> rows;
    Device<Segment> segments;
    std::vector<ConvolutionTile> conv_tiles;
    Device<ConvolutionTile> conv_tile_device;
    Device<Sample> samples;
    Device<int> page_table, counts, offsets, expert, order, sampled;
    Device<B> x, normed, proj, work, context, branch, packed, gateup, activated, shared_act,
        route_weights, logits;
    Device<float> delta_qk;
    Device<float2> gates;
    int delta_capacity = 0;
    delta_chunk::Plan delta_plan;
    Device<delta_chunk::Run> delta_runs;
    Device<int> delta_starts;
    Device<Segment> delta_recurrent;
    Device<Winner> winners;
    // Full attention runs one block per (query tile, KV head, split). A query tile is a decode
    // row or up to 8 consecutive rows of a prefill chunk; the `single_tiles` single-row tiles come
    // first. Key stages are split into `attention_splits` ranges of `attention_span` stages when
    // the step has too few (tile, KV head) pairs to fill the GPU.
    AttentionKernels attend;
    int attention_target = 0, attention_splits = 1, attention_span = 1, single_tiles = 0;
    size_t attention_slots = 0;
    std::vector<QueryTile> query_tiles;
    Device<QueryTile> attention_tiles;
    Device<float> attention_partial;
    Device<float2> attention_stats;
    // With --flash-attention, FlashAttention 2 runs each step as up to two calls: the leading
    // single rows (decode) with their query heads folded into rows, then the remaining runs of
    // consecutive positions as causal chunks. It reads the cache in blocks of `page_group` pages,
    // so the scheduler hands out such blocks whole; `slot_pages` keeps each slot's pages for the
    // block tables.
    bool flash;
    int page_group = 1, sms = 0;
    size_t flash_split_rows = 0;
    FlashCall flash_single{}, flash_runs{};
    std::vector<std::vector<int>> slot_pages;
    std::vector<int> flash_host;
    Device<int> flash_index;
    Device<float> flash_lse, flash_accum, flash_lse_accum;
    // Start, after embedding, after each layer's mixer and MoE, after the head.
    std::unique_ptr<Event[]> phase_events;

    Impl(const Checkpoint& model, int seqs, int max_tokens, int limit, double memory_fraction,
         bool flash_attention, bool recurrent_delta, int mtp_depth, int graph_limit,
         int mixed_graph_buckets)
        : c(model.c), graphs(flash_attention ? graph_limit : 0),
          mixed_rows(flash_attention ? mixed_graph_buckets : 0),
          mixed_attention(flash_attention ? mixed_graph_buckets : 0),
          mixed_head(flash_attention ? mixed_graph_buckets : 0), max_rows(max_tokens),
          max_seqs(std::min(seqs, max_tokens)), page_stride(ceildiv(limit, page_size)),
          ff_pitch(ceildiv(c.experts + 2 * c.shared + 1, 8) * 8), draft_depth(mtp_depth),
          flash(flash_attention) {
        cudaDeviceProp gpu{};
        CUDA(cudaGetDeviceProperties(&gpu, 0));

        if (gpu.major < 8)
            throw std::runtime_error("BF16 inference requires an Ampere or newer GPU (SM80+)");

        const size_t packed_rows = std::max(
            size_t(tile_bound(max_rows, c.top, c.experts, moe_tile_rows)) * moe_tile_rows,
            size_t(tile_bound(max_rows, c.top, c.experts, moe_wide_tile_rows)) * moe_wide_tile_rows);
        int largest_proj = std::max({ff_pitch, c.channels() + c.vwidth() + 2 * c.value_heads,
                                     2 * (c.qwidth() + c.kvwidth())});

        if (size_t(max_rows) * std::max({largest_proj, c.hidden, c.shared}) > INT_MAX ||
            packed_rows * std::max(c.hidden, 2 * c.intermediate) > INT_MAX)
            throw std::runtime_error("batch exceeds kernel index range");

        if (!moe_gemm::Experts::supports(c.hidden, c.intermediate))
            throw std::runtime_error("routed experts need hidden and intermediate sizes divisible by 64");

        moe_gemm::Experts::configure();

        const int group = c.heads / c.kv_heads;
        sms = gpu.multiProcessorCount;

        if (flash) {
            if (!flash_supports(c.head_dim) || c.heads % c.kv_heads)
                throw std::runtime_error("FlashAttention supports head_dim 32, 64, 128 or 256");

            page_group = flash_block_tokens(c.head_dim) / page_size;
            page_stride = ceildiv(page_stride, page_group) * page_group;
            // Partial results of up to eight waves of split blocks (two per SM, each one row of
            // a KV head's query heads); FlashAttention's heuristic picks fewer in practice, and a
            // step that would need more gets fewer splits.
            flash_split_rows = 16 * size_t(sms) * group;
        } else {
            attend = attention_kernel(c.head_dim);

            if (group > attention_max_group)
                throw std::runtime_error(
                    "full attention supports at most 8 query heads per KV head");

            CUDA(cudaFuncSetAttribute(attend.single, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      attend.single_smem));
            CUDA(cudaFuncSetAttribute(attend.multi, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      attend.multi_smem));

            // Aim for about two waves of single-row blocks, the ones split in decode steps;
            // partial outputs cover twice that many.
            int resident = 0;
            CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident, attend.single, 32 * attention_warps, attend.single_smem));
            attention_target = 2 * std::max(1, resident) * sms;
            attention_slots = 2 * size_t(attention_target);
        }

        Reader reader(model);
        std::string base = "model.language_model.";
        embedding = reader.matrices({base + "embed_tokens.weight"});

        if (!c.tied)
            head = reader.matrices({"lm_head.weight"});

        final_norm = reader.vector(base + "norm.weight");
        layers.resize(c.full.size());

        auto load_layer = [&](Layer& l, std::string p, bool full, bool draft_head) {
            l.input_norm = reader.vector(p + "input_layernorm.weight");
            l.post_norm = reader.vector(p + "post_attention_layernorm.weight");

            if (full) {
                std::string a = p + "self_attn.";
                l.input_proj = reader.matrices(
                    {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"});
                l.output_proj = reader.matrices({a + "o_proj.weight"});
                l.q_norm = reader.vector(a + "q_norm.weight");
                l.k_norm = reader.vector(a + "k_norm.weight");
            } else {
                std::string a = p + "linear_attn.";
                l.input_proj = reader.matrices({a + "in_proj_qkv.weight", a + "in_proj_z.weight",
                                                a + "in_proj_b.weight", a + "in_proj_a.weight"});
                l.output_proj = reader.matrices({a + "out_proj.weight"});
                l.conv = reader.matrices({a + "conv1d.weight"});
                l.gated_norm_weight = reader.vector(a + "norm.weight");
                l.alog = reader.vector(a + "A_log");
                l.bias = reader.vector(a + "dt_bias");
            }

            p += "mlp.";
            l.router_shared = reader.matrices(
                {p + "gate.weight", p + "shared_expert.gate_proj.weight",
                 p + "shared_expert.up_proj.weight", p + "shared_expert_gate.weight"},
                size_t(ff_pitch - c.experts - 2 * c.shared - 1) * c.hidden);
            l.shared_down = reader.matrices({p + "shared_expert.down_proj.weight"});
            if (draft_head) {
                std::vector<std::string> up, down;
                for (int i = 0; i < c.experts; ++i) {
                    auto prefix = p + "experts." + std::to_string(i) + ".";
                    up.push_back(prefix + "gate_proj.weight");
                    up.push_back(prefix + "up_proj.weight");
                    down.push_back(prefix + "down_proj.weight");
                }
                l.expert_up = reader.matrices(up);
                l.expert_down = reader.matrices(down);
            } else {
                l.expert_up = reader.matrices({p + "experts.gate_up_proj"});
                l.expert_down = reader.matrices({p + "experts.down_proj"});
            }
            // Bound transient device memory during loading to a small group of experts.
            const int group_size = std::min(c.experts, 8);
            const size_t down_stride = size_t(c.hidden) * c.intermediate;
            Device<B> scratch;
            scratch.allocate(group_size * 2 * down_stride);
            for (int first = 0; first < c.experts; first += group_size) {
                const int count = std::min(group_size, c.experts - first);
                B* up = l.expert_up.p + first * 2 * down_stride;
                B* down = l.expert_down.p + first * down_stride;
                moe_gemm::Experts::pack_up(up, scratch.p, count, c.hidden, c.intermediate);
                CUDA(cudaMemcpyAsync(up, scratch.p, count * 2 * down_stride * sizeof(B),
                                     cudaMemcpyDeviceToDevice));
                moe_gemm::Experts::pack_down(down, scratch.p, count, c.hidden, c.intermediate);
                CUDA(cudaMemcpyAsync(down, scratch.p, count * down_stride * sizeof(B),
                                     cudaMemcpyDeviceToDevice));
            }
            CUDA(cudaStreamSynchronize(nullptr));
        };
        for (size_t i = 0; i < layers.size(); ++i)
            load_layer(layers[i], base + "layers." + std::to_string(i) + ".", c.full[i], false);
        if (mtp_depth) {
            load_layer(mtp_layer, "mtp.layers.0.", true, true);
            mtp_fc = reader.matrices({"mtp.fc.weight"});
            mtp_enorm = reader.vector("mtp.pre_fc_norm_embedding.weight");
            mtp_hnorm = reader.vector("mtp.pre_fc_norm_hidden.weight");
            mtp_norm = reader.vector("mtp.norm.weight");
            size_t hidden_rows = size_t(max_rows) * c.hidden;
            mtp_input.allocate(2 * hidden_rows);
            mtp_hidden.allocate(hidden_rows);
            target_hidden.allocate(hidden_rows);
            mtp_source.allocate(max_rows);
            const size_t tentative = size_t(max_seqs) * mtp_depth;
            for (size_t i = 0; i < layers.size(); ++i) {
                if (!c.full[i]) {
                    layers[i].conv_journal.allocate(tentative * c.channels());
                    layers[i].state_changes.allocate(tentative * c.vwidth());
                    layers[i].state_factors.allocate(2 * tentative * (c.kwidth() + c.value_heads));
                }
            }
        }

        size_t r = max_rows;
        rows.allocate(r);
        segments.allocate(max_seqs);
        if (max_rows > ConvolutionTile::width && std::count(c.full.begin(), c.full.end(), false)) {
            size_t capacity = max_seqs + r / ConvolutionTile::width;
            conv_tiles.reserve(capacity);
            conv_tile_device.allocate(capacity);
        }
        int max_outputs = std::min(max_rows, max_seqs * (1 + mtp_depth));
        samples.allocate(max_outputs);
        counts.allocate(c.experts);
        offsets.allocate(c.experts + 1 + tile_bound(max_rows, c.top, c.experts, moe_tile_rows));
        x.allocate(r * c.hidden);
        normed.allocate(r * c.hidden);
        branch.allocate(r * c.hidden);
        work.allocate(r * std::max(c.channels(), c.qwidth()));
        context.allocate(r * std::max(c.vwidth(), c.qwidth()));
        proj.allocate(r * largest_proj);
        shared_act.allocate(r * c.shared);
        expert.allocate(r * c.top);
        order.allocate(r * c.top);
        route_weights.allocate(r * c.top);
        delta_qk.allocate(r * 2 * c.kwidth());
        gates.allocate(r * c.value_heads);
        packed.allocate(packed_rows * c.hidden);
        CUDA(cudaMemset(packed.p, 0, packed_rows * c.hidden * sizeof(B)));
        const size_t gateup_elements = packed_rows * 2 * c.intermediate;
        gateup.allocate(gateup_elements);
        // Chunk factors occupy idle MoE workspace. Excess chunks can always run recurrently.
        if (flash && !recurrent_delta && limit >= delta_chunk::width && c.dk % 16 == 0 &&
            c.dv % 16 == 0 && std::count(c.full.begin(), c.full.end(), false))
            delta_capacity = std::min<size_t>(max_rows / delta_chunk::width,
                                              gateup_elements * sizeof(B) /
                                                  (c.value_heads * sizeof(delta_chunk::Factors)));
        if (delta_capacity) {
            delta_runs.allocate(std::min(delta_capacity, max_seqs));
            delta_starts.allocate(delta_capacity);
            delta_recurrent.allocate(max_seqs);
        }
        activated.allocate(packed_rows * c.intermediate);
        logits.allocate(size_t(max_outputs) * c.vocab);
        winners.allocate(size_t(max_outputs) * ceildiv(c.vocab, sample_tile));
        if (flash) {
            // Block tables, key lengths and query offsets of at most one sequence per row.
            flash_index.allocate(size_t(max_rows) * (page_stride / page_group + 2) + 1);
            flash_lse.allocate(size_t(max_rows) * c.heads);
            flash_accum.allocate(flash_split_rows * c.head_dim);
            flash_lse_accum.allocate(flash_split_rows);
        } else {
            attention_tiles.allocate(max_rows);
            attention_partial.allocate(attention_slots * group * c.head_dim);
            attention_stats.allocate(attention_slots * group);
        }

        sampled.allocate(max_outputs);
        page_table.allocate(size_t(max_seqs) * page_stride);
        size_t free, total;
        CUDA(cudaMemGetInfo(&free, &total));
        size_t reserve = size_t((1.0 - memory_fraction) * total);
        size_t available = free > reserve ? free - reserve : 0;
        size_t full = std::count(c.full.begin(), c.full.end(), true), linear = layers.size() - full;
        size_t slot_cost = linear * (size_t(c.value_heads) * c.dk * c.dv * sizeof(float) +
                                     size_t(c.channels()) * (c.conv - 1) * sizeof(B));
        size_t page_cost = (full + (mtp_depth > 0)) * 2 * c.kvwidth() * page_size * sizeof(B);

        if (page_cost * page_stride + slot_cost > available)
            throw std::runtime_error(
                "insufficient VRAM for one request at the configured context limit");

        // Leave at least one complete context's pages, then fill the remaining KV pool.
        if (slot_cost)
            max_seqs =
                std::min<size_t>(max_seqs, (available - page_cost * page_stride) / slot_cost);

        size_t page_cap = size_t(max_seqs) * page_stride;
        page_count =
            int(page_cost ? std::min(page_cap, (available - max_seqs * slot_cost) / page_cost)
                          : page_cap);
        page_count -= page_count % page_group;
        slot_pages.resize(max_seqs);
        if (mtp_depth)
            mtp_layer.kv.allocate(size_t(page_count) * page_size * 2 * c.kvwidth());

        for (size_t i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];

            if (c.full[i])
                l.kv.allocate(size_t(page_count) * page_size * 2 * c.kvwidth());
            else {
                l.state.allocate(size_t(max_seqs) * c.value_heads * c.dv * c.dk);
                l.history.allocate(size_t(max_seqs) * (c.conv - 1) * c.channels());
            }
        }

        std::cerr << "Loaded " << model.tensors.size() << " tensors on " << gpu.name << ", "
                  << max_seqs << " request slots, " << page_count << " KV pages"
                  << (flash ? ", FlashAttention 2" : "")
                  << (delta_runs.p ? ", 64-token DeltaNet prefill" : "")
                  << (mtp_depth ? ", MTP drafts " + std::to_string(mtp_depth) : "")
                  << (flash && graph_limit ? ", CUDA graphs" : "") << "\n";
    }

    void plan_convolution(const Batch& b) {
        constexpr int width = ConvolutionTile::width;
        conv_tiles.clear();
        if (!conv_tile_device.p || b.rows.size() - b.decode_rows <= width ||
            std::none_of(b.segments.begin(), b.segments.end(),
                         [](const Segment& s) { return s.draft < 0 && s.length > width; }))
            return;

        for (int i = 0, ns = int(b.segments.size()); i < ns; ++i) {
            const Segment& s = b.segments[i];
            // A speculative segment keeps its existing history and journal updates in one tile.
            int tile_width = s.draft < 0 ? width : s.length;
            for (int offset = 0; offset < s.length; offset += tile_width)
                conv_tiles.push_back({i, offset, std::min(tile_width, s.length - offset)});
        }
        conv_tile_device.upload(conv_tiles.data(), conv_tiles.size());
    }

    template <bool verify = false>
    void delta(Layer& l, int n, int ns) {
        int pitch = c.channels() + c.vwidth() + 2 * c.value_heads;
        blas.linear(normed.p, l.input_proj.p, proj.p, n, c.hidden, pitch);
        int blocks = ceildiv(c.channels(), 128);
        if (conv_tiles.empty()) {
            convolution<verify><<<dim3(blocks, ns), 128, 0, stream>>>(
                proj.p, l.conv.p, l.history.p, work.p, segments.p, c.channels(), pitch, c.conv,
                l.conv_journal.p, draft_depth);
        } else {
            convolution<verify, true><<<dim3(blocks, conv_tiles.size()), 128, 0, stream>>>(
                proj.p, l.conv.p, l.history.p, work.p, segments.p, c.channels(), pitch, c.conv,
                l.conv_journal.p, draft_depth, conv_tile_device.p);
        }
        if (c.dk == 128)
            delta_inputs128<<<ceildiv(n * c.key_heads, 4), 128, 0, stream>>>(
                work.p, proj.p, l.alog.p, l.bias.p, delta_qk.p, gates.p, n, c.key_heads,
                c.value_heads, c.dk, c.vwidth(), c.channels(), pitch);
        else
            delta_inputs<<<dim3(n, c.key_heads), 256, 0, stream>>>(
                work.p, proj.p, l.alog.p, l.bias.p, delta_qk.p, gates.p, c.key_heads,
                c.value_heads, c.dk, c.vwidth(), c.channels(), pitch);
        const Segment* recurrent = segments.p;
        if (!delta_plan.runs.empty()) {
            auto* factors = reinterpret_cast<delta_chunk::Factors*>(gateup.p);
            delta_chunk::forward(delta_plan, delta_runs.p, delta_starts.p, factors, delta_qk.p,
                                 work.p, gates.p, l.state.p, context.p, c.key_heads, c.value_heads,
                                 c.dk, c.dv, stream);
            recurrent = delta_recurrent.p;
            ns = delta_plan.recurrent.size();
        }
        if (ns) {
            dim3 grid(ceildiv(c.dv, 4), c.value_heads, ns);
            if (!verify && c.dk == 128 && c.dv % 16 == 0 && n == ns)
                delta_decode128<<<dim3(c.dv / 16, c.value_heads, ns), 128, 0, stream>>>(
                    delta_qk.p, work.p, gates.p, l.state.p, context.p, recurrent, c.key_heads,
                    c.value_heads, c.dv, c.channels());
            else if (c.dk <= 128)
                delta_scan<4, verify><<<grid, 128, 0, stream>>>(
                    delta_qk.p, work.p, gates.p, l.state.p, context.p, recurrent, c.key_heads,
                    c.value_heads, c.dk, c.dv, c.channels(), l.state_changes.p,
                    l.state_factors.p, draft_depth);
            else
                delta_scan<8, verify><<<grid, 128, 0, stream>>>(
                    delta_qk.p, work.p, gates.p, l.state.p, context.p, recurrent, c.key_heads,
                    c.value_heads, c.dk, c.dv, c.channels(), l.state_changes.p,
                    l.state_factors.p, draft_depth);
        }

        if (c.dv == 128)
            gated_norm128<<<ceildiv(n * c.value_heads, 4), 128, 0, stream>>>(
                context.p, proj.p, l.gated_norm_weight.p, n, c.value_heads, pitch, c.channels(), c.eps);
        else
            gated_norm<<<dim3(n, c.value_heads), 256, 0, stream>>>(
                context.p, proj.p, l.gated_norm_weight.p, c.value_heads, c.dv,
                pitch, c.channels(), c.eps);
        blas.linear(context.p, l.output_proj.p, branch.p, n, c.vwidth(), c.hidden);
    }
    // Group the rows into query tiles, single rows first and each kind longest first, then split
    // key stages only when (tile, KV head) pairs alone cannot fill the GPU. Each split then covers
    // about total / target stages, and the longest tile decides the split count.
    void plan_attention(const std::vector<Row>& batch) {
        long long stages = 0;
        int longest = 0;
        query_tiles.clear();

        for (int i = 0, n = int(batch.size()); i < n;) {
            int j = i + 1;

            while (j < n && j - i < attention_max_tokens && batch[j].slot == batch[i].slot &&
                   batch[j].pos == batch[j - 1].pos + 1)
                ++j;

            const int s = batch[j - 1].pos / attention_stage + 1;
            query_tiles.push_back({i, j - i});
            stages += s;
            longest = std::max(longest, s);
            i = j;
        }

        auto key = [&](QueryTile t) {
            return std::make_pair(t.count == 1, batch[t.first + t.count - 1].pos);
        };
        std::sort(query_tiles.begin(), query_tiles.end(),
                  [&](QueryTile a, QueryTile b) { return key(a) > key(b); });
        single_tiles = int(std::count_if(query_tiles.begin(), query_tiles.end(),
                                         [](QueryTile t) { return t.count == 1; }));
        attention_tiles.upload(query_tiles.data(), query_tiles.size());
        const size_t pairs = query_tiles.size() * size_t(c.kv_heads);
        attention_splits = 1;
        attention_span = longest;

        if (pairs < size_t(attention_target)) {
            attention_span = int(std::max(1LL, (stages * c.kv_heads + attention_target - 1) /
                                                   attention_target));
            // The workspace holds one partial output per (row, KV head, split).
            const size_t row_pairs = std::max<size_t>(1, batch.size() * c.kv_heads);
            const int most = int(std::min<size_t>(attention_slots / row_pairs, longest));

            if (ceildiv(longest, attention_span) > most)
                attention_span = ceildiv(longest, std::max(1, most));

            attention_splits = ceildiv(longest, attention_span);
        }
    }
    // FlashAttention's sequences are the runs of consecutive positions of one slot. Leading single
    // rows go to `flash_single`, the other runs to `flash_runs`. Each call's table holds the query
    // offsets of its runs (flash_runs only), the key lengths, then a row of block indices per
    // sequence, as many as a request can hold.
    //
    // The kernel takes each sequence's key count from the table; of `max_keys` it uses only the
    // key blocks per split, ceil(blocks / splits). Calls state the fewest keys that give the same
    // blocks per split (or the context limit without splits) so that the launch parameters, and
    // the CUDA graphs keyed on them, change with the split layout rather than with every token.
    void plan_flash(const std::vector<Row>& batch) {
        const int n = int(batch.size()), tokens = page_group * page_size;
        const int width = page_stride / page_group, capacity = page_stride * page_size;
        std::vector<std::pair<int, int>> runs;

        for (int i = 0; i < n;) {
            int j = i + 1;

            while (j < n && batch[j].slot == batch[i].slot && batch[j].pos == batch[j - 1].pos + 1)
                ++j;

            runs.push_back({i, j - i});
            i = j;
        }

        size_t singles = 0;

        while (singles < runs.size() && runs[singles].second == 1)
            ++singles;

        FlashCall* calls[] = {&flash_single, &flash_runs};
        size_t starts[2];
        flash_host.clear();

        for (int k = 0; k < 2; ++k) {
            const size_t begin = k ? singles : 0, end = k ? runs.size() : singles;
            FlashCall& call = *calls[k];
            call = FlashCall{};
            starts[k] = flash_host.size();

            if (begin == end)
                continue;

            const size_t first = runs[begin].first;
            call.q = work.p + first * c.qwidth();
            call.out = context.p + first * c.qwidth();
            call.heads = c.heads;
            call.kv_heads = c.kv_heads;
            call.head_dim = c.head_dim;
            call.sequences = int(end - begin);
            call.block_stride = width;
            call.splits = 1;
            call.lse = flash_lse.p;
            call.accum = flash_accum.p;
            call.lse_accum = flash_lse_accum.p;

            if (k) {
                flash_host.push_back(0);

                for (size_t r = begin; r < end; ++r)
                    flash_host.push_back(flash_host.back() + runs[r].second);
            }

            for (size_t r = begin; r < end; ++r) {
                const int keys = batch[runs[r].first + runs[r].second - 1].pos + 1;
                call.rows += runs[r].second;
                call.max_queries = std::max(call.max_queries, runs[r].second);
                call.max_keys = std::max(call.max_keys, keys);
                flash_host.push_back(keys);
            }

            for (size_t r = begin; r < end; ++r) {
                const Row& last = batch[runs[r].first + runs[r].second - 1];
                const auto& pages = slot_pages.at(last.slot);
                const int blocks = ceildiv(last.pos + 1, tokens);

                if (size_t(blocks) * page_group > pages.size())
                    throw std::logic_error("attention reads unmapped KV pages");

                for (int b = 0; b < width; ++b)
                    flash_host.push_back(b < blocks ? pages[size_t(b) * page_group] / page_group
                                                    : 0);
            }
        }

        flash_index.upload(flash_host.data(), flash_host.size());

        for (int k = 0; k < 2; ++k) {
            FlashCall& call = *calls[k];

            if (!call.sequences)
                continue;

            const int* table = flash_index.p + starts[k];

            if (k) {
                call.query_offsets = table;
                table += call.sequences + 1;
            }

            call.key_lengths = table;
            call.blocks = table + call.sequences;
        }

        if (flash_single.sequences) {
            const size_t pairs = size_t(flash_single.sequences) * c.heads;
            const int splits = flash_splits(flash_single.sequences, c.heads, c.kv_heads,
                                            flash_single.max_keys, c.head_dim, sms);
            flash_single.splits =
                int(std::max<size_t>(1, std::min<size_t>(splits, flash_split_rows / pairs)));
        }

        for (FlashCall* call : calls) {
            if (call->splits > 1) {
                const int per_split = ceildiv(ceildiv(call->max_keys, tokens), call->splits);
                call->max_keys = per_split * call->splits * tokens;
            } else if (call->sequences) {
                call->max_keys = capacity;
            }
        }
    }
    void full_attention(Layer& l, int n) {
        const int group = c.heads / c.kv_heads;
        blas.linear(normed.p, l.input_proj.p, proj.p, n, c.hidden, 2 * (c.qwidth() + c.kvwidth()));
        prepare_attention<<<dim3(n, c.heads + c.kv_heads), 256, 0, stream>>>(
            proj.p, rows.p, page_table.p, l.q_norm.p, l.k_norm.p, work.p, l.kv.p, c.heads,
            c.kv_heads, c.head_dim, c.rotary_dim, c.theta, c.eps, page_stride);

        if (flash) {
            for (FlashCall* call : {&flash_single, &flash_runs})
                if (call->sequences) {
                    call->cache = l.kv.p;
                    flash_attention(*call, stream);
                }

            gate_attention<<<dim3(n, c.heads), c.head_dim, 0, stream>>>(context.p, proj.p, c.heads,
                                                             c.kv_heads);
            blas.linear(context.p, l.output_proj.p, branch.p, n, c.qwidth(), c.hidden);
            return;
        }

        const int multi_tiles = int(query_tiles.size()) - single_tiles;

        if (single_tiles)
            attend.single<<<dim3(attention_splits, c.kv_heads, single_tiles), 32 * attention_warps, attend.single_smem, stream>>>(
                work.p, proj.p, rows.p, attention_tiles.p, page_table.p, l.kv.p, context.p,
                attention_partial.p, attention_stats.p, c.kv_heads, group, page_stride,
                attention_span);

        if (multi_tiles)
            attend.multi<<<dim3(attention_splits, c.kv_heads, multi_tiles), 32 * attention_warps, attend.multi_smem, stream>>>(
                work.p, proj.p, rows.p, attention_tiles.p + single_tiles, page_table.p, l.kv.p,
                context.p, attention_partial.p, attention_stats.p, c.kv_heads, group,
                page_stride, attention_span);

        if (attention_splits > 1)
            merge_attention<<<dim3(n, c.heads), c.head_dim, 0, stream>>>(
                attention_partial.p, attention_stats.p, proj.p, rows.p, context.p, c.kv_heads,
                group, attention_splits, attention_span);

        blas.linear(context.p, l.output_proj.p, branch.p, n, c.qwidth(), c.hidden);
    }
    // A batch can contain 65,536 verification outputs. CUDA grid.y allows 65,535 blocks.
    void sample_hidden(int count) {
        blas.linear(normed.p, c.tied ? embedding.p : head.p, logits.p, count, c.hidden, c.vocab);
        const int tiles = ceildiv(c.vocab, sample_tile);
        constexpr int max_grid_y = 65535;
        for (int first = 0; first < count; first += max_grid_y) {
            const int n = std::min(count - first, max_grid_y);
            sample_tiles<<<dim3(tiles, n), 256, 0, stream>>>(logits.p + size_t(first) * c.vocab,
                                                  samples.p + first,
                                                  winners.p + size_t(first) * tiles, c.vocab);
        }
        sample_final<<<count, 256, 0, stream>>>(winners.p, sampled.p, tiles);
    }
    void route_experts(Layer& l, int n) {
        blas.linear(normed.p, l.router_shared.p, proj.p, n, c.hidden, ff_pitch);
        CUDA(cudaMemsetAsync(counts.p, 0, c.experts * sizeof(int), stream));
        if (c.experts == 256 && c.top == 8)
            route_256_top8<<<ceildiv(n, 4), 128, 0, stream>>>(proj.p, ff_pitch, n, counts.p,
                                                            expert.p, order.p, route_weights.p);
        else
            route<<<n, 256, 0, stream>>>(proj.p, ff_pitch, c.experts, c.top, counts.p, expert.p,
                                         order.p, route_weights.p);
    }
    // The grid covers the tile bound of `n` rows; the GEMMs read the routed tile count that
    // tile_offsets leaves in offsets[experts], so nothing here waits on the host.
    template <int tile_rows>
    void routed_experts_tiled(Layer& l, int n, ExpertEvents* events) {
        const int bound = tile_bound(n, c.top, c.experts, tile_rows);
        auto mark = [&](int i) {
            if (events)
                (*events)[i].record(stream);
        };
        mark(0);
        tile_offsets<<<1, 32, 0, stream>>>(counts.p, offsets.p, c.experts, tile_rows);
        permute<<<n * c.top, 128, 0, stream>>>(normed.p, packed.p, expert.p, order.p, offsets.p,
                                               c.top, c.hidden, tile_rows);
        mark(1);
        moe_gemm::Experts::up<tile_rows>(packed.p, l.expert_up.p, activated.p, offsets.p, c.experts, bound,
                              c.hidden, c.intermediate, stream);
        mark(2);
        moe_gemm::Experts::down<tile_rows>(activated.p, l.expert_down.p, packed.p, offsets.p, c.experts, bound,
                                c.hidden, c.intermediate, stream);
        mark(3);
    }
    void routed_experts(Layer& l, int n, ExpertEvents* events = nullptr) {
        // Wider tiles reuse the weights across more tokens. Keep smaller tiles when the
        // average routing load is low enough that padding would dominate the extra rows.
        if (n * c.top >= 32 * c.experts)
            routed_experts_tiled<moe_wide_tile_rows>(l, n, events);
        else
            routed_experts_tiled<moe_tile_rows>(l, n, events);
    }
    void finish_moe(Layer& l, int n, B* hidden) {
        swiglu<<<ceildiv(n * c.shared, 256), 256, 0, stream>>>(proj.p, shared_act.p, n, c.shared, ff_pitch,
                                                    c.experts);
        blas.linear(shared_act.p, l.shared_down.p, branch.p, n, c.shared, c.hidden);
        combine<<<ceildiv(n * c.hidden, 256), 256, 0, stream>>>(
            hidden, packed.p, order.p, route_weights.p, branch.p, proj.p, ff_pitch,
            c.experts + 2 * c.shared, c.top, c.hidden, n * c.hidden);
    }
    void profile_moe(Layer& l, int n, MoeLayerProfile& result) {
        ExpertEvents expert_events;
        Event router_start, shared_end;
        router_start.record(stream);
        route_experts(l, n);
        routed_experts(l, n, &expert_events);
        finish_moe(l, n, x.p);
        shared_end.record(stream);
        result.counts.resize(c.experts);
        CUDA(cudaMemcpy(result.counts.data(), counts.p, c.experts * sizeof(int),
                        cudaMemcpyDeviceToHost));
        result.router_ms = router_start.until(expert_events.front());
        result.shared_ms = expert_events.back().until(shared_end);

        for (size_t i = 0; i < result.stage_ms.size(); ++i)
            result.stage_ms[i] = expert_events[i].until(expert_events[i + 1]);
    }
    void forward(int n, int ns, int outputs, bool verify, Event* marks,
                 std::vector<MoeLayerProfile>* profile);
    void forward_mixed(int n, int ns, int outputs, bool verify);
    void layer_input(Layer& l, int n);
    void layer_output(Layer& l, int n, Event* mixer_end = nullptr, MoeLayerProfile* profile = nullptr);
    void forward_head(int n, int outputs);
    std::vector<int> read_samples(int outputs, std::vector<float>* dump);
    void transfer_prefix(unsigned char* host, int slot, const std::vector<int>& pages,
                         int tokens, bool restore, int target_slot = -1,
                         const std::vector<int>* target_pages = nullptr);
    void forward_draft(int n, int count, bool from_target);
    std::vector<long long> graph_key(std::initializer_list<long long> head) const;
};

Engine::Engine(const Checkpoint& model, int seqs, int max_rows, int limit, double fraction,
               bool flash_attention, bool recurrent_delta, int mtp_depth, int cuda_graphs,
               int mixed_graph_buckets)
    : impl(std::make_unique<Impl>(model, seqs, max_rows, limit, fraction, flash_attention,
                                  recurrent_delta, mtp_depth, cuda_graphs, mixed_graph_buckets)),
      slots(impl->max_seqs), pages(impl->page_count), page_group(impl->page_group) {}
Engine::~Engine() = default;
size_t Engine::prefix_bytes(int tokens) const {
    const auto& c = impl->c;
    const size_t full = std::count(c.full.begin(), c.full.end(), true);
    const size_t state = size_t(c.value_heads) * c.dv * c.dk * sizeof(float);
    const size_t history = size_t(c.conv - 1) * c.channels() * sizeof(B);
    return full * tokens * 2 * c.kvwidth() * sizeof(B) + (c.full.size() - full) * (state + history)
           + c.hidden * sizeof(B);
}

void Engine::Impl::transfer_prefix(unsigned char* host, int slot, const std::vector<int>& pages,
                                   int tokens, bool restore, int target_slot,
                                   const std::vector<int>* target_pages) {
    const size_t state = size_t(c.value_heads) * c.dv * c.dk;
    const size_t history = size_t(c.conv - 1) * c.channels();
    const size_t kv = 2 * size_t(c.kvwidth());
    auto copy = [&](void* device, void* target, size_t bytes) {
        if (target) {
            CUDA(cudaMemcpyAsync(target, device, bytes, cudaMemcpyDeviceToDevice, stream));
            return;
        }
        if (restore)
            CUDA(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
        else
            CUDA(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
        host += bytes;
    };
    for (size_t layer = 0; layer < layers.size(); ++layer) {
        auto& l = layers[layer];
        if (!c.full[layer]) {
            copy(l.state.p + slot * state, target_pages ? l.state.p + target_slot * state : nullptr,
                 state * sizeof(float));
            copy(l.history.p + slot * history, target_pages ? l.history.p + target_slot * history : nullptr,
                 history * sizeof(B));
            continue;
        }
        // Copy only initialized KV positions. Consecutive physical pages form one transfer.
        const int count = ceildiv(tokens, page_size);
        for (int first = 0; first < count;) {
            int end = first + 1;
            while (end < count && pages.at(end) == pages[first] + end - first &&
                   (!target_pages || target_pages->at(end) == target_pages->at(first) + end - first))
                ++end;
            const int rows = std::min(tokens, end * page_size) - first * page_size;
            B* target = target_pages ? l.kv.p + size_t(target_pages->at(first)) * page_size * kv : nullptr;
            copy(l.kv.p + size_t(pages.at(first)) * page_size * kv, target, rows * kv * sizeof(B));
            first = end;
        }
    }
    CUDA(cudaStreamSynchronize(stream));
}

PrefixState Engine::save_prefix(int slot, const std::vector<int>& pages, int tokens) {
    const size_t bytes = prefix_bytes(tokens) - impl->c.hidden * sizeof(B);
    unsigned char* host = nullptr;
    const auto result = cudaMallocHost(&host, bytes);
    PrefixState state;
    if (result == cudaSuccess)
        state = PrefixState(host, [](unsigned char* p) { cudaFreeHost(p); });
    else if (result == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        state = PrefixState(new (std::nothrow) unsigned char[bytes],
                            std::default_delete<unsigned char[]>());
    } else {
        check(result, "allocate prompt snapshot");
    }
    if (state)
        impl->transfer_prefix(state.get(), slot, pages, tokens, false);
    return state;
}

void Engine::restore_prefix(const PrefixState& state, int slot, const std::vector<int>& pages,
                            int tokens) {
    impl->transfer_prefix(state.get(), slot, pages, tokens, true);
}

void Engine::copy_prefix(int src_slot, const std::vector<int>& src_pages, int dst_slot,
                         const std::vector<int>& dst_pages, int tokens) {
    impl->transfer_prefix(nullptr, src_slot, src_pages, tokens, false, dst_slot, &dst_pages);
}

size_t Engine::used_memory() const {
    size_t free, total;
    CUDA(cudaMemGetInfo(&free, &total));
    return total - free;
}
GraphStats Engine::graph_stats() const {
    return impl->graphs.stats();
}
GraphStats Engine::mixed_graph_stats() const {
    GraphStats stats;
    for (const auto* cache : {&impl->mixed_rows, &impl->mixed_attention, &impl->mixed_head}) {
        const auto part = cache->stats();
        stats.captures += part.captures;
        stats.replays += part.replays;
        stats.direct += part.direct;
        stats.cached += part.cached;
        stats.evictions += part.evictions;
        stats.capture_seconds += part.capture_seconds;
    }
    return stats;
}
void Engine::map_pages(int slot, const std::vector<int>& pages) {
    auto& e = *impl;

    if (pages.size() > size_t(e.page_stride))
        throw std::logic_error("more KV pages than a request can use");

    if (e.flash) {
        const size_t group = e.page_group;

        for (size_t i = 0; i < pages.size(); ++i)
            if (pages.size() % group || pages[i - i % group] % group ||
                pages[i] != pages[i - i % group] + int(i % group))
                throw std::logic_error("FlashAttention needs KV pages in aligned blocks");

        e.slot_pages.at(slot) = pages;
    }

    CUDA(cudaMemcpy(e.page_table.p + size_t(slot) * e.page_stride, pages.data(),
                    pages.size() * sizeof(int), cudaMemcpyHostToDevice));
}

void Engine::Impl::layer_input(Layer& l, int n) {
    norm<<<n, 256, 0, stream>>>(x.p, l.input_norm.p, normed.p, c.hidden, c.eps);
}

void Engine::Impl::layer_output(Layer& l, int n, Event* mixer_end, MoeLayerProfile* profile) {
    residual<<<ceildiv(n * c.hidden, 256), 256, 0, stream>>>(x.p, branch.p, n * c.hidden);
    if (mixer_end)
        mixer_end->record(stream);
    norm<<<n, 256, 0, stream>>>(x.p, l.post_norm.p, normed.p, c.hidden, c.eps);
    if (profile) {
        profile_moe(l, n, *profile);
    } else {
        route_experts(l, n);
        routed_experts(l, n);
        finish_moe(l, n, x.p);
    }
}

// The launches of one step after its uploads and plans. Without events or a MoE profile it reads
// nothing from the host but the arguments and the plans, which graph_key covers.
void Engine::Impl::forward(int n, int ns, int outputs, bool verify, Event* marks,
                           std::vector<MoeLayerProfile>* profile) {
    const size_t layer_count = layers.size();
    embed<<<n, 256, 0, stream>>>(rows.p, embedding.p, x.p, c.hidden);

    if (marks)
        marks[1].record(stream);

    for (size_t i = 0; i < layer_count; ++i) {
        auto& l = layers[i];
        layer_input(l, n);

        if (c.full[i])
            full_attention(l, n);
        else if (verify)
            delta<true>(l, n, ns);
        else
            delta(l, n, ns);

        layer_output(l, n, marks ? &marks[2 + 2 * i] : nullptr,
                     profile ? &(*profile)[i] : nullptr);

        if (marks)
            marks[3 + 2 * i].record(stream);
    }

    forward_head(n, outputs);
}

void Engine::Impl::forward_mixed(int n, int ns, int outputs, bool verify) {
    auto* row_bucket = mixed_rows.select({n});
    auto* attention_bucket = mixed_attention.select(graph_key({n}));

    // Each graph ends at the input of a GDN mixer. The next graph starts at its residual,
    // so all launches, including the direct mixer, retain model order on the engine stream.
    const size_t end = layers.size();
    size_t previous = end;
    for (size_t next = 0; next <= end; ++next) {
        if (next < end && c.full[next])
            continue;

        const size_t first = previous == end ? 0 : previous + 1;
        const bool has_attention = first < next;
        auto& cache = has_attention ? mixed_attention : mixed_rows;
        cache.run(stream, has_attention ? attention_bucket : row_bucket, next, [&] {
            if (previous == end)
                embed<<<n, 256, 0, stream>>>(rows.p, embedding.p, x.p, c.hidden);
            else
                layer_output(layers[previous], n);

            for (size_t i = first; i < next; ++i) {
                auto& l = layers[i];
                layer_input(l, n);
                full_attention(l, n);
                layer_output(l, n);
            }
            if (next < end)
                layer_input(layers[next], n);
        });

        if (next < end) {
            if (verify)
                delta<true>(layers[next], n, ns);
            else
                delta(layers[next], n, ns);
        }
        previous = next;
    }

    if (outputs || target_hidden.p)
        mixed_head.run(stream, {n, outputs}, [&] { forward_head(n, outputs); });
}

void Engine::Impl::forward_head(int n, int outputs) {
    // Preserve the post-final-norm target hidden for every prompt and verification row.
    if (target_hidden.p)
        norm<<<n, 256, 0, stream>>>(x.p, final_norm.p, target_hidden.p, c.hidden, c.eps);

    if (outputs) {
        norm<<<outputs, 256, 0, stream>>>(x.p, final_norm.p, normed.p, c.hidden, c.eps, samples.p);
        sample_hidden(outputs);
    }
}

void Engine::Impl::forward_draft(int n, int count, bool from_target) {
    auto& l = mtp_layer;
    mtp::inputs<<<dim3(n, 2), 256, 0, stream>>>(rows.p, mtp_source.p, embedding.p,
                                                 from_target ? target_hidden.p : mtp_hidden.p,
                                                 mtp_enorm.p, mtp_hnorm.p, mtp_input.p, c.hidden,
                                                 c.eps);
    blas.linear(mtp_input.p, mtp_fc.p, x.p, n, 2 * c.hidden, c.hidden);
    norm<<<n, 256, 0, stream>>>(x.p, l.input_norm.p, normed.p, c.hidden, c.eps);
    full_attention(l, n);
    if (!count)
        return;

    // The attention projection consumed the draft input workspace. Reuse it
    // for the rows selected to feed the MLP and sample another draft token.
    B* selected = mtp_input.p;
    mtp::selected_residual<<<count, 256, 0, stream>>>(x.p, branch.p, samples.p, selected, c.hidden);
    norm<<<count, 256, 0, stream>>>(selected, l.post_norm.p, normed.p, c.hidden, c.eps);
    route_experts(l, count);
    routed_experts(l, count);
    finish_moe(l, count, selected);
    norm<<<count, 256, 0, stream>>>(selected, mtp_norm.p, normed.p, c.hidden, c.eps);
    mtp::scatter<<<count, 256, 0, stream>>>(normed.p, samples.p, mtp_hidden.p, c.hidden);
    sample_hidden(count);
}

// Every host value the launches of a planned FlashAttention step depend on besides the arguments
// of forward or forward_draft: device buffers are fixed and the rest is uploaded per step.
std::vector<long long> Engine::Impl::graph_key(std::initializer_list<long long> head) const {
    std::vector<long long> key(head);

    for (const FlashCall* call : {&flash_single, &flash_runs})
        key.insert(key.end(), {call->sequences, call->rows, call->max_queries, call->max_keys,
                               call->splits});

    return key;
}

std::vector<int> Engine::Impl::read_samples(int outputs, std::vector<float>* dump) {
    std::vector<int> result(outputs);

    if (outputs) {
        CUDA(cudaMemcpy(result.data(), sampled.p, outputs * sizeof(int), cudaMemcpyDeviceToHost));

        if (dump) {
            size_t count = size_t(outputs) * c.vocab;
            std::vector<B> host(count);
            CUDA(cudaMemcpy(host.data(), logits.p, count * sizeof(B), cudaMemcpyDeviceToHost));
            dump->resize(count);

            for (size_t i = 0; i < count; ++i)
                (*dump)[i] = __bfloat162float(host[i]);
        }
    } else {
        CUDA(cudaStreamSynchronize(stream));
    }

    CUDA(cudaGetLastError());
    return result;
}

PrefixHidden Engine::prefix_hidden(int row) const {
    auto& e = *impl;
    auto hidden = std::make_shared<std::vector<uint16_t>>(e.c.hidden);
    CUDA(cudaMemcpy(hidden->data(), e.x.p + size_t(row) * e.c.hidden,
                    hidden->size() * sizeof(B), cudaMemcpyDeviceToHost));
    return hidden;
}

std::vector<int> Engine::sample_prefixes(const std::vector<PrefixHidden>& hidden,
                                          const std::vector<Sample>& samples,
                                          std::vector<float>* dump) {
    auto& e = *impl;
    const int count = int(hidden.size());
    const size_t width = e.c.hidden;
    std::vector<uint16_t> input;
    input.reserve(size_t(count) * width);
    for (const auto& h : hidden)
        input.insert(input.end(), h->begin(), h->end());
    CUDA(cudaMemcpy(e.x.p, input.data(), input.size() * sizeof(B), cudaMemcpyHostToDevice));
    e.samples.upload(samples.data(), count);
    norm<<<count, 256, 0, e.stream>>>(e.x.p, e.final_norm.p, e.normed.p, e.c.hidden, e.c.eps);
    e.sample_hidden(count);
    return e.read_samples(count, dump);
}

std::vector<int> Engine::step(const Batch& b, std::vector<float>* dump,
                              std::vector<MoeLayerProfile>* profile, StepPhases* phases) {
    auto& e = *impl;
    auto& c = e.c;
    int n = b.rows.size(), ns = b.segments.size(), outputs = b.samples.size();
    if (!n)
        return {};

    if (profile) {
        if (!b.is_decode80())
            throw std::logic_error("MoE profiling requires 80 pure decode rows");

        profile->resize(e.layers.size());
    }

    e.rows.upload(b.rows.data(), n);
    e.segments.upload(b.segments.data(), ns);
    e.samples.upload(b.samples.data(), outputs);
    e.plan_convolution(b);
    if (e.delta_capacity) {
        e.delta_plan.build(b, e.delta_capacity);
        e.delta_runs.upload(e.delta_plan.runs.data(), e.delta_plan.runs.size());
        e.delta_starts.upload(e.delta_plan.starts.data(), e.delta_plan.starts.size());
        e.delta_recurrent.upload(e.delta_plan.recurrent.data(), e.delta_plan.recurrent.size());
    }

    if (e.flash)
        e.plan_flash(b.rows);
    else
        e.plan_attention(b.rows);

    const size_t layer_count = e.layers.size();
    const bool verify = b.draft_rows > 0 || b.replay_drafts;

    if (phases) {
        if (!e.phase_events)
            e.phase_events = std::make_unique<Event[]>(3 + 2 * layer_count);

        Event* marks = e.phase_events.get();
        marks[0].record(e.stream);
        const auto issue_start = std::chrono::steady_clock::now();
        e.forward(n, ns, outputs, verify, marks, profile);
        marks[2 + 2 * layer_count].record(e.stream);
        const auto issue_end = std::chrono::steady_clock::now();
        CUDA(cudaStreamSynchronize(e.stream));
        *phases = {};
        phases->embed_ms = marks[0].until(marks[1]);

        for (size_t i = 0; i < layer_count; ++i) {
            float mixer = marks[1 + 2 * i].until(marks[2 + 2 * i]),
                  moe = marks[2 + 2 * i].until(marks[3 + 2 * i]);
            (c.full[i] ? phases->attention_ms : phases->delta_ms) += mixer;
            (c.full[i] ? phases->moe_full_ms : phases->moe_delta_ms) += moe;
        }

        phases->head_ms = marks[1 + 2 * layer_count].until(marks[2 + 2 * layer_count]);
        phases->enqueue_ms =
            std::chrono::duration<float, std::milli>(issue_end - issue_start).count();
    } else if (!profile && e.mixed_rows.enabled() && n != ns && b.decode_rows > 0 && b.decode_rows < n) {
        e.forward_mixed(n, ns, outputs, verify);
    } else if (profile || n != ns || !e.delta_plan.runs.empty()) {
        // Multi-token prompt segments generally introduce a new shape.
        e.forward(n, ns, outputs, verify, nullptr, profile);
    } else {
        // A one-token prefix remainder has the same launch shapes as a decode row.
        e.graphs.run(e.stream, e.graph_key({0, n, ns, outputs, verify}),
                     [&] { e.forward(n, ns, outputs, verify, nullptr, nullptr); });
    }

    return e.read_samples(outputs, dump);
}

std::vector<int> Engine::draft(const std::vector<Row>& rows, const std::vector<int>& hidden_rows,
                               const std::vector<Sample>& selections, bool from_target) {
    auto& e = *impl;
    int n = rows.size(), count = selections.size();
    if (!n)
        return {};
    e.rows.upload(rows.data(), n);
    e.mtp_source.upload(hidden_rows.data(), n);
    e.samples.upload(selections.data(), count);
    if (e.flash)
        e.plan_flash(rows);
    else
        e.plan_attention(rows);

    // Only single-row drafts repeat their shapes; the first draft of a round carries every
    // accepted row and prompt chunk.
    if (e.flash_runs.sequences)
        e.forward_draft(n, count, from_target);
    else
        e.graphs.run(e.stream, e.graph_key({1, n, count, from_target}),
                     [&] { e.forward_draft(n, count, from_target); });

    std::vector<int> ids(count);
    if (count)
        CUDA(cudaMemcpy(ids.data(), e.sampled.p, count * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA(cudaGetLastError());
    return ids;
}
