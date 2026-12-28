#include "flash_attention.hpp"
#include "kernels.cuh"
#include "delta_chunk.cuh"
#include "moe_gemm.cuh"
#include "mtp.cuh"
#include "token_pipeline.cuh"
#include "startup_profile.hpp"
#include <cublas_v2.h>
#ifdef QWEN_NVTX
#include <nvtx3/nvToolsExt.h>
#endif
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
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

// Host metadata cannot be reused while an asynchronous upload is pending.
// Each draft depth has its own staging area, reusable after the next target event.
template <class T>
struct Pinned {
    T* p = nullptr;
    size_t capacity = 0;
    Pinned() = default;
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    ~Pinned() {
        if (p)
            cudaFreeHost(p);
    }
    void reserve(size_t n) {
        if (n <= capacity)
            return;
        if (p)
            CUDA(cudaFreeHost(p));
        p = nullptr;
        capacity = 0;
        CUDA(cudaMallocHost(&p, n * sizeof(T)));
        capacity = n;
    }
    void upload(Device<T>& dst, const std::vector<T>& src, cudaStream_t stream) {
        if (src.empty())
            return;
        reserve(src.size());
        size_t bytes = src.size() * sizeof(T);
        std::memcpy(p, src.data(), bytes);
        CUDA(cudaMemcpyAsync(dst.p, p, bytes, cudaMemcpyHostToDevice, stream));
    }
};

struct Upload {
    Pinned<Row> rows;
    Pinned<Sample> samples;
    Pinned<int> source, flash;
    Pinned<QueryTile> tiles;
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

struct LayerCache {
    Device<float> state;
    Device<B> history, kv;
};

struct Layer {
    LayerCache cache;
    Device<float> input_norm, post_norm, q_norm, k_norm, alog, bias, gated_norm_weight;
    Device<B> input_proj, output_proj, conv;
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

struct SyncEvent {
    cudaEvent_t handle = nullptr;
    SyncEvent() { CUDA(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming)); }
    ~SyncEvent() {
        if (handle)
            cudaEventDestroy(handle);
    }
    SyncEvent(const SyncEvent&) = delete;
    SyncEvent& operator=(const SyncEvent&) = delete;
    void record(cudaStream_t stream) { CUDA(cudaEventRecord(handle, stream)); }
    void wait(cudaStream_t stream) { CUDA(cudaStreamWaitEvent(stream, handle, 0)); }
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
    Stream engine_stream, aux_stream_obj;
    cudaStream_t stream = engine_stream.handle;
    cudaStream_t aux_stream = aux_stream_obj.handle;
    Blas blas{stream}, aux_blas{aux_stream};
    SyncEvent moe_fork, moe_join;
    GraphCache graphs;
    // Separate shape limits prevent variable FlashAttention layouts from evicting MoE graphs.
    GraphCache mixed_rows, mixed_attention, mixed_head;
    int max_rows, max_seqs, page_stride, page_count, shared_pitch, ff_pitch, draft_depth,
        kv_blocks;
    bool prefix_cache;
    Device<B> embedding, head;
    Device<float> final_norm;
    std::vector<Layer> layers;
    std::vector<Layer*> gdn_layers;
    std::vector<B*> cache_planes;
    Device<B> gdn_only_plane;
    int gdn_groups = 0;
    Layer mtp_layer;
    Device<B> mtp_fc, mtp_input, mtp_hidden, target_hidden;
    Device<float> mtp_enorm, mtp_hnorm, mtp_norm;
    Device<int> mtp_source;
    Device<int> token_cache;
    Device<VerifiedToken> verified;
    Pinned<VerifiedToken> host_results;
    Pinned<Segment> host_segments;
    Pinned<ConvolutionTile> host_conv;
    Pinned<delta_chunk::Run> host_runs;
    Pinned<int> host_starts;
    Pinned<Segment> host_recurrent;
    std::unique_ptr<Upload[]> uploads;
    SyncEvent target_done;
    int in_flight = -1;
    Device<Row> rows;
    Device<Segment> segments;
    std::vector<ConvolutionTile> conv_tiles;
    Device<ConvolutionTile> conv_tile_device;
    Device<Sample> samples;
    Device<int> page_table, counts, expert_counts, offsets, expert, order, tile_to_slot, sampled;
    Device<B> x, normed, proj, work, context, branch, packed, gateup, activated, shared_act,
        route_weights, logits;
    Device<float> delta_qk, rope_inv_freq;
    Device<float2> gates;
    bool use_bf16_qk = false;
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
    // consecutive positions as causal chunks. It reads page_group pages per kernel block.
    // slot_pages expands the scheduler's whole group IDs for the attention kernels.
    bool flash;
    int page_group = 1, sms = 0;
    size_t flash_split_rows = 0, flash_lse_rows = 0, gateup_capacity = 0;
    FlashCall flash_single{}, flash_packed{}, flash_runs{};
    const int* flash_packed_runs = nullptr;
    std::vector<std::vector<int>> slot_pages;
    std::vector<int> flash_host;
    Device<int> flash_index;
    Device<float> flash_lse, flash_accum, flash_lse_accum;
    // Start, after embedding, after each layer's mixer and MoE, after the head.
    std::unique_ptr<Event[]> phase_events;

    Impl(const Checkpoint& model, int seqs, int max_tokens, int limit, double memory_fraction,
         bool flash_attention, bool recurrent_delta, int mtp_depth, int graph_limit,
         int mixed_graph_buckets, bool prefix_cache, int kv_blocks)
        : c(model.c), graphs(flash_attention ? graph_limit : 0),
          mixed_rows(flash_attention ? mixed_graph_buckets : 0),
          mixed_attention(flash_attention ? mixed_graph_buckets : 0),
          mixed_head(flash_attention ? mixed_graph_buckets : 0), max_rows(max_tokens),
          max_seqs(std::min(seqs, max_tokens)), page_stride(ceildiv(limit, page_size)),
          shared_pitch(ceildiv(2 * c.shared + 1, 8) * 8),
          ff_pitch(ceildiv(c.experts, 8) * 8 + shared_pitch), draft_depth(mtp_depth),
          kv_blocks(kv_blocks), prefix_cache(prefix_cache), flash(flash_attention) {
        cudaDeviceProp gpu{};
        CUDA(cudaGetDeviceProperties(&gpu, 0));

        if (gpu.major < 8)
            throw std::runtime_error("BF16 inference requires an Ampere or newer GPU (SM80+)");

        const size_t packed_rows = std::max({
            size_t(tile_bound(max_rows, c.top, c.experts, moe_tile_rows)) * moe_tile_rows,
            size_t(tile_bound(max_rows, c.top, c.experts, moe_wide_tile_rows)) * moe_wide_tile_rows,
            size_t(tile_bound(max_rows, c.top, c.experts, moe_prefill_tile_rows)) *
                moe_prefill_tile_rows,
        });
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
                size_t(shared_pitch - (2 * c.shared + 1)) * c.hidden);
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
        CUDA(cudaMemset(counts.p, 0, c.experts * sizeof(int)));
        expert_counts.allocate(c.experts);
        offsets.allocate(c.experts + 1);
        tile_to_slot.allocate(packed_rows);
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
        use_bf16_qk = !recurrent_delta && c.dk == 128 && c.dv == 128 && c.channels() % 4 == 0 &&
                      (c.channels() + c.vwidth() + 2 * c.value_heads) % 4 == 0;
        if (c.rotary_dim > 0) {
            const int half = c.rotary_dim / 2;
            std::vector<float> inv_freq(half);
            for (int j = 0; j < half; ++j)
                inv_freq[j] = float(std::pow(double(c.theta), -2.0 * j / c.rotary_dim));
            rope_inv_freq.allocate(half);
            rope_inv_freq.upload(inv_freq.data(), half);
        }
        gates.allocate(r * c.value_heads);
        packed.allocate(r * c.top * c.hidden);
        size_t gateup_elements = packed_rows * 2 * c.intermediate;
        const bool enable_delta_chunk = flash && !recurrent_delta && limit >= delta_chunk::width &&
                                        c.dk % 16 == 0 && c.dv % 16 == 0 &&
                                        std::count(c.full.begin(), c.full.end(), false);
        if (enable_delta_chunk) {
            const size_t full_chunks = max_rows / delta_chunk::width;
            const size_t chunk_ws =
                full_chunks * c.value_heads * delta_chunk::chunk_bytes(c.dk, c.dv);
            gateup_elements = std::max(gateup_elements, (chunk_ws + sizeof(B) - 1) / sizeof(B));
        }
        gateup.allocate(gateup_elements);
        gateup_capacity = gateup_elements;
        // Chunk workspace occupies idle MoE workspace. Excess chunks can always run recurrently.
        if (enable_delta_chunk)
            delta_capacity =
                std::min<size_t>(max_rows / delta_chunk::width,
                                 gateup_elements * sizeof(B) /
                                     (c.value_heads * delta_chunk::chunk_bytes(c.dk, c.dv)));
        if (delta_capacity) {
            delta_chunk::configure(c.dk, c.dv);
            delta_runs.allocate(std::min(delta_capacity, max_seqs));
            delta_starts.allocate(delta_capacity);
            delta_recurrent.allocate(max_seqs);
        }
        activated.allocate(packed_rows * c.intermediate);
        logits.allocate(size_t(max_outputs) * c.vocab);
        winners.allocate(size_t(max_outputs) * ceildiv(c.vocab, sample_tile));
        if (flash) {
            const int max_packed_q =
                (group > 1 && group <= 64 && (c.head_dim & 7) == 0) ? (64 / group) : 1;
            // Block tables, key lengths, and either query offsets or packed {first, len} pairs.
            flash_index.allocate(size_t(max_rows) * (page_stride / page_group + 3) + 1);
            flash_lse_rows = std::max(size_t(max_rows), size_t(max_seqs) * max_packed_q);
            flash_lse.allocate(flash_lse_rows * c.heads);
            flash_accum.allocate(flash_split_rows * c.head_dim);
            flash_lse_accum.allocate(flash_split_rows);
        } else {
            attention_tiles.allocate(max_rows);
            attention_partial.allocate(attention_slots * group * c.head_dim);
            attention_stats.allocate(attention_slots * group);
        }

        sampled.allocate(max_outputs);
        token_cache.allocate(size_t(max_seqs) * (1 + draft_depth));
        verified.allocate(max_outputs);
        host_results.reserve(max_outputs);
        uploads = std::make_unique<Upload[]>(1 + draft_depth);
        page_table.allocate(size_t(max_seqs) * page_stride);
        const int full = std::count(c.full.begin(), c.full.end(), true);
        const int linear = int(layers.size()) - full, kv_layers = full + (mtp_depth > 0);
        gdn_groups = ceildiv(linear, std::max(1, full));
        const size_t slot_cost = linear * gdn_checkpoint_bytes(c);
        const size_t plane_elements = 2 * size_t(c.kvwidth()) * page_size;
        // Every pool page has one slice in each attention layer. A GDN group
        // reuses these same slices. A recurrent-only model needs one backing plane.
        const size_t page_cost =
            std::max(kv_layers, int(prefix_cache)) * plane_elements * sizeof(B);
        const int block_pages = prefix_checkpoint_tokens(c, page_group) / page_size;
        const startup::PoolLimits limits{slot_cost, page_cost, block_pages,
                                         kv_layers ? ceildiv(page_stride, block_pages) : 0,
                                         gdn_groups};
        size_t before, total;
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemGetInfo(&before, &total));
        const size_t reserve = size_t((1.0 - memory_fraction) * total);
        // Bound the dummy shape by what could fit. Final slots and KV storage are allocated
        // only after the eager forward and the destruction of its disposable cache.
        const auto upper = limits.fit(startup::available_bytes(before, reserve), max_seqs,
                                      prefix_cache, kv_blocks);
        const auto batch =
            startup::dummy_batch(max_rows, upper.slots, limit, block_pages * page_size,
                                 upper.pages / block_pages, kv_layers != 0, mtp_depth, c.vocab);
        const size_t transient = profile_forward(batch, kv_layers != 0);
        size_t after;
        CUDA(cudaMemGetInfo(&after, &total));
        const size_t available =
            startup::available_bytes(std::min(before, after), reserve, transient);
        const auto pool = limits.fit(available, max_seqs, prefix_cache, kv_blocks);
        max_seqs = pool.slots;
        page_count = pool.pages;
        slot_pages.resize(max_seqs);
        if (mtp_depth)
            mtp_layer.cache.kv.allocate(page_count * plane_elements);

        for (size_t i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];

            if (c.full[i]) {
                l.cache.kv.allocate(page_count * plane_elements);
                cache_planes.push_back(l.cache.kv.p);
            } else {
                l.cache.state.allocate(size_t(max_seqs) * c.value_heads * c.dv * c.dk);
                l.cache.history.allocate(size_t(max_seqs) * (c.conv - 1) * c.channels());
                gdn_layers.push_back(&l);
            }
        }
        if (mtp_depth)
            cache_planes.push_back(mtp_layer.cache.kv.p);
        if (!kv_layers && prefix_cache) {
            gdn_only_plane.allocate(page_count * plane_elements);
            cache_planes.push_back(gdn_only_plane.p);
        }

        std::cerr << "Eager startup profile: " << batch.rows.size() << " rows, "
                  << batch.segments.size() << " sequences, free before/after " << before << "/"
                  << after << " bytes, sampled transient headroom " << transient
                  << " bytes, KV pool " << page_count * page_cost << " bytes\n";
        std::cerr << "Loaded " << model.tensors.size() << " tensors on " << gpu.name << ", "
                  << max_seqs << " request slots, " << page_count << " KV pages"
                  << (flash ? ", FlashAttention 2" : "")
                  << (delta_runs.p ? ", 64-token DeltaNet prefill" : "")
                  << (mtp_depth ? ", MTP drafts " + std::to_string(mtp_depth) : "")
                  << (block_pages
                          ? ", " + std::to_string(page_count / block_pages) + " KV blocks"
                          : "")
                  << (prefix_cache ? ", prefix cache enabled" : "")
                  << (flash && graph_limit ? ", CUDA graphs" : "") << "\n";
    }

    void plan_convolution(const Batch& b, bool async) {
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
        if (async)
            host_conv.upload(conv_tile_device, conv_tiles, stream);
        else
            conv_tile_device.upload(conv_tiles.data(), conv_tiles.size());
    }

    template <bool verify = false>
    void delta(Layer& l, LayerCache& cache, int n, int ns) {
        int pitch = c.channels() + c.vwidth() + 2 * c.value_heads;
        blas.linear(normed.p, l.input_proj.p, proj.p, n, c.hidden, pitch);
        if (!verify && c.conv == 4 && c.channels() % 4 == 0 && pitch % 4 == 0) {
            const int blocks4 = ceildiv(c.channels() / 4, 64);
            if (conv_tiles.empty()) {
                convolution_k4_vec4<false><<<dim3(blocks4, ns), 64, 0, stream>>>(
                    proj.p, l.conv.p, cache.history.p, work.p, segments.p, c.channels(), pitch);
            } else {
                convolution_k4_vec4<true><<<dim3(blocks4, conv_tiles.size()), 64, 0, stream>>>(
                    proj.p, l.conv.p, cache.history.p, work.p, segments.p, c.channels(), pitch,
                    conv_tile_device.p);
            }
        } else {
            int blocks = ceildiv(c.channels(), 128);
            if (conv_tiles.empty()) {
                convolution<verify><<<dim3(blocks, ns), 128, 0, stream>>>(
                    proj.p, l.conv.p, cache.history.p, work.p, segments.p, c.channels(), pitch,
                    c.conv, l.conv_journal.p, draft_depth);
            } else {
                convolution<verify, true><<<dim3(blocks, conv_tiles.size()), 128, 0, stream>>>(
                    proj.p, l.conv.p, cache.history.p, work.p, segments.p, c.channels(), pitch,
                    c.conv, l.conv_journal.p, draft_depth, conv_tile_device.p);
            }
        }
        const Segment* recurrent = segments.p;
        if (use_bf16_qk) {
            B* qk_bf16 = reinterpret_cast<B*>(delta_qk.p);
            delta_inputs_128<B><<<dim3(n, ceildiv(c.key_heads, 8)), 256, 0, stream>>>(
                work.p, proj.p, l.alog.p, l.bias.p, qk_bf16, gates.p, c.key_heads, c.value_heads,
                c.vwidth(), c.channels(), pitch);
            if (!delta_plan.runs.empty()) {
                delta_chunk::forward(delta_plan, delta_runs.p, delta_starts.p, gateup.p, qk_bf16,
                                     work.p, gates.p, cache.state.p, context.p, c.key_heads,
                                     c.value_heads, c.dk, c.dv, stream);
                recurrent = delta_recurrent.p;
                ns = delta_plan.recurrent.size();
            }
            if (ns) {
                dim3 grid(ceildiv(c.dv, 4), c.value_heads, ns);
                delta_scan<4, verify, B><<<grid, 128, 0, stream>>>(
                    qk_bf16, work.p, gates.p, cache.state.p, context.p, recurrent, c.key_heads,
                    c.value_heads, c.dk, c.dv, c.channels(), l.state_changes.p, l.state_factors.p,
                    draft_depth);
            }
        } else {
            if (c.dk == 128 && c.channels() % 4 == 0 && pitch % 4 == 0) {
                delta_inputs_128<float><<<dim3(n, ceildiv(c.key_heads, 8)), 256, 0, stream>>>(
                    work.p, proj.p, l.alog.p, l.bias.p, delta_qk.p, gates.p, c.key_heads,
                    c.value_heads, c.vwidth(), c.channels(), pitch);
            } else {
                delta_inputs<<<dim3(n, c.key_heads), 256, 0, stream>>>(
                    work.p, proj.p, l.alog.p, l.bias.p, delta_qk.p, gates.p, c.key_heads,
                    c.value_heads, c.dk, c.vwidth(), c.channels(), pitch);
            }
            if (!delta_plan.runs.empty()) {
                delta_chunk::forward(delta_plan, delta_runs.p, delta_starts.p, gateup.p, delta_qk.p,
                                     work.p, gates.p, cache.state.p, context.p, c.key_heads,
                                     c.value_heads, c.dk, c.dv, stream);
                recurrent = delta_recurrent.p;
                ns = delta_plan.recurrent.size();
            }
            if (ns) {
                dim3 grid(ceildiv(c.dv, 4), c.value_heads, ns);
                if (c.dk <= 128)
                    delta_scan<4, verify, float><<<grid, 128, 0, stream>>>(
                        delta_qk.p, work.p, gates.p, cache.state.p, context.p, recurrent,
                        c.key_heads, c.value_heads, c.dk, c.dv, c.channels(), l.state_changes.p,
                        l.state_factors.p, draft_depth);
                else
                    delta_scan<8, verify, float><<<grid, 128, 0, stream>>>(
                        delta_qk.p, work.p, gates.p, cache.state.p, context.p, recurrent,
                        c.key_heads, c.value_heads, c.dk, c.dv, c.channels(), l.state_changes.p,
                        l.state_factors.p, draft_depth);
            }
        }

        if (c.dv == 128 && c.channels() % 4 == 0 && pitch % 4 == 0) {
            gated_norm_128<<<dim3(n, ceildiv(c.value_heads, 8)), 256, 0, stream>>>(
                context.p, proj.p, l.gated_norm_weight.p, c.value_heads, pitch, c.channels(),
                c.eps);
        } else {
            gated_norm<<<dim3(n, c.value_heads), 256, 0, stream>>>(
                context.p, proj.p, l.gated_norm_weight.p, c.value_heads, c.dv, pitch, c.channels(),
                c.eps);
        }
        blas.linear(context.p, l.output_proj.p, branch.p, n, c.vwidth(), c.hidden);
    }
    // Group the rows into query tiles, single rows first and each kind longest first, then split
    // key stages only when (tile, KV head) pairs alone cannot fill the GPU. Each split then covers
    // about total / target stages, and the longest tile decides the split count.
    void plan_attention(const std::vector<Row>& batch, Upload* stage = nullptr) {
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
        if (stage)
            stage->tiles.upload(attention_tiles, query_tiles, stream);
        else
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
    void plan_flash(const std::vector<Row>& batch, Upload* stage = nullptr) {
        const int n = int(batch.size()), tokens = page_group * page_size;
        const int width = page_stride / page_group, capacity = page_stride * page_size;
        const int group = c.heads / c.kv_heads;
        const int max_packed_q =
            (group > 1 && group <= 64 && (c.head_dim & 7) == 0) ? (64 / group) : 0;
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

        size_t packed_end = 0;
        int packed_max_q = 0;
        if (max_packed_q >= 2) {
            while (packed_end < runs.size() && runs[packed_end].second <= max_packed_q) {
                packed_max_q = std::max(packed_max_q, runs[packed_end].second);
                ++packed_end;
            }
        }
        const size_t packed_elems = packed_end * size_t(packed_max_q) * c.qwidth();
        const bool use_packed = packed_end > singles && 2 * packed_elems <= gateup_capacity &&
                                packed_end * size_t(packed_max_q) <= flash_lse_rows;

        FlashCall* calls[] = {&flash_single, &flash_packed, &flash_runs};
        const std::pair<size_t, size_t> ranges[] = {
            {0, use_packed ? 0 : singles},
            {0, use_packed ? packed_end : 0},
            {use_packed ? packed_end : singles, runs.size()},
        };
        size_t starts[3];
        flash_host.clear();
        flash_packed_runs = nullptr;

        for (int k = 0; k < 3; ++k) {
            const auto [begin, end] = ranges[k];
            FlashCall& call = *calls[k];
            call = FlashCall{};
            starts[k] = flash_host.size();

            if (begin == end)
                continue;

            const size_t first = runs[begin].first;
            call.q = k == 1 ? gateup.p : work.p + first * c.qwidth();
            call.out = k == 1 ? gateup.p + packed_elems : context.p + first * c.qwidth();
            call.heads = c.heads;
            call.kv_heads = c.kv_heads;
            call.head_dim = c.head_dim;
            call.sequences = int(end - begin);
            call.block_stride = width;
            call.splits = 1;
            call.gqa_group = k == 1 ? group : 1;
            call.lse = flash_lse.p;
            call.accum = flash_accum.p;
            call.lse_accum = flash_lse_accum.p;

            if (k == 1) {
                for (size_t r = begin; r < end; ++r) {
                    flash_host.push_back(runs[r].first);
                    flash_host.push_back(runs[r].second);
                }
            } else if (k == 2) {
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

        if (stage)
            stage->flash.upload(flash_index, flash_host, stream);
        else
            flash_index.upload(flash_host.data(), flash_host.size());

        for (int k = 0; k < 3; ++k) {
            FlashCall& call = *calls[k];

            if (!call.sequences)
                continue;

            const int* table = flash_index.p + starts[k];

            if (k == 1) {
                flash_packed_runs = table;
                table += 2 * call.sequences;
            } else if (k == 2) {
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

        if (flash_packed.sequences) {
            const size_t pairs =
                size_t(flash_packed.sequences) * flash_packed.max_queries * c.heads;
            const int splits = flash_splits(flash_packed.sequences, c.heads, c.kv_heads,
                                            flash_packed.max_keys, c.head_dim, sms);
            flash_packed.splits =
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
    void full_attention(Layer& l, B* kv, int n) {
        const int group = c.heads / c.kv_heads;
        blas.linear(normed.p, l.input_proj.p, proj.p, n, c.hidden, 2 * (c.qwidth() + c.kvwidth()));
        const int half_rot = c.rotary_dim >> 1;
        if (c.head_dim == 256 && c.rotary_dim > 0 && c.rotary_dim <= 256 &&
            (c.rotary_dim & 15) == 0 && (half_rot & (half_rot - 1)) == 0) {
            prepare_attention_256<<<dim3(n, ceildiv(c.heads + c.kv_heads, 8)), 256, 0, stream>>>(
                proj.p, rows.p, page_table.p, l.q_norm.p, l.k_norm.p, rope_inv_freq.p, work.p, kv,
                c.heads, c.kv_heads, c.rotary_dim, c.eps, page_stride);
        } else {
            prepare_attention<<<dim3(n, c.heads + c.kv_heads), 256, 0, stream>>>(
                proj.p, rows.p, page_table.p, l.q_norm.p, l.k_norm.p, work.p, kv, c.heads,
                c.kv_heads, c.head_dim, c.rotary_dim, c.theta, c.eps, page_stride);
        }

        if (flash) {
            if (flash_single.sequences) {
                flash_single.cache = kv;
                flash_attention(flash_single, stream);
            }
            if (flash_packed.sequences) {
                const dim3 grid(flash_packed.sequences * flash_packed.max_queries,
                                ceildiv(c.heads, 8));
                pack_flash_q<<<grid, 256, 0, stream>>>(
                    work.p, const_cast<B*>(flash_packed.q), flash_packed_runs,
                    flash_packed.max_queries, c.heads, c.kv_heads, c.head_dim);
                flash_packed.cache = kv;
                flash_attention(flash_packed, stream);
                unpack_flash_o<<<grid, 256, 0, stream>>>(
                    flash_packed.out, context.p, flash_packed_runs, flash_packed.max_queries,
                    c.heads, c.kv_heads, c.head_dim);
            }
            if (flash_runs.sequences) {
                flash_runs.cache = kv;
                flash_attention(flash_runs, stream);
            }

            if ((c.head_dim & 7) == 0) {
                gate_attention_vec<<<dim3(n, ceildiv(c.heads, 8)), 256, 0, stream>>>(
                    context.p, proj.p, c.heads, c.kv_heads, c.head_dim);
            } else {
                gate_attention<<<dim3(n, c.heads), c.head_dim, 0, stream>>>(
                    context.p, proj.p, c.heads, c.kv_heads);
            }
            blas.linear(context.p, l.output_proj.p, branch.p, n, c.qwidth(), c.hidden);
            return;
        }

        const int multi_tiles = int(query_tiles.size()) - single_tiles;

        if (single_tiles)
            attend.single<<<dim3(attention_splits, c.kv_heads, single_tiles), 32 * attention_warps, attend.single_smem, stream>>>(
                work.p, proj.p, rows.p, attention_tiles.p, page_table.p, kv, context.p,
                attention_partial.p, attention_stats.p, c.kv_heads, group, page_stride,
                attention_span);

        if (multi_tiles)
            attend.multi<<<dim3(attention_splits, c.kv_heads, multi_tiles), 32 * attention_warps, attend.multi_smem, stream>>>(
                work.p, proj.p, rows.p, attention_tiles.p + single_tiles, page_table.p, kv,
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
    B* shared_proj_buffer(int n) const {
        return proj.p + size_t(ceildiv(n * c.experts, 8)) * 8;
    }
    void route_experts(Layer& l, int n) {
        blas.linear(normed.p, l.router_shared.p, proj.p, n, c.hidden, c.experts);
        if (c.experts == 256 && c.top == 8)
            route_256_top8<<<ceildiv(n, 4), 128, 0, stream>>>(proj.p, c.experts, n, counts.p,
                                                            expert.p, order.p, route_weights.p);
        else
            route<<<n, 256, 0, stream>>>(proj.p, c.experts, c.experts, c.top, counts.p, expert.p,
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
        tile_offsets<<<1, 256, 0, stream>>>(counts.p, offsets.p, c.experts, tile_rows, !events,
                                            expert_counts.p);
        build_slot_map<<<ceildiv(n * c.top, 256), 256, 0, stream>>>(
            expert.p, order.p, offsets.p, tile_to_slot.p, n * c.top, tile_rows);
        mark(1);
        moe_gemm::Experts::up<tile_rows>(normed.p, l.expert_up.p, activated.p, offsets.p,
                                         expert_counts.p, tile_to_slot.p, c.experts, c.top, bound,
                                         c.hidden, c.intermediate, stream);
        mark(2);
        moe_gemm::Experts::down<tile_rows>(activated.p, l.expert_down.p, packed.p, offsets.p,
                                           expert_counts.p, tile_to_slot.p, c.experts, c.top, bound,
                                           c.hidden, c.intermediate, stream);
        mark(3);
    }
    void routed_experts(Layer& l, int n, ExpertEvents* events = nullptr) {
        // Wider tiles reuse weights across more tokens. Keep smaller tiles when average routing
        // load is low enough that padding would dominate the extra rows.
        if (n * c.top >= 128 * c.experts)
            routed_experts_tiled<moe_prefill_tile_rows>(l, n, events);
        else if (n * c.top >= 32 * c.experts)
            routed_experts_tiled<moe_wide_tile_rows>(l, n, events);
        else
            routed_experts_tiled<moe_tile_rows>(l, n, events);
    }
    void run_shared_expert(Layer& l, int n, B* shared_proj, Blas& target_blas,
                           cudaStream_t target_stream) {
        const B* shared_weights = l.router_shared.p + size_t(c.experts) * c.hidden;
        target_blas.linear(normed.p, shared_weights, shared_proj, n, c.hidden, shared_pitch);
        const int swiglu_items =
            (c.shared % 8 == 0 && shared_pitch % 8 == 0) ? n * (c.shared >> 3) : n * c.shared;
        swiglu<<<ceildiv(swiglu_items, 256), 256, 0, target_stream>>>(shared_proj, shared_act.p, n,
                                                                      c.shared, shared_pitch, 0);
        target_blas.linear(shared_act.p, l.shared_down.p, branch.p, n, c.shared, c.hidden);
    }
    void run_moe(Layer& l, int n, B* hidden, const float* next_norm_w = nullptr,
                 B* next_normed = nullptr) {
        B* shared_proj = shared_proj_buffer(n);
        // Fork aux_stream after post_norm so the shared expert overlaps the routed experts inside
        // both eager execution and captured CUDA graphs.
        moe_fork.record(stream);
        moe_fork.wait(aux_stream);

        route_experts(l, n);
        run_shared_expert(l, n, shared_proj, aux_blas, aux_stream);
        moe_join.record(aux_stream);

        routed_experts(l, n);
        moe_join.wait(stream);

        if (next_norm_w) {
            combine_vec<true><<<n, 256, 0, stream>>>(
                hidden, packed.p, route_weights.p, branch.p, shared_proj, shared_pitch,
                2 * c.shared, c.top, c.hidden, next_norm_w, next_normed, c.eps);
        } else {
            combine_vec<false><<<n, 256, 0, stream>>>(
                hidden, packed.p, route_weights.p, branch.p, shared_proj, shared_pitch,
                2 * c.shared, c.top, c.hidden);
        }
    }
    void profile_moe(Layer& l, int n, MoeLayerProfile& result) {
        ExpertEvents expert_events;
        Event router_start, shared_end;
        B* shared_proj = shared_proj_buffer(n);
        router_start.record(stream);
        route_experts(l, n);
        routed_experts(l, n, &expert_events);
        run_shared_expert(l, n, shared_proj, blas, stream);
        combine_vec<false><<<n, 256, 0, stream>>>(
            x.p, packed.p, route_weights.p, branch.p, shared_proj, shared_pitch, 2 * c.shared,
            c.top, c.hidden);
        shared_end.record(stream);
        result.counts.resize(c.experts);
        CUDA(cudaMemcpy(result.counts.data(), counts.p, c.experts * sizeof(int),
                        cudaMemcpyDeviceToHost));
        CUDA(cudaMemsetAsync(counts.p, 0, c.experts * sizeof(int), stream));
        result.router_ms = router_start.until(expert_events.front());
        result.shared_ms = expert_events.back().until(shared_end);

        for (size_t i = 0; i < result.stage_ms.size(); ++i)
            result.stage_ms[i] = expert_events[i].until(expert_events[i + 1]);
    }
    void prepare_batch(const Batch&, bool has_attention, Upload* stage = nullptr);
    void enqueue(const Batch&, std::vector<MoeLayerProfile>* profile);
    size_t profile_forward(const Batch&, bool has_attention);
    void forward(int n, int ns, int outputs, bool verify, Event* marks,
                 std::vector<MoeLayerProfile>* profile, LayerCache* scratch = nullptr);
    void forward_mixed(int n, int ns, int outputs, bool verify);
    void layer_input(Layer& l, int n);
    void layer_output(Layer& l, int n, Event* mixer_end = nullptr,
                      MoeLayerProfile* profile = nullptr, const float* next_norm_w = nullptr);
    void forward_head(int n, int outputs);
    void forward_draft(int n, int count, bool from_target, B* kv);
    std::vector<long long> graph_key(std::initializer_list<long long> head) const;
};

Engine::Engine(const Checkpoint& model, int seqs, int max_rows, int limit, double fraction,
               bool flash_attention, bool recurrent_delta, int mtp_depth, int cuda_graphs,
               int mixed_graph_buckets, bool prefix_cache, int kv_blocks)
    : impl(std::make_unique<Impl>(model, seqs, max_rows, limit, fraction, flash_attention,
                                  recurrent_delta, mtp_depth, cuda_graphs, mixed_graph_buckets,
                                  prefix_cache, kv_blocks)),
      slots(impl->max_seqs), pages(impl->page_count), page_group(impl->page_group),
      prefix_block_tokens(prefix_checkpoint_tokens(model.c, page_group)),
      prefix_cache(impl->prefix_cache),
      has_attention(mtp_depth || std::count(model.c.full.begin(), model.c.full.end(), true)),
      gdn_groups(impl->gdn_groups) {}
Engine::~Engine() {
    // A final draft or an interrupted target may still reference pinned storage.
    cudaStreamSynchronize(impl->stream);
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
void Engine::map_blocks(int slot, const std::vector<int>& blocks, size_t first) {
    auto& e = *impl;
    auto& pages = e.slot_pages.at(slot);
    const size_t start = expand_block_pages(pages, blocks, first, e.page_stride);
    if (start < pages.size())
        CUDA(cudaMemcpy(e.page_table.p + size_t(slot) * e.page_stride + start, pages.data() + start,
                        (pages.size() - start) * sizeof(int), cudaMemcpyHostToDevice));
}

void Engine::transfer_gdn_state(int slot, int group, int block_id, bool save) {
    auto& e = *impl;
    const size_t state = size_t(e.c.value_heads) * e.c.dk * e.c.dv;
    const size_t history = size_t(e.c.channels()) * (e.c.conv - 1);
    const size_t block_bytes = size_t(prefix_block_tokens) * 2 * e.c.kvwidth() * sizeof(B);
    // In each (GDN, GDN, GDN, attention) repeat, the three GDN layers use
    // different group block IDs in the same attention plane.
    for (int i = group, plane = 0; i < int(e.gdn_layers.size()); i += gdn_groups, ++plane) {
        auto& layer = *e.gdn_layers[i];
        transfer_gdn_layer(
            block_id, block_bytes, e.cache_planes[plane], layer.cache.state.p + slot * state,
            state * sizeof(float), history ? layer.cache.history.p + slot * history : nullptr,
            history * sizeof(B), save, [&](void* dst, const void* src, size_t n) {
                CUDA(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, e.stream));
            });
    }
}

void Engine::Impl::layer_input(Layer& l, int n) {
    norm<<<n, 256, 0, stream>>>(x.p, l.input_norm.p, normed.p, c.hidden, c.eps);
}

void Engine::Impl::layer_output(Layer& l, int n, Event* mixer_end, MoeLayerProfile* profile,
                                const float* next_norm_w) {
    if (mixer_end) {
        residual<<<ceildiv(n * c.hidden, 256), 256, 0, stream>>>(x.p, branch.p, n * c.hidden);
        mixer_end->record(stream);
        norm<<<n, 256, 0, stream>>>(x.p, l.post_norm.p, normed.p, c.hidden, c.eps);
    } else {
        residual_norm<<<n, 256, 0, stream>>>(x.p, branch.p, l.post_norm.p, normed.p, c.hidden,
                                             c.eps);
    }
    if (profile) {
        profile_moe(l, n, *profile);
    } else {
        run_moe(l, n, x.p, next_norm_w, next_norm_w ? normed.p : nullptr);
    }
}

// The launches of one step after its uploads and plans. Without events or a MoE profile it reads
// nothing from the host but the arguments and the plans, which graph_key covers.
void Engine::Impl::forward(int n, int ns, int outputs, bool verify, Event* marks,
                           std::vector<MoeLayerProfile>* profile, LayerCache* scratch) {
    const size_t layer_count = layers.size();
    embed<<<n, 256, 0, stream>>>(rows.p, embedding.p, x.p, c.hidden);

    if (marks)
        marks[1].record(stream);

    const bool fuse_next_norm = !marks && !profile;
    if (fuse_next_norm && layer_count > 0)
        layer_input(layers[0], n);

    for (size_t i = 0; i < layer_count; ++i) {
        auto& l = layers[i];
        auto& cache = scratch ? *scratch : l.cache;
        if (!fuse_next_norm)
            layer_input(l, n);

        if (c.full[i])
            full_attention(l, cache.kv.p, n);
        else if (verify)
            delta<true>(l, cache, n, ns);
        else
            delta(l, cache, n, ns);

        const float* next_norm =
            (fuse_next_norm && i + 1 < layer_count) ? layers[i + 1].input_norm.p : nullptr;
        layer_output(l, n, marks ? &marks[2 + 2 * i] : nullptr,
                     profile ? &(*profile)[i] : nullptr, next_norm);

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
            if (previous == end) {
                embed<<<n, 256, 0, stream>>>(rows.p, embedding.p, x.p, c.hidden);
                if (first < end)
                    layer_input(layers[first], n);
            } else {
                const float* next_norm = (first < end) ? layers[first].input_norm.p : nullptr;
                layer_output(layers[previous], n, nullptr, nullptr, next_norm);
            }

            for (size_t i = first; i < next; ++i) {
                auto& l = layers[i];
                full_attention(l, l.cache.kv.p, n);
                const float* next_norm = (i + 1 < end) ? layers[i + 1].input_norm.p : nullptr;
                layer_output(l, n, nullptr, nullptr, next_norm);
            }
        });

        if (next < end) {
            if (verify)
                delta<true>(layers[next], layers[next].cache, n, ns);
            else
                delta(layers[next], layers[next].cache, n, ns);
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

void Engine::Impl::forward_draft(int n, int count, bool from_target, B* kv) {
    auto& l = mtp_layer;
    mtp::inputs<<<dim3(n, 2), 256, 0, stream>>>(
        rows.p, mtp_source.p, embedding.p, from_target ? target_hidden.p : mtp_hidden.p,
        mtp_enorm.p, mtp_hnorm.p, mtp_input.p, c.hidden, c.eps);
    blas.linear(mtp_input.p, mtp_fc.p, x.p, n, 2 * c.hidden, c.hidden);
    norm<<<n, 256, 0, stream>>>(x.p, l.input_norm.p, normed.p, c.hidden, c.eps);
    full_attention(l, kv, n);
    if (!count)
        return;

    // The attention projection consumed the draft input workspace. Reuse it
    // for the rows selected to feed the MLP and sample another draft token.
    B* selected = mtp_input.p;
    mtp::selected_residual<<<count, 256, 0, stream>>>(x.p, branch.p, samples.p, selected, c.hidden);
    norm<<<count, 256, 0, stream>>>(selected, l.post_norm.p, normed.p, c.hidden, c.eps);
    run_moe(l, count, selected, mtp_norm.p, normed.p);
    mtp::scatter<<<count, 256, 0, stream>>>(normed.p, samples.p, mtp_hidden.p, c.hidden);
    sample_hidden(count);
}

// Every host value the launches of a planned FlashAttention step depend on besides the arguments
// of forward or forward_draft: device buffers are fixed and the rest is uploaded per step.
std::vector<long long> Engine::Impl::graph_key(std::initializer_list<long long> head) const {
    std::vector<long long> key(head);

    for (const FlashCall* call : {&flash_single, &flash_packed, &flash_runs})
        key.insert(key.end(), {call->sequences, call->rows, call->max_queries, call->max_keys,
                               call->splits});

    return key;
}

void Engine::Impl::prepare_batch(const Batch& b, bool has_attention, Upload* stage) {
    if (stage) {
        stage->rows.upload(rows, b.rows, stream);
        host_segments.upload(segments, b.segments, stream);
        stage->samples.upload(samples, b.samples, stream);
    } else {
        rows.upload(b.rows.data(), b.rows.size());
        segments.upload(b.segments.data(), b.segments.size());
        samples.upload(b.samples.data(), b.samples.size());
    }
    plan_convolution(b, stage != nullptr);
    if (delta_capacity) {
        delta_plan.build(b, delta_capacity);
        if (stage) {
            host_runs.upload(delta_runs, delta_plan.runs, stream);
            host_starts.upload(delta_starts, delta_plan.starts, stream);
            host_recurrent.upload(delta_recurrent, delta_plan.recurrent, stream);
        } else {
            delta_runs.upload(delta_plan.runs.data(), delta_plan.runs.size());
            delta_starts.upload(delta_plan.starts.data(), delta_plan.starts.size());
            delta_recurrent.upload(delta_plan.recurrent.data(), delta_plan.recurrent.size());
        }
    }
    if (has_attention) {
        if (flash)
            plan_flash(b.rows, stage);
        else
            plan_attention(b.rows, stage);
    }
}

size_t Engine::Impl::profile_forward(const Batch& batch, bool has_attention) {
    const int n = batch.rows.size(), ns = batch.segments.size(), outputs = batch.samples.size();
    // Every dummy sequence starts at position zero. Layers execute in order on one stream
    // and can reuse the same K/V plane and recurrent state without allocating the real pool.
    LayerCache scratch;
    if (has_attention) {
        int pages = 0;
        slot_pages.resize(ns);
        for (const auto& s : batch.segments) {
            auto& mapped = slot_pages[s.slot];
            mapped.resize(ceildiv(s.length, page_size * page_group) * page_group);
            std::iota(mapped.begin(), mapped.end(), pages);
            pages += int(mapped.size());
            CUDA(cudaMemcpy(page_table.p + size_t(s.slot) * page_stride, mapped.data(),
                            mapped.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        scratch.kv.allocate(size_t(pages) * page_size * 2 * c.kvwidth());
    }
    if (gdn_groups) {
        scratch.state.allocate(size_t(ns) * c.value_heads * c.dv * c.dk);
        scratch.history.allocate(size_t(ns) * (c.conv - 1) * c.channels());
    }
    if (draft_depth) {
        std::vector<int> source(n);
        std::iota(source.begin(), source.end(), 0);
        mtp_source.upload(source.data(), source.size());
    }
    int device;
    CUDA(cudaGetDevice(&device));
    auto read_free = [device] {
        // The sampler thread must observe the same CUDA device as the inference thread.
        CUDA(cudaSetDevice(device));
        size_t free, total;
        CUDA(cudaMemGetInfo(&free, &total));
        return free;
    };
    const auto transient = startup::measure_transient(read_free, [&] {
        prepare_batch(batch, has_attention);
        forward(n, ns, outputs, batch.draft_rows > 0, nullptr, nullptr, &scratch);
        if (draft_depth) {
            std::vector<Sample> last;
            for (const auto& s : batch.segments)
                last.push_back({s.first + s.length - 1, 0, 0});
            samples.upload(last.data(), last.size());
            forward_draft(n, ns, true, scratch.kv.p);
        }
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(stream));
    });
    slot_pages.clear();
    return transient;
}

void Engine::Impl::enqueue(const Batch& b, std::vector<MoeLayerProfile>* profile) {
    const int n = b.rows.size(), ns = b.segments.size(), outputs = b.samples.size();
    const bool verify = b.draft_rows > 0 || b.replay_drafts;
    if (!profile && mixed_rows.enabled() && b.decode_rows > 0 && b.decode_rows < n) {
        forward_mixed(n, ns, outputs, verify);
    } else if (profile || b.decode_rows != n || !delta_plan.runs.empty()) {
        forward(n, ns, outputs, verify, nullptr, profile);
    } else {
        graphs.run(stream, graph_key({0, n, ns, outputs, verify}),
                   [&] { forward(n, ns, outputs, verify, nullptr, nullptr); });
    }
}

void Engine::launch(const Batch& b) {
    auto& e = *impl;
    if (e.in_flight >= 0)
        throw std::logic_error("target already in flight");
    e.prepare_batch(b, has_attention, &e.uploads[0]);
    const int stride = e.draft_depth + 1;
    if (b.decode_rows)
        token_pipeline::gather<<<ceildiv(b.decode_rows, 128), 128, 0, e.stream>>>(
            e.rows.p, b.decode_rows, e.token_cache.p, stride, nullptr);
    e.enqueue(b, nullptr);
    const int n = b.samples.size();
    if (n) {
        token_pipeline::publish<<<ceildiv(n, 128), 128, 0, e.stream>>>(
            n, e.rows.p, e.samples.p, e.sampled.p, e.token_cache.p, stride, e.verified.p);
        CUDA(cudaMemcpyAsync(e.host_results.p, e.verified.p, n * sizeof(VerifiedToken),
                             cudaMemcpyDeviceToHost, e.stream));
    }
    CUDA(cudaGetLastError());
    e.target_done.record(e.stream);
    e.in_flight = n;
}

std::vector<int> Engine::collect(std::vector<uint8_t>& matches) {
    auto& e = *impl;
    if (e.in_flight < 0)
        throw std::logic_error("no target in flight");
    std::vector<int> tokens(e.in_flight);
    matches.resize(tokens.size());
    CUDA(cudaEventSynchronize(e.target_done.handle));
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = e.host_results.p[i].token;
        matches[i] = e.host_results.p[i].matched;
    }
    e.in_flight = -1;
    return tokens;
}

std::vector<int> Engine::step(const Batch& b, std::vector<float>* dump,
                              std::vector<MoeLayerProfile>* profile, StepPhases* phases) {
#ifdef QWEN_NVTX
    struct NvtxScope {
        explicit NvtxScope(const char* name) { nvtxRangePushA(name); }
        ~NvtxScope() { nvtxRangePop(); }
    } _nvtx_step("engine_step");
#endif
    auto& e = *impl;
    auto& c = e.c;
    int n = b.rows.size(), ns = b.segments.size(), outputs = b.samples.size();

    if (profile) {
        if (!b.is_decode80())
            throw std::logic_error("MoE profiling requires 80 pure decode rows");
        profile->resize(e.layers.size());
    }
    e.prepare_batch(b, has_attention);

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
    } else {
        e.enqueue(b, profile);
    }

    std::vector<int> result(outputs);

    if (outputs) {
        CUDA(cudaMemcpy(result.data(), e.sampled.p, outputs * sizeof(int), cudaMemcpyDeviceToHost));

        if (dump) {
            size_t count = size_t(outputs) * c.vocab;
            std::vector<B> host(count);
            CUDA(cudaMemcpy(host.data(), e.logits.p, count * sizeof(B), cudaMemcpyDeviceToHost));
            dump->resize(count);

            for (size_t i = 0; i < count; ++i)
                (*dump)[i] = __bfloat162float(host[i]);
        }
    } else {
        CUDA(cudaStreamSynchronize(e.stream));
    }

    CUDA(cudaGetLastError());
    return result;
}

std::vector<int> Engine::draft(const std::vector<Row>& rows, const std::vector<int>& hidden_rows,
                               const std::vector<Sample>& selections, bool from_target,
                               int device_depth) {
#ifdef QWEN_NVTX
    struct NvtxScope {
        explicit NvtxScope(const char* name) { nvtxRangePushA(name); }
        ~NvtxScope() { nvtxRangePop(); }
    } _nvtx_draft("engine_draft");
#endif
    auto& e = *impl;
    int n = rows.size(), count = selections.size();
    if (!n)
        return {};
    Upload* stage = nullptr;
    if (device_depth >= 0) {
        if (device_depth >= e.draft_depth || from_target != (device_depth == 0))
            throw std::logic_error("invalid device draft depth");
        stage = &e.uploads[device_depth + 1];
        stage->rows.upload(e.rows, rows, e.stream);
        stage->source.upload(e.mtp_source, hidden_rows, e.stream);
        stage->samples.upload(e.samples, selections, e.stream);
        token_pipeline::gather<<<ceildiv(n, 128), 128, 0, e.stream>>>(
            e.rows.p, n, e.token_cache.p, e.draft_depth + 1, from_target ? e.sampled.p : nullptr);
    } else {
        e.rows.upload(rows.data(), n);
        e.mtp_source.upload(hidden_rows.data(), n);
        e.samples.upload(selections.data(), count);
    }
    if (e.flash)
        e.plan_flash(rows, stage);
    else
        e.plan_attention(rows, stage);

    // Only single-row drafts repeat their shapes; the first draft of a round carries every
    // accepted row and prompt chunk.
    if (e.flash_runs.sequences)
        e.forward_draft(n, count, from_target, e.mtp_layer.cache.kv.p);
    else
        e.graphs.run(e.stream, e.graph_key({1, n, count, from_target}),
                     [&] { e.forward_draft(n, count, from_target, e.mtp_layer.cache.kv.p); });

    if (stage) {
        if (count)
            token_pipeline::scatter<<<ceildiv(count, 128), 128, 0, e.stream>>>(
                count, e.rows.p, e.samples.p, e.sampled.p, e.token_cache.p,
                e.draft_depth + 1, device_depth);
        CUDA(cudaGetLastError());
        return {};
    }

    std::vector<int> ids(count);
    if (count)
        CUDA(cudaMemcpy(ids.data(), e.sampled.p, count * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA(cudaGetLastError());
    return ids;
}
