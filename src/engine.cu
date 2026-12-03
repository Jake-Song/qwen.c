#include "flash_attention.hpp"
#include "kernels.cuh"
#include "delta_chunk.cuh"
#include "mtp.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <fstream>
#include <iostream>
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

struct Blas {
    cublasHandle_t handle = nullptr;
    Blas() { CUDA(cublasCreate(&handle)); }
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
    void tiles(void** ptrs, int count, int tile_rows, int in, int out) {
        const float one = 1, zero = 0;
        CUDA(cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, tile_rows, in, &one, ptrs,
                                 CUDA_R_16BF, in, ptrs + count, CUDA_R_16BF, in, &zero,
                                 ptrs + 2 * count, CUDA_R_16BF, out, count, CUBLAS_COMPUTE_32F,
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
    Device<float> state_journal;
};

int tile_bound(int rows, int top, int experts) {
    return std::min(rows * top, ceildiv(rows * top, moe_tile_rows) + experts - 1);
}

class Event {
    cudaEvent_t handle;

public:
    Event() { CUDA(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record() { CUDA(cudaEventRecord(handle)); }
    float until(const Event& end) const {
        float ms;
        CUDA(cudaEventElapsedTime(&ms, handle, end.handle));
        return ms;
    }
};
using ExpertEvents = std::array<Event, 5>;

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
    Blas blas;
    int max_rows, max_seqs, page_stride, page_count, ff_pitch;
    Device<B> embedding, head;
    Device<float> final_norm;
    std::vector<Layer> layers;
    Layer mtp_layer;
    Device<B> mtp_fc, mtp_input, mtp_hidden, target_hidden;
    Device<float> mtp_enorm, mtp_hnorm, mtp_norm;
    Device<int> mtp_source;
    Device<DraftCommit> commits;
    Device<Row> rows;
    Device<Segment> segments;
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
    Device<void*> pointers;
    Device<Winner> winners;
    // Multi-row exact-tile batches read the routed tile count before the expert GEMMs.
    bool exact_tiles;
    int* host_tiles = nullptr;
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
         bool exact_tiles, bool flash_attention, bool recurrent_delta, int mtp_depth)
        : c(model.c), max_rows(max_tokens), max_seqs(std::min(seqs, max_tokens)),
          page_stride(ceildiv(limit, page_size)),
          ff_pitch(ceildiv(c.experts + 2 * c.shared + 1, 8) * 8), exact_tiles(exact_tiles),
          flash(flash_attention) {
        cudaDeviceProp gpu{};
        CUDA(cudaGetDeviceProperties(&gpu, 0));

        if (gpu.major < 8)
            throw std::runtime_error("BF16 inference requires an Ampere or newer GPU (SM80+)");

        const int max_tiles = tile_bound(max_rows, c.top, c.experts);
        const size_t packed_rows = size_t(max_tiles) * moe_tile_rows;
        int largest_proj = std::max({ff_pitch, c.channels() + c.vwidth() + 2 * c.value_heads,
                                     2 * (c.qwidth() + c.kvwidth())});

        if (size_t(max_rows) * std::max({largest_proj, c.hidden, c.shared}) > INT_MAX ||
            packed_rows * std::max(c.hidden, 2 * c.intermediate) > INT_MAX)
            throw std::runtime_error("batch exceeds kernel index range");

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
            commits.allocate(max_seqs);
            const size_t tentative = std::min(max_rows, max_seqs * mtp_depth);
            for (size_t i = 0; i < layers.size(); ++i) {
                if (!c.full[i]) {
                    layers[i].conv_journal.allocate(tentative * c.channels());
                    layers[i].state_journal.allocate(tentative *
                                                     (c.kwidth() + c.vwidth() + c.value_heads));
                }
            }
        }

        size_t r = max_rows;
        rows.allocate(r);
        segments.allocate(max_seqs);
        int max_outputs = std::min(max_rows, max_seqs * (1 + mtp_depth));
        samples.allocate(max_outputs);
        counts.allocate(c.experts);
        offsets.allocate(c.experts + 1);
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
        pointers.allocate(6 * max_tiles);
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
        CUDA(cudaMallocHost(&host_tiles, sizeof(int)));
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
                  << (exact_tiles ? ", exact MoE tiles" : "") << (flash ? ", FlashAttention 2" : "")
                  << (delta_runs.p ? ", 64-token DeltaNet prefill" : "")
                  << (mtp_depth ? ", MTP drafts " + std::to_string(mtp_depth) : "") << "\n";
    }
    ~Impl() {
        if (host_tiles)
            cudaFreeHost(host_tiles);
    }

    template <bool verify = false>
    void delta(Layer& l, int n, int ns) {
        int pitch = c.channels() + c.vwidth() + 2 * c.value_heads;
        blas.linear(normed.p, l.input_proj.p, proj.p, n, c.hidden, pitch);
        convolution<verify><<<dim3(ceildiv(c.channels(), 128), ns), 128>>>(
            proj.p, l.conv.p, l.history.p, work.p, segments.p, c.channels(), pitch, c.conv,
            l.conv_journal.p);
        delta_inputs<<<dim3(n, c.key_heads), 256>>>(work.p, proj.p, l.alog.p, l.bias.p, delta_qk.p,
                                                    gates.p, c.key_heads, c.value_heads, c.dk,
                                                    c.vwidth(), c.channels(), pitch);
        const Segment* recurrent = segments.p;
        if (!delta_plan.runs.empty()) {
            auto* factors = reinterpret_cast<delta_chunk::Factors*>(gateup.p);
            delta_chunk::forward(delta_plan, delta_runs.p, delta_starts.p, factors, delta_qk.p,
                                 work.p, gates.p, l.state.p, context.p, c.key_heads, c.value_heads,
                                 c.dk, c.dv);
            recurrent = delta_recurrent.p;
            ns = delta_plan.recurrent.size();
        }
        if (ns) {
            dim3 grid(ceildiv(c.dv, 4), c.value_heads, ns);
            if (c.dk <= 128)
                delta_scan<4, verify><<<grid, 128>>>(
                    delta_qk.p, work.p, gates.p, l.state.p, context.p, recurrent, c.key_heads,
                    c.value_heads, c.dk, c.dv, c.channels(), l.state_journal.p);
            else
                delta_scan<8, verify><<<grid, 128>>>(
                    delta_qk.p, work.p, gates.p, l.state.p, context.p, recurrent, c.key_heads,
                    c.value_heads, c.dk, c.dv, c.channels(), l.state_journal.p);
        }

        gated_norm<<<dim3(n, c.value_heads), 256>>>(context.p, proj.p, l.gated_norm_weight.p,
                                                    c.value_heads, c.dv, pitch, c.channels(),
                                                    c.eps);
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
    // sequence, as long as the longest sequence of the step needs.
    void plan_flash(const std::vector<Row>& batch) {
        const int n = int(batch.size()), tokens = page_group * page_size;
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

        int width = 1;

        for (auto [first, count] : runs)
            width = std::max(width, ceildiv(batch[first + count - 1].pos + 1, tokens));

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
    }
    void full_attention(Layer& l, int n) {
        const int group = c.heads / c.kv_heads;
        blas.linear(normed.p, l.input_proj.p, proj.p, n, c.hidden, 2 * (c.qwidth() + c.kvwidth()));
        prepare_attention<<<dim3(n, c.heads + c.kv_heads), 256>>>(
            proj.p, rows.p, page_table.p, l.q_norm.p, l.k_norm.p, work.p, l.kv.p, c.heads,
            c.kv_heads, c.head_dim, c.rotary_dim, c.theta, c.eps, page_stride);

        if (flash) {
            for (FlashCall* call : {&flash_single, &flash_runs})
                if (call->sequences) {
                    call->cache = l.kv.p;
                    flash_attention(*call);
                }

            gate_attention<<<dim3(n, c.heads), c.head_dim>>>(context.p, proj.p, c.heads,
                                                             c.kv_heads);
            blas.linear(context.p, l.output_proj.p, branch.p, n, c.qwidth(), c.hidden);
            return;
        }

        const int multi_tiles = int(query_tiles.size()) - single_tiles;

        if (single_tiles)
            attend.single<<<dim3(attention_splits, c.kv_heads, single_tiles),
                            32 * attention_warps, attend.single_smem>>>(
                work.p, proj.p, rows.p, attention_tiles.p, page_table.p, l.kv.p, context.p,
                attention_partial.p, attention_stats.p, c.kv_heads, group, page_stride,
                attention_span);

        if (multi_tiles)
            attend.multi<<<dim3(attention_splits, c.kv_heads, multi_tiles), 32 * attention_warps,
                           attend.multi_smem>>>(
                work.p, proj.p, rows.p, attention_tiles.p + single_tiles, page_table.p, l.kv.p,
                context.p, attention_partial.p, attention_stats.p, c.kv_heads, group,
                page_stride, attention_span);

        if (attention_splits > 1)
            merge_attention<<<dim3(n, c.heads), c.head_dim>>>(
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
            sample_tiles<<<dim3(tiles, n), 256>>>(logits.p + size_t(first) * c.vocab,
                                                  samples.p + first,
                                                  winners.p + size_t(first) * tiles, c.vocab);
        }
        sample_final<<<count, 256>>>(winners.p, sampled.p, tiles);
    }
    void route_experts(Layer& l, int n) {
        blas.linear(normed.p, l.router_shared.p, proj.p, n, c.hidden, ff_pitch);
        CUDA(cudaMemsetAsync(counts.p, 0, c.experts * sizeof(int)));
        route<<<n, 256>>>(proj.p, ff_pitch, c.experts, c.top, counts.p, expert.p, order.p,
                          route_weights.p);
    }
    template <bool timed = false>
    void routed_experts(Layer& l, int n, ExpertEvents* events = nullptr) {
        const int bound = tile_bound(n, c.top, c.experts);
        int tiles = bound;
        if constexpr (timed)
            (*events)[0].record();
        tile_offsets<<<1, 1>>>(counts.p, offsets.p, c.experts);

        // One row selects distinct experts, so its tile bound is already exact.
        if (exact_tiles && n > 1) {
            CUDA(
                cudaMemcpy(host_tiles, offsets.p + c.experts, sizeof(int), cudaMemcpyDeviceToHost));
            tiles = *host_tiles;

            if (tiles < 1 || tiles > bound)
                throw std::logic_error("routed tile count outside its bound");
        }

        permute<<<n * c.top, 128>>>(normed.p, packed.p, expert.p, order.p, offsets.p, c.top,
                                    c.hidden);
        expert_pointers<<<ceildiv(tiles, 128), 128>>>(
            pointers.p, tiles, offsets.p, c.experts, packed.p, gateup.p, activated.p, l.expert_up.p,
            l.expert_down.p, c.hidden, c.intermediate);
        if constexpr (timed)
            (*events)[1].record();
        blas.tiles(pointers.p, tiles, moe_tile_rows, c.hidden, 2 * c.intermediate);
        if constexpr (timed)
            (*events)[2].record();
        swiglu<<<ceildiv(tiles * moe_tile_rows * c.intermediate, 256), 256>>>(
            gateup.p, activated.p, tiles * moe_tile_rows, c.intermediate, 2 * c.intermediate, 0);
        if constexpr (timed)
            (*events)[3].record();
        blas.tiles(pointers.p + 3 * tiles, tiles, moe_tile_rows, c.intermediate, c.hidden);
        if constexpr (timed)
            (*events)[4].record();
    }
    void finish_moe(Layer& l, int n) {
        swiglu<<<ceildiv(n * c.shared, 256), 256>>>(proj.p, shared_act.p, n, c.shared, ff_pitch,
                                                    c.experts);
        blas.linear(shared_act.p, l.shared_down.p, branch.p, n, c.shared, c.hidden);
        combine<<<ceildiv(n * c.hidden, 256), 256>>>(
            x.p, packed.p, order.p, route_weights.p, branch.p, proj.p, ff_pitch,
            c.experts + 2 * c.shared, c.top, c.hidden, n * c.hidden);
    }
    void profile_moe(Layer& l, int n, MoeLayerProfile& result) {
        ExpertEvents expert_events;
        Event router_start, shared_end;
        router_start.record();
        route_experts(l, n);
        routed_experts<true>(l, n, &expert_events);
        finish_moe(l, n);
        shared_end.record();
        result.counts.resize(c.experts);
        CUDA(cudaMemcpy(result.counts.data(), counts.p, c.experts * sizeof(int),
                        cudaMemcpyDeviceToHost));
        result.router_ms = router_start.until(expert_events.front());
        result.shared_ms = expert_events.back().until(shared_end);

        for (size_t i = 0; i < result.tile16_ms.size(); ++i)
            result.tile16_ms[i] = expert_events[i].until(expert_events[i + 1]);
    }
};

Engine::Engine(const Checkpoint& model, int seqs, int max_rows, int limit, double fraction,
               bool exact_tiles, bool flash_attention, bool recurrent_delta, int mtp_depth)
    : impl(std::make_unique<Impl>(model, seqs, max_rows, limit, fraction, exact_tiles,
                                  flash_attention, recurrent_delta, mtp_depth)),
      slots(impl->max_seqs), pages(impl->page_count), page_group(impl->page_group) {}
Engine::~Engine() = default;
size_t Engine::used_memory() const {
    size_t free, total;
    CUDA(cudaMemGetInfo(&free, &total));
    return total - free;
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
std::vector<int> Engine::step(const Batch& b, std::vector<float>* dump,
                              std::vector<MoeLayerProfile>* profile, StepPhases* phases) {
    auto& e = *impl;
    auto& c = e.c;
    int n = b.rows.size(), ns = b.segments.size(), outputs = b.samples.size();

    if (profile) {
        if (!b.is_decode80())
            throw std::logic_error("MoE profiling requires 80 pure decode rows");

        profile->resize(e.layers.size());
    }

    e.rows.upload(b.rows.data(), n);
    e.segments.upload(b.segments.data(), ns);
    e.samples.upload(b.samples.data(), outputs);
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
    Event* marks = nullptr;
    std::chrono::steady_clock::time_point issue_start, issue_end;

    if (phases) {
        if (!e.phase_events)
            e.phase_events = std::make_unique<Event[]>(3 + 2 * layer_count);

        marks = e.phase_events.get();
        marks[0].record();
        issue_start = std::chrono::steady_clock::now();
    }

    embed<<<n, 256>>>(e.rows.p, e.embedding.p, e.x.p, c.hidden);

    if (marks)
        marks[1].record();

    for (size_t i = 0; i < layer_count; ++i) {
        auto& l = e.layers[i];
        norm<<<n, 256>>>(e.x.p, l.input_norm.p, e.normed.p, c.hidden, c.eps);

        if (c.full[i])
            e.full_attention(l, n);
        else if (b.draft_rows)
            e.delta<true>(l, n, ns);
        else
            e.delta(l, n, ns);

        residual<<<ceildiv(n * c.hidden, 256), 256>>>(e.x.p, e.branch.p, n * c.hidden);

        if (marks)
            marks[2 + 2 * i].record();

        norm<<<n, 256>>>(e.x.p, l.post_norm.p, e.normed.p, c.hidden, c.eps);

        if (profile)
            e.profile_moe(l, n, (*profile)[i]);
        else {
            e.route_experts(l, n);
            e.routed_experts(l, n);
            e.finish_moe(l, n);
        }

        if (marks)
            marks[3 + 2 * i].record();
    }

    // Preserve the post-final-norm target hidden for every prompt and verification row.
    if (e.target_hidden.p)
        norm<<<n, 256>>>(e.x.p, e.final_norm.p, e.target_hidden.p, c.hidden, c.eps);
    std::vector<int> result(outputs);

    if (outputs) {
        norm<<<outputs, 256>>>(e.x.p, e.final_norm.p, e.normed.p, c.hidden, c.eps, e.samples.p);
        e.sample_hidden(outputs);
    }

    if (marks) {
        marks[2 + 2 * layer_count].record();
        issue_end = std::chrono::steady_clock::now();
    }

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
        CUDA(cudaDeviceSynchronize());
    }

    CUDA(cudaGetLastError());

    if (marks) {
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
    }

    return result;
}

void Engine::commit_drafts(const std::vector<DraftCommit>& accepted) {
    if (accepted.empty())
        return;
    auto& e = *impl;
    const auto& c = e.c;
    e.commits.upload(accepted.data(), accepted.size());
    for (auto& l : e.layers) {
        if (!l.state.p)
            continue;
        mtp::
            commit_state<<<dim3(ceildiv(c.value_heads * c.dv * c.dk, 256), accepted.size()), 256>>>(
                l.state.p, l.state_journal.p, e.commits.p, c.key_heads, c.value_heads, c.dk, c.dv);
        if (c.conv > 1)
            mtp::commit_history<<<dim3(ceildiv(c.channels(), 256), accepted.size()), 256>>>(
                l.history.p, l.conv_journal.p, e.commits.p, c.channels(), c.conv - 1);
    }
    CUDA(cudaGetLastError());
}

std::vector<int> Engine::draft(const std::vector<Row>& rows, const std::vector<int>& hidden_rows,
                               const std::vector<Sample>& selections, bool from_target) {
    auto& e = *impl;
    const auto& c = e.c;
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
    auto& l = e.mtp_layer;
    mtp::inputs<<<dim3(n, 2), 256>>>(e.rows.p, e.mtp_source.p, e.embedding.p,
                                     from_target ? e.target_hidden.p : e.mtp_hidden.p,
                                     e.mtp_enorm.p, e.mtp_hnorm.p, e.mtp_input.p, c.hidden, c.eps);
    e.blas.linear(e.mtp_input.p, e.mtp_fc.p, e.x.p, n, 2 * c.hidden, c.hidden);
    norm<<<n, 256>>>(e.x.p, l.input_norm.p, e.normed.p, c.hidden, c.eps);
    e.full_attention(l, n);
    residual<<<ceildiv(n * c.hidden, 256), 256>>>(e.x.p, e.branch.p, n * c.hidden);
    norm<<<n, 256>>>(e.x.p, l.post_norm.p, e.normed.p, c.hidden, c.eps);
    e.route_experts(l, n);
    e.routed_experts(l, n);
    e.finish_moe(l, n);
    norm<<<n, 256>>>(e.x.p, e.mtp_norm.p, e.mtp_hidden.p, c.hidden, c.eps);
    std::vector<int> ids(count);
    if (count) {
        mtp::gather<<<count, 256>>>(e.mtp_hidden.p, e.samples.p, e.normed.p, c.hidden);
        e.sample_hidden(count);
        CUDA(cudaMemcpy(ids.data(), e.sampled.p, count * sizeof(int), cudaMemcpyDeviceToHost));
    }
    CUDA(cudaGetLastError());
    return ids;
}
