#include "kernels.cuh"
#include <cublas_v2.h>
#include <nvtx3/nvToolsExt.h>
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
    Device<B> router_shared, shared_down, expert_up, expert_down;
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
    void record() { CUDA(cudaEventRecord(handle)); }
    float until(const Event& end) const {
        float ms;
        CUDA(cudaEventElapsedTime(&ms, handle, end.handle));
        return ms;
    }
};
using ExpertEvents = std::array<Event, 5>;
} // namespace

struct Engine::Impl {
    Config c;
    Blas blas;
    int max_rows, max_seqs, page_stride, page_count, ff_pitch, decode_tile;
    Device<B> embedding, head;
    Device<float> final_norm;
    std::vector<Layer> layers;
    Device<Row> rows;
    Device<Segment> segments;
    Device<Sample> samples;
    Device<int> page_table, counts, offsets, expert, order, sampled, replay_order;
    Device<B> x, normed, proj, work, context, branch, packed, gateup, activated, shared_act,
        route_weights, logits;
    Device<float> delta_qk;
    Device<float2> gates;
    Device<void*> pointers;
    Device<Winner> winners;
    // With exact tiles, the host reads the routed tile count before each expert GEMM.
    bool exact_tiles;
    int* host_tiles = nullptr;
    // Start, after embedding, after each layer's mixer and MoE, after the head.
    std::unique_ptr<Event[]> phase_events;

    Impl(const Checkpoint& model, int seqs, int max_tokens, int limit, double memory_fraction,
         int decode_tile, bool exact_tiles)
        : c(model.c), max_rows(max_tokens), max_seqs(std::min(seqs, max_tokens)),
          page_stride(ceildiv(limit, page_size)),
          ff_pitch(ceildiv(c.experts + 2 * c.shared + 1, 8) * 8), decode_tile(decode_tile),
          exact_tiles(exact_tiles) {
        if (decode_tile != 8 && decode_tile != 16)
            throw std::runtime_error("decode tile must be 8 or 16");

        cudaDeviceProp gpu{};
        CUDA(cudaGetDeviceProperties(&gpu, 0));

        if (gpu.major < 8)
            throw std::runtime_error("BF16 inference requires an Ampere or newer GPU (SM80+)");

        const int tiles16 = tile_bound(max_rows, c.top, c.experts, 16);
        const int tiles8 = max_seqs >= 80 ? tile_bound(80, c.top, c.experts, 8) : 0;
        const int max_tiles = std::max(tiles16, tiles8);
        const size_t packed_rows = std::max(size_t(tiles16) * 16, size_t(tiles8) * 8);
        int largest_proj = std::max({ff_pitch, c.channels() + c.vwidth() + 2 * c.value_heads,
                                     2 * (c.qwidth() + c.kvwidth())});

        if (size_t(max_rows) * std::max({largest_proj, c.hidden, c.shared}) > INT_MAX ||
            packed_rows * std::max(c.hidden, 2 * c.intermediate) > INT_MAX)
            throw std::runtime_error("batch exceeds kernel index range");

        Reader reader(model);
        std::string base = "model.language_model.";
        embedding = reader.matrices({base + "embed_tokens.weight"});

        if (!c.tied)
            head = reader.matrices({"lm_head.weight"});

        final_norm = reader.vector(base + "norm.weight");
        layers.resize(c.full.size());

        for (size_t i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];
            std::string p = base + "layers." + std::to_string(i) + ".";
            l.input_norm = reader.vector(p + "input_layernorm.weight");
            l.post_norm = reader.vector(p + "post_attention_layernorm.weight");

            if (c.full[i]) {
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
            l.expert_up = reader.matrices({p + "experts.gate_up_proj"});
            l.expert_down = reader.matrices({p + "experts.down_proj"});
        }

        size_t r = max_rows;
        rows.allocate(r);
        segments.allocate(max_seqs);
        samples.allocate(max_seqs);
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
        gateup.allocate(packed_rows * 2 * c.intermediate);
        activated.allocate(packed_rows * c.intermediate);
        pointers.allocate(6 * max_tiles);
        logits.allocate(size_t(max_seqs) * c.vocab);
        winners.allocate(size_t(max_seqs) * ceildiv(c.vocab, sample_tile));
        sampled.allocate(max_seqs);
        page_table.allocate(size_t(max_seqs) * page_stride);
        CUDA(cudaMallocHost(&host_tiles, sizeof(int)));
        size_t free, total;
        CUDA(cudaMemGetInfo(&free, &total));
        size_t reserve = size_t((1.0 - memory_fraction) * total);
        size_t available = free > reserve ? free - reserve : 0;
        size_t full = std::count(c.full.begin(), c.full.end(), true), linear = layers.size() - full;
        size_t slot_cost = linear * (size_t(c.value_heads) * c.dk * c.dv * sizeof(float) +
                                     size_t(c.channels()) * (c.conv - 1) * sizeof(B));
        size_t page_cost = full * 2 * c.kvwidth() * page_size * sizeof(B);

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
                  << (exact_tiles ? ", exact MoE tiles" : "") << "\n";
    }
    ~Impl() {
        if (host_tiles)
            cudaFreeHost(host_tiles);
    }

    void delta(Layer& l, int n, int ns) {
        int pitch = c.channels() + c.vwidth() + 2 * c.value_heads;
        blas.linear(normed.p, l.input_proj.p, proj.p, n, c.hidden, pitch);
        convolution<<<dim3(ceildiv(c.channels(), 128), ns), 128>>>(
            proj.p, l.conv.p, l.history.p, work.p, segments.p, c.channels(), pitch, c.conv);
        delta_inputs<<<dim3(n, c.key_heads), 256>>>(work.p, proj.p, l.alog.p, l.bias.p, delta_qk.p,
                                                    gates.p, c.key_heads, c.value_heads, c.dk,
                                                    c.vwidth(), c.channels(), pitch);
        dim3 grid(ceildiv(c.dv, 4), c.value_heads, ns);

        if (c.dk <= 128)
            delta_scan<4><<<grid, 128>>>(delta_qk.p, work.p, gates.p, l.state.p, context.p,
                                         segments.p, c.key_heads, c.value_heads, c.dk, c.dv,
                                         c.channels());
        else
            delta_scan<8><<<grid, 128>>>(delta_qk.p, work.p, gates.p, l.state.p, context.p,
                                         segments.p, c.key_heads, c.value_heads, c.dk, c.dv,
                                         c.channels());

        gated_norm<<<dim3(n, c.value_heads), 256>>>(context.p, proj.p, l.gated_norm_weight.p,
                                                    c.value_heads, c.dv, pitch, c.channels(),
                                                    c.eps);
        blas.linear(context.p, l.output_proj.p, branch.p, n, c.vwidth(), c.hidden);
    }
    void full_attention(Layer& l, int n) {
        blas.linear(normed.p, l.input_proj.p, proj.p, n, c.hidden, 2 * (c.qwidth() + c.kvwidth()));
        prepare_attention<<<dim3(n, c.heads + c.kv_heads), 256>>>(
            proj.p, rows.p, page_table.p, l.q_norm.p, l.k_norm.p, work.p, l.kv.p, c.heads,
            c.kv_heads, c.head_dim, c.rotary_dim, c.theta, c.eps, page_stride);
        attention<<<dim3(n, c.heads), 256>>>(work.p, proj.p, rows.p, page_table.p, l.kv.p,
                                             context.p, c.heads, c.kv_heads, c.head_dim,
                                             page_stride);
        blas.linear(context.p, l.output_proj.p, branch.p, n, c.qwidth(), c.hidden);
    }
    void route_experts(Layer& l, int n) {
        blas.linear(normed.p, l.router_shared.p, proj.p, n, c.hidden, ff_pitch);
        CUDA(cudaMemsetAsync(counts.p, 0, c.experts * sizeof(int)));
        route<<<n, 256>>>(proj.p, ff_pitch, c.experts, c.top, counts.p, expert.p, order.p,
                          route_weights.p);
    }
    template <int tile_rows, bool timed = false>
    void routed_experts(Layer& l, int n, int* positions, ExpertEvents* events = nullptr) {
        const int bound = tile_bound(n, c.top, c.experts, tile_rows);
        int tiles = bound;
        if constexpr (timed)
            (*events)[0].record();
        tile_offsets<tile_rows><<<1, 1>>>(counts.p, offsets.p, c.experts);

        if (exact_tiles) {
            // Launch only the tiles that hold routed rows instead of the worst-case bound.
            CUDA(
                cudaMemcpy(host_tiles, offsets.p + c.experts, sizeof(int), cudaMemcpyDeviceToHost));
            tiles = *host_tiles;

            if (tiles < 1 || tiles > bound)
                throw std::logic_error("routed tile count outside its bound");
        }

        permute<tile_rows><<<n * c.top, 128>>>(normed.p, packed.p, expert.p, positions, offsets.p,
                                               c.top, c.hidden);
        expert_pointers<tile_rows><<<ceildiv(tiles, 128), 128>>>(
            pointers.p, tiles, offsets.p, c.experts, packed.p, gateup.p, activated.p, l.expert_up.p,
            l.expert_down.p, c.hidden, c.intermediate);
        if constexpr (timed)
            (*events)[1].record();
        blas.tiles(pointers.p, tiles, tile_rows, c.hidden, 2 * c.intermediate);
        if constexpr (timed)
            (*events)[2].record();
        swiglu<<<ceildiv(tiles * tile_rows * c.intermediate, 256), 256>>>(
            gateup.p, activated.p, tiles * tile_rows, c.intermediate, 2 * c.intermediate, 0);
        if constexpr (timed)
            (*events)[3].record();
        blas.tiles(pointers.p + 3 * tiles, tiles, tile_rows, c.intermediate, c.hidden);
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
    void selected_experts(Layer& l, int n, bool narrow) {
        if (narrow)
            routed_experts<8>(l, n, order.p);
        else
            routed_experts<16>(l, n, order.p);
    }
    template <int tile_rows>
    void replay_experts(Layer& l, int n, ExpertEvents& events) {
        // Permutation rewrites positions in place. Each replay gets the original route.
        CUDA(cudaMemcpyAsync(replay_order.p, order.p, size_t(n) * c.top * sizeof(int),
                             cudaMemcpyDeviceToDevice));
        nvtxRangePushA(tile_rows == 8 ? "moe_tile_8" : "moe_tile_16");
        routed_experts<tile_rows, true>(l, n, replay_order.p, &events);
        nvtxRangePop();
    }
    void profile_moe(Layer& l, int n, bool narrow, bool eight_first, MoeLayerProfile& result) {
        if (!replay_order.p)
            replay_order.allocate(size_t(n) * c.top);

        ExpertEvents tile8, tile16;
        Event router_start, router_end, shared_start, shared_end;
        router_start.record();
        route_experts(l, n);
        router_end.record();

        if (eight_first) {
            replay_experts<8>(l, n, tile8);
            replay_experts<16>(l, n, tile16);
        } else {
            replay_experts<16>(l, n, tile16);
            replay_experts<8>(l, n, tile8);
        }

        // Recreate the configured result before updating the residual stream.
        selected_experts(l, n, narrow);
        shared_start.record();
        finish_moe(l, n);
        shared_end.record();
        result.counts.resize(c.experts);
        CUDA(cudaMemcpy(result.counts.data(), counts.p, c.experts * sizeof(int),
                        cudaMemcpyDeviceToHost));
        result.eight_first = eight_first;
        result.router_ms = router_start.until(router_end);
        result.shared_ms = shared_start.until(shared_end);

        for (size_t i = 0; i < result.tile8_ms.size(); ++i) {
            result.tile8_ms[i] = tile8[i].until(tile8[i + 1]);
            result.tile16_ms[i] = tile16[i].until(tile16[i + 1]);
        }
    }
};

Engine::Engine(const Checkpoint& model, int seqs, int max_rows, int limit, double fraction,
               int decode_tile, bool exact_tiles)
    : impl(
          std::make_unique<Impl>(model, seqs, max_rows, limit, fraction, decode_tile, exact_tiles)),
      slots(impl->max_seqs), pages(impl->page_count) {}
Engine::~Engine() = default;
size_t Engine::used_memory() const {
    size_t free, total;
    CUDA(cudaMemGetInfo(&free, &total));
    return total - free;
}
void Engine::map_pages(int slot, const std::vector<int>& pages) {
    CUDA(cudaMemcpy(impl->page_table.p + size_t(slot) * impl->page_stride, pages.data(),
                    pages.size() * sizeof(int), cudaMemcpyHostToDevice));
}
std::vector<int> Engine::step(const Batch& b, std::vector<float>* dump,
                              std::vector<MoeLayerProfile>* profile, bool eight_first,
                              StepPhases* phases) {
    auto& e = *impl;
    auto& c = e.c;
    int n = b.rows.size(), ns = b.segments.size(), outputs = b.samples.size();
    const bool narrow = b.is_decode80() && e.decode_tile == 8;

    if (profile) {
        if (!b.is_decode80())
            throw std::logic_error("MoE replay requires 80 pure decode rows");

        profile->resize(e.layers.size());
    }

    e.rows.upload(b.rows.data(), n);
    e.segments.upload(b.segments.data(), ns);
    e.samples.upload(b.samples.data(), outputs);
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
        else
            e.delta(l, n, ns);

        residual<<<ceildiv(n * c.hidden, 256), 256>>>(e.x.p, e.branch.p, n * c.hidden);

        if (marks)
            marks[2 + 2 * i].record();

        norm<<<n, 256>>>(e.x.p, l.post_norm.p, e.normed.p, c.hidden, c.eps);

        if (profile)
            e.profile_moe(l, n, narrow, eight_first != (i % 2 != 0), (*profile)[i]);
        else {
            e.route_experts(l, n);
            e.selected_experts(l, n, narrow);
            e.finish_moe(l, n);
        }

        if (marks)
            marks[3 + 2 * i].record();
    }

    std::vector<int> result(outputs);

    if (outputs) {
        norm<<<outputs, 256>>>(e.x.p, e.final_norm.p, e.normed.p, c.hidden, c.eps, e.samples.p);
        e.blas.linear(e.normed.p, c.tied ? e.embedding.p : e.head.p, e.logits.p, outputs, c.hidden,
                      c.vocab);
        int tiles = ceildiv(c.vocab, sample_tile);
        sample_tiles<<<dim3(tiles, outputs), 256>>>(e.logits.p, e.samples.p, e.winners.p, c.vocab);
        sample_final<<<outputs, 256>>>(e.winners.p, e.sampled.p, tiles);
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
