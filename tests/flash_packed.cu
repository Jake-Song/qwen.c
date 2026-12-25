// Unit test for right-aligned GQA-packed causal split-KV FlashAttention.
// Compares packed split-KV output against both unpacked flash_runs and a CPU FP32 reference
// across uniform/variable query lengths, edge key lengths (including K < max_q), shuffled
// block tables, and split counts (splits = 1 and splits > 1).

#include "flash_attention.hpp"
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using B = __nv_bfloat16;

void check(cudaError_t e, const char* op) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", op, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Case {
    const char* name;
    int head_dim;
    int heads;
    int kv_heads;
    std::vector<int> qlens;
    std::vector<int> klens;
    int splits;
};

void cpu_ref(const std::vector<B>& q, const std::vector<B>& cache,
             const std::vector<int>& blocks, int block_stride, int page_tokens, int heads,
             int kv_heads, int d, const std::vector<int>& qlens, const std::vector<int>& klens,
             std::vector<float>& out) {
    const int seqs = int(qlens.size());
    const int group = heads / kv_heads;
    const float scale = 1.0f / std::sqrt(float(d));
    const long kv_tok_stride = 2L * kv_heads * d;
    int row_base = 0;
    for (int s = 0; s < seqs; ++s) {
        const int ql = qlens[s], kl = klens[s];
        for (int t = 0; t < ql; ++t) {
            const int max_k = kl - ql + t + 1;
            for (int h = 0; h < heads; ++h) {
                const int kvh = h / group;
                const B* qp = q.data() + (size_t(row_base + t) * heads + h) * d;
                std::vector<float> scores(max_k);
                float max_s = -1e30f;
                for (int k = 0; k < max_k; ++k) {
                    const int blk = blocks[s * block_stride + k / page_tokens];
                    const int off = k % page_tokens;
                    const B* kp = cache.data() + (size_t(blk) * page_tokens + off) * kv_tok_stride +
                                  size_t(kvh) * d;
                    float dot = 0.0f;
                    for (int i = 0; i < d; ++i)
                        dot += __bfloat162float(qp[i]) * __bfloat162float(kp[i]);
                    scores[k] = dot * scale;
                    max_s = std::max(max_s, scores[k]);
                }
                float denom = 0.0f;
                for (int k = 0; k < max_k; ++k) {
                    scores[k] = std::exp(scores[k] - max_s);
                    denom += scores[k];
                }
                float* op = out.data() + (size_t(row_base + t) * heads + h) * d;
                std::fill_n(op, d, 0.0f);
                for (int k = 0; k < max_k; ++k) {
                    const float w = scores[k] / denom;
                    const int blk = blocks[s * block_stride + k / page_tokens];
                    const int off = k % page_tokens;
                    const B* vp = cache.data() + (size_t(blk) * page_tokens + off) * kv_tok_stride +
                                  size_t(kv_heads + kvh) * d;
                    for (int i = 0; i < d; ++i)
                        op[i] += w * __bfloat162float(vp[i]);
                }
            }
        }
        row_base += ql;
    }
}

void run_case(const Case& tc) {
    const int seqs = int(tc.qlens.size());
    const int d = tc.head_dim, heads = tc.heads, kv_heads = tc.kv_heads;
    const int group = heads / kv_heads;
    const int page_tokens = flash_block_tokens(d);
    const int total_q = std::accumulate(tc.qlens.begin(), tc.qlens.end(), 0);
    const int max_q = *std::max_element(tc.qlens.begin(), tc.qlens.end());
    const int max_k = *std::max_element(tc.klens.begin(), tc.klens.end());
    const int block_stride = (max_k + page_tokens - 1) / page_tokens;

    int total_blocks = 0;
    for (int kl : tc.klens)
        total_blocks += (kl + page_tokens - 1) / page_tokens;

    std::mt19937 rng(42 + total_q * 13 + max_k * 7 + tc.splits);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Shuffle physical block IDs to verify paged block table indexing.
    std::vector<int> perm(total_blocks);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<int> blocks(seqs * block_stride, 0);
    int next_blk = 0;
    for (int s = 0; s < seqs; ++s) {
        const int nb = (tc.klens[s] + page_tokens - 1) / page_tokens;
        for (int b = 0; b < nb; ++b)
            blocks[s * block_stride + b] = perm[next_blk++];
    }

    std::vector<B> h_q(size_t(total_q) * heads * d);
    std::vector<B> h_kv(size_t(total_blocks) * page_tokens * 2 * kv_heads * d);
    for (auto& v : h_q)
        v = __float2bfloat16(dist(rng));
    for (auto& v : h_kv)
        v = __float2bfloat16(dist(rng));

    std::vector<int> h_qoff(seqs + 1, 0), h_runs(2 * seqs);
    for (int s = 0; s < seqs; ++s) {
        h_runs[2 * s] = h_qoff[s];
        h_runs[2 * s + 1] = tc.qlens[s];
        h_qoff[s + 1] = h_qoff[s] + tc.qlens[s];
    }

    B *d_q, *d_kv, *d_out_ref, *d_out_pack, *d_q_pack, *d_o_pack;
    int *d_qoff, *d_klens, *d_blocks, *d_runs;
    float *d_lse, *d_accum, *d_lse_accum;
    const size_t q_bytes = h_q.size() * sizeof(B);
    const size_t pack_bytes = size_t(seqs) * max_q * heads * d * sizeof(B);
    const size_t split_rows = size_t(tc.splits) * seqs * max_q * heads;

    check(cudaMalloc(&d_q, q_bytes), "malloc q");
    check(cudaMalloc(&d_kv, h_kv.size() * sizeof(B)), "malloc kv");
    check(cudaMalloc(&d_out_ref, q_bytes), "malloc out_ref");
    check(cudaMalloc(&d_out_pack, q_bytes), "malloc out_pack");
    check(cudaMalloc(&d_q_pack, pack_bytes), "malloc q_pack");
    check(cudaMalloc(&d_o_pack, pack_bytes), "malloc o_pack");
    check(cudaMalloc(&d_qoff, h_qoff.size() * sizeof(int)), "malloc qoff");
    check(cudaMalloc(&d_klens, tc.klens.size() * sizeof(int)), "malloc klens");
    check(cudaMalloc(&d_blocks, blocks.size() * sizeof(int)), "malloc blocks");
    check(cudaMalloc(&d_runs, h_runs.size() * sizeof(int)), "malloc runs");
    check(cudaMalloc(&d_lse, size_t(std::max(total_q, seqs * max_q)) * heads * sizeof(float)), "malloc lse");
    check(cudaMalloc(&d_accum, split_rows * d * sizeof(float)), "malloc accum");
    check(cudaMalloc(&d_lse_accum, split_rows * sizeof(float)), "malloc lse_accum");

    check(cudaMemcpy(d_q, h_q.data(), q_bytes, cudaMemcpyHostToDevice), "copy q");
    check(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(B), cudaMemcpyHostToDevice), "copy kv");
    check(cudaMemcpy(d_qoff, h_qoff.data(), h_qoff.size() * sizeof(int), cudaMemcpyHostToDevice), "copy qoff");
    check(cudaMemcpy(d_klens, tc.klens.data(), tc.klens.size() * sizeof(int), cudaMemcpyHostToDevice), "copy klens");
    check(cudaMemcpy(d_blocks, blocks.data(), blocks.size() * sizeof(int), cudaMemcpyHostToDevice), "copy blocks");
    check(cudaMemcpy(d_runs, h_runs.data(), h_runs.size() * sizeof(int), cudaMemcpyHostToDevice), "copy runs");
    check(cudaMemset(d_out_ref, 0, q_bytes), "zero ref");
    check(cudaMemset(d_out_pack, 0, q_bytes), "zero pack");

    // 1. Reference unpacked varlen FlashAttention (existing flash_runs path)
    FlashCall ref{};
    ref.q = d_q;
    ref.out = d_out_ref;
    ref.cache = d_kv;
    ref.heads = heads;
    ref.kv_heads = kv_heads;
    ref.head_dim = d;
    ref.sequences = seqs;
    ref.rows = total_q;
    ref.max_queries = max_q;
    ref.max_keys = max_k;
    ref.query_offsets = d_qoff;
    ref.key_lengths = d_klens;
    ref.blocks = d_blocks;
    ref.block_stride = block_stride;
    ref.splits = 1;
    ref.gqa_group = 1;
    ref.lse = d_lse;
    flash_attention(ref);

    // 2. New right-aligned GQA-packed causal split-KV path
    const dim3 grid(seqs * max_q, (heads + 7) / 8);
    kernels::pack_flash_q<<<grid, 256>>>(d_q, d_q_pack, d_runs, max_q, heads, kv_heads, d);
    FlashCall packed{};
    packed.q = d_q_pack;
    packed.out = d_o_pack;
    packed.cache = d_kv;
    packed.heads = heads;
    packed.kv_heads = kv_heads;
    packed.head_dim = d;
    packed.sequences = seqs;
    packed.rows = total_q;
    packed.max_queries = max_q;
    packed.max_keys = max_k;
    packed.query_offsets = nullptr;
    packed.key_lengths = d_klens;
    packed.blocks = d_blocks;
    packed.block_stride = block_stride;
    packed.splits = tc.splits;
    packed.gqa_group = group;
    packed.lse = d_lse;
    packed.accum = d_accum;
    packed.lse_accum = d_lse_accum;
    flash_attention(packed);
    kernels::unpack_flash_o<<<grid, 256>>>(d_o_pack, d_out_pack, d_runs, max_q, heads, kv_heads, d);
    check(cudaDeviceSynchronize(), "sync");

    std::vector<B> h_ref(h_q.size()), h_pack(h_q.size());
    check(cudaMemcpy(h_ref.data(), d_out_ref, q_bytes, cudaMemcpyDeviceToHost), "d2h ref");
    check(cudaMemcpy(h_pack.data(), d_out_pack, q_bytes, cudaMemcpyDeviceToHost), "d2h pack");

    float max_diff_ref = 0.0f;
    for (size_t i = 0; i < h_q.size(); ++i) {
        const float a = __bfloat162float(h_ref[i]), b = __bfloat162float(h_pack[i]);
        if (!std::isfinite(b)) {
            std::fprintf(stderr, "FAIL %s: non-finite packed output at %zu\n", tc.name, i);
            std::exit(1);
        }
        max_diff_ref = std::max(max_diff_ref, std::fabs(a - b));
    }

    // Also verify against CPU FP32 reference for moderate total_k
    float max_diff_cpu = -1.0f;
    if (max_k <= 600) {
        std::vector<float> h_cpu(h_q.size());
        cpu_ref(h_q, h_kv, blocks, block_stride, page_tokens, heads, kv_heads, d, tc.qlens,
                tc.klens, h_cpu);
        max_diff_cpu = 0.0f;
        for (size_t i = 0; i < h_q.size(); ++i)
            max_diff_cpu = std::max(max_diff_cpu, std::fabs(h_cpu[i] - __bfloat162float(h_pack[i])));
    }

    const float tol = tc.splits == 1 ? 1e-6f : 1e-2f;
    std::printf("  %-32s splits=%2d max_diff_vs_varlen=%.6f max_diff_vs_cpu=%.6f %s\n", tc.name,
                tc.splits, max_diff_ref, max_diff_cpu, max_diff_ref <= tol ? "OK" : "FAIL");
    if (max_diff_ref > tol || (max_diff_cpu >= 0 && max_diff_cpu > 1.5e-2f)) {
        std::fprintf(stderr, "FAIL %s: diff exceeds tolerance\n", tc.name);
        std::exit(1);
    }

    cudaFree(d_q);
    cudaFree(d_kv);
    cudaFree(d_out_ref);
    cudaFree(d_out_pack);
    cudaFree(d_q_pack);
    cudaFree(d_o_pack);
    cudaFree(d_qoff);
    cudaFree(d_klens);
    cudaFree(d_blocks);
    cudaFree(d_runs);
    cudaFree(d_lse);
    cudaFree(d_accum);
    cudaFree(d_lse_accum);
}
} // namespace

int main() {
    std::vector<Case> cases = {
        {"uniform_q2_k128_s1", 256, 16, 2, {2}, {128}, 1},
        {"uniform_q2_k128_s2", 256, 16, 2, {2}, {128}, 2},
        {"uniform_q4_k257_s1", 256, 16, 2, {4, 4, 4, 4}, {257, 65, 128, 300}, 1},
        {"uniform_q4_k257_s4", 256, 16, 2, {4, 4, 4, 4}, {257, 65, 128, 300}, 4},
        {"uniform_q8_k513_s8", 256, 16, 2, {8, 8}, {513, 193}, 8},
        {"varlen_draft0_s1", 256, 16, 2, {1, 4, 2, 3}, {120, 300, 64, 65}, 1},
        {"varlen_draft0_s4", 256, 16, 2, {1, 4, 2, 3}, {120, 300, 64, 65}, 4},
        {"edge_k_lt_maxq_s1", 256, 16, 2, {1, 4, 2, 1}, {1, 4, 2, 63}, 1},
        {"edge_k_lt_maxq_s2", 256, 16, 2, {1, 4, 2, 1}, {1, 4, 2, 65}, 2},
        {"long_12k_b1_q4_s32", 256, 16, 2, {4}, {12003}, 32},
        {"long_12k_b4_varlen_s16", 256, 16, 2, {4, 2, 3, 1}, {12003, 1812, 8096, 4993}, 16},
        {"hdim128_varlen_s4", 128, 16, 2, {3, 1, 4}, {257, 130, 513}, 4},
    };
    for (const auto& tc : cases)
        run_case(tc);
    std::printf("All %zu flash_packed tests passed!\n", cases.size());
    return 0;
}
