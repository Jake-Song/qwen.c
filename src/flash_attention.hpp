#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// FlashAttention 2's split-KV forward kernel (third_party/flash-attention), the kernel that
// flash_attn_with_kvcache and flash_attn_varlen_func run on a paged KV cache, called on the engine's
// cache, whose tokens hold the K of every KV head followed by the V of every KV head.
//
// The kernel reads keys in tiles of flash_block_tokens(head_dim) tokens and finds each tile through
// a block table, so a cache block is that many consecutive tokens.
struct FlashCall {
    const __nv_bfloat16* q; // query rows, [row][head][dim]
    __nv_bfloat16* out;     // the same layout
    const __nv_bfloat16* cache;
    int heads, kv_heads, head_dim;
    // With `query_offsets` null, sequence i has the single query row i, and the query heads of each
    // KV head become the rows of one problem, as flash_attn_with_kvcache does for single-token
    // queries. Otherwise sequence i has rows query_offsets[i] to query_offsets[i + 1] - 1, the last
    // positions of its keys, under a causal mask, as in flash_attn_varlen_func.
    int sequences, rows, max_queries, max_keys;
    const int* query_offsets;
    const int* key_lengths;
    const int* blocks; // cache block indices, [sequence][block_stride]
    int block_stride;
    // Key splits of a single-row or GQA-packed call (see flash_splits). When `gqa_group > 1`,
    // `query_offsets` is null and `q`/`out` have layout [sequence][kv_head][max_queries * gqa_group][dim],
    // right-aligned within `max_queries` under causal masking. `lse` holds a value per
    // (sequence, max_queries, query head); `accum` and `lse_accum` hold `splits` partial results.
    int splits;
    int gqa_group;
    float *lse, *accum, *lse_accum;
};

// Whether FlashAttention kernels were built for this head dimension.
bool flash_supports(int head_dim);
int flash_block_tokens(int head_dim);
// The key splits FlashAttention picks for single-row calls (num_splits_heuristic).
int flash_splits(int sequences, int heads, int kv_heads, int max_keys, int head_dim, int sms);
void flash_attention(const FlashCall& call, cudaStream_t stream = 0);
