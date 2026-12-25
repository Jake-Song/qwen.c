#include "flash_attention.hpp"
#include "flash.h"
#include <algorithm>
#include <cmath>
#include <cutlass/numeric_types.h>
#include <stdexcept>
#include <vector>

namespace {
// The key tile run_mha_fwd_splitkv_dispatch uses for each head dimension.
int key_tile(int head_dim) {
    return head_dim <= 64 ? 256 : head_dim <= 128 ? 128 : 64;
}

// num_splits_heuristic from FlashAttention 2.8.3's csrc/flash_attn/flash_api.cpp, unchanged:
// the fewest splits that reach 85% of the best wave efficiency.
int num_splits_heuristic(int batch_nheads_mblocks, int num_SMs, int num_n_blocks, int max_splits) {
    if (batch_nheads_mblocks >= 0.8f * num_SMs)
        return 1;

    max_splits = std::min({max_splits, num_SMs, num_n_blocks});
    float max_efficiency = 0.f;
    std::vector<float> efficiency;
    efficiency.reserve(max_splits);
    auto ceildiv = [](int a, int b) { return (a + b - 1) / b; };
    auto is_split_eligible = [&ceildiv, &num_n_blocks](int num_splits) {
        return num_splits == 1 ||
               ceildiv(num_n_blocks, num_splits) != ceildiv(num_n_blocks, num_splits - 1);
    };

    for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
        if (!is_split_eligible(num_splits)) {
            efficiency.push_back(0.f);
        } else {
            float n_waves = float(batch_nheads_mblocks * num_splits) / num_SMs;
            float eff = n_waves / ceil(n_waves);

            if (eff > max_efficiency)
                max_efficiency = eff;

            efficiency.push_back(eff);
        }
    }

    for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
        if (!is_split_eligible(num_splits))
            continue;

        if (efficiency[num_splits - 1] >= 0.85 * max_efficiency)
            return num_splits;
    }

    return 1;
}

template <int D>
void run(flash::Flash_fwd_params& params, cudaStream_t stream) {
    if (params.is_causal)
        flash::run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, D, true>(params, stream);
    else
        flash::run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, D, false>(params, stream);
}
} // namespace

bool flash_supports(int head_dim) {
    return head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256;
}

int flash_block_tokens(int head_dim) {
    return key_tile(head_dim);
}

int flash_splits(int sequences, int heads, int kv_heads, int max_keys, int head_dim, int sms) {
    // As set_params_splitkv: 64-row query blocks, two thread blocks per SM.
    const int query_blocks = (heads / kv_heads + 63) / 64;
    const int key_blocks = (max_keys + key_tile(head_dim) - 1) / key_tile(head_dim);
    return num_splits_heuristic(sequences * kv_heads * query_blocks, 2 * sms, key_blocks, 128);
}

// Fill the parameters as set_params_fprop and set_params_splitkv do for flash_attn_with_kvcache
// (single rows) and flash_attn_varlen_func (causal runs) with a block table.
void flash_attention(const FlashCall& a, cudaStream_t stream) {
    if (!flash_supports(a.head_dim) || a.heads % a.kv_heads)
        throw std::logic_error("unsupported FlashAttention shape");

    const bool packed = !a.query_offsets && a.gqa_group > 1;
    const bool single = !a.query_offsets && !packed;
    const int d = a.head_dim, group = a.heads / a.kv_heads;
    const long token = 2L * a.kv_heads * d;
    auto rounded = [](int x, int m) { return (x + m - 1) / m * m; };
    flash::Flash_fwd_params p{};
    p.is_bf16 = true;
    p.gqa_group = 1;
    p.q_ptr = const_cast<__nv_bfloat16*>(a.q);
    p.o_ptr = a.out;
    p.k_ptr = const_cast<__nv_bfloat16*>(a.cache);
    p.v_ptr = const_cast<__nv_bfloat16*>(a.cache) + long(a.kv_heads) * d;
    p.k_batch_stride = p.v_batch_stride = key_tile(d) * token;
    p.k_row_stride = p.v_row_stride = token;
    p.k_head_stride = p.v_head_stride = d;
    p.h_k = a.kv_heads;
    p.b = a.sequences;
    p.seqlen_k = a.max_keys;
    p.seqlen_k_rounded = rounded(a.max_keys, 128);
    p.d = p.d_rounded = d;
    p.cu_seqlens_k = const_cast<int*>(a.key_lengths);
    p.is_seqlens_k_cumulative = false;
    p.block_table = const_cast<int*>(a.blocks);
    p.block_table_batch_stride = a.block_stride;
    p.page_block_size = key_tile(d);
    p.softmax_lse_ptr = a.lse;
    p.scale_softmax = 1.0f / std::sqrt(float(d));
    p.scale_softmax_log2 = p.scale_softmax * float(M_LOG2E);
    // Keep-probability 1: no dropout.
    p.p_dropout = 1.0f;
    p.p_dropout_in_uint8_t = 255;
    p.rp_dropout = 1.0f;
    p.scale_softmax_rp_dropout = p.scale_softmax;

    if (single) {
        // Row i of the problem of (sequence, KV head h) is query head h * group + i.
        p.h = a.kv_heads;
        p.seqlen_q = group;
        p.q_batch_stride = p.o_batch_stride = long(a.heads) * d;
        p.q_row_stride = p.o_row_stride = d;
        p.q_head_stride = p.o_head_stride = long(group) * d;
        p.window_size_left = p.window_size_right = -1;
        p.num_splits = a.splits;

        if (a.splits > 1) {
            p.oaccum_ptr = a.accum;
            p.softmax_lseaccum_ptr = a.lse_accum;
        }
    } else if (packed) {
        // Multi-query GQA-packed decode/verify: each sequence's queries are right-aligned in
        // [sequence][kv_head][max_queries * gqa_group][d] so one 64-row tile serves all heads
        // of a KV head with split-KV parallelism under causal masking.
        const int packed_q = a.max_queries * a.gqa_group;
        p.h = a.kv_heads;
        p.seqlen_q = packed_q;
        p.q_batch_stride = p.o_batch_stride = long(a.kv_heads) * packed_q * d;
        p.q_head_stride = p.o_head_stride = long(packed_q) * d;
        p.q_row_stride = p.o_row_stride = d;
        p.is_causal = true;
        p.window_size_left = -1;
        p.window_size_right = 0;
        p.num_splits = a.splits;
        p.gqa_group = a.gqa_group;

        if (a.splits > 1) {
            p.oaccum_ptr = a.accum;
            p.softmax_lseaccum_ptr = a.lse_accum;
        }
    } else {
        p.h = a.heads;
        p.seqlen_q = a.max_queries;
        p.total_q = a.rows;
        p.cu_seqlens_q = const_cast<int*>(a.query_offsets);
        p.q_row_stride = p.o_row_stride = long(a.heads) * d;
        p.q_head_stride = p.o_head_stride = d;
        p.is_causal = true;
        p.window_size_left = a.max_keys;
        p.window_size_right = 0;
        p.unpadded_lse = true;
        p.num_splits = 1;
    }

    p.h_h_k_ratio = p.h / p.h_k;
    p.seqlen_q_rounded = rounded(p.seqlen_q, 128);

    switch (d) {
    case 32:
        return run<32>(p, stream);
    case 64:
        return run<64>(p, stream);
    case 128:
        return run<128>(p, stream);
    case 256:
        return run<256>(p, stream);
    }
}
