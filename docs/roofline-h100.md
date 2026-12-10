# 커널별 물리적 하한 (Roofline Lower Bound) — NVIDIA H100-SXM5-80GB

`Qwen3.5-35B-A3B` 추론 시 각 CUDA 커널의 이론적 최소 실행 시간($T_{\text{LB}} = \max(\text{FLOPs}/\text{Peak}_{\text{BF16}},\; \text{Bytes}/\text{Peak}_{\text{HBM3}})$)과 실측 `nsys` 시간을 **NVIDIA H100-SXM5-80GB (700W, `ARCH=90`)** 기준으로 정리한 문서입니다.

- 관련 문서: [성능 레이어 세분화](./performance-layers.md) · [A100 물리적 하한](./roofline-a100.md) · [실험 설계](./experiment-design.md) · [벤치마크 설계](./benchmark-design.md)
- 실측 원시 데이터: [H100 SXM5 리포트](../experiments/h100-sxm5-bf16qk-attnvec/report.md) ([`results.json`](../experiments/h100-sxm5-bf16qk-attnvec/results.json))

---

## 1. 기준 파라미터

- **하드웨어**: NVIDIA H100-SXM5-80GB (700W) — BF16 Tensor Core **`989.5 TFLOPS`**, HBM3 **`3,350 GB/s`**, Ridge Point **`295.4 FLOP/B`**, 132 SMs
- **모델 (`Qwen3.5-35B-A3B`)**: 40층 (GDN 30층 + Full Attention 10층), `hidden=2048`, `vocab=248320`, MoE `256E Top-8` (`intermediate=512`, `shared=512`), Full Attn `heads=16, kv_heads=2, head_dim=256`, GDN `kh=16, dk=128, vh=32, dv=128, C=64`, FP32 상태 $S$, BF16 `delta_qk`

> H100은 A100 대비 연산 피크가 **3.17×**, HBM 대역폭이 **1.64×** 커져 Ridge Point가 `295.4 FLOP/B`로 상승합니다. 이에 따라 8K MoE `expert_gemm`은 H100에서 **HBM3-bound**로 전환됩니다.

---

## 2. Prefill 8K (`n = 8192`, `span = 175.78 ms`, 하한 합 `75.51 ms`)

| 커널 | 실측 (ms) | Compute LB | HBM3 LB | **물리 하한** | 병목 | **효율** | 실효 성능 | **남은 여지** |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`expert_gemm<up>` (`M=64 N=128`)** | 42.53 | 11.11 | 14.02 | **14.02** | HBM3 | **33.0%** | 1,105 GB/s | **+28.51 ms** |
| **`expert_gemm<down>` (`M=64 N=128`)** | 30.21 | 5.56 | 10.42 | **10.42** | HBM3 | **34.5%** | 1,155 GB/s | **+19.79 ms** |
| **`fla_chunk_h_128<BF16>`** | 21.04 | 0.52 | 3.34 | **3.34** | HBM3 | **15.9%** | 532 GB/s | **+17.69 ms** |
| **`flash_fwd` (FA2 SM80)** | 18.97 | 5.56 | 0.45 | **5.56** | Compute | **29.3%** | 290 TF | **+13.41 ms** |
| Dense GEMM (`cuBLAS` WGMMA) | 31.34 | 23.69 | 6.58 | **23.69** | Compute | **75.6%** | 748 TF | +7.65 ms |
| **`fla_prepare_wu_128<BF16>`** | 8.89 | 0.34 | 2.14 | **2.14** | HBM3 | **24.1%** | 807 GB/s | **+6.74 ms** |
| `fla_chunk_o_128<BF16>` | 5.59 | 0.46 | 3.03 | **3.03** | HBM3 | 54.3% | 1,817 GB/s | +2.56 ms |
| `route_256_top8` | 1.51 | 0.00 | 0.06 | **0.06** | HBM3 | 3.8% | 128 GB/s | +1.46 ms |
| `convolution_k4_vec4` | 3.55 | 0.00 | 2.40 | **2.40** | HBM3 | 67.7% | 2,269 GB/s | +1.15 ms |
| `combine_vec` | 5.48 | 0.00 | 4.81 | **4.81** | HBM3 | **87.8%** | 2,941 GB/s | +0.67 ms |
| `prepare_attention_256` | 0.95 | 0.00 | 0.50 | **0.50** | HBM3 | 52.6% | 1,761 GB/s | +0.45 ms |
| `gated_norm_128` | 2.13 | 0.00 | 1.80 | **1.80** | HBM3 | **84.6%** | 2,836 GB/s | +0.33 ms |
| `delta_inputs_128<BF16>` | 1.44 | 0.00 | 1.23 | **1.23** | HBM3 | **85.2%** | 2,856 GB/s | +0.21 ms |
| `swiglu` (shared) | 0.47 | 0.00 | 0.30 | **0.30** | HBM3 | 64.6% | 2,164 GB/s | +0.16 ms |
| `residual_norm` | 1.70 | 0.00 | 1.60 | **1.60** | HBM3 | **94.0%** | 3,150 GB/s | +0.10 ms |
| `gate_attention_vec` | 0.66 | 0.00 | 0.60 | **0.60** | HBM3 | **91.0%** | 3,048 GB/s | +0.06 ms |
| **합계 (16개 그룹)** | **176.46** *(span 175.78)* | — | — | **75.51** | — | **42.8%** | — | **+100.95 ms** |

---

## 3. Decode `B=80, L=128` (`span = 14.44 ms`)

| 커널 | 실측 (ms) | HBM3 LB (ms) | **효율** | 실효 대역폭 | **남은 여지** |
|---|---:|---:|---:|---:|---:|
| `expert_gemm` (`up+down`, ~88 act E)* | 7.570 | ~6.611 | **~87%** | ~2,929 GB/s | ~+0.959 ms |
| `delta_scan<4, BF16>` (FP32 상태 S) | 3.453 | **3.005** | **87.0%** | **2,916 GB/s** | +0.448 ms |
| **Dense GEMM + `lm_head` (`cuBLAS`)** | 2.641 | **1.158** | 43.8% | 1,468 GB/s | **+1.483 ms** |
| `combine_vec` | 0.233 | 0.047 | 20.2% | 675 GB/s | +0.186 ms |
| `flash_fwd` (`L~160`) | 0.222 | 0.078 | 35.2% | 1,180 GB/s | +0.144 ms |
| `convolution_k4_vec4` | 0.160 | 0.094 | 59.0% | 1,975 GB/s | +0.066 ms |

*\*`B=80` 실제 모델 라우팅은 편향 분포로 층당 ~88개 expert가 활성화됨. `test-moe-gemm` `rows=80` (221 active E 실측) 기준 실효 대역폭은 **2,929 GB/s (87.4%)**.*

---

## 4. Decode `B=1, L=128` (`span = 4.06 ms`, 가중치/상태 하한 합 `1.797 ms`)

| 커널 | 실측 (ms) | HBM3 LB (ms) | **효율** | 실효 대역폭 | **남은 여지** |
|---|---:|---:|---:|---:|---:|
| Dense GEMM + `lm_head` (`cuBLAS`) | 2.048 | **1.158** | 56.5% | 1,894 GB/s | +0.890 ms |
| `expert_gemm<up>` (8 act E) | 0.775 | **0.401** | 51.7% | 1,733 GB/s | +0.374 ms |
| `expert_gemm<down>` (8 act E) | 0.386 | **0.200** | 51.9% | 1,739 GB/s | +0.186 ms |
| `delta_scan<4, BF16>` (FP32 S) | 0.089 | **0.038** | 42.1% | 1,410 GB/s | +0.052 ms |
| `flash_fwd` (`L~160`) | 0.085 | **0.001** | 1.1% | 39 GB/s | +0.084 ms |
| 기타 보조 커널 + 런치 오버헤드 | 0.788 | ~0.000 | — | — | +0.788 ms |
| **합계 (가중치/상태 커널)** | **3.468** *(span 4.06)* | **1.797** | **51.8%** | — | **+1.671 ms** |

---

## 5. H100 남은 최적화 여지 요약

- **완료 구간 (HBM3 85~94% / WGMMA 76% 포화)**: `residual_norm` (94.0%), `gate_attention_vec` (91.0%), `combine_vec` (87.8%), `delta_scan` B=80 (87.0%), `delta_inputs_128` (85.2%), `gated_norm_128` (84.6%), `cuBLAS` Dense WGMMA (75.6%, 748 TF)
- **8K Prefill 핵심 여지 (`+86.1 ms` = 전체 여지의 85.3%)**:
  1. **`expert_gemm` up/down (`+48.3 ms`, 33~35%)**: SM90 WGMMA + TMA + Persistent/L2 swizzling
  2. **`fla_chunk_h_128` (`+17.7 ms`, 15.9%)**: 현재 64블록만 런치(132 SM 중 절반 유휴) → `dv` 4분할(128블록)
  3. **`flash_fwd` (`+13.4 ms` 이론 / `~10 ms` 현실, 29.3%)**: FA2 SM80 → FA3 SM90 (8K 이하에선 제한적, 32K+ 초장문에서 지배적)
  4. **`fla_prepare_wu_128` (`+6.7 ms`, 24.1%)**: 64×64 역행렬 구간 병렬화
- **Decode 핵심 여지**: `B=80` `delta_scan` 상태 FP32→BF16 전환 시 `-1.5 ms`, Dense small-M GEMM (`+1.48 ms`); `B=1` 소배치 GEMV 커스텀 커널 및 런치 오버헤드 (`+1.67 ms`)
