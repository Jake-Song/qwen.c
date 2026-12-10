# 커널별 물리적 하한 (Roofline Lower Bound) — NVIDIA A100-SXM4-80GB

`Qwen3.5-35B-A3B` 추론 시 각 CUDA 커널의 이론적 최소 실행 시간($T_{\text{LB}} = \max(\text{FLOPs}/\text{Peak}_{\text{BF16}},\; \text{Bytes}/\text{Peak}_{\text{HBM2e}})$)과 실측 `nsys` 시간을 **NVIDIA A100-SXM4-80GB (400W)** 기준으로 정리한 문서입니다.

- 관련 문서: [성능 레이어 세분화](./performance-layers.md) · [H100 물리적 하한](./roofline-h100.md) · [실험 설계](./experiment-design.md) · [벤치마크 설계](./benchmark-design.md)
- 실측 원시 데이터: [A100 SXM4 리포트](../experiments/p5-moe256-bf16qk-attnvec/report.md) ([`results.json`](../experiments/p5-moe256-bf16qk-attnvec/results.json))

---

## 1. 기준 파라미터

- **하드웨어**: NVIDIA A100-SXM4-80GB (400W) — BF16 Tensor Core **`312.0 TFLOPS`**, HBM2e **`2,039 GB/s`**, Ridge Point **`153.0 FLOP/B`**, 108 SMs
- **모델 (`Qwen3.5-35B-A3B`)**: 40층 (GDN 30층 + Full Attention 10층), `hidden=2048`, `vocab=248320`, MoE `256E Top-8` (`intermediate=512`, `shared=512`), Full Attn `heads=16, kv_heads=2, head_dim=256`, GDN `kh=16, dk=128, vh=32, dv=128, C=64`, FP32 상태 $S$, BF16 `delta_qk`

---

## 2. Prefill 8K (`n = 8192`, `M=64 N=128`, 하한 합 `181.47 ms`)

| 커널 | 실측 (ms) | Compute LB | HBM2e LB | **물리 하한** | 병목 | **효율** | 실효 성능 | **남은 여지** |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Dense GEMM (`cuBLAS`) | 95.90 | 75.13 | 10.81 | **75.13** | Compute | **78.3%** | 244 TF | +20.76 ms |
| **`expert_gemm<up>` (`M=64 N=128`)** | 74.18 | 35.24 | 23.04 | **35.24** | Compute | **47.5%** | 148 TF | **+38.94 ms** |
| **`expert_gemm<down>` (`M=64 N=128`)** | 51.54 | 17.62 | 17.11 | **17.62** | Compute | **34.2%** | 107 TF | **+33.92 ms** |
| `flash_fwd` (FA2 SM80) | 36.20 | 17.62 | 0.74 | **17.62** | Compute | 48.7% | 152 TF | +18.58 ms |
| **`fla_chunk_h_128<BF16>`** | 26.16 | 1.65 | 5.49 | **5.49** | HBM2e | **21.0%** | 428 GB/s | **+20.67 ms** |
| **`fla_prepare_wu_128<BF16>`** | 13.50 | 1.07 | 3.52 | **3.52** | HBM2e | **26.0%** | 531 GB/s | **+9.99 ms** |
| `combine_vec` | 9.29 | 0.00 | 7.90 | **7.90** | HBM2e | **85.1%** | 1,735 GB/s | +1.39 ms |
| `fla_chunk_o_128<BF16>` | 8.47 | 1.45 | 4.98 | **4.98** | HBM2e | 58.9% | 1,200 GB/s | +3.48 ms |
| `convolution_k4_vec4` | 5.64 | 0.00 | 3.95 | **3.95** | HBM2e | 70.1% | 1,429 GB/s | +1.69 ms |
| `gated_norm_128` | 3.54 | 0.00 | 2.96 | **2.96** | HBM2e | **83.8%** | 1,708 GB/s | +0.57 ms |
| `residual_norm` | 2.81 | 0.00 | 2.63 | **2.63** | HBM2e | **93.6%** | 1,909 GB/s | +0.18 ms |
| `delta_inputs_128<BF16>` | 2.65 | 0.00 | 2.02 | **2.02** | HBM2e | **76.2%** | 1,553 GB/s | +0.63 ms |
| `prepare_attention_256` | 1.52 | 0.00 | 0.82 | **0.82** | HBM2e | 54.2% | 1,105 GB/s | +0.70 ms |
| `gate_attention_vec` | 1.11 | 0.00 | 0.99 | **0.99** | HBM2e | **88.7%** | 1,808 GB/s | +0.13 ms |
| `route_256_top8` | 1.05 | 0.00 | 0.10 | **0.10** | HBM2e | 9.1% | 185 GB/s | +0.96 ms |
| `swiglu` (shared) | 1.04 | 0.00 | 0.49 | **0.49** | HBM2e | 47.5% | 969 GB/s | +0.54 ms |
| **합계 (16개 그룹)** | **334.59** | — | — | **181.47** | — | **54.2%** | — | **+153.12 ms** |

---

## 3. Decode `B=80, L=128` (`span = 24.31 ms`)

| 커널 | 실측 (ms) | HBM2e LB (ms) | **효율** | 실효 대역폭 | **남은 여지** |
|---|---:|---:|---:|---:|---:|
| `expert_gemm` (`up+down`, ~88 act E)* | 12.652 | ~10.861 | **~86%** | ~1,750 GB/s | ~+1.791 ms |
| `delta_scan<4, BF16>` (FP32 상태 S) | 6.175 | **4.937** | **80.0%** | **1,630 GB/s** | +1.238 ms |
| **Dense GEMM + `lm_head` (`cuBLAS`)** | 5.163 | **1.902** | 36.8% | 751 GB/s | **+3.261 ms** |
| `combine_vec` | 0.301 | 0.077 | 25.6% | 522 GB/s | +0.224 ms |
| `flash_fwd` (`L~160`) | 0.273 | 0.129 | 47.0% | 959 GB/s | +0.145 ms |
| `convolution_k4_vec4` | 0.266 | 0.155 | 58.4% | 1,190 GB/s | +0.111 ms |

*\*`B=80` 실제 모델 라우팅은 편향 분포로 층당 ~88개 expert가 활성화됨. `test-moe-gemm` `rows=80` (221 active E 실측) 기준 실효 대역폭은 **1,682 GB/s (82.5%)**.*

---

## 4. Decode `B=1, L=128` (`span = 5.88 ms`, 가중치/상태 하한 합 `2.953 ms`)

| 커널 | 실측 (ms) | HBM2e LB (ms) | **효율** | 실효 대역폭 | **남은 여지** |
|---|---:|---:|---:|---:|---:|
| Dense GEMM + `lm_head` (`cuBLAS`) | 3.250 | **1.902** | 58.5% | 1,193 GB/s | +1.348 ms |
| `expert_gemm<up>` (8 act E) | 1.086 | **0.658** | 60.6% | 1,236 GB/s | +0.427 ms |
| `expert_gemm<down>` (8 act E) | 0.639 | **0.329** | 51.5% | 1,050 GB/s | +0.310 ms |
| `delta_scan<4, BF16>` (FP32 S) | 0.138 | **0.062** | 44.7% | 911 GB/s | +0.076 ms |
| `flash_fwd` (`L~160`) | 0.118 | **0.002** | 1.4% | 28 GB/s | +0.117 ms |
| 기타 보조 커널 + 런치 오버헤드 | 0.870 | ~0.000 | — | — | +0.870 ms |
| **합계 (가중치/상태 커널)** | **5.232** *(span 5.88)* | **2.953** | **56.4%** | — | **+2.279 ms** |

---

## 5. A100 남은 최적화 여지 요약

- **완료 구간 (HBM2e 76~94% 포화)**: `residual_norm` (93.6%), `gate_attention_vec` (88.7%), `combine_vec` (85.1%), `gated_norm_128` (83.8%), `delta_scan` B=80 (80.0%), `cuBLAS` Dense 8K (78.3%), `delta_inputs_128` (76.2%)
- **8K Prefill 핵심 여지**: `expert_gemm` up/down (`+72.9 ms`, 47.5%/34.2% — `M=64 N=128` 2 blocks/SM이 실측 최선), `fla_chunk_h_128` (`+20.7 ms`, 21.0%), `fla_prepare_wu_128` (`+10.0 ms`, 26.0%)
- **Decode 핵심 여지**: `B=80` Dense small-M GEMM (`+3.26 ms`) 및 `delta_scan` 상태 FP32→BF16 전환 시 `-2.47 ms`; `B=1` 소배치 GEMV 효율 및 런치 오버헤드 (`+2.28 ms`)
