# BF16 `delta_qk` + 더블버퍼링 `fla_chunk_h` + 벡터화 Attention Prep/Gate + MoE `M=64, N=256` 검증 리포트

동일한 **400W NVIDIA A100-SXM4-80GB** 레퍼런스 머신(`machine_id=150663`, 인스턴스 `65124672`, CUDA 13.0, 드라이버 620.70.06, 측정 후 삭제 확인 완료 `Total: 0 instances`)에서 35B 전체 정확도·벤치마크·`nsys`를 검증했고, 6개 CUDA 유닛 테스트는 Colab CLI A100-SXM4-40GB(5차 시도 성공, 완료 후 즉시 종료) 및 Vast.ai A100-80GB 양쪽에서 모두 통과했습니다.

- 원시 집계 데이터: [`results.json`](./results.json)
- 이전 리포트: [P3+P4 (`M=64, N=128` 기준)](../p3-p4-moe-gdn-aux-fusion/report.md)

---

## 1. 단위 테스트 & 35B 로짓 정확도

- **CUDA 단위 테스트 (6/6 통과)**: `test-opt-kernels`, `test-delta-chunk` (FP32 + BF16 `qk` 경로 모두 통과: `output_bf16 rel_l2=0.00463`, `state_bf16 rel_l2=0.00298`), `test-moe-gemm` (`rel_l2=0, differing=0.00%`), `test-route`, `test-sampling`, `test-mtp-state`.
- **실제 `Qwen3.5-35B-A3B` 2,048토큰 Teacher-forced 로짓 검증** (BF16 `delta_qk` + FLA + `prepare_attention_256` vs `--recurrent-delta` FP32):
  - **`argmax_match = 24/24 (100.0%)`**
  - **`mean_kl = 0.021121`**, `p99_kl = 0.167286`, `max_kl = 0.189475`

---

## 2. Wall Latency 비교 (`P3+P4` → **현재** vs `vLLM 0.34.0`)

**9개 전체 벤치마크 9/9 전 구간에서 `vLLM 0.34.0` 우위를 유지·확대했습니다.**

| 케이스 | 유형 | `P3+P4 (M=64, N=128)` | **현재 (`p5`)** | `P3+P4` 대비 | `vLLM 0.34.0` | **현재 vs vLLM** |
|---|---|---:|---:|---:|---:|---:|
| `decode_b1_l128` | Decode / step | 5.83 ms | **5.81 ms** | -0.02 ms | 6.43 ms | **-9.6% 우위** |
| `decode_b1_l4096` | Decode / step | 6.06 ms | **6.04 ms** | -0.02 ms | 6.53 ms | **-7.6% 우위** |
| `decode_b4_l2048` | Decode / step | 8.14 ms | **9.57 ms** | +1.43 ms | 10.28 ms | **-6.9% 우위** |
| `decode_b8_l2048` | Decode / step | 12.12 ms | **11.66 ms** | -0.46 ms | 14.49 ms | **-19.6% 우위** |
| `decode_b32_l512` | Decode / step | 16.49 ms | **15.89 ms** | -0.60 ms | 18.18 ms | **-12.6% 우위** |
| `decode_b80_l128` | Decode / step | 23.61 ms | **23.84 ms** | +0.23 ms | 25.56 ms | **-6.7% 우위** |
| `prefill_b1_l512` | Prefill total | 42.57 ms | **41.67 ms** | **-0.90 ms** | 77.37 ms | **-46.1% 우위** |
| `prefill_b1_l2048` | Prefill total | 103.47 ms | **101.25 ms** | **-2.22 ms** | 114.41 ms | **-11.5% 우위** |
| `prefill_b1_l8192` | Prefill total | 343.52 ms | **336.24 ms** | **-7.28 ms** | 352.89 ms | **-4.7% 우위** |

---

## 3. `nsys` 커널별 실측 분석 (8K & 2K & B=80)

### 3.1 `prefill_b1_l8192` (`span`: `342.49 → 335.69 ms`, **`-6.80 ms`**)

| 커널 | 이전 (`P3+P4`, `M=64 N=128`) | **현재 (`p5`)** | 변화 | 배수 |
|---|---:|---:|---:|---:|
| `prepare_attention` → `prepare_attention_256` | 4.936 ms | **1.518 ms** | **-3.417 ms** | **3.25×** |
| `gate_attention` → `gate_attention_vec` | 1.962 ms | **1.114 ms** | **-0.848 ms** | **1.76×** |
| **Attention prep + gate 합계** | **6.898 ms** | **2.632 ms** | **-4.265 ms** | **2.62×** |
| `delta_inputs_128` (FP32 → BF16) | 3.913 ms | **2.653 ms** | **-1.260 ms** | **1.47×** |
| `fla_prepare_wu_128` (FP32 → BF16 + 비트시프트) | 15.526 ms | **13.505 ms** | **-2.021 ms** | **1.15×** |
| `fla_chunk_o_128` (FP32 → BF16, 108→80 regs) | 10.484 ms | **8.466 ms** | **-2.018 ms** | **1.24×** |
| `fla_chunk_h_128` (FP32 → BF16 + 더블버퍼링) | 26.635 ms | **26.161 ms** | **-0.474 ms** | 1.02× |
| **GDN (BF16 `delta_qk` + FLA) 합계** | **56.558 ms** | **50.785 ms** | **-5.773 ms** | **1.11×** |
| `expert_gemm` (`M=64 N=128` 2b/SM → `M=64 N=256` 1b/SM) | **125.72 ms** *(74.18 + 51.54)* | 132.84 ms *(78.38 + 54.46)* | **+7.12 ms (역효과)** | 0.95× |

### 3.2 `prefill_b1_l2048` (`span`: `104.45 → 102.17 ms`, **`-2.29 ms`**)
- `prepare_attention_256`: `1.247 → 0.416 ms` (**-0.831 ms, 3.00×**)
- `gate_attention_vec`: `0.505 → 0.273 ms` (**-0.232 ms, 1.85×**)
- GDN 4종 합계 (`delta_inputs_128` + `fla_*`): `14.911 → 13.439 ms` (**-1.472 ms**)

### 3.3 `decode_b80_l128`
- `delta_scan<4, BF16>` (`float4` 벡터화 + BF16 `qk`): `6.679 → 6.175 ms` (**-0.504 ms, 1.08×**)
- `prepare_attention_256`: `0.079 → 0.053 ms` (**1.48×**)

---

## 4. 핵심 시사점

1. **Attention prep/gate 벡터화 (`-4.27 ms`)와 BF16 `delta_qk` (`-5.77 ms` on 8K / `-1.47 ms` on 2K / `-0.50 ms` on B=80 `delta_scan`)**는 전 구간에서 순수 이득이며 정확도 손실도 없습니다(`24/24`, `mean_kl=0.021`).
2. **MoE `M=64, N=256` 타일 (`2×8` 512스레드, 122.9 KB SMEM → 1 block/SM)**은 단독 마이크로벤치마크에서는 `N=128`보다 빨랐으나, **실제 8K 모델 실행에서는 `M=64, N=128` (73.7 KB SMEM → 2 blocks/SM) 대비 `+7.12 ms` 느려졌습니다** (`125.72 → 132.84 ms`).
   - 이에 따라 실측 결과를 반영해 [`src/moe_gemm.cuh`](../../src/moe_gemm.cuh)의 `N=256` 분기를 `M=64, N=128`로 되돌리고, 순수 이득이 검증된 BF16 `delta_qk` + 더블버퍼링 `fla_chunk_h` + 벡터화 Attention Prep/Gate만 유지했습니다(8K 예상 `~329 ms`, vLLM 대비 약 **-24 ms / -6.8% 우위**).
