# MoE Gather/Scatter + P4 Residual/RMSNorm 퓨전 + GDN 보조 커널 3종 검증 리포트

S1·P0+P1·P2 v2와 **동일한 400W NVIDIA A100-SXM4-80GB 머신**(`machine_id=150663`, 1차 인스턴스 `65108148` `$1.02` + `M=64` 추가 검증 `65114613` `$0.17`, CUDA 13.0, 드라이버 620.70.06, 측정 후 삭제 확인 완료)에서 아래 최적화 묶음을 검증했습니다. (Colab CLI A100 5회 시도 모두 `503` 재시도 타임아웃으로 Vast.ai 레퍼런스 머신 사용)

- 원시 집계 데이터: [`results.json`](./results.json)
- 변경 소스: [`src/moe_gemm.cuh`](../../src/moe_gemm.cuh), [`src/kernels.cuh`](../../src/kernels.cuh), [`src/engine.cu`](../../src/engine.cu), [`tests/moe_gemm.cu`](../../tests/moe_gemm.cu), [`tests/opt_kernels.cu`](../../tests/opt_kernels.cu)
- 이전 리포트: [S1](../s1-layer9/report.md) · [P0+P1](../p0-p1-tile-offsets-multistream/report.md) · [P2 v2](../p2-delta-chunk-v2-ptx-fla/report.md)

---

## 1. 구현 요약

1. **MoE `permute` 제거 + `expert_gemm` 직접 Gather/Scatter + `uint4` `combine`**
   - `tile_offsets`가 `expert_counts[e]`(1 KB)를 보존하고, `permute` 대신 256 KB 인덱스 맵 `build_slot_map`만 기록.
   - `expert_gemm<up>`이 `normed`에서 직접 `cp.async` gather (패딩 행은 `cp.async ..., 16, 0`으로 HBM 로드 생략 + `normed` L2 캐시 상주).
   - `expert_gemm<down>`이 SMEM 스테이징 후 유효 행만 `[n, top, hidden]` 슬롯 순으로 16B `uint4` coalesced scatter-write (패딩 행 스토어 생략).
   - `tile_rows = 64` (`moe_prefill_tile_rows`, 8워프 `2×4`, `stages=3`, 72 KB SMEM → 2 blocks/SM = 16 warps/SM, 0 spill): `n * top >= 128 * experts`(`n >= 4096`) 긴 프리필 분기 추가.
   - `combine_vec`: 1블록 = 1토큰(`256` 스레드), `uint4` 순차 스트리밍 로드/스토어, `weights[top]`/`sigmoid` 블록당 1회 연산.
2. **P4 — Residual + RMSNorm 퓨전 및 벡터화**
   - `residual_norm`: 전 층 `residual + post_norm` 40회 퓨전 (`uint4` + `float4`, 레지스터 1패스).
   - `combine_vec<true>`: `combine` + 다음 층 `input_norm`(및 MTP `mtp_norm`) 39회 퓨전 (스텝당 79개 커널 런치 및 `x` 왕복 제거).
   - `norm`, `embed`, `swiglu` `uint4` 벡터화.
3. **GDN 보조 커널 3종 최적화**
   - `convolution_k4_vec4`: `kernel=4` 고속 경로. 4채널/스레드 `uint2`, 가중치 16개 레지스터 호이스팅, 4타임스텝 언롤 프리페치 (스택 프레임 `64B → 0B`).
   - `delta_inputs_128` / `gated_norm_128`: 1워프 = 1헤드(8워프/블록), `uint2` + `float4`, `__syncthreads()` 0회 · SMEM 0B.

---

## 2. 정확성 · 단위 테스트 검증 (A100 SM80)

- **`tests/opt_kernels.cu`**: `norm`, `residual_norm`, `swiglu`, `combine_vec<false/true>`, `convolution_k4_vec4` (tiled/untiled), `delta_inputs_128`, `gated_norm_128` **전 케이스 비트 일치 / 통과**.
- **`tests/moe_gemm.cu`**: 새 gather/scatter `expert_gemm` vs 기존 `permute` + cuBLAS + `swiglu` 전 배치 통과 (`rows=80` `rel_l2=0, differing=0.00%`, `1,655 GB/s`).
- **`tests/route.cu` & `tests/delta_chunk.cu`**: 전체 통과.
- **실제 `Qwen3.5-35B-A3B` 2,048토큰 Teacher-forced 로짓 검증** (vs `--recurrent-delta` FP32): `argmax_match = 23/24 (95.8%)`, `mean_kl = 0.131` (P2 v2와 동일한 `23/24` 일치).

---

## 3. Wall Latency 비교 (`base` → `P2 v2` → **현재** vs `vLLM 0.34.0`)

**9개 전체 벤치마크 9/9 전 구간(Decode 6개 + Prefill 512·2048·8192)에서 `vLLM 0.34.0`을 추월했습니다.**

| 케이스 | 유형 | `qwen base` | `P2 v2` | **현재 (최종, M=64 포함)** | **P2 v2 대비** | `vLLM 0.34.0` | **현재 vs vLLM** |
|---|---|---:|---:|---:|---:|---:|---:|
| `decode_b1_l128` | Decode / step | 7.90 ms | 6.51 ms | **5.83 ms** | **-0.68 ms (-10.4%)** | 6.43 ms | **-0.60 ms (-9.4% 우위)** |
| `decode_b1_l4096` | Decode / step | 8.11 ms | 6.73 ms | **6.06 ms** | **-0.67 ms (-10.0%)** | 6.53 ms | **-0.47 ms (-7.1% 우위)** |
| `decode_b4_l2048` | Decode / step | 11.94 ms | 10.53 ms | **8.14 ms** | **-2.39 ms (-22.7%)** | 10.28 ms | **-2.13 ms (-20.8% 우위)** |
| `decode_b8_l2048` | Decode / step | 13.73 ms | 12.89 ms | **12.12 ms** | **-0.77 ms (-6.0%)** | 14.49 ms | **-2.36 ms (-16.3% 우위)** |
| `decode_b32_l512` | Decode / step | 21.89 ms | 18.10 ms | **16.49 ms** | **-1.61 ms (-8.9%)** | 18.18 ms | **-1.69 ms (-9.3% 우위)** |
| `decode_b80_l128` | Decode / step | 29.68 ms | 27.94 ms | **23.61 ms** | **-4.33 ms (-15.5%)** | 25.56 ms | **-1.95 ms (-7.6% 우위)** |
| `prefill_b1_l512` | Prefill total | 61.98 ms | 51.35 ms | **42.57 ms** | **-8.78 ms (-17.1%)** | 77.37 ms | **-34.80 ms (-45.0% 우위)** |
| `prefill_b1_l2048` | Prefill total | 167.84 ms | 126.52 ms | **103.47 ms** | **-23.05 ms (-18.2%)** | 114.41 ms | **-10.94 ms (-9.6% 우위)** |
| `prefill_b1_l8192` | Prefill total | 589.18 ms | 435.76 ms | **343.52 ms** | **-92.24 ms (-21.2%)** | 352.89 ms | **-9.37 ms (-2.7% 우위)** |

---

## 4. `nsys` 주요 커널 단축 내역 (`P2 v2` → **현재**)

### 4.1 `prefill_b1_l2048` (`span`: `127.50 → 104.45 ms`, 커널 수 `815 → 736`)
| 커널 / 그룹 | `P2 v2` (ms) | **현재 (ms)** | `vLLM` (ms) | 단축 배수 |
|---|---:|---:|---:|---:|
| `permute` → `build_slot_map` | 4.99 | **0.14** | - | **35.6×** |
| `expert_gemm` (`up` + `down`) | 58.17 *(35.86 + 22.31)* | **51.34** *(30.51 + 20.83)* | 54.71 | **-6.83 ms (vLLM 추월)** |
| `combine` + `norm` + `residual` → `combine_vec<true>` + `residual_norm` | 6.87 | **3.11** *(2.48 + 0.63)* | ~5.8 | **2.21×** |
| `convolution` → `convolution_k4_vec4` | 5.00 | **1.85** | 1.94 | **2.70× (vLLM 추월)** |
| `delta_inputs` → `delta_inputs_128` | 2.74 | **0.95** | 1.25 | **2.88× (vLLM 추월)** |
| `gated_norm` → `gated_norm_128` | 4.00 | **0.90** | 0.82 | **4.44×** |
| **GDN 보조 3종 합계** | **11.74** | **3.70** | **4.00** | **3.17× (vLLM 추월)** |

### 4.2 `prefill_b1_l8192` (`span`: `439.68 → 379.60 → 342.49 ms`, 총 **`-97.2 ms`**)
- **`expert_gemm` (`M=32 → M=64`)**: `166.36` *(up 98.84 + down 67.52)* → **`125.72 ms`** *(up 74.18 + down 51.54, **-40.64 ms**, up `111 → 148 TFLOPS` · down `81 → 107 TFLOPS`)*
- `permute` → `build_slot_map`: `17.48 → 0.19 ms` (**-17.29 ms**)
- `combine` + `norm` + `residual` → `combine_vec<true>` + `residual_norm`: `26.47 → 12.10 ms` (**-14.37 ms**)
- **GDN 보조 3종**: `44.40 → 13.06 ms` (`conv` 5.63 + `delta_inputs` 3.91 + `gated_norm` 3.52, **-31.34 ms**)
- `swiglu`: `1.78 → 0.95 ms` (**-0.83 ms**)

### 4.3 `decode_b80_l128` (`span`: `29.22 → 23.92 ms`)
- `expert_gemm` (`up` + `down`): `15.62 → 11.93 ms` (**-3.69 ms**, vLLM `fused_moe` `13.74 ms` 추월 — 패딩 행 `cp.async src-size=0` 로드 스킵 및 패딩 스토어 스킵 효과)
- `combine` + `norm` + `residual`: `0.97 → 0.45 ms` (`-0.52 ms`)
- GDN 보조 3종: `0.96 → 0.49 ms` (`-0.47 ms`)
