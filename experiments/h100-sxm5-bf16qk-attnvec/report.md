# NVIDIA H100 SXM5 80GB (`ARCH=90`) 검증 리포트 (`bf16-delta-qk-attn-vec` `22c3c8d`)

**700W NVIDIA H100 80GB HBM3** (`mach_id=148671`, 인스턴스 `65130636`, CUDA 13.0, 드라이버 610.57.04, 측정 후 삭제 확인 완료 `Total: 0 instances`)에서 브랜치 `bf16-delta-qk-attn-vec` (`22c3c8d`: `M=64, N=128` + BF16 `delta_qk` + 더블버퍼링 `fla_chunk_h` + 벡터화 `prepare_attention_256`/`gate_attention_vec` + `float4` `delta_scan`)를 `ARCH=90` (`sm_90`)으로 네이티브 빌드해 검증했습니다.

- 원시 집계 데이터: [`results.json`](./results.json)
- A100 비교 리포트: [`p5-moe256-bf16qk-attnvec`](../p5-moe256-bf16qk-attnvec/report.md)

---

## 1. 단위 테스트 & 35B 로짓 정확도

- **CUDA 단위 테스트 (6/6 통과, `-arch=sm_90`)**:
  - `test-opt-kernels`, `test-delta-chunk`, `test-route`, `test-sampling`, `test-mtp-state`, `test-moe-gemm` 전 케이스 통과.
  - `test-moe-gemm` `rows=80` (B=80 Decode): `expert_gemm 474.7 us` (**2,929 GB/s**, H100 HBM3 3.35 TB/s의 **87.4%**, `cuBLAS+swiglu` `496.2 us` 추월).
- **실제 `Qwen3.5-35B-A3B` 2,048토큰 Teacher-forced 로짓 검증** (vs `--recurrent-delta` FP32):
  - **`argmax_match = 24/24 (100.0%)`**, **`mean_kl = 0.079783`**

---

## 2. Wall Latency 비교 (`A100-SXM4-80GB` vs **`H100-SXM5-80GB`**)

| 케이스 | 유형 | A100-SXM4-80GB | **H100-SXM5-80GB** | **H100 가속** | **H100 처리량** |
|---|---|---:|---:|---:|---:|
| `decode_b1_l128` | Decode / step | 5.81 ms | **4.04 ms** | **1.44×** | **247 tok/s** |
| `decode_b1_l4096` | Decode / step | 6.04 ms | **4.26 ms** | **1.42×** | **235 tok/s** |
| `decode_b4_l2048` | Decode / step | 9.57 ms | **5.21 ms** | **1.84×** | **767 tok/s** |
| `decode_b8_l2048` | Decode / step | 11.66 ms | **7.38 ms** | **1.58×** | **1,084 tok/s** |
| `decode_b32_l512` | Decode / step | 15.89 ms | **10.19 ms** | **1.56×** | **3,140 tok/s** |
| `decode_b80_l128` | Decode / step | 23.84 ms | **14.35 ms** | **1.66×** | **5,574 tok/s** |
| `prefill_b1_l512` | Prefill total | 41.67 ms | **22.35 ms** | **1.86×** | **22,905 tok/s** |
| `prefill_b1_l2048` | Prefill total | 101.25 ms | **52.79 ms** | **1.92×** | **38,794 tok/s** |
| `prefill_b1_l8192` | Prefill total | 336.24 ms | **176.92 ms** | **1.90×** | **46,303 tok/s** |

---

## 3. H100 `nsys` 주요 커널 분석 & 병목 이동

### 3.1 `prefill_b1_l8192` (`span = 175.78 ms`, `busy = 174.54 ms`, A100 대비 `1.91×`)

| 커널 / 그룹 | A100 (ms) | **H100 (ms)** | **H100 가속** | **H100 비중** | 비고 |
|---|---:|---:|---:|---:|---|
| cuBLAS Dense GEMM (`nvjet_*` WGMMA) | 95.32 | **31.01** | **3.07×** | 17.6% | Hopper WGMMA+TMA 자동 적용 |
| `expert_gemm` (`M=64, N=128` SM80 `mma.sync`) | 125.72 | **72.74** *(42.53 + 30.21)* | **1.73×** | **41.4%** | **H100 최대 병목** (WGMMA/TMA 미적용) |
| `fla_chunk_h_128<BF16>` | 26.16 | **21.04** | **1.24×** | **12.0%** | 64 blocks만 런치 → H100 132 SM 중 절반 유휴 |
| `flash_fwd_splitkv_kernel` (FA2 SM80) | 36.20 | **18.97** | **1.91×** | 10.8% | FA2 SM80 커널 (FA3 Hopper 미적용) |
| `fla_prepare_wu_128<BF16>` | 13.51 | **8.89** | **1.52×** | 5.1% | |
| `fla_chunk_o_128<BF16>` | 8.47 | **5.59** | **1.51×** | 3.2% | |
| `combine_vec` + `residual_norm` | 12.10 | **7.05** *(5.35 + 1.71)* | **1.72×** | 4.0% | HBM3 1.64× 대역폭 스케일링 |
| GDN 보조 3종 (`conv` + `delta_inputs` + `gated_norm`) | 11.83 | **7.12** *(3.55 + 1.44 + 2.13)* | **1.66×** | 4.1% | |
| `prepare_attention_256` + `gate_attention_vec` | 2.63 | **1.61** *(0.95 + 0.66)* | **1.63×** | 0.9% | |

### 3.2 `decode_b80_l128` (`span = 14.44 ms`, A100 대비 `1.68×`)
- `expert_gemm` (`up` + `down`): `12.65 → 7.57 ms` (`4.96 + 2.61`, **1.67×**)
- `delta_scan<4, BF16>` (`float4`): `6.18 → 3.45 ms` (**1.79×**, 약 **2,690 GB/s** = HBM3 피크의 **80.3%**)
- cuBLAS Dense GEMM: `4.61 → 2.64 ms` (**1.75×**)

### 3.3 `decode_b1_l128` (`span = 4.06 ms`, **247 tok/s**)
- cuBLAS Dense GEMM: `1.92 ms`
- `expert_gemm`: `1.16 ms` (`0.78 + 0.39`)
- `delta_scan<4, BF16>`: `0.089 ms`

---

## 4. H100 특화 추가 최적화 여지

H100에서는 cuBLAS Dense GEMM이 Hopper WGMMA로 **3.07×** 빨라지면서, 아직 SM80 경로를 쓰는 3개 커널이 전체 8K 프리필의 **64.2%**를 차지합니다:
1. **`expert_gemm` (`72.74 ms`, 41.4%)**: SM90 WGMMA + TMA (`m64n256k16` / persistent kernel) 적용 시 이론상 `30~40 ms`대 진입 가능.
2. **`fla_chunk_h_128` (`21.04 ms`, 12.0%)**: 현재 `grid.x = 2` (총 64 blocks)라 H100의 132 SM 중 절반이 유휴 상태 → `dv`를 4분할(`grid.x = 4`, 총 128 blocks = 132 SM 풀가동!)하면 상태 크기/레지스터 절반 + SM 가동률 2배로 단축 가능.
3. **FlashAttention (`18.97 ms`, 10.8%)**: FA2 SM80 → FA3 SM90 교체 시 추가 단축 가능.
