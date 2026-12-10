# P2 v2 검증 리포트: 순수 CUDA/PTX FLA `delta_chunk` 커널 (`dk=128, dv=128`)

Python/Triton 의존성 없이 **순수 C++/CUDA SM80 PTX**(`cp.async.cg` 16B + `float4` 로드 + XOR-swizzle `ldmatrix.x4` / `ldmatrix.x4.trans` + `mma.sync.m16n8k16` + 레지스터 상주 FP32 상태 `S`)로 vLLM FLA의 WY-split 3단계 파이프라인을 구현하고, S1·P0+P1과 동일한 **400W A100-SXM4-80GB 머신**(`machine_id=150663`, 인스턴스 `65079832`, 비용 `$1.14`, 삭제 확인 완료)에서 검증했습니다.

- 원시 집계 데이터: [`results.json`](./results.json)
- 변경 소스: [`src/delta_chunk.cuh`](../../src/delta_chunk.cuh), [`src/engine.cu`](../../src/engine.cu), [`tests/delta_chunk.cu`](../../tests/delta_chunk.cu)
- 이전 리포트: [S1](../s1-layer9/report.md) · [P0+P1](../p0-p1-tile-offsets-multistream/report.md) · [P2 v1 회고](../p2-delta-chunk-v1/report.md)

---

## 1. 구현 구조 및 `ptxas` 검증 (Zero Register Spills)

`dk == 128 && dv == 128`일 때 3개 PTX 커널로 분기하며, 그 외 `(dk, dv)`는 기존 일반화 커널을 유지합니다.

| 커널 | Grid / Block | 역할 | `ptxas` 레지스터 · 스필 |
|---|---|---|---|
| `fla_prepare_wu_128` | `(chunks, vh)` / 256 (8 warps) | `float4` `K` 1회 로드 → `K@K^T` → FP32 역행렬 → SMEM 제자리 `p*K` 스케일 → `W=T@(p*K)`, `U=T@V` (PTX MMA) | **64 regs, 0 spill** |
| `fla_chunk_h_128` | `(2, vh, runs)` / 256 (**64블록 = 1 wave**) | **FP32 상태 `S[64][128]` 100% 레지스터 상주(32 regs/thread)**, 청크당 **2 GEMM**(`U - W@S^T`, `S = d*S + (s*Δ)^T@K`) + `H_c` 저장 | **170 regs, 0 spill**, 41 KB SMEM |
| `fla_chunk_o_128` | `(chunks, vh)` / 256 (8 warps) | 전 청크 병렬 `R = lower(D*(Q@K^T))`, 레지스터 퓨전 `Y = p*(Q@H_c^T) + R@Δ` | **108 regs, 0 spill**, 41 KB SMEM |

---

## 2. 정확성 검증

- **`tests/delta_chunk.cu` 12/12 전부 통과**:
  - `dk=128, dv=128` (PTX FLA): `output rel_l2 = 0.00460 (max_abs 0.000275)`, `state rel_l2 = 0.00283 (max_abs 0.00253)`
  - `dk=32, dv=32` / `dk=256, dv=48` (일반화 경로): `state rel_l2 = 3.8e-7`
- **실제 `Qwen3.5-35B-A3B` 2,048토큰 로짓 비교 (P2 v2 vs `--recurrent-delta` FP32)**:
  - **`mean_kl = 0.0375`**, **`p99_kl = 0.288`**, **`argmax_match = 23/24` (95.8%)** — 일반 BF16 배치 구성 차이(`mean_kl = 0.0622, p99_kl = 1.25`)보다 ~2배 정밀.

---

## 3. Wall Latency 비교 (`base` → `P0+P1` → `P0+P1+P2 v2` vs `vLLM 0.34.0`)

| 케이스 | `qwen base` | `P0+P1` | **`P0+P1+P2 v2`** | **P2 v2 단축** | `vLLM 0.34.0` | **vs vLLM** |
|---|---:|---:|---:|---:|---:|---:|
| `decode_b1_l128` | 7.90 ms | 6.50 ms | **6.51 ms** | +0.01 ms | 6.43 ms | +0.08 ms (+1.2%) |
| `decode_b1_l4096` | 8.11 ms | 6.72 ms | **6.73 ms** | +0.01 ms | 6.53 ms | +0.20 ms (+3.1%) |
| `decode_b4_l2048` | 11.94 ms | 10.51 ms | **10.53 ms** | +0.03 ms | 10.28 ms | +0.25 ms (+2.5%) |
| `decode_b8_l2048` | 13.73 ms | 12.23 ms | **12.89 ms** | +0.66 ms | 14.49 ms | **-1.59 ms (-11.0% 우위)** |
| `decode_b32_l512` | 21.89 ms | 20.49 ms | **18.10 ms** | **-2.39 ms** | 18.18 ms | **-0.08 ms (-0.4% 우위)** |
| `decode_b80_l128` | 29.68 ms | 28.08 ms | **27.94 ms** | -0.14 ms | 25.56 ms | +2.38 ms (+9.3%) |
| `prefill_b1_l512` | 61.98 ms | 60.15 ms | **51.35 ms** | **-8.80 ms (-14.6%)** | 77.37 ms | **-26.01 ms (-33.6% 우위)** |
| `prefill_b1_l2048` | 167.84 ms | 164.21 ms | **126.52 ms** | **-37.69 ms (-23.0%)** | 114.41 ms | +12.11 ms (+10.6%) |
| `prefill_b1_l8192` | 589.18 ms | 582.47 ms | **435.76 ms** | **-146.71 ms (-25.2%)** | 352.89 ms | +82.87 ms (+23.5%) |

---

## 4. `nsys` 2K Prefill GDN 커널 1:1 비교 (`qwen.c P2 v2` vs `vLLM FLA`, 30층 합계)

| 단계 | `qwen.c` 기존 (`apply+prepare`) | **`qwen.c P2 v2` (PTX)** | `vLLM 0.34.0` (FLA) | 비고 |
|---|---:|---:|---:|---|
| `prepare` / `kkt + inv + wu` | 9.03 ms | **4.38 ms** | 5.68 ms | **`qwen.c`가 vLLM보다 23% 빠름** |
| `chunk_h` (상태 전이) | 42.86 ms *(전체 통합)* | **6.75 ms** | 3.89 ms | 기존 대비 6.35×, v1(`100.8 ms`) 대비 **15× 단축** |
| `chunk_o` (병렬 출력) | *(상동)* | **2.77 ms** | 2.97 ms | **`qwen.c`가 vLLM보다 7% 빠름** |
| **`delta_chunk` 합계** | **51.89 ms** | **13.90 ms (-3.73×)** | **12.54 ms** | **차이 단 `+1.36 ms`!** |
| `convolution` | 4.99 ms | 5.00 ms | 1.94 ms | **남은 GDN 주변 커널 격차 (+3.06 ms)** |
| `gated_norm` | 3.94 ms | 4.00 ms | 0.82 ms | **남은 GDN 주변 커널 격차 (+3.18 ms)** |
| `delta_inputs` | 2.73 ms | 2.74 ms | 1.25 ms | **남은 GDN 주변 커널 격차 (+1.49 ms)** |
| **GDN 전체 합계 (30층)** | **63.55 ms** | **25.64 ms (-2.48×)** | **16.73 ms** | 남은 `+8.9 ms` 중 **`7.7 ms`가 conv/gated_norm/delta_inputs** |

---

## 5. 남은 격차 분석 (전 구간 vLLM 추월을 위한 다음 타겟)

1. **`delta_chunk` 자체는 이미 vLLM FLA와 사실상 동등 (`13.90 ms` vs `12.54 ms`, 2/3 커널은 vLLM 추월)**.
2. **긴 프리필 남은 `+12.1 ms`(2K) / `+82.9 ms`(8K)의 실제 원인**:
   - **GDN 보조 커널 3종** (`convolution` 5.00 + `gated_norm` 4.00 + `delta_inputs` 2.74 = `11.74 ms` vs vLLM `4.01 ms`, **+7.7 ms @ 2K / +31 ms @ 8K**)
   - **MoE `permute + combine`** (`4.99 + 4.31 = 9.30 ms` vs vLLM `~3.5 ms`, **+5.8 ms @ 2K / +23 ms @ 8K**)
3. **소배치 Decode(`B=1, 4`) 남은 `+0.08 ~ +0.25 ms`**:
   - **P4 (`Residual + RMSNorm` 퓨전 및 `norm` 벡터화)**로 `-0.35~0.45 ms/step` 단축 시 `B=1, 4, 8, 32` 전 구간에서 `vLLM` 추월 가능.
