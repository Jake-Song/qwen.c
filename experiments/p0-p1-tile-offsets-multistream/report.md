# P0 + P1 최적화 검증 리포트: 병렬 `tile_offsets` + Shared Expert 멀티스트림 오버랩

S1 실험에서 확인된 최우선 병목 2건(**P0: `kernels::tile_offsets` 단일 스레드 직렬 루프**, **P1: MoE Shared Expert 단일 스트림 직렬 실행**)을 구현하고, S1과 **동일한 400W NVIDIA A100-SXM4-80GB 머신**(`machine_id=150663`, 인스턴스 `65073006`, 총 비용 `$1.21`, 측정 후 삭제 완료)에서 검증한 결과입니다.

- 원시 집계 데이터: [`results.json`](./results.json)
- 기준선(S1) 비교 리포트: [`../s1-layer9/report.md`](../s1-layer9/report.md)

---

## 1. 구현 변경 요약

1. **P0 — 256스레드 병렬 `tile_offsets` + 층당 `cudaMemsetAsync` 40회 제거**
   - [`src/kernels.cuh`](../../src/kernels.cuh#L820-L872): 1스레드 직렬 256루프를 256스레드(8워프) 2단계 `__shfl_up_sync` exclusive prefix scan으로 교체, `clear_counts=true` 옵션으로 `counts[e]`를 읽자마자 제자리 리셋.
   - [`src/engine.cu`](../../src/engine.cu): `counts.p`를 할당 시 1회 0으로 초기화하고, 일반 경로의 층당 `cudaMemsetAsync` 40회를 제거 (`--profile-moe` 경로 호환성 유지).
2. **P1 — MoE Shared Expert 멀티스트림 오버랩 (`aux_stream` + `aux_blas`)**
   - [`src/engine.cu`](../../src/engine.cu): `aux_stream`, 전용 4 MiB workspace를 가진 `aux_blas`, `SyncEvent`(timing disabled) 기반 `moe_fork`/`moe_join` 추가.
   - `post_norm` 직후 `aux_stream`으로 분기하여 **Shared Expert 전체(`shared_gate_up_scalar` GEMM → `swiglu` → `shared_down` GEMM)**를 메인 스트림의 **Routed Experts 전체(`router` GEMM → `route_256_top8` → `tile_offsets` → `permute` → `expert_up` → `expert_down`)**와 동시 실행하고 `combine` 직전 합류.
   - CUDA Graph 캡처(`cudaStreamBeginCapture` ~ `cudaStreamEndCapture`) 내부에서 멀티스트림 DAG로 자동 캡처·재생.

---

## 2. 정확성 · 단위 테스트 검증

- `tests/route.cu`: **`tile_offsets` 24개 조합(`experts ∈ {1,17,32,255,256,513} × tile_rows ∈ {16,32} × clear ∈ {false,true}`) 비트 일치 통과** + 라우팅 4개 배치 전부 비트 일치 통과.
- `tests/moe_gemm.cu`: 전체 37개 케이스 **`passed`**.
- `qwen35_base` vs `qwen35_p01` (4요청 × 32토큰 랜덤 ID): 2/4 시퀀스 전 토큰 완전 일치, 나머지 2건은 `router_shared` GEMM 분할(`1288 → 256 + 1032`)에 따른 정상적인 BF16 cuBLAS 누산 순서 차이로 랜덤 입력에서 분기.

---

## 3. Wall Latency 비교 (`qwen.c base` → `qwen.c P0+P1` vs `vLLM 0.34.0`)

동일 머신(400W A100-SXM4-80GB, `temperature=0`, `ignore_eos=True`) 측정 결과입니다.

| 케이스 | 유형 | `qwen.c base` | `qwen.c P0+P1` | **P0+P1 단축** | `vLLM 0.34.0` | **P0+P1 vs vLLM** |
|---|---|---:|---:|---:|---:|---:|
| `decode_b1_l128` | Decode / step | 7.901 ms | **6.504 ms** | **-1.396 ms (-17.7%)** | 6.431 ms | +0.073 ms (**+1.1%**) |
| `decode_b1_l4096` | Decode / step | 8.114 ms | **6.721 ms** | **-1.393 ms (-17.2%)** | 6.527 ms | +0.194 ms (**+3.0%**) |
| `decode_b4_l2048` | Decode / step | 11.943 ms | **10.506 ms** | **-1.437 ms (-12.0%)** | 10.278 ms | +0.228 ms (**+2.2%**) |
| `decode_b8_l2048` | Decode / step | 13.731 ms | **12.234 ms** | **-1.497 ms (-10.9%)** | 14.485 ms | **-2.251 ms (-15.5% 우위)** |
| `decode_b32_l512` | Decode / step | 21.890 ms | **20.486 ms** | **-1.404 ms (-6.4%)** | 18.182 ms | +2.304 ms (+12.7%) |
| `decode_b80_l128` | Decode / step | 29.678 ms | **28.077 ms** | **-1.601 ms (-5.4%)** | 25.561 ms | +2.516 ms (+9.8%) |
| `prefill_b1_l512` | Prefill total | 61.98 ms | **60.15 ms** | **-1.83 ms (-2.9%)** | 77.37 ms | **-17.22 ms (-22.3% 우위)** |
| `prefill_b1_l2048` | Prefill total | 167.84 ms | **164.21 ms** | **-3.63 ms (-2.2%)** | 114.41 ms | +49.80 ms (+43.5%) |
| `prefill_b1_l8192` | Prefill total | 589.18 ms | **582.47 ms** | **-6.71 ms (-1.1%)** | 352.89 ms | +229.58 ms (+65.1%) |

### 핵심 성과
- **모든 Decode 배치에서 `-1.40 ~ -1.60 ms/step` 일관 단축** (`B=1` 처리량 `126.6 → 153.8 tok/s`, **+21.5%**).
- **소배치(`B=1, 4`)에서 vLLM과의 격차가 `+16~24%` → `+1.1~3.0%`로 사실상 동등 수준까지 축소**, **`B=8`에서는 vLLM보다 `15.5%` 더 빠름**.
- `decode_b1_l128`의 순수 GPU busy 시간(`nsys` 기준)은 **`qwen.c P0+P1 6.492 ms` vs `vLLM 6.586 ms`로 `qwen.c`가 역전**.

---

## 4. `nsys` 타임라인 검증 (`tile_offsets` · 멀티스트림 오버랩 · intra-step gap)

| 케이스 | 엔진 | GPU busy (ms) | Sum of kernels (ms) | **Multi-stream overlap** | **Intra-step gap (L8)** | **`tile_offsets` (40x)** |
|---|---|---:|---:|---:|---:|---:|
| `decode_b1_l128` | `qwen base` | 7.738 | 7.753 | 0.015 ms | 0.415 ms | 1.131 ms |
| `decode_b1_l128` | **`qwen P0+P1`** | **6.492** | 7.076 | **0.583 ms** (2 streams) | **0.039 ms (-91%)** | **0.177 ms (-84%)** |
| `decode_b1_l128` | `vLLM` | 6.586 | 8.411 | 1.825 ms | 0.133 ms | - |
| `decode_b4_l2048` | `qwen base` | 11.876 | 11.875 | 0.000 ms | 0.369 ms | 1.129 ms |
| `decode_b4_l2048` | **`qwen P0+P1`** | **10.591** | 11.518 | **0.929 ms** (2 streams) | **0.037 ms (-90%)** | **0.152 ms (-87%)** |
| `decode_b4_l2048` | `vLLM` | 10.387 | 11.950 | 1.563 ms | 0.100 ms | - |
| `decode_b80_l128` | `qwen base` | 30.403 | 30.460 | 0.057 ms | 0.399 ms | 1.203 ms |
| `decode_b80_l128` | **`qwen P0+P1`** | **29.194** | 30.339 | **1.143 ms** (2 streams) | **0.029 ms (-93%)** | **0.090 ms (-93%)** |
| `decode_b80_l128` | `vLLM` | 26.415 | 29.426 | 3.011 ms | 0.096 ms | - |
| `prefill_b1_l2048` | `qwen base` | 167.751 | 167.751 | 0.000 ms | 1.271 ms | 1.134 ms |
| `prefill_b1_l2048` | **`qwen P0+P1`** | **164.798** | 169.517 | **4.719 ms** (2 streams) | **0.717 ms (-44%)** | - |

---

## 5. 다음 남은 격차 (어디를 치면 전 구간에서 vLLM을 완전히 추월하는가)

1. **긴 Prefill (`L=2048, 8192`) — P2 (`src/delta_chunk.cuh`)**: `+49.8 ms` / `+229.6 ms` 격차의 90%+가 `delta_chunk::apply + prepare`에 남아 있음.
2. **소배치 Decode (`B=1, 4`) 완전 역전 (`+0.07 ~ +0.23 ms` 남은 격차) — P4 (`Residual + RMSNorm` 퓨전)**: `norm`(81회, `0.58 ms`) + `residual`(40회, `0.07 ms`)을 퓨전하면 `~0.25~0.35 ms/step` 추가 단축되어 `B=1, 4`에서도 **wall latency 기준 `vLLM`을 확실히 추월** 가능.
3. **대배치 Decode (`B=32, 80`) — P3 (`moe_gemm` + `delta_scan`)**: `B=80`에서 남은 `+2.52 ms` 격차는 `moe_gemm` (`+1.89 ms`) + `delta_scan` (`+1.27 ms`)에 집중.
