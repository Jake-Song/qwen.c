# S1 (Layer 9) 실험 결과: qwen.c vs vLLM 커널 6종 분해 (A100-SXM4-80GB)

Colab CLI에서 A100 할당을 5회 이상 시도했으나 연속 `503 Service Unavailable`이 반환되어, **Vast.ai NVIDIA A100-SXM4-80GB** 인스턴스(`65066221`, 400 W, CUDA 13.0, 드라이버 620.70.06, Nsight Systems 2025.3.2)에서 S1 실험(Layer 9 + Layer 8/4 타임라인 분해)을 수행했습니다. 측정 완료 후 인스턴스는 삭제 확인했습니다(총 비용 `$1.40`).

- 원시 집계 데이터: [`results.json`](./results.json)
- 관련 설계 문서: [레이어 세분화](../../docs/performance-layers.md) · [실험 설계](../../docs/experiment-design.md) · [벤치마크 설계](../../docs/benchmark-design.md)

---

## 1. 핵심 요약 (5가지 결정적 발견)

1. **`kernels::tile_offsets` 단일 스레드 루프가 매 스텝 `1.13~1.20 ms`를 태우고 있음 (최대 저비용 개선 포인트)**
   - [`src/kernels.cuh:820`](../../src/kernels.cuh#L820-L829)의 `tile_offsets`가 `<<<1, 1>>>` 단일 스레드로 256개 전문가를 직렬 순회하면서 **40층 합계 `1.13~1.20 ms/step`**(층당 28~30 µs)을 소모합니다.
   - `B=1` Decode 전체 격차(`+1.51 ms`)의 **75%**가 이 8줄짜리 메타데이터 커널 하나에서 발생합니다. 256스레드 워프/블록 스캔으로 바꾸면 **즉시 ~1.1 ms/step 단축**됩니다.
2. **Decode에서 `qwen.c`는 총 커널 연산량 자체는 `vLLM`과 대등하거나 더 적지만, `vLLM`의 멀티스트림 동시 실행(`1.56~3.01 ms/step` 오버랩)에서 밀림**
   - `B=1`에서 개별 커널 시간 총합은 `qwen.c 7.753 ms` vs `vLLM 8.411 ms`로 **`qwen.c`가 오히려 0.66 ms 더 적게 연산**합니다.
   - 그러나 `vLLM`은 CUDA Graph 내부에서 멀티스트림(예: Shared Expert · Aux 스트림) 동시 실행으로 **`1.825 ms`**(`B=4` `1.563 ms`, `B=80` `3.011 ms`)를 숨겨 실제 GPU busy 시간을 `6.586 ms`로 줄인 반면, `qwen.c`는 단일 스트림 직렬 실행(`0.00~0.06 ms` 오버랩)입니다.
3. **긴 Prefill(`L=2048, 8192`) 격차의 100%는 `delta_chunk::apply + prepare`(GDN 청크 커널)**
   - `L=2048`에서 `qwen.c` GDN 프리필(`63.55 ms`, 그중 `delta_chunk::apply 42.86 ms + prepare 9.03 ms`)이 `vLLM` FLA(`16.73 ms`)보다 **3.8배(`+46.8 ms`) 느려** 전체 프리필 격차(`+45.9 ms`)를 단독으로 설명합니다.
   - `L=8192`에서는 `qwen.c` GDN(`313.8 ms`)이 전체 프리필(`589.0 ms`)의 **53.3%**를 차지해 `vLLM`(`352.9 ms`) 대비 `+236.3 ms`(+67.0%)까지 벌어집니다.
4. **대배치(`B=80`) Decode에서는 `moe_gemm` + `delta_scan` + `tile_offsets` + 멀티스트림 4중 격차**
   - `B=80` GPU busy 격차(`+3.99 ms`: `30.40 ms` vs `26.42 ms`)는 `moe_gemm` vs `fused_moe_kernel` (`+1.89 ms`), `tile_offsets` (`+0.96 ms`), `delta_scan` vs FLA decode (`+1.27 ms`), 멀티스트림 오버랩 차이(`3.01 ms`)에서 발생합니다.
   - 반면 `qwen.c`는 **Dense GEMM**(`4.02 vs 5.43 ms`), **Norm/Elem**(`0.67 vs 1.41 ms`), **Full Attention**(`0.45 vs 0.56 ms`)에서 모두 `vLLM`보다 빠릅니다.
5. **Layer 8(intra-step gap) `+0.27~0.30 ms` + Layer 4(inter-step gap) `+0.08~0.10 ms`**
   - `qwen.c`는 단일 스트림 직렬 그래프 노드 간 간격(`0.37~0.42 ms`)과 동기 스텝 루프 버블(`0.08~0.10 ms`)이 `vLLM`(`0.10~0.13 ms`, `0.006 ms`)보다 큽니다.

---

## 2. 전체 9개 케이스 Wall Latency 비교 (`temperature=0`, `ignore_eos=True`)

| 케이스 | 유형 | `qwen.c` (ms) | `vLLM` (ms) | 차이 (ms) | 상대 차이 | 비고 |
|---|---|---:|---:|---:|---:|---|
| `decode_b1_l128` | Decode / step | 7.901 | 6.431 | +1.469 | +22.8% | Pi 단일 순차 격차(`+1.53 ms`) 재현 |
| `decode_b1_l4096` | Decode / step | 8.114 | 6.527 | +1.587 | +24.3% | 문맥 길이 증가 영향 작음 |
| `decode_b4_l2048` | Decode / step | 11.943 | 10.278 | +1.665 | +16.2% | Pi `sessions4` 활성 배치 구간 |
| `decode_b8_l2048` | Decode / step | **13.731** | 14.485 | **-0.754** | **-5.2%** | `qwen.c` 우위 |
| `decode_b32_l512` | Decode / step | 21.890 | 18.182 | +3.709 | +20.4% | 중배치 MoE/GDN 격차 확대 |
| `decode_b80_l128` | Decode / step | 29.678 | 25.561 | +4.117 | +16.1% | 대배치 MoE/GDN/오버랩 격차 |
| `prefill_b1_l512` | Prefill total | **61.98** | 77.37 | **-15.39** | **-19.9%** | 짧은 프리필에서 `qwen.c` 우위 |
| `prefill_b1_l2048` | Prefill total | 167.84 | 114.41 | +53.43 | +46.7% | `delta_chunk` 병목 본격화 |
| `prefill_b1_l8192` | Prefill total | 589.18 | 352.89 | +236.29 | +67.0% | `delta_chunk` 선형 확대 |

---

## 3. `nsys` 6개 연산자군 + Multi-stream / Gap 정밀 분해 (`--cuda-graph-trace=node`)

> **주의**: `Sum of kernels`는 모든 CUDA 커널 실행 시간의 단순 합, `GPU busy`는 타임라인 상 실제 GPU가 바쁜 구간 합집합(interval union)입니다. `Overlap = Sum of kernels − GPU busy`가 **멀티스트림 동시 실행으로 숨긴 시간**입니다.

### 3.1 `decode_b1_l128` (단일 요청 Decode, 정상상태 43~54스텝 중앙값)

| 구분 / 연산자군 | `qwen.c` (ms) | `vLLM` (ms) | 차이 (ms) | 비율 |
|---|---:|---:|---:|---:|
| **Wall step (nsys)** | **8.234** | **6.724** | **+1.510** | 1.22× |
| ├─ GPU busy (union) | 7.738 | 6.586 | +1.152 | 1.17× |
| ├─ Intra-step gap (Layer 8) | 0.415 | 0.133 | +0.283 | 3.14× |
| └─ Inter-step gap (Layer 4) | 0.083 | 0.006 | +0.077 | 14.5× |
| *Sum of kernels (overlap 전)* | *7.753* | *8.411* | *-0.658* | *0.92×* |
| *Multi-stream overlap* | *0.015* | ***1.825*** | *-1.810* | - |
| **9a. Full Attention (10층)** | **0.177** | 0.413 | **-0.236** | 0.43× |
| **9b. Gated DeltaNet (30층)** | 0.465 | 0.414 | +0.051 | 1.12× |
| **9c. MoE (라우팅+패킹+GEMM)** | 3.383 | 2.918 | +0.465 | 1.16× |
| &nbsp;&nbsp;↳ *`expert_gemm` vs `fused_moe`* | *1.715* | *1.813* | *-0.098* | *0.95×* |
| &nbsp;&nbsp;↳ *`tile_offsets` (40x)* | ***1.131*** | *~0.05* | ***+1.08*** | - |
| **9d. Dense Linear / LM Head** | **3.069** | 3.903 | **-0.835** | 0.79× |
| **9e. Norm · Act · Residual** | **0.655** | 0.717 | **-0.062** | 0.91× |
| **9f. Sampling** | **0.005** | 0.029 | **-0.023** | 0.19× |

### 3.2 `decode_b4_l2048` (동시 4요청 Decode, 문맥 2048)

| 구분 / 연산자군 | `qwen.c` (ms) | `vLLM` (ms) | 차이 (ms) | 비율 |
|---|---:|---:|---:|---:|
| **Wall step (nsys)** | **12.347** | **10.494** | **+1.853** | 1.18× |
| ├─ GPU busy (union) | 11.876 | 10.387 | +1.489 | 1.14× |
| ├─ Intra-step gap (Layer 8) | 0.369 | 0.100 | +0.268 | 3.67× |
| └─ Inter-step gap (Layer 4) | 0.081 | 0.006 | +0.075 | 13.6× |
| *Sum of kernels (overlap 전)* | *11.875* | *11.950* | *-0.075* | *0.99×* |
| *Multi-stream overlap* | *0.000* | ***1.563*** | *-1.563* | - |
| **9a. Full Attention** | **0.351** | 0.403 | **-0.052** | 0.87× |
| **9b. Gated DeltaNet** | 0.679 | 0.559 | +0.120 | 1.21× |
| **9c. MoE** (중 `tile_offsets` **1.129 ms**) | 6.918 | 5.930 | +0.988 | 1.17× |
| **9d. Dense Linear / LM Head** | **3.284** | 4.448 | **-1.163** | 0.74× |
| **9e. Norm · Act · Residual** | 0.636 | 0.563 | +0.073 | 1.13× |
| **9f. Sampling** | **0.007** | 0.029 | **-0.022** | 0.25× |

### 3.3 `decode_b80_l128` (대배치 80요청 Decode)

| 구분 / 연산자군 | `qwen.c` (ms) | `vLLM` (ms) | 차이 (ms) | 비율 |
|---|---:|---:|---:|---:|
| **Wall step (nsys)** | **31.047** | **26.512** | **+4.535** | 1.17× |
| ├─ GPU busy (union) | 30.403 | 26.415 | +3.988 | 1.15× |
| ├─ Intra-step gap (Layer 8) | 0.399 | 0.096 | +0.303 | 4.14× |
| └─ Inter-step gap (Layer 4) | 0.101 | 0.006 | +0.095 | 17.1× |
| *Sum of kernels (overlap 전)* | *30.460* | *29.426* | *+1.034* | *1.04×* |
| *Multi-stream overlap* | *0.057* | ***3.011*** | *-2.954* | - |
| **9a. Full Attention** | **0.453** | 0.564 | **-0.111** | 0.80× |
| **9b. Gated DeltaNet** (`delta_scan` 6.71 vs FLA 6.00) | 7.672 | 6.399 | +1.272 | 1.20× |
| **9c. MoE** (`expert_gemm` 15.62 vs `fused_moe` 13.74; `tile_offsets` **1.203 ms**) | 17.603 | 15.543 | +2.060 | 1.13× |
| **9d. Dense Linear / LM Head** | **4.015** | 5.427 | **-1.412** | 0.74× |
| **9e. Norm · Act · Residual** | **0.668** | 1.406 | **-0.737** | 0.48× |
| **9f. Sampling** | **0.050** | 0.067 | **-0.017** | 0.74× |

> `qwen.c --profile-moe` (`decode_b80_l128` step #1): 평균 활성 전문가 `83.5개/층`, 16행 타일 `102.8개/층`, A100 HBM 이론 하한(라우팅 전문가) `10.86 ms` 대비 `qwen.c` 라우팅 GEMM `14.64 ms`(HBM 효율 **74.2%**) + `stage[0]`(tile_offsets+permute) `1.59 ms`.

### 3.4 `prefill_b1_l2048` (2,048토큰 Prefill 1스텝)

| 구분 / 연산자군 | `qwen.c` (ms) | `vLLM` (ms) | 차이 (ms) | 비율 |
|---|---:|---:|---:|---:|
| **Span (nsys 1 step)** | **169.022** | **123.143** | **+45.879** | 1.37× |
| ├─ GPU busy | 167.751 | 119.830 | +47.921 | 1.40× |
| └─ Intra-step gap | **1.271** | 3.312 | **-2.042** | 0.38× |
| **9a. Full Attention** | **4.636** | 4.750 | **-0.114** | 0.98× |
| **9b. Gated DeltaNet (30층)** | **63.552** | **16.734** | **+46.818** | **3.80×** |
| &nbsp;&nbsp;↳ `qwen.c`: `delta_chunk::apply` **42.86** + `prepare` **9.03** + `conv` 4.99 + `gated_norm` 3.94 + `delta_inputs` 2.73 | | | | |
| &nbsp;&nbsp;↳ `vLLM`: `chunk_h` 3.89 + `inv_64x64` 3.05 + `chunk_o` 2.97 + `conv` 1.94 + `recompute_wu` 1.63 + `post_conv` 1.25 + `kkt` 1.01 + `silu` 0.82 | | | | |
| **9c. MoE** (`expert_gemm` 57.93 + `combine/permute/tile_offsets` 9.62 vs `fused_moe` 54.71 + `sum/act/topk` 5.82) | 68.355 | 60.528 | +7.827 | 1.13× |
| **9d. Dense Linear / LM Head** | **28.631** | 34.872 | **-6.241** | 0.82× |
| **9e. Norm · Act · Residual** | **2.572** | 2.919 | **-0.347** | 0.88× |
| **9f. Sampling** | **0.007** | 0.021 | **-0.014** | 0.33× |

---

## 4. `qwen.c`가 `vLLM`을 추월하기 위한 우선 최적화 로드맵 (S1 기반)

| 순위 | 대상 커널 / 구조 | 예상 단축 효과 | 난이도 | 근거 |
|---|---|---|---|---|
| **P0** | [`src/kernels.cuh`](../../src/kernels.cuh#L820-L829) `tile_offsets` 병렬화 (또는 `route_256_top8`에 퓨전) | **전 배치 Decode `-1.05 ~ -1.13 ms/step`**<br>(`B=1` 7.90 → ~6.8 ms, `B=4` 11.94 → ~10.8 ms) | 매우 낮음 | 1스레드 직렬 256루프 제거 |
| **P1** | **MoE Shared Expert / Aux 멀티스트림 오버랩** (CUDA Graph 내 2번째 스트림 분기·합류) | **Decode `-0.8 ~ -2.0 ms/step`**<br>(`B=1, 4`에서 **`vLLM` 추월** 가능) | 중 | `vLLM`이 `1.56~3.01 ms/step`을 숨기는 핵심 메커니즘 |
| **P2** | [`src/delta_chunk.cuh`](../../src/delta_chunk.cuh) **GDN 64토큰 청크 프리필 커널** 최적화 (FLA WY-representation / `chunk_h` + `chunk_o` 분리 및 Tensor Core 재설계) | **2K Prefill `-40~45 ms`**, **8K Prefill `-180~200 ms`**<br>(TTFT 35~40% 단축) | 높음 | `delta_chunk::apply + prepare`가 FLA 대비 4.1× 느림 |
| **P3** | 대배치(`B=32~80`) [`src/moe_gemm.cuh`](../../src/moe_gemm.cuh) & `delta_scan` 튜닝 (`tile_rows=32` 임계 조정, HBM 벡터화) | **대배치 Decode `-2.5 ~ -3.0 ms/step`** | 중~높음 | `B=80`에서 MoE `+1.89 ms`, GDN `+1.27 ms` |
| **P4** | **Residual + RMSNorm 퓨전** 및 **비동기 스텝 발행(Layer 4)** | **소배치 Decode `-0.25 ~ -0.35 ms/step`** | 중 | `norm` 81회 + `residual` 40회 퓨전 및 `inter_gap` `0.08 ms` 제거 |
