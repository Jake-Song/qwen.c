# qwen.c vs vLLM 성능 분석을 위한 레이어 세분화

`qwen.c`로 `vLLM`보다 높은 성능(출력 처리량 `tok/s`, `TTFT`, `TPOT/ITL`, 꼬리 지연 `p95/p99`)을 내기 위해, 기존 3분류(**HTTP 프런트엔드 / 서빙 프레임워크 / 모델**)를 실제 `Qwen3.5-35B-A3B`(Full Attention 10층 + Gated DeltaNet 30층 + MoE 256E Top-8 + MTP) 서빙 경로에 맞춰 **9개 세부 레이어(+ 모델 연산 6개 하위군)**로 세분화한 문서입니다.

- 관련 문서: [실험 설계](./experiment-design.md) · [벤치마크 설계](./benchmark-design.md) · [A100 물리적 하한](./roofline-a100.md) · [H100 물리적 하한](./roofline-h100.md)

---

## 1. 전체 구조 매핑 (3분류 → 9개 레이어)

```text
[기존 3분류]                [세분화 9개 레이어]
─────────────────────────────────────────────────────────────────────────
HTTP 프런트엔드       ──▶   Layer 1. HTTP / ASGI / SSE 스트리밍
                            Layer 2. 토크나이징 · 채팅 템플릿 · 디토크나이징
                            Layer 3. API ↔ 워커 IPC 및 직렬화 프로토콜
─────────────────────────────────────────────────────────────────────────
서빙 프레임워크       ──▶   Layer 4. 엔진 오케스트레이션 · CPU-GPU 파이프라이닝
                            Layer 5. 스케줄링 · 배칭 · 선점 정책
                            Layer 6. 하이브리드 메모리 풀 & Prefix 캐시
                            Layer 7. Speculative Decoding (MTP)
─────────────────────────────────────────────────────────────────────────
모델 (추론 엔진/커널) ──▶   Layer 8. CUDA 런타임 · 커널 런치 · CUDA Graph
                            Layer 9. 모델 연산 · CUDA 커널 (연산자 6개 군)
                                     ├─ 9a. Full Attention (10층)
                                     ├─ 9b. Gated DeltaNet (30층)
                                     ├─ 9c. MoE (256E Top-8 + Shared Expert)
                                     ├─ 9d. Dense Linear / LM Head
                                     ├─ 9e. Norm · Activation · Residual
                                     └─ 9f. Sampling & Logits D2H
```

---

## 2. 레이어별 상세 분석 포인트

### Layer 1. HTTP / ASGI / SSE 스트리밍
- **관련 코드**: [`serving/app.py`](../serving/app.py), [`tools/pi_coding/qwen_server.py`](../tools/pi_coding/qwen_server.py)
- **비교 포인트 (`qwen.c` vs `vLLM`)**:
  - Uvicorn / FastAPI 이벤트 루프 지연(`qwen_api_event_loop_lag_seconds`), Pydantic 요청 스키마 검증 비용
  - **SSE 스트림 청크 배칭**: `qwen.c`는 토큰 1개마다 `sse()` 직렬화 및 `yield`를 수행(MTP $K=3$으로 4토큰이 동시에 나와도 개별 이벤트로 분할 전송)하는 반면, `vLLM`은 복수 토큰을 한 SSE 이벤트로 묶어 전송 가능
  - 연결 끊김 감시 태스크(`watch_disconnect`) 오버헤드
- **주요 영향 지표**: 고동시성 시 API 프로세스 CPU 포화, ITL 지터, 클라이언트 관측 TTFT 오버헤드

### Layer 2. 토크나이징 · 채팅 템플릿 · 디토크나이징
- **관련 코드**: [`serving/app.py`](../serving/app.py), [`tools/pi_coding/qwen_server.py`](../tools/pi_coding/qwen_server.py)
- **비교 포인트**:
  - 요청당 `asyncio.to_thread(tokenizer.apply_chat_template, ...)` 실행 시 Python 스레드풀 경합 및 GIL 영향
  - 긴 대화 이력 + 툴 정의(`tools`)의 Jinja2 템플릿 렌더링 비용
  - 스트리밍 중 매 토큰 `DecodeStream.step()` 및 (`qwen_server.py`의 경우) `Qwen3EngineToolParser.extract_tool_calls_streaming()` 호출 비용
- **주요 영향 지표**: 긴 프롬프트 **TTFT**, 고동시성 시 API CPU 사용률(`process_cpu_seconds_total`)

### Layer 3. API ↔ 워커 IPC 및 직렬화 프로토콜
- **관련 코드**: [`serving/worker.py`](../serving/worker.py), [`src/serving.cpp`](../src/serving.cpp)
- **비교 포인트**:
  - `qwen.c`: Python API ↔ C++ `qwen35 --serve` 간 **stdin/stdout 파이프 + JSONL**(`nlohmann::json` 파싱, 출력 스레드에서 묶음 단위 `write()`)
  - `vLLM`: ZMQ + 바이너리 직렬화(msgpack 등) 기반 IPC
  - 입력 스레드가 JSONL 파싱과 `input_ids` 검증을 마친 뒤 [SPSC 큐](../src/spsc_queue.hpp)로 명령을 전달합니다. 전송부터 접수까지의 지연은 `submit` 전송 시각과 `accepted` 수신 시각으로 측정합니다.
  - `qwen_worker_host_seconds{phase="input"}`은 메인 스레드가 명령을 꺼내 적용하는 시간만 집계합니다. `phase="output"`은 메인 스레드에서 스텝 결과를 처리하고 출력 큐로 넘기는 시간입니다. 출력 큐가 가득 차서 기다리는 시간은 포함하고, 출력 스레드의 직렬화·전송 시간은 제외합니다.
- **주요 영향 지표**: 긴 프롬프트 **TTFT**, 고처리량 시 스텝 간 호스트 지연

### Layer 4. 엔진 오케스트레이션 · CPU-GPU 파이프라이닝
- **관련 코드**: [`src/serving.cpp`](../src/serving.cpp), [`src/engine.cu`](../src/engine.cu)
- **비교 포인트**:
  - `--serve`는 본 모델 실행 중 다음 배치를 준비하고 결과를 받은 뒤 위치와 GDN 저널을 확정합니다. [토큰 전달 커널](../src/token_pipeline.cuh)이 슬롯별로 디코드 입력과 MTP 초안 ID를 유지합니다.
  - 동일한 요청을 `--sync-steps` 유무에 따라 비교합니다. `stats.pipeline.plans_used / stats.pipeline.plans_built`는 준비한 배치의 재사용률입니다. 준비한 배치가 없으면 비율을 계산하지 않습니다. 실제 GPU 유휴 시간은 CUDA 타임라인에서 확인합니다.
  - 스텝 완료 후 검증 결과 D2H 복사 → 스케줄러 상태 갱신 → 출력 큐 전달 → 다음 스텝 발행까지 발생하는 **GPU 유휴 버블(inter-step gap)**
- **주요 영향 지표**: 소배치 **TPOT/ITL** (스텝 자체가 짧은 구간에서 호스트 버블 비중이 치명적), GPU utilization

### Layer 5. 스케줄링 · 배칭 · 선점 정책
- **관련 코드**: [`src/scheduler.cpp`](../src/scheduler.cpp), [`src/scheduler.hpp`](../src/scheduler.hpp)
- **비교 포인트**:
  - Continuous batching 및 Chunked prefill 예산 배분(`--max-batch-tokens`, `--prefill-batch-min` 최대 2스텝 지연 정책)
  - Decode-first vs Mixed batch 구성 비율 (디코드 진행 중 프리필 청크가 끼어들 때 발생하는 ITL 스파이크)
  - 대기열 입장 제어(`--max-waiting`, HTTP 429 vs SSE 503) 및 메모리 부족 시 선점(preemption)·재계산 전략(`preemptions`, `recomputed_tokens`)
- **주요 영향 지표**: **TTFT vs TPOT 트레이드오프**, 버스트 처리량, p95/p99 tail latency

### Layer 6. 하이브리드 메모리 풀 & Prefix 캐시
- **관련 코드**: [`src/scheduler.cpp`](../src/scheduler.cpp), [`src/engine.hpp`](../src/engine.hpp)
- **비교 포인트**:
  - **실효 풀 용량 → 최대 동시 배치 크기(`max_seqs`)**: 시작 프로파일 여유 메모리 산정, 1,088토큰 정렬 패딩(80 KiB/블록), 지연 할당(lazy KV) 효율
  - **Prefix 캐시 적중률 및 퇴출 정책**: 공용 GPU 풀에서 Full Attention(10층) 블록과 GDN(3그룹 × 10층) 경계 체크포인트의 보존·퇴출 우선순위, 풀 크기(`--kv-blocks`)
  - **GDN 체크포인트 저장/복원 복사 비용**: `transfer_gdn_layer`의 GPU 메모리 대역폭 소비
- **주요 영향 지표**: 프리필 스킵 비율(`cached_tokens / prompt_tokens`) → **TTFT** 및 멀티턴 **전체 처리량**

### Layer 7. Speculative Decoding (MTP)
- **관련 코드**: [`src/mtp.cuh`](../src/mtp.cuh), [`src/scheduler.cpp`](../src/scheduler.cpp)
- **비교 포인트**:
  - Draft 헤드 실행 비용(행당 순차 $K$회 실행 오버헤드) vs 검증(verification) 배치 실행 비용
  - Depth별 채택률(`proposed_by_depth`, `eligible_by_depth`, `accepted_by_depth`) 및 샘플링 일치성
  - 채택/거절에 따른 GDN FP32 저널 커밋 및 KV 롤백 오버헤드
- **주요 영향 지표**: **TPOT**, 출력 처리량(`tok/s`)

### Layer 8. CUDA 런타임 · 커널 런치 · CUDA Graph
- **관련 코드**: [`src/engine.cu`](../src/engine.cu)
- **비교 포인트**:
  - **CUDA Graph 커버리지**: 순수 Decode·MTP 검증·MTP 초안 외에 **Mixed / Prefill 스텝**의 커버 여부(`--mixed-graph-buckets`), 키 캐시 미스로 인한 `direct` 실행 비율
  - 그래프 캡처 정지 시간(`capture_seconds`) 및 `--cuda-graphs` 한도 초과로 인한 LRU 퇴출(`evictions`)
  - 호스트 커널 투입 시간(`enqueue_ms`), H2D 메타데이터(page table, batch descriptors) 복사, 불필요한 `cudaStreamSynchronize` 유무
- **주요 영향 지표**: 소배치 **TPOT**, 가변 배치 구간의 지연 지터

### Layer 9. 모델 연산 · CUDA 커널 (연산자 6개 군)

| 하위 연산자군 | `qwen.c` 구현 위치 | `vLLM` 대응 구현 | 핵심 비교 포인트 | 주 영향 지표 |
|---|---|---|---|---|
| **9a. Full Attention (10층)** | [`src/flash_attention.cu`](../src/flash_attention.cu), [`src/kernels.cuh`](../src/kernels.cuh) | FlashAttention / FlashInfer | split-KV 분할 전략, page table 변환, Q/K norm + partial RoPE + KV write + output gate 퓨전 효율 | 긴 문맥 TTFT · TPOT |
| **9b. Gated DeltaNet (30층)** | [`src/delta_chunk.cuh`](../src/delta_chunk.cuh), [`src/kernels.cuh`](../src/kernels.cuh) | FLA (Flash Linear Attention) Triton/CUDA | 64토큰 청크 Tensor Core 프리필 커널 & 디코드/꼬리 순환 커널의 HBM 대역폭·레지스터 효율 (전체 40층 중 **75%**) | TTFT · TPOT 모두 핵심 |
| **9c. MoE (256E Top-8 + Shared)** | [`src/moe_gemm.cuh`](../src/moe_gemm.cuh), [`src/kernels.cuh`](../src/kernels.cuh) | Triton / CUTLASS Fused MoE | 라우팅·타일 오프셋 패킹, BF16 `mma.sync` 16/32행 타일 및 소배치 HBM 가중치 로딩 효율, SwiGLU 에필로그 퓨전 | **Decode TPOT 최핵심** (가중치 로딩 bound) |
| **9d. Dense Linear / LM Head** | [`src/engine.cu`](../src/engine.cu) | cuBLAS / torch.compile | `cublasGemmEx` 소배치 split-K 휴리스틱, 결합 가중치 레이아웃, workspace 활용 | Prefill · Decode 공통 |
| **9e. Norm · Act · Residual** | [`src/kernels.cuh`](../src/kernels.cuh) | Fused RMSNorm / torch.compile | RMSNorm·Residual·Gate 퓨전 정도 (중간 텐서 HBM 왕복 횟수 및 커널 런치 횟수) | 소배치 TPOT |
| **9f. Sampling & Logits** | [`src/kernels.cuh`](../src/kernels.cuh) | FlashInfer / PyTorch sampler | Argmax / Gumbel / Top-k 커널 속도 및 GPU→CPU D2H 전송 오버헤드 | 스텝 말미 지연 |

---

## 3. 기존 벤치마크에서 이미 관측된 레이어별 단서

[`benchmarks/vast-a100-pi-coding-lazy-kv.md`](../benchmarks/vast-a100-pi-coding-lazy-kv.md) 결과를 위 9개 레이어에 매핑하면 핵심 병목 후보가 크게 2개 축으로 압축됩니다.

1. **하위 레이어 (Layer 9 + Layer 8 + Layer 4) 격차**
   - **단일 순차, MTP $K=0$**에서 두 엔진의 캐시 재사용률이 `16.1%`로 동일한데도 ITL p50이 `qwen.c 8.29 ms` vs `vLLM 6.76 ms` (**+1.53 ms/step, 약 18.5% 느림**).
   - 스케줄링·캐시·동시성 변수가 거의 없는 구간이므로, 이 `1.53 ms`는 **MoE/GDN 커널 효율(Layer 9) + CUDA Graph/런치 간격(Layer 8) + 스텝 간 호스트 버블(Layer 4)**의 합으로 귀속됩니다.
2. **메모리 풀 & Prefix 캐시 (Layer 6) 격차**
   - **동시 4세션**: 캐시 재사용률 `qwen.c 67.2%` vs `vLLM 79.5%` ($K=0$), `72.7%` vs `79.5%` ($K=3$).
   - **96요청 버스트**: 캐시 재사용률 `qwen.c 36.8%` vs `vLLM 53.6%` ($K=0$), `34.3%` vs `48.9%` ($K=3$).
   - 동일한 1,088토큰 블록 경계에서도 `qwen.c`에서 체크포인트 축출(182~241회)이 잦아 프리필 연산량 자체가 더 많이 발생하고 있습니다.
3. **프런트엔드 SSE 배칭 (Layer 1) 비대칭**
   - MTP $K=3$에서 `vLLM`은 ITL p50이 `0.00 ms`(한 SSE 이벤트에 복수 토큰 묶음)인 반면 `qwen.c`는 `0.18 ms`(토큰별 개별 파싱·전송)로 나타납니다.
