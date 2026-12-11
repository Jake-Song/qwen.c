# 레이어별 1:1 정량 비교 실험 설계

[레이어 세분화](./performance-layers.md)에서 정의한 9개 레이어를 **바닥(Layer 9) → 상단(Layer 1)** 순서로 하나씩 쌓아 올리며, `qwen.c`와 `vLLM`의 성능 차이를 밀리초(ms)와 % 단위로 귀속(attribution)하기 위한 실험 프로토콜입니다.

- 관련 문서: [레이어 세분화](./performance-layers.md) · [벤치마크 설계](./benchmark-design.md) · [S5·S4·S6~S9 상세 설계](./experiment-design-s4-s9.md)

---

## 1. 공통 통제 조건 (Control Variables)

모든 실험 단계(S1~S9)에서 아래 조건을 동일하게 고정해야 레이어 간 교란을 막을 수 있습니다.

- **하드웨어 & 환경**: 동일 GPU(예: A100-SXM4-80GB 1장), 고정 전력 한도, 동일 드라이버/CUDA, 워밍업 완료 후 본 측정
- **모델**: 동일 체크포인트 리비전(`Qwen/Qwen3.5-35B-A3B` BF16, `59d61f3ce65a6d9863b86d2e96597125219dc754`), TP=1
- **디코딩 통제 (S1~S4, S6~S9 격리 실험)**: `temperature=0`, `ignore_eos=True`, 고정 `input_ids`, 고정 출력 길이 사용
  - EOS를 허용하면 BF16 배치 구성 차이로 생성 길이가 달라져 출력 처리량(`tok/s`)과 프리필 비중이 왜곡됨
- **엔진 한도 일치**: `max_context`, `max_seqs`, `max_batch_tokens`, `memory_fraction`, `prefix_cache` on/off, `mtp_k` 동일 설정

---

## 2. 단계별 1:1 비교 실험 매트릭스 (S1 → S9)

| 단계 (대상 레이어) | 격리 목적 & 워크로드 | `qwen.c` 측정 방법 · 지표 | `vLLM` 대응 측정 방법 · 지표 | 격차 판정 기준 |
|---|---|---|---|---|
| **S1. Layer 9**<br>CUDA 커널<br>(연산자 6개 군) | 순수 GPU 커널 연산 시간 비교<br>• **Decode**: 고정 $B \in \{1, 4, 8, 32, 80\}$, 문맥 $L \in \{128, 2048, 16384\}$, 128스텝<br>• **Prefill**: $B=1$, $L \in \{512, 2048, 8192\}$, 1토큰 생성 | • `./qwen35 --profile-phases` (`embed`, `attention`, `delta`, `moe_full`, `moe_delta`, `head`)<br>• `--profile-moe` + [`tools/moe_bound.py`](../tools/moe_bound.py) (HBM 이론 하한 대비 효율)<br>• `nsys profile --trace=cuda --cuda-graph-trace=node` | • `vllm bench latency` (오프라인 엔진) + `nsys profile --trace=cuda --cuda-graph-trace=node`<br>• 커널명 정규식으로 6개 군 집계 (Full Attn / GDN / MoE / Dense / Norm·Act / Sampling) | `nsys` GPU 커널 총합 $\Delta_{\text{gpu}}$를 6개 군으로 분해.<br>각 연산자군의 `실측 / 이론하한`(A100 HBM 1,935 GB/s, BF16 Tensor 312 TFLOP/s) 격차가 큰 커널이 직접 병목 |
| **S2. Layer 8**<br>CUDA Graph ·<br>커널 런치 | 호스트 커널 런치 및 그래프 커버리지 비교<br>• S1의 Decode($B=1,4,8$) + **Mixed 스텝**(디코드 4 + 프리필 청크 2048) | • `--cuda-graphs 0` vs `64` vs `--mixed-graph-buckets 32`<br>• `cuda_graphs` / `mixed_cuda_graphs`의 `replays`, `direct`, `captures`, `capture_seconds`, `evictions`<br>• `--profile-phases`의 `enqueue_ms` vs GPU 시간 | • `--enforce-eager` vs 기본 CUDA Graph (full / piecewise)<br>• `nsys`에서 `cudaGraphLaunch` vs `cudaLaunchKernel` 비율, 스텝 내 커널 간 빈 공간(intra-step gap) 합계 | 그래프 ON 상태에서 **intra-step GPU gap**과 `direct` 실행 비율 비교.<br>Mixed 스텝에서 `qwen.c`가 eager로 실행되는 비중 확인 |
| **S3. Layer 4**<br>CPU-GPU<br>파이프라이닝 | 스텝 간 **GPU 유휴 버블** 비교<br>• S1의 $B=1, 4, 8$ 연속 256스텝 (CLI 오프라인 vs `--serve` 워커) | • `nsys` 타임라인에서 스텝 $N$ 마지막 커널 종료 ~ 스텝 $N+1$ 첫 커널 시작 간격(inter-step gap)<br>• `qwen_worker_host_seconds` (`schedule`, `output`, `input`) ÷ 총 스텝 수 | • 동일 워크로드 `nsys` 타임라인에서 inter-step GPU gap 측정<br>• vLLM V1 Async Scheduling ON/OFF 비교 | $\text{wall\_step\_ms} - \text{gpu\_busy\_ms}$ 비교.<br>소배치에서 스텝당 호스트 버블이 `0.3~1.0 ms` 이상이면 비동기 스텝 오버랩 부재가 핵심 병목 |
| **S4. Layer 7**<br>Speculative<br>(MTP) | Draft 비용 · 채택률 · 저널 비용 비교<br>• 고정 프롬프트 16건, $K=0$ vs $K=3$ ($B=1, 4$) | • 통계 `mtp`: `proposed_by_depth`, `eligible_by_depth`, `accepted_by_depth`, `verification_rounds`<br>• 스텝 유형별 `engine_seconds` (draft vs verify) | • 동일 입력 `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`<br>• `vllm:spec_decode_num_draft_tokens_total`, `vllm:spec_decode_num_accepted_tokens_total` | 1) 평균 채택 길이 $\bar{\alpha}$ 일치 여부 확인<br>2) $\text{라운드 시간} / (1 + \bar{\alpha})$ vs $K=0$ 스텝 시간 비교<br>→ $\bar{\alpha}$가 같은데 느리면 draft 커널 또는 GDN 저널 비용 문제 |
| **S5. Layer 6**<br>메모리 풀 &<br>Prefix 캐시 | 실효 동시성 & 캐시 적중률 비교<br>• **풀 용량**: 최대 문맥으로 슬롯 포화·선점 시점 측정<br>• **캐시**: Pi 4세션·버스트 + 고정 Prefix 트리 재생 | • 시작 로그 `Eager startup profile` (총 풀 블록 수, `free_pages`)<br>• `qwen_worker_prefix_cache_{hits,cached_tokens,evictions}`, `preemptions`, `recomputed_tokens`<br>• 그룹별 상한 16(이전 커밋) 대 상한 제거, `--kv-blocks`로 블록 수 고정 | • 시작 로그 KV 캐시 총 토큰 수 · 최대 동시성<br>• `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`, `vllm:num_preemptions_total` | 1) 동일 `memory_fraction`에서 확보된 캐시 블록 수 비교<br>2) 동일 입력·순서에서 `cached_tokens / prompt_tokens` 및 `evictions` 발생 시점 비교<br>3) `transfer_gdn_layer` D2D 복사 시간(`nsys`) 확인 |
| **S6. Layer 5**<br>스케줄링 ·<br>배칭 정책 | 혼합 부하에서 TTFT/TPOT 균형 비교<br>• 오프라인 [`tools/benchmark.py`](../tools/benchmark.py) (256 reqs)<br>• 온라인 [`tools/workloads/serving-mixed.jsonl`](../tools/workloads/serving-mixed.jsonl) | • `step_kinds` (`decode`, `mixed`, `prefill` 스텝 수·행 수·p50 ms)<br>• `--max-batch-tokens`, `--prefill-batch-min` 스윕<br>• `qwen_queue_wait_seconds` | • 동일 도착 타임스탬프 재생<br>• `vllm:time_in_queue_seconds`, `vllm:num_requests_running/waiting`, 스텝당 평균 활성 배치 크기 | 평균 활성 배치 크기(`decode_rows / decode_steps`), `mixed` 스텝 비율과 p95 ITL 스파이크 대조 |
| **S7. Layer 3**<br>API ↔ 워커<br>IPC / JSONL | 프로세스 간 통신·직렬화 오버헤드 격리<br>• **긴 입력**: 16K~32K 토큰 `input_ids` 32건 연속 제출<br>• **고속 출력**: 동시 32요청 스트리밍 | • `qwen_worker_host_seconds{phase="input"\|"output"}`<br>• [`src/serving.cpp`](../src/serving.cpp) `submit` 파싱~`admitted` 지연 및 `emit()` 쓰기 블로킹 시간 | • 동일 입력의 ZMQ IPC 구간(API submit → EngineCore add_request 및 output return) 지연 | `input_ids` 길이에 비례해 `host_seconds.input`과 submit→admitted 지연이 커지면 JSONL 파싱·파이프가 병목 |
| **S8. Layer 2**<br>토크나이징 ·<br>디토크나이징 | 전·후처리 CPU 비용 격리<br>• 동일 부하를 **(a) 텍스트 프롬프트** vs **(b) pre-tokenized `input_ids`**로 비교 | • [`serving/app.py`](../serving/app.py) `apply_chat_template` 경과 시간, `DecodeStream` 누적 CPU 시간<br>• API 프로세스 `process_cpu_seconds_total` | • `/v1/chat/completions` vs `/v1/completions`(token ID 직접 입력) TTFT 차이<br>• API 프로세스 CPU 사용률 | **(a) − (b) TTFT 차이** = 채팅 템플릿 + 토크나이징 순수 비용.<br>고동시성 시 `asyncio.to_thread` 대기 급증 여부 확인 |
| **S9. Layer 1**<br>HTTP / ASGI /<br>SSE 스트리밍 | HTTP/SSE 직렬화 및 이벤트 루프 지연 격리<br>• [`tools/benchmark_serving.py`](../tools/benchmark_serving.py) `--metrics-url`, 동시성 4 / 32 / 96 | • `qwen_api_event_loop_lag_seconds`<br>• 클라이언트 TTFT/ITL vs 서버 네이티브 히스토그램 차이<br>• SSE 이벤트 수 vs 출력 토큰 수 비율 | • 클라이언트 TTFT/ITL vs `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds` 차이<br>• SSE 청크당 토큰 수 (`multi_token_events`) | `클라이언트 − 서버` 지연 차이가 크거나 이벤트 루프 lag이 증가하면 토큰별 SSE 직렬화/Uvicorn이 병목 |

---

## 3. Layer 9 (`nsys` 커널 6종 분해) 실행 명령 템플릿

동일 배치($B \in \{1, 4, 80\}$)의 순수 Decode 구간을 캡처할 때 반드시 `--cuda-graph-trace=node`를 포함해야 CUDA Graph 내부 커널별 시간이 집계됩니다.

```bash
# 1) qwen.c: 고정 길이 JSONL 입력, 워밍업 후 순수 Decode 캡처
nsys profile -o qwen_b1 --trace=cuda,nvtx --cuda-graph-trace=node \
  ./qwen35 --model model --input decode_b1.jsonl --flash-attention \
  --max-seqs 8 --max-context 4096 --temperature 0 --ignore-eos --warmup

nsys stats --report cuda_gpu_kern_sum --format csv qwen_b1.nsys-rep > qwen_b1_kernels.csv

# 2) vLLM: 동일 길이·배치 오프라인 latency 벤치마크 캡처
nsys profile -o vllm_b1 --trace=cuda,nvtx --cuda-graph-trace=node \
  vllm bench latency --model model --input-len 128 --output-len 128 \
  --batch-size 1 --num-iters-warmup 3 --num-iters 5

nsys stats --report cuda_gpu_kern_sum --format csv vllm_b1.nsys-rep > vllm_b1_kernels.csv
```

추가로 심층 커널 분석이 필요한 연산자(예: `moe_gemm.cuh` 또는 GDN 순환 커널)는 `ncu`(Nsight Compute)로 **DRAM 대역폭 활용률(`dram__throughput.avg.pct_of_peak_sustained_elapsed`), Warp occupancy, Tensor Core 활용률, 레지스터 스필**을 1:1 대조합니다.

---

## 4. 전체 격차 대차대조표 (Attribution 분해식)

S1~S9 결과를 합산했을 때 최종 E2E 관측치와 일치하는지 교차 검증합니다.

### TPOT (스텝당 지연) 분해
$$\Delta\text{TPOT}_{\text{E2E}} = \underbrace{\Delta T_{\text{GDN}} + \Delta T_{\text{MoE}} + \Delta T_{\text{Attn}} + \Delta T_{\text{Dense}} + \Delta T_{\text{Norm/Sample}}}_{\text{S1 (Layer 9: GPU 커널)}} + \underbrace{\Delta T_{\text{intra-gap}}}_{\text{S2 (Layer 8: Graph/런치)}} + \underbrace{\Delta T_{\text{host-bubble}}}_{\text{S3 (Layer 4: 파이프라이닝)}} + \underbrace{\Delta T_{\text{IPC+SSE}}}_{\text{S7+S9 (Layer 1, 3)}}$$

### TTFT (첫 토큰 지연) 분해
$$\Delta\text{TTFT}_{\text{E2E}} = \underbrace{\Delta T_{\text{HTTP+Tok+IPC}}}_{\text{S7~S9 (Layer 1~3)}} + \underbrace{\Delta T_{\text{queue}}}_{\text{S6 (Layer 5)}} + \underbrace{\Delta T_{\text{prefill-miss}}}_{\text{S5 (Layer 6: 캐시 적중률 차)}} + \underbrace{\Delta T_{\text{prefill-kernel}}}_{\text{S1 (Layer 9: Chunk GDN/FA2/MoE)}}$$

---

## 5. 최우선 착수 순서 (ROI 기준)

2~4순위의 상세 설계와 갱신된 기준선은 [S5 · S4 · S6~S9 상세 실험 설계](./experiment-design-s4-s9.md)에 있습니다.

1. **1순위 — S1 + S2 + S3 ($B=1, 4$, $K=0$ 순수 Decode `nsys` 비교)**
   - 기존 벤치마크에서 캐시 적중률이 동일한데도 발생한 **+1.53 ms/step**(`8.29 ms` vs `6.76 ms`) 격차를 `MoE 커널`, `GDN 순환 커널`, `CUDA Graph gap`, `스텝 간 호스트 버블`로 즉시 쪼갤 수 있음.
2. **2순위 — S5 (Prefix 캐시 그룹별 상한 제거 효과 검증 및 퇴출 로그 추적)**
   - 동시 4세션(`67.2%` vs `79.5%`) 및 버스트(`36.8%` vs `53.6%`)의 캐시 적중률 차가 **체크포인트 개수 상한(`16`) 때문인지, 공용 풀 퇴출 정책 때문인지** 코드 변경 전에 즉시 판별 가능.
3. **3순위 — S4 (MTP $K=3$ 라운드 시간 및 채택률 분해)**
   - $K=0$에서는 `-15.1%`였던 격차가 $K=3$에서 `-2.4%`로 크게 줄어든 이유(채택률 우위인지, verify 배치 효율 우위인지, vLLM의 MTP 오버헤드인지)를 정량 확인.
4. **4순위 — S6~S9 (중·고동시성 온라인 스윕)**
   - 동시성 `32~100+` 구간으로 확장했을 때 스케줄링·JSONL IPC·Python SSE/토크나이저가 병목으로 올라오는 임계점 확인.
