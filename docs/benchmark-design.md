# 벤치마크 분석 및 보완 벤치마크 설계

현재 저장소에서 `qwen.c`와 `vLLM` 비교의 기준으로 쓰이는 **Pi 코딩 벤치마크**의 상세 동작 방식과 한계를 정리하고, 레이어별 병목을 빠짐없이 검증하기 위한 **4축 보완 벤치마크 스위트**를 설계한 문서입니다.

- 관련 문서: [레이어 세분화](./performance-layers.md) · [실험 설계](./experiment-design.md)

---

## 1. 현재 Pi 코딩 벤치마크 상세 구조

Pi 코딩 벤치마크는 실제 코딩 에이전트의 멀티턴 HTTP 트래픽을 1회 캡처해 두고, 두 엔진에 동일한 입력을 루프백으로 재생하는 **Record-and-Replay 서빙 벤치마크**입니다.

### 1.1 입력 데이터셋 생성 (사전 1회 캡처)
1. **과제 선정** ([`tools/pi_coding/prepare.py`](../tools/pi_coding/prepare.py), [`benchmarks/pi-coding-tasks.json`](../benchmarks/pi-coding-tasks.json))
   - HuggingFace `SWE-bench/SWE-smith-trajectories`에서 4개 Python 프로젝트(`strsimpy`, `flashtext`, `markdownify`, `schedule`) × 프로젝트당 2개 이슈 = **총 8개 버그 수정 과제**와 버그 커밋 소스 트리를 추출합니다.
2. **에이전트 세션 캡처** ([`tools/pi_coding/capture.mjs`](../tools/pi_coding/capture.mjs))
   - `@earendil-works/pi-coding-agent`에 `read`, `bash`, `edit`, `write` 4개 툴을 연결해 과제당 최대 12턴을 실행하고, 에이전트가 보낸 OpenAI `/v1/chat/completions` 요청 본문 전체를 세션별 `.json.gz`로 저장합니다.
   - 아카이브 결과([`benchmarks/pi-coding-inputs.tar.gz`](../benchmarks/pi-coding-inputs.tar.gz)): **8개 세션 · 79개 고유 턴 · 총 입력 589,952토큰**.
   - 고정 요청 파라미터: `temperature=0`, `max_tokens=768`, `stream=true`, `stream_options.include_usage=true`, `chat_template_kwargs.enable_thinking=false`, `tools` 포함.
   - **특징**: 재생 시 실제 툴은 실행하지 않으므로 **에이전트 툴 실행 시간은 제외**되며, 같은 세션의 후반 턴일수록 이전 대화와 툴 출력이 누적되어 **긴 컨텍스트 + 높은 멀티턴 prefix 공유율**을 보입니다.

### 1.2 서버 기동 구성 ([`tools/pi_coding/serve.sh`](../tools/pi_coding/serve.sh), [`tools/pi_coding/qwen_server.py`](../tools/pi_coding/qwen_server.py))
- **비교 매트릭스 (4개 셀)**: `{qwen, vllm} × MTP K ∈ {0, 3}` (A100-SXM4-80GB 1장, TP=1).
- **공통 한도**: `max_context=32768`, `max_seqs=8`, `max_batch_tokens=2048`, `memory_fraction=0.96`, 대기열 상한 `32`.
- **`qwen.c` 서버 ([`qwen_server.py`](../tools/pi_coding/qwen_server.py))**:
  - 기본 [`serving/app.py`](../serving/app.py) 위에 `/pi/v1/chat/completions` 엔드포인트를 추가한 전용 프런트엔드를 사용합니다.
  - vLLM 0.34의 `ChatCompletionRequest` 검증과 `Qwen3EngineToolParser`를 그대로 import하여 **토큰 1개마다** 스트리밍 툴 파싱을 수행합니다.
  - 워커 옵션: `--flash-attention --mtp-k {0|3} --max-seqs 8 --max-context 32768 --max-batch-tokens 2048 --memory-fraction 0.96 --cuda-graphs 32 --max-waiting 32` (캐시 실험에서는 `--prefix-cache` 추가. GDN 그룹별 상한을 없애기 전의 측정은 `--prefix-cache 16`).
- **`vLLM` 서버 ([`serve.sh`](../tools/pi_coding/serve.sh))**:
  - `vLLM 0.34.0`, `--enable-prefix-caching`, `--enable-chunked-prefill`, `--mamba-cache-mode align`, `--mamba-ssm-cache-dtype float32`, `--mamba-cache-dtype bfloat16`, `--tool-call-parser qwen3_coder`, `--max-num-queued-reqs 32`, `VLLM_USE_BREAKABLE_CUDAGRAPH=0`.

### 1.3 부하 재생 및 3가지 프로파일 ([`tools/pi_coding/replay.py`](../tools/pi_coding/replay.py))
모든 요청에 `"return_token_ids": true`를 추가해 `127.0.0.1:8000`으로 전송합니다.

1. **워밍업**: 과제와 무관한 16토큰 요청 1건(`"List two Python file extensions."`, Pi 툴 스키마 포함)을 보내 prefix 캐시를 오염시키지 않고 서버를 워밍업합니다.
2. **반복 및 초기화**: 아래 3개 프로파일을 `--repeats 2`(2회) 실행하며 매 실행 전후 `/metrics` 스냅샷(`.before.prom`, `.after.prom`)을 수집합니다. (`vLLM`은 `POST /reset_prefix_cache` 호출, 최신 Vast 실험에서는 두 엔진 모두 프로파일·회차마다 서버를 재기동해 빈 캐시 상태에서 시작).
3. **3가지 프로파일**:
   - **`serial` (단일 순차, 16건/회)**: 8개 세션의 **첫 턴(`seq[0]`)과 마지막 턴(`seq[-1]`)**만 추출해 1건씩 순차 전송.
   - **`sessions4` (동시 4세션, 79건/회)**: `ThreadPoolExecutor(4)`로 8개 세션을 4개 워커에 분배. 각 워커는 자기 세션의 이전 턴 응답이 끝나면 즉시 다음 턴을 전송.
   - **`burst96` (96요청 동시 버스트, 96건/회)**: 8개 세션의 턴을 라운드로빈(`mixed`)으로 섞어 96개를 만든 뒤 `threading.Barrier`로 **96개 스레드에서 동시 발사**.

### 1.4 지표 정의 및 무결성 검증 ([`replay.py`](../tools/pi_coding/replay.py), [`summarize.py`](../tools/pi_coding/summarize.py))
- **출력 처리량 (`output_tok_s`)**: 성공한 요청의 실제 생성 토큰 합 ÷ `(마지막 응답 완료 시각 − 프로파일 시작 시각)` (2회차 합산 pooled 집계).
- **TTFT**: HTTP 송신 시작 시각부터 **첫 `token_ids`가 담긴 SSE 청크** 도착 시각까지.
- **ITL**: 연속 SSE 이벤트 도착 간격(`ms - prev`). **한 SSE 이벤트에 $N$개 토큰이 묶여 오면 나머지 $N-1$개 토큰의 ITL은 `0.0 ms`**로 기록하고, 실제 SSE 이벤트 간격은 `chunk_ms`로 별도 집계.
- **토큰 입력 무결성 검증**: [`summarize.py`](../tools/pi_coding/summarize.py)에서 4개 셀의 79개 턴 전체에 대해 서버가 반환한 `prompt_token_ids`의 SHA-256 해시가 100% 일치하는지 검증(`tokenized_trace_sha256`).

---

## 2. 현재 Pi 벤치마크의 강점과 구조적 한계

### 강점
- 실제 코딩 에이전트(긴 프롬프트, 툴 스키마, 멀티턴 prefix 누적, greedy 디코딩)의 트래픽 특성을 충실히 반영함.
- 모든 셀에서 토크나이징 결과의 SHA-256 일치를 강제해 입력 불일치 오류를 원천 차단함.

### 레이어별 성능 최적화 관점에서의 4가지 한계
1. **동시성이 지나치게 낮음 (`max_seqs=8`, 주력 부하 `sessions4`는 최대 동시 4)**
   - A100 80GB에서 배치 1~4는 거의 순수 **HBM 대역폭 bound(소배치 MoE·GDN)** 영역만 봅니다.
   - 중·고동시성(16~100+ 요청)에서의 **MoE 타일링·연산 효율, KV 풀 포화, 선점(preemption)·재계산, 스케줄러 처리량**이 사실상 테스트되지 않습니다(최근 Vast 측정에서 선점 0회).
2. **EOS 허용으로 인한 총 출력 토큰 수 변동**
   - `temperature=0`이어도 BF16 배치 구성 차이 때문에 79턴 중 약 절반만 출력 토큰열이 일치하며, 두 엔진의 총 생성 토큰 수 자체가 달라집니다(예: `18.7k vs 20.2k`).
   - 출력이 길게 나온 쪽이 프리필 비용이 더 많이 희석되어 `output tok/s`가 유리하게 보이는 노이즈가 생깁니다.
3. **`qwen_server.py` 프런트엔드의 토큰 단위 파싱/SSE 비대칭**
   - [`qwen_server.py`](../tools/pi_coding/qwen_server.py#L89-L110)는 MTP $K=3$으로 한 스텝에 여러 토큰이 나와도 **토큰 1개마다** 파이프 수신 → `DecodeStream.step` → `Qwen3EngineToolParser.extract_tool_calls_streaming` → `sse()` 1회 전송을 반복합니다.
   - 반면 vLLM은 복수 토큰을 한 SSE 이벤트로 묶어 보낼 수 있어 ITL p50(`0.18 ms` vs `0.00 ms`)과 API CPU 부하에 비대칭이 발생합니다.
4. **`burst96`은 실제 실행량이 32건뿐이며 비결정적**
   - 대기열 상한(`32`) 때문에 96건 중 **64건이 즉시 거절**(`qwen.c` HTTP 429 / `vLLM` HTTP 200 중 SSE 503)되고 실제 실행되는 건 32건뿐입니다.
   - 또한 매 회차 먼저 입장하는 32건의 조합이 달라져 캐시 적중률 편차가 커집니다.

---

## 3. 보완 벤치마크 스위트 설계 (4축 표준화)

Pi 벤치마크를 **실전 에이전트 축(Axis B)**으로 유지하되, 위 4가지 빈 구멍을 메우기 위해 총 **4축 벤치마크 스위트**로 구성합니다.

| 축 | 벤치마크 유형 | 핵심 워크로드 · 설정 | 주 검증 레이어 | 핵심 지표 |
|---|---|---|---|---|
| **Axis A**<br>고정 길이<br>마이크로벤치 | 오프라인 CLI / 엔진 단독<br>(`ignore_eos=True`, 고정 입출력) | • **Pure Decode**: $B \in \{1, 4, 8, 32, 80\}$, $L \in \{128, 2048, 16384\}$, 출력 128토큰<br>• **Pure Prefill**: $B=1$, $L \in \{512, 2048, 8192, 16384\}$, 출력 1토큰<br>• **MTP Grid**: $B \in \{1, 4, 16\}$, $K \in \{0, 3\}$ | **Layer 9** (커널 6종)<br>**Layer 8** (CUDA Graph)<br>**Layer 7** (MTP)<br>**Layer 4** (호스트 버블) | 스텝당 GPU ms, 스텝당 Wall ms, `tok/s`, 연산자별 HBM 효율, $\bar{\alpha}$ |
| **Axis B**<br>실전 멀티턴<br>(현행 Pi 코딩) | HTTP Record-and-Replay<br>([`tools/pi_coding/replay.py`](../tools/pi_coding/replay.py)) | • 현행 `serial`(16), `sessions4`(79), `burst96`(96) 유지<br>• **추가 보강**: `sessions16` (16세션 또는 8세션×2 복제, `max_seqs=16~32`) + `--ignore-eos` 고정 출력 변형 1종 추가 | **Layer 1~9** 전체<br>(특히 실전 멀티턴 **Layer 6** 캐시 + 툴 파싱) | 출력 `tok/s`, TTFT p50/p95, ITL p50/p95, `chunk_ms`, 캐시 재사용률 |
| **Axis C**<br>중·고동시성<br>온라인 스윕 | HTTP Poisson arrival 스윕<br>([`tools/serving_sweep.py`](../tools/serving_sweep.py) 기반) | • 혼합 길이([`serving-mixed.jsonl`](../tools/workloads/serving-mixed.jsonl) 등), `max_seqs=64~116`, `ignore_eos=True`<br>• 도착률(QPS)을 저부하 → 포화 직전 → 과부하(선점 유발)까지 단계적 스윕<br>• 텍스트 입력 vs pre-tokenized 입력 대조 | **Layer 5** (스케줄링/선점)<br>**Layer 3** (IPC/JSONL)<br>**Layer 2** (토크나이저)<br>**Layer 1** (HTTP/SSE) | **Goodput**(SLO 만족 QPS: 예 TTFT < 1s & TPOT < 30ms), 포화 시 `tok/s`, 선점/재계산 토큰, API CPU%, Event loop lag |
| **Axis D**<br>결정적 Prefix<br>공유 트리 | 오프라인 / HTTP<br>(고정 순서, `ignore_eos=True`) | • 공유 루트(4K~8K) + 분기(2K×4) + 리프(1K) 트리 구조를 고정 순서로 재생<br>• 풀 크기를 **여유 / 경계 압박 / 퇴출 강제** 3단계로 변경 | **Layer 6** (메모리 풀 · Prefix 캐시 적중률 · LRU 퇴출 · GDN 복사) | 이론 최대 대비 실효 캐시 적중률(%), 퇴출 횟수, GDN 상태 복사 오버헤드 |

---

## 4. 벤치마크 운영 원칙

1. **최적화 PR 검증 게이트**: 커널/그래프/오버랩 변경은 **Axis A**에서 1차 검증(노이즈 < 1%), 스케줄러/캐시/프런트엔드 변경은 **Axis C · D**에서 검증하고, 최종 회귀 확인을 **Axis B(Pi 코딩)**에서 수행합니다.
2. **동일 비교 공정성 유지**:
   - Axis B에서 `qwen_server.py`의 토큰별 SSE 전송을 vLLM과 같은 조건(또는 스텝 단위 배칭)으로 맞춘 비교와, 기본 동작 비교를 구분해 기록합니다.
   - 모든 벤치마크 결과 JSON에는 `host_seconds`, `cuda_graphs`, `prefix_cache`, `mtp`, `preemptions` 카운터를 함께 저장해 **결과 수치만 보고도 어느 레이어가 변했는지 역추적**할 수 있게 유지합니다.
