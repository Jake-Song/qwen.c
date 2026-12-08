# A100에서 Pi 코딩 요청을 재생한 qwen.c와 vLLM 비교

같은 Vast.ai A100 80GB에서 Pi 코딩 세션 4개를 동시에 재생하면 MTP K=3 사용 시 qwen.c의 출력 처리량은 **147.72 → 191.12토큰/초(+29.4%)**, vLLM은 **232.03 → 302.98토큰/초(+30.6%)**였다. 각 조건을 두 번씩 실행해 세 부하에서 총 1,528건을 측정했다. [집계 JSON](a100-pi-coding.json) · [요청별 토큰 도착 시각·서버 지표·로그](a100-pi-coding-raw.tar.gz)

## 동시 4세션

| 엔진 | MTP K | 출력 토큰/초 | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | 완료 / 전송 | HTTP 429 | HTTP 503 | SSE 503 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen.c | 0 | 147.72 | 893.6 / 1,566.0 | 12.52 / 19.20 | 158 / 158 | 0 | 0 | 0 |
| qwen.c | 3 | 191.12 | 997.2 / 2,174.6 | 0.19 / 29.60 | 158 / 158 | 0 | 0 | 0 |
| vLLM | 0 | 232.03 | 264.9 / 979.3 | 10.85 / 11.25 | 158 / 158 | 0 | 0 | 0 |
| vLLM | 3 | 302.98 | 302.2 / 1,090.7 | 0.00 / 27.28 | 158 / 158 | 0 | 0 | 0 |

네 조건 모두 회차마다 79개 코딩 턴을 완료했다. 79개 턴 각각의 전체 입력 토큰 ID 해시가 네 조건에서 일치했다. vLLM은 MTP를 끄거나 켜도 입력 토큰의 79.5%를 접두사 캐시에서 재사용했다. qwen.c는 요청마다 전체 이력을 다시 처리했다. 두 엔진 모두 MTP를 켜면 출력 처리량이 올랐고 첫 토큰 대기 시간과 토큰 간격의 p95도 길어졌다.

## 단일 요청

| 엔진 | MTP K | 출력 토큰/초 | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | 완료 / 전송 | HTTP 429 | HTTP 503 | SSE 503 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen.c | 0 | 87.36 | 372.1 / 1,484.7 | 8.28 / 8.40 | 32 / 32 | 0 | 0 | 0 |
| qwen.c | 3 | 122.92 | 359.9 / 1,503.2 | 0.19 / 18.60 | 32 / 32 | 0 | 0 | 0 |
| vLLM | 0 | 105.57 | 334.1 / 1,302.6 | 6.77 / 6.92 | 32 / 32 | 0 | 0 | 0 |
| vLLM | 3 | 123.36 | 370.5 / 1,719.0 | 0.00 / 18.48 | 32 / 32 | 0 | 0 | 0 |

## 96개 요청 동시 발송

| 엔진 | MTP K | 출력 토큰/초 | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | 완료 / 전송 | HTTP 429 | HTTP 503 | SSE 503 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen.c | 0 | 187.67 | 11,409.2 / 28,262.3 | 16.91 / 185.89 | 64 / 192 | 128 | 0 | 0 |
| qwen.c | 3 | 249.64 | 8,581.3 / 22,525.9 | 0.19 / 191.32 | 64 / 192 | 128 | 0 | 0 |
| vLLM | 0 | 256.65 | 8,010.2 / 15,971.5 | 16.06 / 99.88 | 64 / 192 | 0 | 0 | 128 |
| vLLM | 3 | 343.86 | 7,353.1 / 13,104.4 | 0.00 / 120.16 | 64 / 192 | 0 | 0 | 128 |

SSE 503은 응답 헤더가 HTTP 200인 상태에서 스트림의 오류 이벤트가 코드 503을 전달한 경우다. HTTP 성공 상태만 세면 이 요청까지 완료 건수에 포함된다. vLLM K=0 예비 실행에서 이를 확인한 뒤 측정 클라이언트를 수정하고 해당 조건의 두 회차를 다시 측정했다. 버스트의 처리량과 지연에는 입장한 요청의 길이와 큐 대기가 함께 반영된다.

## 코딩 입력과 실행 조건

허깅페이스의 합성 오류 수정 데이터셋 SWE-smith-trajectories의 `tool` 분할 첫 샤드에서 Python 문자열 거리, FlashText 키워드 추출, HTML→Markdown 변환, 작업 스케줄링 프로젝트를 선택했다. 샤드 순서대로 프로젝트당 처음 두 개의 서로 다른 과제를 사용했다. 입력은 원 궤적의 첫 사용자 메시지에 담긴 이슈 설명이다. 각 작업 디렉터리에는 이슈에 대응하는 오류가 포함된 커밋을 풀었다. 데이터셋 리비전, 궤적 ID, 소스 커밋과 이슈 전문을 매니페스트에 기록했다. [원본 코딩 궤적](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/tree/08e109b4a59eaeebf80e4675cd125d42e7ac99a4) · [과제 매니페스트](pi-coding-tasks.json)

Pi Coding Agent 0.80.8의 `createAgentSession`으로 동시 4세션을 실행했다. 개인 확장과 스킬을 끄고 Pi의 기본 `read`, `bash`, `edit`, `write`를 제공하고 과제별로 최대 12번 모델을 호출했다. vLLM K=0에서 수집한 8개 세션에는 실제 도구 실행 75건과 모델 요청 79개가 있다. 네 세션은 12턴 한도에 도달했다. 요청당 입력은 1,670~15,053토큰이고 중앙값은 8,020토큰이다. 재생에는 시스템 프롬프트, 도구 스키마, 이전 답변, 파일 내용과 명령 출력까지 보존한 HTTP 본문을 사용했다. 각 엔진은 응답을 새로 생성한다. 다음 턴은 고정된 입력을 사용하므로 생성 결과가 달라도 두 엔진에 같은 이력이 들어간다. 측정 시간에는 모델 요청과 응답의 HTTP 왕복이 들어가고, 턴 사이에 Pi가 도구를 실행한 시간은 빠진다. [Pi SDK](https://github.com/earendil-works/pi/tree/v0.80.8/packages/coding-agent) · [고정 입력](pi-coding-inputs.tar.gz)

| 항목 | 설정 |
|---|---|
| GPU | 2026-12-08, Vast.ai NVIDIA A100-SXM4-80GB 1장, 81,920 MiB, 400 W, 드라이버 615.71.09 |
| 모델 | Qwen3.5-35B-A3B BF16, 체크포인트 `59d61f3ce65a6d9863b86d2e96597125219dc754`, TP=1 |
| 생성 | temperature 0, thinking 끔, 요청당 최대 768토큰, EOS 허용 |
| 공통 예산 | 활성 슬롯 8개, 최대 문맥 32,768토큰, 스텝당 최대 2,048토큰, GPU 메모리 비율 0.96 |
| MTP | K=0은 끔, K=3은 검증 라운드마다 최대 3개 초안 토큰 |
| qwen.c | 커밋 `59798af0188a3da6771bb41b454a133ba7590f16`, FlashAttention, CUDA Graph 32개, HTTP 진행 중 한도 32, 워커 대기 한도 32 |
| vLLM | 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, chunked prefill, prefix caching 켬, Mamba 캐시 align, SSM 상태 FP32, 기본 Triton MoE 설정, `--max-num-queued-reqs 32` |

qwen.c에는 Pi의 구조화된 도구 메시지를 받는 벤치마크용 HTTP 경로 `/pi/v1/chat/completions`를 붙였다. 이 경로는 qwen.c의 CUDA 워커에 입력 ID를 전달하고, vLLM과 같은 Qwen 도구 호출 파서로 결과를 스트리밍한다. vLLM에는 기본 `/v1/chat/completions` 경로를 사용했다. qwen.c K=3에도 Pi를 직접 연결해 FlashText와 Markdownify 과제에서 모델 호출 15건, 도구 실행 13건, 두 세션의 정상 종료를 확인했다. 이 연결 확인은 qwen.c의 부하 측정을 마친 뒤 별도로 수행했다. 두 서버를 동일 인스턴스의 루프백에서 하나씩 실행했다. vLLM은 각 회차의 부하를 시작할 때 접두사 캐시를 비우고 그 부하 안에서 다시 쌓는다. [qwen.c 측정용 HTTP 경로](../tools/pi_coding/qwen_server.py) · [서버 설정](../tools/pi_coding/serve.sh)

## 부하와 지표

각 엔진과 MTP 조합에서 별도 입력으로 워밍업한 후 아래 세 부하를 두 번씩 실행했다.

| 부하 | 회차당 요청 | 발송 방식 |
|---|---:|---|
| 단일 요청 | 16 | 8개 세션의 첫 턴과 마지막 턴을 하나씩 순차 발송 |
| 동시 4세션 | 79 | 최대 4개 세션이 동시에 진행한다. 한 세션에서는 앞선 응답이 끝나면 다음 턴을 보낸다 |
| 96요청 버스트 | 96 | 같은 턴 번호끼리 세션을 순회해 79개 요청을 나열하고 처음 17개를 한 번 더 넣는다. 96개 클라이언트가 동시에 발송을 시작한다 |

- **출력 처리량**은 성공한 스트림의 실제 출력 토큰 합을 첫 발송 시작부터 마지막 요청 종료까지의 시간으로 나눈 값이다. 두 회차의 토큰 수와 시간을 각각 합산했다. 생성 길이와 포화 때 입장한 요청은 엔진과 회차에 따라 달라질 수 있다.
- **TTFT**는 HTTP 전송 시작부터 출력 토큰 ID가 처음 도착할 때까지다. 응답 헤더와 역할만 있는 첫 SSE 이벤트는 제외한다. 서버 큐 대기와 prefill 시간을 포함한다.
- **ITL**은 요청 내 연속 출력 토큰의 클라이언트 도착 시각 차이다. 하나의 SSE 이벤트에 토큰이 여러 개 들어오면 같은 시각을 부여한다. MTP의 묶음 전송으로 ITL 중앙값이 0에 가까워질 수 있다. JSON에는 서로 다른 토큰 포함 이벤트 사이 간격(`chunk_ms`)과 평균 ITL도 있다.
- 성공한 요청마다 스트림의 토큰 ID 개수와 최종 `usage`를 대조했다. TTFT 백분위수는 요청 단위, ITL 백분위수는 토큰 간격 단위로 두 회차의 표본을 합쳐 계산했다. HTTP 상태와 HTTP 200 스트림 안의 오류 코드는 별도로 집계했다. 스트림 내부 503도 거절 건수에 포함하고 처리량·지연 표본에서는 제외했다. 부하를 건 클라이언트는 요청을 재시도하지 않는다.

## 재현

저장한 입력으로 측정을 반복하려면 CUDA 빌드와 모델 다운로드 후 아래 순서로 실행한다. 모델 디렉터리, `qwen35` 빌드와 Python 환경은 두 서버가 공유한다. [빌드와 체크포인트](../README.md) · [Pi 입력 수집기](../tools/pi_coding/capture.mjs) · [재생 클라이언트](../tools/pi_coding/replay.py)

```sh
python -m pip install -r requirements-serve.txt 'vllm==0.34.0'
mkdir -p /tmp/pi-inputs
tar -xzf benchmarks/pi-coding-inputs.tar.gz -C /tmp/pi-inputs
# 한 터미널에서 서버를 시작한다. 엔진은 qwen 또는 vllm, K는 0 또는 3이다.
PYTHON=python bash tools/pi_coding/serve.sh qwen 0 model
```

```sh
# 같은 호스트의 다른 터미널에서 실행한다. 네 조건은 서버를 바꿔 가며 측정한다.
python tools/pi_coding/replay.py /tmp/pi-inputs /tmp/pi-results/qwen-0 --engine qwen
# 네 결과 디렉터리 이름은 qwen-0, qwen-3, vllm-0, vllm-3이다.
python tools/pi_coding/summarize.py /tmp/pi-inputs /tmp/pi-results /tmp/pi-summary.json
```

새 Pi 궤적을 수집할 때는 측정에 쓸 코딩 작업 디렉터리와 Node.js 24.11.1, Git, ripgrep을 준비한다. 도구 실행에 쓴 Python 3.12 환경에는 pytest 8.3.5, beautifulsoup4 4.13.3, six 1.17.0, pytz 2025.2를 설치했다. 캡처 명령에 지정할 서버 URL은 vLLM에서 `http://127.0.0.1:8000/v1`, qwen.c 측정용 서버에서 `http://127.0.0.1:8000/pi/v1`이다. 캡처 경로는 새 디렉터리여야 한다. 동봉한 입력을 재생하면 모델 출력의 변화와 무관하게 이번 실험의 요청을 그대로 사용할 수 있다.

```sh
python tools/pi_coding/prepare.py /tmp/pi-corpus
npm ci --prefix tools/pi_coding
PI_OFFLINE=1 node tools/pi_coding/capture.mjs benchmarks/pi-coding-tasks.json \
  /tmp/pi-corpus/trees http://127.0.0.1:8000/v1 /tmp/pi-new-capture 4
```
