# qwen.c

Qwen3.5-35B-A3B BF16 CUDA 추론 구현입니다.

## 빌드

cuBLAS를 포함한 CUDA 개발 툴킷, Make, `nvcc`가 지원하는 C++ 컴파일러가 필요합니다. 기본 빌드 대상은 SM80(A100)이며 호스트 컴파일러는 `make CXX=g++-12`처럼 지정할 수 있습니다. FlashAttention 2 커널이 쓰는 CUTLASS는 서브모듈이므로 처음 빌드하기 전에 받습니다. FlashAttention 커널 파일은 하나를 컴파일할 때 메모리를 약 3 GB 씁니다.

```sh
git submodule update --init
make -j
```

가중치 다운로드:

```sh
hf download Qwen/Qwen3.5-35B-A3B \
  --revision 59d61f3ce65a6d9863b86d2e96597125219dc754 --local-dir model
```

## 실행

### CLI

가중치 검사와 토큰 ID 실행:

```sh
./qwen35 --model model --inspect
printf '%s\n' '{"id":"first","input_ids":[9707,0],"max_new_tokens":12}' | ./qwen35 --model model
```

파일 입력:

```sh
./qwen35 --model model --input requests.jsonl
```

`--flash-attention`을 주면 전체 어텐션 층을 FlashAttention 2(v2.8.3.post2, `third_party/flash-attention`)의 split-KV 커널로 실행합니다. 이 커널은 KV 캐시를 키 타일 단위 블록(head_dim 256에서 64토큰)으로 읽으므로 요청의 KV 페이지도 그 단위로 할당합니다.

이 경로의 Gated DeltaNet 층은 긴 prefill을 64토큰씩 나눠 처리합니다. 각 청크의 토큰 간 상호작용을 Tensor Core에서 계산하고, 같은 요청의 다음 청크에 FP32 상태를 넘깁니다. 디코드, 64토큰 미만의 꼬리, MoE 작업 공간에 들어가지 않은 구간은 순환 커널로 처리합니다. 청크 커널은 키와 값의 헤드 차원이 모두 16의 배수일 때 사용합니다. `--recurrent-delta`를 주면 모든 구간에 기존 순환 커널을 사용합니다.

`--mtp-k K`는 한 번의 검증에 제안할 **draft 토큰 수**입니다. 기본값은 0이고, 1부터 3까지 지정하면 체크포인트의 BF16 MTP 헤드를 로드합니다. 헤드는 직전 hidden state와 다음 토큰의 임베딩을 결합해 초안을 만듭니다. 본 모델은 초안을 한 번에 검증하고, 연속해서 일치한 토큰과 본 모델이 선택한 다음 토큰을 반환합니다. `K=3`이면 한 라운드에서 최대 4토큰을 반환합니다. 샘플링에서는 두 모델이 같은 출력 위치에 같은 난수를 사용합니다. EOS, 요청별 출력 상한과 남은 배치 공간에 따라 라운드가 짧아질 수 있습니다. [vLLM의 Qwen3.5 MTP 헤드 구현](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)

텍스트 프롬프트 실행(`transformers==5.22.2`, `jinja2` 필요):

```sh
printf '%s\n' '{"id":"sky","prompt":"하늘은 왜 파란가요?","max_new_tokens":64}' |
  python tools/generate.py --model model
```

### HTTP 서빙

Linux와 Python 3.11 이상이 필요합니다. ([Google Colab에서 서빙 노트북 열기](https://colab.research.google.com/github/Jake-Song/qwen.c/blob/moe-exact-tiles-step-breakdown/notebooks/serving.ipynb))

```sh
python -m pip install -r requirements-serve.txt
python -m serving --model model --served-model-name qwen35 --port 8000 -- \
  --flash-attention --max-batch-tokens 2048 --max-waiting 128
```

요청 예시(기본 주소 `127.0.0.1:8000`):

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen35","messages":[{"role":"user","content":"하늘은 왜 파란가요?"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

Python (`openai` SDK):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")

res = client.chat.completions.create(
    model="qwen35",
    messages=[{"role": "user", "content": "하늘은 왜 파란가요?"}],
    max_tokens=64,
    temperature=0,
)
print(res.choices[0].message.content)

stream = client.chat.completions.create(
    model="qwen35",
    messages=[{"role": "user", "content": "하늘은 왜 파란가요?"}],
    max_tokens=64,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Python (표준 라이브러리 `urllib`):

```python
import json
from urllib.request import Request, urlopen

payload = {
    "model": "qwen35",
    "messages": [{"role": "user", "content": "하늘은 왜 파란가요?"}],
    "max_tokens": 64,
    "temperature": 0,
}

req = Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(req) as resp:
    data = json.load(resp)
print(data["choices"][0]["message"]["content"])
```

## 벤치마크

NVIDIA A100 PCIe 80 GB 한 장에서 256개 요청(입력 142,827토큰, 출력 133,966토큰)을 처리했을 때 출력 처리량 중앙값은 **815.88토큰/초**입니다. ([측정 조건과 결과](worklog.md) · [결과 JSON](benchmarks/a100-bf16.json) · [성능 분석](https://github.com/Jake-Song/qwen.c/blob/cb34387/benchmarks/a100-bf16-performance.md))

FlashAttention 2와 `--moe-exact-tiles`를 켜고 같은 256개 요청을 슬롯 설정별로 1회씩 측정했습니다. 출력 처리량은 80슬롯에서 1,221.3토큰/초, 106슬롯에서 1,362.9토큰/초(+11.6%), 112슬롯에서 1,334.8토큰/초였습니다. [슬롯별 측정 결과](benchmarks/a100-flash-attention-slot-throughput.json)

106슬롯에서 같은 실행 파일로 Gated DeltaNet 스캔을 경로별 1회씩 비교했습니다. 기존 순환 경로는 1,364.6토큰/초, 64토큰 청크 경로는 1,394.2토큰/초(+2.17%)였습니다. 총 1,959스텝 중 prefill과 decode가 섞인 165스텝의 합계가 25.34초에서 23.19초로 줄었습니다. TTFT p95는 63.81초에서 62.07초로, ITL p95는 148.85 ms에서 134.03 ms로 줄었습니다. [측정 결과](benchmarks/a100-delta-chunk.json) · [원본 로그와 반환 토큰](benchmarks/a100-delta-chunk-raw.tar.gz)

입력 이력을 고정한 27개 위치에서 두 경로의 로짓 값이 하나라도 달랐던 위치는 20개, 1위 토큰 ID가 달랐던 위치는 2개였습니다. 두 위치 모두 순환 경로에서 두 토큰이 공동 1위였습니다. 별도의 Hugging Face BF16 기준 15개 위치에서는 두 경로 모두 1위 토큰이 일치했습니다. 처리량 실험의 샘플링 설정(`temperature=0.6`, `seed=0`)에서는 첫 출력 토큰이 240/256개 요청에서, 전체 출력이 15/256개 요청에서 일치했습니다.

같은 A100에서 MTP의 draft 토큰 수 `K`를 0부터 3까지 바꿔 같은 256개 요청을 각각 한 번 측정했습니다. 네 설정 모두 FlashAttention 2, 청크 DeltaNet, 정확한 MoE 타일 수, 스텝당 최대 2,048행, GPU 메모리 한도 98%를 사용했고 활성 요청이 106개에 도달했습니다. 채택률의 분모는 검증에 제출한 전체 초안 수입니다. [MTP 측정 결과](benchmarks/a100-mtp-drafts.json) · [검증 결과와 원본 로그](benchmarks/a100-mtp-drafts-raw.tar.gz)

| Draft 토큰 수 | 출력 토큰/초 | 초안 채택률 | TTFT p95 | ITL p95 |
|---:|---:|---:|---:|---:|
| 0 | 1,397.4 | — | 61.85초 | 133.8 ms |
| 1 | 1,471.8 | 86.37% | 60.30초 | 180.1 ms |
| 2 | 1,679.6 | 77.10% | 53.10초 | 195.3 ms |
| 3 | **1,766.0** | 68.34% | 51.72초 | 210.9 ms |

`K=3`에서는 검증 라운드당 초안을 평균 2.05개 채택했고 전체 출력 처리량이 26.38% 높아졌습니다. 함께 반환하는 토큰들은 같은 시각에 기록되므로 `K=2,3`의 네이티브 ITL 중앙값은 0이었습니다. 다음 묶음을 기다리는 시간이 길어져 ITL p95는 증가했습니다.

106슬롯·`K=3`으로 모델을 로드한 뒤 같은 요청을 FIFO 순서로 배정해 메모리 한도도 확인했습니다. 기본 94%에서는 KV 풀 1,752페이지 중 1,748페이지를 처음 27개 요청이 예약했고, 다음 요청에는 120페이지가 필요했습니다. 실험에 사용한 98%에서는 KV 풀 11,200페이지 중 처음 106개 요청이 7,248페이지를 예약했습니다. 별도로 이 워크로드에서 페이지를 가장 많이 예약하는 106개를 실제 배정했을 때도 1,288페이지가 남았습니다. 한 페이지는 16토큰이며 FlashAttention은 4페이지씩 예약합니다.

### 배치 벤치마크

워밍업 후 256개 요청을 세 번 측정합니다.

```sh
python tools/benchmark.py --model model --output /tmp/benchmark.json
```

옵션:
- `--moe-exact-tiles`: 층별 실제 타일 수만 실행하는 경로 측정
- `--flash-attention`: 전체 어텐션을 FlashAttention 2로 실행하는 경로 측정
- `--max-seqs N`은 CLI, 서버, 벤치마크에서 동시에 사용할 요청 슬롯의 상한입니다. 기본값은 FlashAttention 2에서 106, 기존 어텐션 경로에서 80입니다. `--profile-moe`는 80요청 디코드를 측정하므로 기본값이 80입니다.
- `--repeat N`으로 워밍업 후 측정 횟수를 지정합니다. 기본값은 처리량 측정 3회, 프로파일링 1회입니다.
- `--mtp-k K`를 켜면 결과의 `mtp`에 초안 위치별 제안 수, 앞선 초안이 모두 채택되어 비교한 수, 채택 수를 기록합니다. 한 라운드에서 함께 반환한 토큰끼리의 네이티브 ITL은 0입니다.
- `--profile-moe`: 80요청 순수 디코드 표본에서 MoE 단계별 CUDA 이벤트 시간 측정
- `--profile-phases`: 스텝 유형별·층 종류별 GPU 시간 측정

### 서빙 벤치마크

실행 중인 HTTP 서버에 부하를 걸어 처리량과 지연(p50/p95)을 측정합니다.

```sh
python tools/benchmark_serving.py --model qwen35 --requests 32 --concurrency 8 --rate 4
```

짧은 요청 17개와 긴 요청 3개가 섞인 고정 목록을 반복하려면 다음과 같이 실행합니다. `--metrics-url`을 주면 실행 전후의 Prometheus 히스토그램 차이로 네이티브 대기 시간, 서버 첫 토큰 지연, 토큰 간 지연을 집계합니다. 이 지표는 해당 서버의 전체 요청을 포함하므로 전용 서버에서 측정합니다.

```sh
python tools/benchmark_serving.py --model qwen35 \
  --workload benchmarks/serving-mixed.jsonl --requests 100 --concurrency 100 --rate 4 \
  --metrics-url http://127.0.0.1:8000/metrics
```

Vast.ai A100 PCIe 80GB 한 장에서 Qwen3.5-35B-A3B BF16을 80슬롯, 대기열 128개, 스텝당 2,048토큰으로 실행했습니다. 입력 토큰 중앙값은 짧은 요청 133개, 긴 요청 2,714개였고 출력 상한은 각각 64개와 256개였습니다. 워밍업 후 HTTP 루프백으로 각 부하를 한 번씩 측정했습니다. 클라이언트 동시성 상한은 각 구간의 전송 건수와 같습니다. [결과 JSON](benchmarks/a100-serving-mixed.json) · [실행 로그](benchmarks/a100-serving-mixed.log) · [워크로드](benchmarks/serving-mixed.jsonl)

| 전송률(요청/초) | 완료/전송 | 짧은 요청 첫 텍스트 p95 | 긴 요청 첫 텍스트 p95 | 네이티브 대기 p95 상한 | 서버 토큰 간격 p95 상한 | HTTP 429 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100/100 | 98 ms | 938 ms | 0.5 ms | 35 ms | 0% |
| 2 | 100/100 | 503 ms | 1.03초 | 0.5 ms | 75 ms | 0% |
| 4 | 100/100 | 868 ms | 1.15초 | 0.5 ms | 500 ms | 0% |
| 8 | 100/100 | 7.14초 | 7.42초 | 7.5초 | 750 ms | 0% |
| 16 | 237/320 | 32.21초 | 32.43초 | 45초 | 750 ms | 25.94% |
| 32 | 208/320 | 33.54초 | 33.92초 | 45초 | 750 ms | 35.00% |

첫 텍스트 지연은 클라이언트가 전송을 시작해 첫 비어 있지 않은 스트리밍 텍스트를 받을 때까지의 시간입니다. 서버 대기 시간은 네이티브 대기열 진입부터 슬롯 배정 결정까지입니다. 서버 p95는 해당 백분위가 들어간 히스토그램 버킷의 상한입니다. 429 응답 195건은 모두 네이티브 대기열이 가득 찼을 때 발생했습니다. 모든 구간이 끝날 때마다 슬롯 80개와 KV 페이지 14,074개가 반환됐습니다.

결과 JSON의 소스 해시는 측정 당시 파일 기준입니다. 측정 후 코드를 포맷하고 기존 Prometheus 대시보드와의 호환을 위해 2.5초 버킷을 추가했습니다. 결과 회수 후 Vast.ai 인스턴스 `63661825`를 삭제했고, 인스턴스별 청구 조회액은 GPU·디스크·네트워크를 포함해 $1.045였습니다.
