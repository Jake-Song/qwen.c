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

`--flash-attention`을 주면 전체 어텐션 층을 FlashAttention 2(v2.8.3.post2, `third_party/flash-attention`)의 split-KV 커널로 실행합니다. 이 커널은 KV 캐시를 키 타일 단위(head_dim 256에서 64토큰)로 읽습니다. 엔진은 요청의 그룹 블록 ID를 커널이 읽는 페이지 테이블로 변환합니다.

CLI와 서빙 워커는 가중치와 작업 버퍼를 올린 뒤 설정한 배치 한도 안에서 더미 토큰을 모델 전체에 통과시킵니다. MTP를 켜면 초안 헤드도 실행합니다. GPU 여유 메모리를 실행 전후와 실행 중 약 1밀리초 간격으로 측정합니다. 임시 캐시를 반환한 뒤 실행 전후 여유량 중 작은 값에서 `--memory-fraction`이 남겨 두는 공간과 실행 중에만 관측된 추가 사용량을 뺍니다. 그 예산에서 활성 슬롯의 GDN 상태를 확보하고, 공용 풀을 온전한 그룹 블록 단위로 할당합니다. 시작 로그의 `Eager startup profile`에서 측정값과 최종 풀 바이트를 확인할 수 있습니다. CUDA Graph 메모리는 이 예산에서 제외합니다. CLI의 `--warmup`은 풀 할당 뒤 짧게 자른 입력 요청으로 벤치마크를 준비하는 별도 옵션입니다.

처음에는 모든 그룹 블록 ID가 free queue에 있습니다. Qwen3.5-35B-A3B에서 요청의 attention KV는 1번째부터 1,088번째 토큰까지 한 블록을 사용하고, 1,089번째 위치에 쓸 때 다음 블록을 받습니다. Prefix 캐시를 꺼도 같은 단위로 할당합니다. 풀이 부족하면 회수할 수 있는 attention 또는 GDN 캐시 블록을 오래 사용하지 않은 순서로 퇴출하고 가능한 행만 실행합니다. 모든 요청이 다음 블록을 기다리면 가장 늦게 입장한 요청부터 선점해 슬롯과 KV 블록을 반환합니다. 선점된 요청은 새 요청보다 먼저 재개합니다. 남은 요청과 함께 완료할 공간이 생기면 재사용 가능한 가장 긴 prefix에서 프롬프트와 확정된 출력 이력을 다시 계산하고, 다음 출력 토큰부터 스트리밍을 이어갑니다. CLI 통계와 워커 통계의 `preemptions`, `recomputed_tokens`에서 선점 횟수와 재계산한 토큰 수를 확인할 수 있습니다.

이 경로의 Gated DeltaNet 층은 긴 prefill을 64토큰씩 나눠 처리합니다. 각 청크의 토큰 간 상호작용을 Tensor Core에서 계산하고, 같은 요청의 다음 청크에 FP32 상태를 넘깁니다. 디코드, 64토큰 미만의 꼬리, MoE 작업 공간에 들어가지 않은 구간은 순환 커널로 처리합니다. 청크 커널은 키와 값의 헤드 차원이 모두 16의 배수일 때 사용합니다. `--recurrent-delta`를 주면 모든 구간에 기존 순환 커널을 사용합니다.

`--mtp-k K`는 한 번의 검증에 제안할 **draft 토큰 수**입니다. 기본값은 0이고, 1부터 8까지 지정하면 체크포인트의 BF16 MTP 헤드를 로드합니다. 헤드는 직전 hidden state와 다음 토큰의 임베딩을 결합해 초안을 만듭니다. 본 모델은 초안을 한 번에 검증하고, 연속해서 일치한 토큰과 본 모델이 선택한 다음 토큰을 반환합니다. `K=3`이면 한 라운드에서 최대 4토큰을 반환합니다. 샘플링에서는 두 모델이 같은 출력 위치에 같은 난수를 사용합니다. EOS, 요청별 출력 상한과 남은 배치 공간에 따라 라운드가 짧아질 수 있습니다. [vLLM의 Qwen3.5 MTP 헤드 구현](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)

`--prefix-cache 16`은 요청 간 prefix 재사용을 켜고 GDN 그룹마다 최대 16개 경계의 상태를 보관합니다. 기본값은 `0`입니다. HTTP 서버에서는 이 옵션을 `--` 뒤에 전달합니다. 캐시는 그룹별로 누적 prefix 해시를 조회하고 실제 토큰을 확인합니다. MTP를 사용하면 각 attention 구간 끝에서 초안 KV에 쓰인 다음 토큰도 확인합니다. 새 요청은 첫 출력 계산에 필요한 마지막 프롬프트 행을 남깁니다.

Qwen3.5-35B-A3B BF16에서 GDN 한 층의 체크포인트는 2,146,304바이트이고, attention 한 층의 KV는 토큰당 2,048바이트입니다. A100 실험의 vLLM 0.34.0은 1,048토큰분의 상태가 들어가도록 기본 캐시 블록 크기 64의 배수로 올려 **1,088토큰**을 선택하고, 남은 80 KiB만큼 GDN 페이지를 패딩합니다(MTP 끔). [vLLM 캐시 기본값](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py) · [하이브리드 페이지 정렬](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/platforms/interface.py)

qwen.c는 full attention 10층의 KV와 10층씩 묶은 GDN 세 그룹의 상태를 같은 GPU 페이지 풀에 저장합니다. 각 그룹의 캐시 블록은 독립적으로 할당하고 퇴출합니다. 이 모델에서 그룹 블록 하나는 1,088토큰 구간에 해당하며, 블록 ID 하나가 연속된 16토큰 페이지 68장을 가리킵니다. 실행 중인 요청의 KV는 필요한 만큼 늘어나고, 각 요청의 최신 GDN 상태와 합성곱 이력은 전용 슬롯에서 갱신됩니다.

그룹 블록의 마지막 참조가 풀리면 미해시 블록은 free queue 앞에, 해시 블록은 뒤에 넣습니다. 큐에 있는 해시 블록도 prefix 조회에 계속 적중합니다. 적중하면 찾은 ID의 앞뒤 링크를 연결해 논리 블록 하나를 O(1)에 꺼내고 해시를 유지합니다. KV는 마지막 요청이 사용을 마치면, GDN은 상태를 요청 슬롯으로 복사하면 큐 뒤로 돌아갑니다. 새 할당은 큐 앞에서 시작하므로 미해시 블록을 먼저 쓰고, 이후에는 가장 오래 대기한 해시 블록을 회수합니다. 한 요청에서 A와 A+B의 KV 참조가 동시에 0이 되면 더 깊은 A+B를 해시 블록 중 먼저 회수하도록 넣습니다. 회수 시에는 해당 그룹 블록의 해시 항목을 지우고 ID 전체를 재할당합니다. 워커의 `free_pages`는 미해시 상태로 대기 중인 용량을 16토큰 페이지로 환산한 값이며, 이 모델에서는 블록당 68입니다.

A와 B가 각각 1,088토큰일 때 `A+B+D` 요청은 A와 B의 KV 전체 및 B 끝의 GDN 세 그룹이 남아 있으면 2,176토큰을 건너뜁니다. A 끝 GDN은 이 요청에 앞서 퇴출해도 됩니다. B 끝 GDN 한 그룹이나 필요한 KV 구간이 빠지면, 모든 조건을 만족하는 앞선 경계에서 재개합니다. 적중한 KV 페이지를 활성 요청이 참조하는 동안에는 해당 페이지를 보호합니다. 워커의 `prefix_cache.entries`는 재사용 가능한 경계 수이고, `attention_blocks`와 `gdn_blocks`는 각 그룹이 보관 중인 블록 수입니다. HTTP 응답의 `usage.prompt_tokens_details.cached_tokens`는 해당 요청에서 실제로 건너뛴 입력 토큰 수입니다. 스트리밍에서는 `stream_options.include_usage`를 켜면 확인할 수 있습니다. 캐시 적중은 한 배치에 함께 들어가는 요청을 바꿀 수 있습니다. A100에서 캐시를 끄고 같은 입력을 3행과 64행 배치로 처리했을 때 첫 DeltaNet 입력 행렬곱부터 BF16 값이 달라져 다음 토큰이 바뀐 사례를 확인했습니다. [캐시 검증 테스트](tests/prefix_cache.py) · [A100 검증과 배치별 로짓](benchmarks/a100-prefix-cache-validation.json)

라우팅된 전문가 행렬곱은 Tensor Core 커널이 GPU에 기록된 실제 타일 수를 읽어 그만큼만 계산합니다. 층마다 타일 수를 CPU로 읽지 않으므로 `--moe-exact-tiles`는 더 이상 필요하지 않으며, 예전 명령과의 호환을 위해 옵션만 받습니다.

`--flash-attention` 경로는 프롬프트 행이 없는 스텝(디코드와 MTP 검증)과 한 행씩 처리하는 MTP 초안을 CUDA Graph로 재생합니다. 그래프 키는 행 수, 세그먼트 수, 출력 수와 FlashAttention의 split 배치입니다. 같은 키가 두 번째로 나올 때 캡처하고, `--cuda-graphs N`개까지 보관합니다(기본 256, 최근에 덜 쓴 것부터 해제, `0`이면 끔). 40층 스텝 그래프 하나는 GPU 메모리를 약 6 MiB 씁니다. `--memory-fraction 0.98`처럼 남는 메모리가 적으면 `N`을 줄입니다.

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

106슬롯·`K=3`으로 모델을 로드한 뒤 같은 요청을 FIFO 순서로 배정해 메모리 한도도 확인했습니다. 기본 94%에서는 KV 풀 1,752페이지 중 1,748페이지를 처음 27개 요청이 예약했고, 다음 요청에는 120페이지가 필요했습니다. 실험에 사용한 98%에서는 KV 풀 11,200페이지 중 처음 106개 요청이 7,248페이지를 예약했습니다. 별도로 이 워크로드에서 페이지를 가장 많이 예약하는 106개를 실제 배정했을 때도 1,288페이지가 남았습니다. 이 실험 당시에는 페이지 하나가 16토큰이었고 FlashAttention 경로가 4페이지씩 예약했습니다.

같은 조건(106슬롯, GPU 메모리 98%, 회차당 1회)에서 CUDA Graph와 GPU가 타일 수를 읽는 전문가 행렬곱을 측정했습니다. 기준은 이전 커밋(`15ff473`)에 `--moe-exact-tiles`를 준 실행입니다. 처리량 증가분 중 K=0의 +3.3%는 층마다 하던 타일 수 동기화를 없앤 효과이고 +1.5%는 그래프 효과입니다. K=3에서는 그래프를 끄더라도 처리량이 0.1%만 낮았습니다. [측정 결과](benchmarks/a100-cuda-graphs.json) · [원본 로그](benchmarks/a100-cuda-graphs-raw.tar.gz)

| 설정 | 기준 | 신규, 그래프 끔 | 신규, 그래프 켬 |
|---|---:|---:|---:|
| 256요청, K=0 | 1,366.5토큰/초 | 1,411.5토큰/초 | **1,432.2토큰/초** (+4.8%) |
| 256요청, K=3 | 1,715.3토큰/초 | 1,784.9토큰/초 | **1,786.9토큰/초** (+4.2%) |
| 동시 1요청 디코드 ITL p50 | 9.05 ms | 8.63 ms | **7.72 ms** (−14.7%) |
| 동시 8요청 디코드 ITL p50 | 14.72 ms | 13.76 ms | **12.83 ms** (−12.9%) |
| 동시 32요청 디코드 ITL p50 | 24.15 ms | 23.00 ms | **22.07 ms** (−8.6%) |
| 동시 1요청, K=3 | 259.0토큰/초 | 278.2토큰/초 | **298.4토큰/초** (+15.2%) |

동시 N요청 측정에서는 128토큰 프롬프트와 256토큰 출력을 가진 요청 N개를 N슬롯으로 처리했고, 워밍업 후 두 번째 회차를 사용했습니다. 그래프 재생과 직접 실행의 반환 토큰과 로짓은 소형 모델, 전체 모델 K=0, K=3에서 모두 비트 단위로 같았습니다.

### 배치 벤치마크

워밍업 후 256개 요청을 세 번 측정합니다.

```sh
python tools/benchmark.py --model model --output /tmp/benchmark.json
```

옵션:
- `--moe-exact-tiles`: 이전 명령과의 호환용입니다. 현재는 항상 실제 타일 수만 실행합니다.
- `--cuda-graphs N`: 프리필 행이 없는 스텝과 MTP 초안의 CUDA Graph 보관 수입니다. `0`이면 이 경로의 그래프를 끕니다.
- `--mixed-graph-buckets N`: FlashAttention 혼합 스텝에서 GDN을 직접 실행하고 나머지 구간을 CUDA Graph로 재사용합니다. 일반 구간은 전체 행 수, FlashAttention 포함 구간은 행 수와 어텐션 호출 형태, 출력 헤드는 행 수와 출력 수가 일치할 때 재사용합니다. 종류별로 최대 `N`개 형태를 보관하며 기본값 `0`은 혼합 스텝을 직접 실행합니다. HTTP 서버에서는 `--` 뒤에 이 옵션을 전달합니다.
- `--flash-attention`: 전체 어텐션을 FlashAttention 2로 실행하는 경로 측정
- `--longest-output-first`는 큐 전체를 알고 있는 오프라인 배치에서 최대 출력 토큰이 큰 요청부터 실행합니다. 동일한 출력 상한의 요청은 제출 순서를 따릅니다.
- `--max-batch-tokens N`은 한 스텝에서 처리할 입력·검증 행의 총 상한입니다. 기본값은 2,048입니다.
- `--prefill-batch-min N`은 디코드가 진행 중일 때 대기 중인 프리필을 묶습니다. 입력이 N행보다 적으면 최대 두 스텝 기다리며, 옵션을 생략하면 바로 처리합니다.
- `--max-seqs N`은 CLI, 서버, 벤치마크에서 동시에 사용할 요청 슬롯의 상한입니다. 기본값은 FlashAttention 2에서 106, 기존 어텐션 경로에서 80입니다. `--profile-moe`는 80요청 디코드를 측정하므로 기본값이 80입니다.
- `--repeat N`으로 워밍업 후 측정 횟수를 지정합니다. 기본값은 처리량 측정 3회, 프로파일링 1회입니다.
- `--mtp-k K`를 켜면 결과의 `mtp`에 초안 위치별 제안 수, 앞선 초안이 모두 채택되어 비교한 수, 채택 수를 기록합니다. 한 라운드에서 함께 반환한 토큰끼리의 네이티브 ITL은 0입니다.
- `--profile-moe`: 80요청 순수 디코드 표본에서 MoE 단계별 CUDA 이벤트 시간 측정
- `--profile-phases`: 스텝 유형별·층 종류별 GPU 시간 측정

### 서빙 벤치마크

접두사 캐시 도입 전의 qwen.c와 vLLM을 비교하기 위해 Pi 코딩 에이전트가 SWE-smith 오류 수정 과제 8개에서 만든 요청 79개를 Vast.ai A100 SXM4 80GB에서 재생했습니다. qwen.c와 vLLM의 MTP 끔·켬을 비교하고, 단일 요청·동시 4세션·96요청 버스트에서 출력 처리량, TTFT, ITL, HTTP 및 스트림 내부의 거절 코드를 측정했습니다. [측정 결과와 재현 방법](benchmarks/a100-pi-coding.md) · [코딩 입력](benchmarks/pi-coding-inputs.tar.gz)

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

`--metrics-url`을 주면 결과의 `server.worker`에 워커가 바빴던 시간의 내역도 기록됩니다. 엔진 시간은 스텝 유형별 순방향 계산과 MTP 초안 생성 시간입니다. 호스트 시간은 그 밖의 서빙 루프 시간이며 배치 구성과 입장(`schedule`), API로 토큰 이벤트를 쓰는 시간(`output`, 파이프가 가득 찼을 때의 대기 포함), API 명령 처리(`input`)로 나뉩니다. 같은 결과에는 MTP 깊이별 채택률과 스텝당 디코드 요청 수가 들어갑니다. `server.api_process`에는 API 프로세스의 CPU 사용률과 출력 토큰당 CPU 시간이 들어갑니다. 원본 카운터는 `/metrics`의 `qwen_worker_*`, `process_cpu_seconds_total`, `qwen_api_event_loop_lag_seconds`입니다.

`tools/serving_sweep.py`는 서버를 직접 띄운 뒤 워밍업하고 전송률별 측정을 차례로 실행합니다. 측정 중에는 약 1초 간격으로 스케줄러 게이지와 GPU 사용률을 기록합니다. `--` 뒤의 옵션은 네이티브 워커에 전달합니다. 결과는 매 전송률이 끝날 때마다 다시 저장되고, 서버 로그는 결과 파일 옆의 `.server.log`에 남습니다.

```sh
python tools/serving_sweep.py --model model --output /tmp/serving-tuned.json -- \
  --flash-attention --mtp-k 3 --max-seqs 116 --max-batch-tokens 4096 \
  --memory-fraction 0.99 --cuda-graphs 64 --prefill-batch-min 1536 --max-waiting 128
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

#### 처리량 튜닝 설정의 HTTP 측정 (2026-12-05)

Vast.ai A100 SXM4 80GB 한 장(전력 한도 400 W, 인스턴스 `64217360`)에서 `tools/serving_sweep.py`로 같은 혼합 워크로드를 측정했습니다. 두 설정 모두 같은 바이너리를 쓰고, 워커 대기열은 128개, API 동시 처리 한도는 256개입니다.
- **튜닝:** 오프라인 처리량용 설정입니다. FlashAttention, MTP K=3, 116슬롯, 스텝당 4,096행, 최소 프리필 1,536행, GPU 메모리 한도 0.99, 그래프 상한 64를 씁니다.
- **80슬롯:** 2026-12-02 서빙 측정과 같은 한도입니다. 네이티브 어텐션, MTP 없음, 스텝당 2,048행, GPU 메모리 한도 0.94를 씁니다.

전송률마다 한 번씩 측정했습니다. [튜닝 결과](benchmarks/a100-serving-tuned.json) · [80슬롯 결과](benchmarks/a100-serving-80.json) · [서버·빌드 로그](benchmarks/a100-serving-sweep-raw.tar.gz)

| 전송률 | 튜닝 완료/전송 | 튜닝 출력 tok/s | 튜닝 짧은 요청 첫 텍스트 p95 | 80슬롯 완료/전송 | 80슬롯 출력 tok/s | 80슬롯 짧은 요청 첫 텍스트 p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100/100 | 93 | 90 ms | 100/100 | 93 | 55 ms |
| 2 | 100/100 | 185 | 89 ms | 100/100 | 180 | 58 ms |
| 4 | 100/100 | 359 | 145 ms | 100/100 | 336 | 183 ms |
| 8 | 100/100 | 658 | 326 ms | 100/100 | 545 | 327 ms |
| 16 | 320/320 | 1,221 | 882 ms | 320/320 | 832 | 8.93초 |
| 32 | 320/320 | 1,287 | 8.68초 | 264/320 | 822 | 13.54초 |
| 64 | 321/640 | 1,309 | 9.33초 | 264/640 | 828 | 13.70초 |

- **포화 처리량:** 튜닝 설정은 약 1,300 tok/s, 80슬롯 설정은 약 830 tok/s에서 포화됐습니다. 튜닝 설정에서는 16 req/s까지 모든 요청이 1초 안에 첫 텍스트를 받았습니다.
- **API와 서빙 루프는 병목이 아니었습니다.**
  - 워커가 바빴던 시간 중 엔진 밖의 서빙 루프에 쓴 시간은 최대 0.54%였습니다.
  - API 프로세스는 CPU 코어 한 개의 최대 27%를 썼고, 출력 토큰당 CPU 시간은 약 0.2 ms였습니다.
  - 이벤트 루프 지연 p95는 모든 구간에서 5 ms 버킷 안에 있었습니다.
- **포화 상태에서는 프리필이 섞인 스텝이 엔진 시간의 대부분을 차지했습니다.** 튜닝 설정의 32 req/s 구간에서 이 스텝은 엔진 시간의 78%였고, 한 번에 평균 363 ms가 걸렸습니다. 이 워크로드는 요청당 평균 입력 520토큰, 출력 93토큰으로 입력이 출력보다 훨씬 깁니다. 이 구간 전체에서 프리필 행은 초당 약 7,200개를 처리했습니다.
- **혼합 스텝의 길이가 토큰 간격의 꼬리를 정합니다.** 16 req/s 이상에서 클라이언트가 받은 텍스트 청크 간격의 p95는 튜닝 설정에서 약 385 ms, 80슬롯 설정에서 약 285 ms였습니다. 튜닝 설정이 스텝당 4,096행을 쓰기 때문입니다.
  - MTP를 쓰면 한 스텝에 토큰 여러 개가 함께 도착합니다. 그래서 두 설정의 청크 간격은 토큰당 지연과 같은 뜻이 아닙니다.
- **MTP 채택률은 부하와 관계없이 일정했습니다.** 깊이별로 약 92%, 88%, 78%였고, 검증 한 번에 평균 3.55토큰을 냈습니다.
- **온라인 부하에서는 CUDA 그래프 재생 비율이 낮았습니다.** 튜닝 설정의 16 req/s 구간에서 그래프를 쓴 스텝과 초안은 캡처 106회, 재생 182회, 직접 실행 182회였습니다. 배치 형태가 자주 바뀌면 재생보다 캡처가 많아지기 때문입니다. 2026-12-06 후속 측정에서 그래프를 끄거나 상한을 256으로 올려도 처리량 차이는 1% 이내였고, 캡처는 바빴던 시간의 1% 미만이었습니다. [후속 측정](benchmarks/a100-cuda-graph-reuse.json)
- 매 구간이 끝날 때마다 슬롯과 KV 페이지가 모두 반환됐습니다. 튜닝 설정에서 관측한 GPU 메모리 최대값은 80,615 MiB였습니다.
- 2026-12-02 측정은 A100 PCIe에서 이전 바이너리로 진행했습니다. 그래서 같은 80슬롯 한도라도 GPU 차이와 바이너리 차이가 결과에 함께 섞여 있습니다.
