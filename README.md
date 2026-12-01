# qwen.c

Qwen3.5-35B-A3B BF16 CUDA 추론 구현입니다.

## 빌드

cuBLAS를 포함한 CUDA 개발 툴킷, Make, `nvcc`가 지원하는 C++ 컴파일러가 필요합니다. 기본 빌드 대상은 SM80(A100)이며 호스트 컴파일러는 `make CXX=g++-12`처럼 지정할 수 있습니다.

```sh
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
  --max-seqs 80 --max-batch-tokens 2048 --max-waiting 128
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

NVIDIA A100 PCIe 80 GB 한 장에서 256개 요청(입력 142,827토큰, 출력 133,966토큰)을 처리했을 때 출력 처리량 중앙값은 **815.88토큰/초**입니다. ([측정 조건과 결과](worklog.md) · [결과 JSON](benchmarks/a100-bf16.json) · [성능 분석](benchmarks/a100-bf16-performance.md))

### 배치 벤치마크

워밍업 후 256개 요청을 세 번 측정합니다.

```sh
python tools/benchmark.py --model model --output /tmp/benchmark.json
```

옵션:
- `--moe-decode-tile 8|16`: 80요청 순수 디코드 스텝의 MoE 타일 행 수 비교
- `--moe-exact-tiles`: 층별 실제 타일 수만 실행하는 경로 측정
- `--profile-moe`: MoE 단계별 CUDA 이벤트 시간 측정
- `--profile-phases`: 스텝 유형별·층 종류별 GPU 시간 측정

### 서빙 벤치마크

실행 중인 HTTP 서버에 부하를 걸어 처리량과 지연(p50/p95)을 측정합니다.

```sh
python tools/benchmark_serving.py --model qwen35 --requests 32 --concurrency 8 --rate 4
```
