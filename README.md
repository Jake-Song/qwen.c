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

CLI와 서빙 워커는 가중치와 작업 버퍼를 올린 뒤 설정한 배치 한도 안에서 더미 토큰을 모델 전체에 통과시킵니다. MTP를 켜면 초안 헤드도 실행합니다. GPU 여유 메모리를 실행 전후와 실행 중 약 1밀리초 간격으로 측정합니다. 임시 캐시를 반환한 뒤 실행 전후 여유량 중 작은 값에서 `--memory-fraction`이 남겨 두는 공간과 실행 중에만 관측된 추가 사용량을 뺍니다. 그 예산에서 활성 슬롯의 GDN 상태를 확보하고, 공용 풀을 온전한 그룹 블록 단위로 할당합니다. Prefix 캐시를 끄면 풀은 모든 슬롯이 최대 문맥을 채우는 크기에서 멈추고, 켜면 남은 예산 전체를 풀로 잡아 남는 블록을 캐시로 씁니다. `--kv-blocks N`은 두 경우 모두 풀을 N블록 이하로 제한합니다. 요청 하나의 최대 문맥(prefix 캐시를 켜면 GDN 경계 하나까지)이 들어가지 않는 값은 거부합니다. 시작 로그의 `Eager startup profile`에서 측정값과 최종 풀 바이트를 확인할 수 있습니다. CUDA Graph 메모리는 이 예산에서 제외합니다. CLI의 `--warmup`은 풀 할당 뒤 짧게 자른 입력 요청으로 벤치마크를 준비하는 별도 옵션입니다.

처음에는 모든 그룹 블록 ID가 free queue에 있습니다. Qwen3.5-35B-A3B에서 요청의 attention KV는 1번째부터 1,088번째 토큰까지 한 블록을 사용하고, 1,089번째 위치에 쓸 때 다음 블록을 받습니다. Prefix 캐시를 꺼도 같은 단위로 할당합니다. 풀이 부족하면 회수할 수 있는 attention 또는 GDN 캐시 블록을 오래 사용하지 않은 순서로 퇴출하고 가능한 행만 실행합니다. 모든 요청이 다음 블록을 기다리면 가장 늦게 입장한 요청부터 선점해 슬롯과 KV 블록을 반환합니다. 선점된 요청은 새 요청보다 먼저 재개합니다. 남은 요청과 함께 완료할 공간이 생기면 재사용 가능한 가장 긴 prefix에서 프롬프트와 확정된 출력 이력을 다시 계산하고, 다음 출력 토큰부터 스트리밍을 이어갑니다. CLI 통계와 워커 통계의 `preemptions`, `recomputed_tokens`에서 선점 횟수와 재계산한 토큰 수를 확인할 수 있습니다.

이 경로의 Gated DeltaNet 층은 긴 prefill을 64토큰씩 나눠 처리합니다. 각 청크의 토큰 간 상호작용을 Tensor Core에서 계산하고, 같은 요청의 다음 청크에 FP32 상태를 넘깁니다. 디코드, 64토큰 미만의 꼬리, MoE 작업 공간에 들어가지 않은 구간은 순환 커널로 처리합니다. 청크 커널은 키와 값의 헤드 차원이 모두 16의 배수일 때 사용합니다. `--recurrent-delta`를 주면 모든 구간에 기존 순환 커널을 사용합니다.

`--mtp-k K`는 한 번의 검증에 제안할 **draft 토큰 수**입니다. 기본값은 0이고, 1부터 8까지 지정하면 체크포인트의 BF16 MTP 헤드를 로드합니다. 헤드는 직전 hidden state와 다음 토큰의 임베딩을 결합해 초안을 만듭니다. 본 모델은 초안을 한 번에 검증하고, 연속해서 일치한 토큰과 본 모델이 선택한 다음 토큰을 반환합니다. `K=3`이면 한 라운드에서 최대 4토큰을 반환합니다. 샘플링에서는 두 모델이 같은 출력 위치에 같은 난수를 사용합니다. EOS, 요청별 출력 상한과 남은 배치 공간에 따라 라운드가 짧아질 수 있습니다. [vLLM의 Qwen3.5 MTP 헤드 구현](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)

`--prefix-cache`는 요청 간 prefix 재사용을 켭니다. 기본값은 꺼짐입니다. 프롬프트가 1,088토큰 경계를 지날 때마다 그 구간의 attention KV 블록을 캐시에 등록합니다. GDN 세 그룹 상태는 vLLM 기본값(`prefix_cache_retention_interval=0`)처럼 나중 요청이 이어 받을 수 있는 경계에만 저장합니다. 같은 프롬프트를 다시 보낼 때 닿는 가장 깊은 경계, 1,088토큰 배수로 끝나는 프롬프트의 끝, 그리고 입장 시 캐시된 KV가 캐시된 GDN 상태보다 깊이 이어지는 공유 prefix 분기점입니다. `--prefix-retention all`을 주면 이전처럼 모든 경계에 저장하고, 그 경계마다 prefill 청크를 끊습니다. vLLM이 종료 시 디코드 경계 상태를 남기는 동작(`cache_blocks_on_free`)과 대체된 상태의 퇴출 우선순위 조정은 아직 없습니다. 그룹별 개수 상한은 없으며, 모든 캐시 블록은 아래의 free queue 하나에서 오래 사용하지 않은 순서로 회수됩니다. 예전의 `--prefix-cache N` 형식은 오류로 거부합니다. HTTP 서버에서는 이 옵션을 `--` 뒤에 전달합니다. 캐시는 그룹별로 누적 prefix 해시를 조회하고 실제 토큰을 확인합니다. MTP를 사용하면 각 attention 구간 끝에서 초안 KV에 쓰인 다음 토큰도 확인합니다. 새 요청은 첫 출력 계산에 필요한 마지막 프롬프트 행을 남깁니다.

Qwen3.5-35B-A3B BF16에서 GDN 한 층의 체크포인트는 2,146,304바이트이고, attention 한 층의 KV는 토큰당 2,048바이트입니다. vLLM 0.34.0은 1,048토큰분의 상태가 들어가도록 기본 캐시 블록 크기 64의 배수로 올려 **1,088토큰**을 선택하고, 남은 80 KiB만큼 GDN 페이지를 패딩합니다(MTP 끔). [vLLM 캐시 기본값](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py) · [하이브리드 페이지 정렬](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/platforms/interface.py)

qwen.c는 full attention 10층의 KV와 10층씩 묶은 GDN 세 그룹의 상태를 같은 GPU 페이지 풀에 저장합니다. 각 그룹의 캐시 블록은 독립적으로 할당하고 퇴출합니다. 이 모델에서 그룹 블록 하나는 1,088토큰 구간에 해당하며, 블록 ID 하나가 연속된 16토큰 페이지 68장을 가리킵니다. 실행 중인 요청의 KV는 필요한 만큼 늘어나고, 각 요청의 최신 GDN 상태와 합성곱 이력은 전용 슬롯에서 갱신됩니다.

그룹 블록의 마지막 참조가 풀리면 미해시 블록은 free queue 앞에, 해시 블록은 뒤에 넣습니다. 큐에 있는 해시 블록도 prefix 조회에 계속 적중합니다. 적중하면 찾은 ID의 앞뒤 링크를 연결해 논리 블록 하나를 O(1)에 꺼내고 해시를 유지합니다. KV는 마지막 요청이 사용을 마치면, GDN은 상태를 요청 슬롯으로 복사하면 큐 뒤로 돌아갑니다. 새 할당은 큐 앞에서 시작하므로 미해시 블록을 먼저 쓰고, 이후에는 가장 오래 대기한 해시 블록을 회수합니다. 한 요청에서 A와 A+B의 KV 참조가 동시에 0이 되면 더 깊은 A+B를 해시 블록 중 먼저 회수하도록 넣습니다. 회수 시에는 해당 그룹 블록의 해시 항목을 지우고 ID 전체를 재할당합니다. 워커의 `free_pages`는 미해시 상태로 대기 중인 용량을 16토큰 페이지로 환산한 값이며, 이 모델에서는 블록당 68입니다.

A와 B가 각각 1,088토큰일 때 `A+B+D` 요청은 A와 B의 KV 전체 및 B 끝의 GDN 세 그룹이 남아 있으면 2,176토큰을 건너뜁니다. A 끝 GDN은 이 요청에 앞서 퇴출해도 됩니다. B 끝 GDN 한 그룹이나 필요한 KV 구간이 빠지면, 모든 조건을 만족하는 앞선 경계에서 재개합니다. 적중한 KV 페이지를 활성 요청이 참조하는 동안에는 해당 페이지를 보호합니다. 워커의 `prefix_cache.pool_blocks`는 공용 풀의 블록 수, `retention`은 `sparse` 또는 `all`, `entries`는 재사용 가능한 경계 수이고, `attention_blocks`와 `gdn_blocks`는 각 그룹이 보관 중인 블록 수입니다. HTTP 응답의 `usage.prompt_tokens_details.cached_tokens`는 해당 요청에서 실제로 건너뛴 입력 토큰 수입니다. 스트리밍에서는 `stream_options.include_usage`를 켜면 확인할 수 있습니다. 캐시 적중은 한 배치에 함께 들어가는 요청을 바꿀 수 있습니다. BF16에서는 배치 구성에 따라 로짓과 다음 토큰이 달라질 수 있습니다. [캐시 검증 테스트](tests/prefix_cache.py)

라우팅된 전문가 행렬곱은 Tensor Core 커널이 GPU에 기록된 실제 타일 수를 읽어 그만큼만 계산합니다. 층마다 타일 수를 CPU로 읽지 않으므로 `--moe-exact-tiles`는 더 이상 필요하지 않으며, 예전 명령과의 호환을 위해 옵션만 받습니다.

`--flash-attention` 경로는 프롬프트 행이 없는 스텝(디코드와 MTP 검증)과 한 행씩 처리하는 MTP 초안을 CUDA Graph로 재생합니다. 그래프 키는 행 수, 세그먼트 수, 출력 수와 FlashAttention의 split 배치입니다. 같은 키가 두 번째로 나올 때 캡처하고, `--cuda-graphs N`개까지 보관합니다(기본 256, 최근에 덜 쓴 것부터 해제, `0`이면 끔). `--memory-fraction 0.98`처럼 남는 메모리가 적으면 `N`을 줄입니다.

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

`--` 앞에 `--dispatch-batch 16 --sse-coalesce`를 주면 워커 이벤트를 최대 16개 처리한 뒤 다른 작업에 실행 기회를 주고, 같은 요청에 이미 도착한 텍스트를 한 SSE 이벤트로 묶습니다. 새 토큰을 기다리지는 않습니다. 기본값은 이벤트 한 개씩 처리하고 병합을 끈 상태입니다. 배치 크기는 `--stream-buffer` 이하여야 합니다. [CPU 실험과 측정 범위](experiments/s7-s9-cpu/README.md)

C++ 워커의 입력 스레드는 추론 중에도 표준 입력에서 JSONL 명령을 읽고 토큰 ID를 검증합니다. 한 번에 읽은 명령을 최대 16개씩 묶어 단일 생산자·단일 소비자(SPSC) 큐로 넘깁니다. 큐에 16묶음이 차면 입력 스레드가 기다립니다. 메인 스레드는 스텝 사이에 최대 16개 명령을 입력 순서대로 처리하며, 요청 접수·취소와 GPU 상태 변경을 담당합니다. 이 큐와 별개로 접수 후 대기하는 요청 수는 `--max-waiting`으로 제한합니다.

메인 스레드는 명령 처리 뒤와 추론 스텝이 끝날 때마다 응답 이벤트를 별도의 SPSC 큐로 보냅니다. 출력 스레드가 이벤트를 순서대로 JSONL로 직렬화해 표준 출력에 씁니다. 출력 큐의 16묶음이 모두 차면 메인 스레드가 빈자리를 기다립니다. 정상 종료 시에는 큐에 남은 이벤트까지 전송합니다.

#### 다음 배치 준비와 MTP

`--serve`에서는 GPU가 본 모델을 실행하는 동안 메인 스레드가 다음 배치의 행, 세그먼트, 샘플링 정보를 준비합니다. 검증이 끝나면 실제 채택 수에 맞춰 위치와 샘플링 시드, GDN 저널을 보정하고 KV 페이지를 할당합니다. 요청이 추가되거나 종료·취소되면 준비한 배치를 폐기합니다. 슬롯 선점, 배치 길이 변경, KV 부족 등으로 재사용할 수 없으면 기존 스케줄러가 다시 구성합니다.

다음 디코드 입력과 MTP 초안 ID는 GPU에서 슬롯별로 보관합니다. 초안 단계 사이에는 ID를 CPU로 복사하지 않습니다. 본 모델의 샘플과 초안 일치 여부는 한 번에 CPU로 보내며, CPU가 EOS와 출력 한도를 확인합니다. 선점된 슬롯은 재개할 때 CPU의 확정 토큰 기록을 사용합니다.

동기 경로와 비교하려면 HTTP 서버 명령의 `--` 뒤에 `--sync-steps`를 추가합니다. 오프라인 CLI는 기존 동기 경로를 사용합니다. `/metrics`의 `qwen_worker_batch_plans_total`에서 `phase="built"`는 준비한 배치 수, `phase="used"`는 다음 스텝에서 실제 사용한 수입니다. MTP 가중치가 있는 체크포인트에서는 `python tests/serving.py --gpu-model model --gpu-mtp-k 3`으로 CLI와 두 서빙 경로의 출력 ID를 비교할 수 있습니다.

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

### Pi 코딩 벤치마크

[RunPod A100에서 배치 사전 구성과 GPU 토큰 전달을 적용하기 전후로 Pi 79턴을 비교했습니다](benchmarks/runpod-a100-pi-coding-pipeline.md). 동시 4세션, MTP K=3에서 출력 처리량은 433.04 → 444.50 tok/s로 2.65% 늘었고 첫 토큰 지연 p99는 1,244 → 1,623 ms로 30.44% 늘었습니다. K=0에서 처리량 변화는 +0.32%였습니다. [고정 길이 합성 입력 측정](benchmarks/runpod-a100-pipeline.md)은 같은 실행 파일에서 `--sync-steps` 유무를 비교합니다.

`bash tools/pi_coding/serve.sh qwen 3 "$MODEL" --optimized`는 Pi 전용 경로 `/pi/v1/chat/completions`에서 prefix 캐시와 `--dispatch-batch 16 --sse-coalesce`를 함께 사용합니다. 도구 파서는 토큰을 하나씩 처리합니다. 이미 도착한 일반 텍스트와 토큰 ID만 묶고 도구 호출은 따로 보냅니다. 같은 GPU에서 서버를 교체해 `bash tools/pi_coding/serve.sh vllm 3 "$MODEL"`과 비교합니다. vLLM은 기존 설정에서 prefix 캐시를 사용합니다. 두 명령에서 `3`을 `0`으로 바꾸면 MTP가 꺼집니다. 캐시가 다음 측정에 영향을 주지 않도록 부하와 회차마다 서버를 새로 시작합니다.

[GDN 상태를 선택적으로 저장하는 버전의 A100 측정](benchmarks/vast-a100-pi-coding-sparse.md)에서 동시 4세션의 출력 처리량은 MTP K=0일 때 qwen.c 262.80, vLLM 234.07 tok/s였고, K=3일 때 각각 368.95, 317.31 tok/s였습니다. 두 엔진 모두 각 설정에서 158건을 전부 완료했습니다.

접두사 캐시 도입 전의 qwen.c와 vLLM을 비교하기 위해 Pi 코딩 에이전트가 SWE-smith 오류 수정 과제 8개에서 만든 요청 79개를 Vast.ai A100 SXM4 80GB에서 재생했습니다. qwen.c와 vLLM의 MTP 끔·켬을 비교하고, 단일 요청·동시 4세션·96요청 버스트에서 출력 처리량, TTFT, ITL, HTTP 및 스트림 내부의 거절 코드를 측정했습니다. [측정 결과와 재현 방법](benchmarks/a100-pi-coding.md) · [코딩 입력](benchmarks/pi-coding-inputs.tar.gz)

같은 Pi 입력으로 prefix 캐시를 켠 실험과 KV 블록을 필요할 때 할당하는 실험도 재생했습니다. [Prefix 캐시 실험](benchmarks/a100-pi-coding-prefix-on.md) · [KV 지연 할당 실험](benchmarks/vast-a100-pi-coding-lazy-kv.md)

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

실행 중인 HTTP 서버에 부하를 걸어 처리량과 지연(p50/p95)을 측정합니다.

```sh
python tools/benchmark_serving.py --model qwen35 --requests 32 --concurrency 8 --rate 4
```

짧은 요청 17개와 긴 요청 3개가 섞인 고정 목록을 반복하려면 다음과 같이 실행합니다. `--metrics-url`을 주면 실행 전후의 Prometheus 히스토그램 차이로 네이티브 대기 시간, 서버 첫 토큰 지연, 토큰 간 지연을 집계합니다. 이 지표는 해당 서버의 전체 요청을 포함하므로 전용 서버에서 측정합니다.

```sh
python tools/benchmark_serving.py --model qwen35 \
  --workload tools/workloads/serving-mixed.jsonl --requests 100 --concurrency 100 --rate 4 \
  --metrics-url http://127.0.0.1:8000/metrics
```

`--metrics-url`을 주면 결과의 `server.worker`에 워커가 바빴던 시간의 내역도 기록됩니다. 엔진 시간은 본 모델 실행을 시작해 MTP 초안 작업을 제출할 때까지의 경과 시간입니다. 이 구간에 겹치는 다음 배치 준비 시간도 포함합니다. 비동기 모드의 `draft_seconds_by_depth`는 CPU가 초안 작업을 제출한 시간이며 실제 GPU 실행은 다음 구간까지 이어질 수 있습니다. 호스트 시간은 그 밖의 서빙 루프 시간이며 배치 구성과 입장(`schedule`), 스텝 결과를 처리하고 출력 큐에 넘기는 시간(`output`, 큐가 가득 찼을 때의 대기 포함), 메인 스레드에서 명령을 꺼내 적용하는 시간(`input`)으로 나뉩니다. 입력 스레드의 읽기·파싱과 출력 스레드의 직렬화·쓰기 시간은 호스트 시간 집계에서 제외합니다. 같은 결과에는 MTP 깊이별 채택률과 스텝당 디코드 요청 수가 들어갑니다. `server.api_process`에는 API 프로세스의 CPU 사용률과 출력 토큰당 CPU 시간이 들어갑니다. 원본 카운터는 `/metrics`의 `qwen_worker_*`, `process_cpu_seconds_total`, `qwen_api_event_loop_lag_seconds`입니다.

`tools/serving_sweep.py`는 서버를 직접 띄운 뒤 워밍업하고 전송률별 측정을 차례로 실행합니다. 측정 중에는 약 1초 간격으로 스케줄러 게이지와 GPU 사용률을 기록합니다. `--` 뒤의 옵션은 네이티브 워커에 전달합니다. 결과는 매 전송률이 끝날 때마다 다시 저장되고, 서버 로그는 결과 파일 옆의 `.server.log`에 남습니다.

```sh
python tools/serving_sweep.py --model model --output /tmp/serving-tuned.json -- \
  --flash-attention --mtp-k 3 --max-seqs 116 --max-batch-tokens 4096 \
  --memory-fraction 0.99 --cuda-graphs 64 --prefill-batch-min 1536 --max-waiting 128
```

첫 텍스트 지연은 클라이언트가 전송을 시작해 첫 비어 있지 않은 스트리밍 텍스트를 받을 때까지의 시간입니다. 서버 대기 시간은 네이티브 대기열 진입부터 슬롯 배정 결정까지입니다. 서버 p95는 해당 백분위가 들어간 히스토그램 버킷의 상한입니다.
