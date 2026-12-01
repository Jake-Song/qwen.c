# qwen.c

Qwen3.5-35B-A3B의 텍스트 생성 경로를 C++17, CUDA, cuBLAS로 구현했습니다. 실행 파일 `qwen35`는 공식 BF16 safetensors를 직접 읽습니다. NVIDIA A100 PCIe 80 GB 한 장에서 256개 요청을 처리했을 때 출력 처리량 중앙값은 **815.88토큰/초**였습니다. [측정 조건과 결과](worklog.md)

## 빌드와 첫 실행

cuBLAS를 포함한 CUDA 개발 툴킷, Make, `nvcc`가 지원하는 C++ 컴파일러가 필요합니다. 기본 빌드 대상은 A100의 SM80입니다. 호스트 컴파일러는 `make CXX=g++-12`처럼 지정할 수 있습니다. 다음 명령은 검증에 사용한 리비전을 내려받고, 가중치를 검사한 뒤 토큰 ID로 한 요청을 실행합니다.

```sh
make -j
hf download Qwen/Qwen3.5-35B-A3B \
  --revision 59d61f3ce65a6d9863b86d2e96597125219dc754 --local-dir model
./qwen35 --model model --inspect
printf '%s\n' '{"id":"first","input_ids":[9707,0],"max_new_tokens":12}' | ./qwen35 --model model
```

텍스트로 질문하려면 Python 환경에 `transformers==5.22.2`와 `jinja2`를 설치하고 저장소 루트에서 아래 명령을 실행합니다. Python 헬퍼가 체크포인트의 토크나이저와 채팅 템플릿을 적용하고, CUDA 실행 파일이 생성한 토큰을 텍스트로 변환합니다.

```sh
printf '%s\n' '{"id":"sky","prompt":"하늘은 왜 파란가요?","max_new_tokens":64}' |
  python tools/generate.py --model model
```

## HTTP 서빙

[Google Colab에서 서빙 노트북 열기](https://colab.research.google.com/github/Jake-Song/qwen.c/blob/moe-exact-tiles-step-breakdown/notebooks/serving.ipynb) · [노트북 파일](notebooks/serving.ipynb)

서버는 Linux와 Python 3.11 이상을 사용합니다. FastAPI 프로세스 하나가 토크나이저를 로드하고, 같은 호스트의 상주 `qwen35 --serve` 워커 하나와 비동기 JSONL로 통신합니다. 워커는 시작할 때 한 번 GPU에 가중치를 올립니다. 배치 CLI와 같은 스케줄러가 매 스텝 사이에 새 요청과 취소를 처리합니다.

```sh
python -m pip install -r requirements-serve.txt
make -j
python -m serving --model model --served-model-name qwen35 --port 8000 -- \
  --max-seqs 80 --max-batch-tokens 2048 --max-waiting 128
```

기본 주소는 `127.0.0.1:8000`입니다. 다음 요청은 체크포인트의 채팅 템플릿을 사용하고, 완성된 텍스트 조각을 SSE로 전송합니다. 마지막에 사용량과 `[DONE]`이 옵니다.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen35","messages":[{"role":"user","content":"하늘은 왜 파란가요?"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

| 경로 | 동작 |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions 형식의 텍스트 API. `system`, `user`, `assistant` 역할과 문자열 메시지를 받습니다. 기본 응답은 본문과 토큰 사용량을 담은 JSON입니다. |
| `GET /v1/models` | `--served-model-name`으로 등록한 모델 ID를 반환합니다. |
| `GET /ready`, `GET /health` | 워커가 준비됐으면 HTTP 200을, 실행 중 워커가 끊기면 503을 반환합니다. |
| `GET /metrics` | Prometheus 형식으로 실행·대기 요청 수, 남은 슬롯·KV 페이지, 생성 토큰 수, 첫 토큰 지연과 토큰 간 지연 히스토그램을 제공합니다. |

출력 한도는 `max_tokens` 또는 `max_completion_tokens` 중 하나로 지정하며, 생략하면 남은 컨텍스트에서 최대 256토큰을 생성합니다. 기본 `temperature`는 0입니다. 양수이면 전체 어휘에서 샘플링하며 `seed`를 지정할 수 있습니다. EOS와 길이 한도는 HTTP 응답에서 각각 `stop`, `length`로 표시됩니다. 사용량에는 생성된 EOS도 포함됩니다.

워커 옵션은 실행 명령의 `--` 뒤에 둡니다. `--max-waiting`은 슬롯이나 페이지를 기다리는 요청 수를, API 옵션 `--max-pending`은 토큰화와 응답 전송을 포함해 처리 중인 HTTP 요청 수를 제한합니다. 한도를 넘는 새 요청에는 HTTP 429를 반환합니다. 연결이 끊기거나 느린 클라이언트의 토큰 버퍼(`--stream-buffer`)가 가득 차면 해당 요청을 취소하고 워커가 슬롯과 페이지를 회수합니다.

실행 중인 서버에 다음 명령으로 부하를 걸 수 있습니다. `--rate`는 초당 목표 도착 수이며 실제 동시 연결은 `--concurrency`로 제한합니다. `--prompt`를 여러 번 주면 순서대로 사용합니다. 결과에는 성공·실패 수, 서버가 보고한 출력 토큰 기준 처리량, 클라이언트에서 관측한 첫 텍스트 도착·텍스트 조각 간격·전체 지연의 p50과 p95가 들어갑니다. 한 글자가 여러 토큰에 걸치면 하나의 텍스트 조각에 여러 토큰이 반영됩니다.

```sh
python tools/benchmark_serving.py --model qwen35 --requests 32 --concurrency 8 --rate 4
```

`python tests/serving.py`는 CPU 테스트 엔진을 실제 워커에 링크해 동시 요청 합류, 취소 후 슬롯·페이지 반환, 한글 스트리밍, 느린 클라이언트와 워커 종료를 검사합니다. CUDA 장치에서 `python tests/serving.py --gpu-model model`로 실행하면 실제 체크포인트의 greedy 생성 토큰 ID와 종료 사유를 배치 CLI와 워커 간에 비교합니다.

A100 PCIe 80GB에서 공식 35B BF16 모델로 확인했습니다. 슬롯 두 개에서 생성 중인 요청에 두 번째 요청이 합류했고, 첫 연결을 끊은 뒤 두 번째 요청은 32토큰을 완료했습니다. 두 요청이 끝나자 슬롯 2개와 KV 페이지 16개가 모두 반환됐습니다. 기본 설정으로 기동했을 때는 슬롯 80개와 KV 페이지 14,074개가 준비됐고, 같은 입력의 JSON 응답과 SSE를 합친 텍스트·사용량·종료 사유가 일치했습니다. [측정 조건과 서빙 검증 결과](benchmarks/a100-serving-validation.json)

## 배치 입력과 출력

`--input requests.jsonl`로 파일을 지정하거나 표준 입력으로 JSONL을 전달합니다. 실행기는 입력 끝까지 요청을 읽고, 생성이 끝나는 순서대로 결과를 한 줄씩 출력합니다.

| 필드 | 의미 |
|---|---|
| `id` | 요청을 구분하는 고유 문자열 또는 정수 |
| `input_ids` | 한 개 이상의 입력 토큰 ID. 텍스트 헬퍼를 사용할 때는 `prompt`에 문자열을 전달 |
| `max_new_tokens` | 생성할 최대 토큰 수 |
| `temperature`, `seed` | 요청별로 지정할 수 있는 샘플링 옵션 |

결과에는 원래 `id`, 생성된 `output_ids`, 종료 사유 `finish_reason`이 들어갑니다. 종료 사유는 EOS 토큰이 나오면 `eos`, 길이 한도에 도달하면 `length`입니다. 생성된 EOS는 `output_ids`에 포함됩니다. 텍스트 헬퍼는 디코딩한 `text`도 반환합니다.

기본값은 greedy 디코딩입니다. 양수 `--temperature`를 주면 전체 어휘에서 샘플링합니다. 난수는 요청 ID, 시드, 출력 위치에서 결정되며, 기본 생성은 체크포인트에 지정된 두 EOS ID를 모두 인식합니다.

## KV 캐시와 스케줄링

- **Paged attention.** 전체 어텐션 10개 층은 요청별 페이지 테이블과 16토큰 단위 BF16 KV 캐시를 사용합니다. 프리필에서 RoPE를 적용한 K와 투영된 V를 저장합니다. 디코드에서 새 토큰의 K/V를 추가하고, 현재 위치까지 필요한 페이지를 CUDA 커널이 직접 읽습니다. 요청을 받을 때 출력 한도까지 필요한 페이지를 예약하고 완료 시 풀에 반환합니다. [페이지 예약과 반환](src/scheduler.cpp) · [캐시 쓰기와 어텐션 커널](src/kernels.cuh)
- **Chunked prefill과 연속 배칭.** 매 스텝에서 활성 요청의 디코드 토큰을 먼저 배치합니다. 남은 토큰 예산만큼 프롬프트를 처리하고, 다음 스텝에서 저장된 위치부터 이어갑니다. Gated DeltaNet 30개 층은 요청 슬롯마다 FP32 순환 상태와 인과적 합성곱 이력을 유지합니다. 슬롯을 재사용하는 새 요청은 위치 0에서 상태를 초기화합니다. [스케줄러](src/scheduler.cpp) · [모델 실행 경로](src/engine.cu)
- **MoE.** 각 층에서 토큰마다 256개 전문가 중 8개를 고르고 라우팅 가중치를 다시 정규화합니다. GPU에서 같은 전문가로 갈 토큰을 모아 16행 타일 단위로 BF16 cuBLAS 행렬곱을 수행하고, sigmoid 게이트를 적용한 공유 전문가의 출력을 더합니다. 어휘 로짓은 다음 토큰을 생성할 행에만 계산합니다.

| 옵션 | 기본값 | 의미 |
|---|---:|---|
| `--max-seqs` | 80 | 동시에 처리할 최대 요청 수 |
| `--max-batch-tokens` | 2048 | 한 스텝에서 처리할 프리필·디코드 토큰의 합계 상한 |
| `--max-context` | 4096 | 요청당 프롬프트와 최대 출력 길이의 합계 상한 |
| `--memory-fraction` | 0.94 | 가중치와 작업 버퍼를 할당한 뒤 상태 슬롯과 KV 페이지 용량을 정할 때 적용하는 GPU 메모리 예산 |
| `--moe-decode-tile` | 16 | 정확히 80개 요청으로 구성한 순수 디코드 스텝의 전문가 행렬곱 타일 행 수. 8 또는 16을 지정 |
| `--moe-exact-tiles` | 꺼짐 | 층마다 실제 전문가 타일 수를 호스트로 읽어 그 수만큼만 행렬곱을 실행. 기본 경로는 최악의 경우 타일 수로 실행 |
| `--profile-phases` | 꺼짐 | 모든 스텝에서 층별 어텐션·DeltaNet·MoE의 CUDA 이벤트 시간과 호스트 커널 투입 시간을 기록. `--metrics`가 필요 |

일반 투영과 LM 헤드는 `cublasGemmEx`, 라우팅된 전문가의 두 투영은 `cublasGemmBatchedEx`를 사용합니다. Paged attention, DeltaNet 상태 갱신, 라우팅, SwiGLU, 전문가 합산과 샘플링은 직접 작성한 CUDA 커널입니다. [호출별 연산과 퓨전 내역](worklog.md#라이브러리-커널과-퓨전)

## 검증과 벤치마크 재현

기준 로짓 생성에는 PyTorch, NumPy, safetensors, Transformers 5.22.2, Accelerate를 사용합니다. 작은 4층 모델 생성과 호스트 검사는 CPU에서 가능합니다. CUDA 수치 비교는 SM80 GPU에서, 전체 35B 검증은 A100 80 GB에서 실행했습니다. 기준 모델과 네이티브 실행기를 각각 별도 프로세스로 실행해 GPU 메모리를 재사용합니다.

```sh
python tests/reference.py tiny --model /tmp/qwen-tiny --out /tmp/qwen-tiny-reference
python tests/host.py --model /tmp/qwen-tiny
python tests/validate.py --model /tmp/qwen-tiny --reference /tmp/qwen-tiny-reference \
  --output /tmp/tiny-validation.json --test-generation

python tests/reference.py full --model model --out /tmp/qwen-reference
python tests/validate.py --model model --reference /tmp/qwen-reference --output /tmp/full-validation.json
python tools/benchmark.py --model model --output /tmp/benchmark.json
```

35B 검증에서는 동일한 토큰 이력으로 공식 HF 모델과 CUDA 실행기의 전체 어휘 로짓을 구해 `KL(HF ‖ CUDA)`를 계산합니다. 단일 요청, 혼합 배치, 순서 변경 배치에서 검사한 45건의 평균은 **0.002156**, 최대는 **0.016307**이었습니다. 벤치마크는 길이가 다른 요청 256개를 동시에 제출하고 워밍업 후 세 번 측정합니다. 매회 입력 142,827토큰과 요청별 출력 길이의 합계 133,966토큰을 검증합니다. [위치별 검증값과 전체 측정 결과](benchmarks/a100-bf16.json)

`tools/benchmark.py`에 `--moe-decode-tile 8` 또는 `16`을 주면 같은 워크로드에서 타일 크기를 비교할 수 있습니다. `--profile-moe`를 추가하면 한 회차에서 80요청 순수 디코드의 1번째, 64번째, 513번째 스텝을 골라 각 층의 같은 입력과 라우팅으로 두 타일을 재실행합니다. 결과 JSON에 전문가별 토큰 수와 패킹, gate/up 행렬곱, SwiGLU, down 행렬곱의 CUDA 이벤트 시간(ms)이 실행 순서대로 기록됩니다. [실측과 이론적 하한](benchmarks/a100-bf16-performance.md)

모든 측정 JSON의 회차마다 `step_kinds`에 스텝 유형별(80요청 순수 디코드, 그 밖의 순수 디코드, 혼합, 프리필만) 횟수와 시간이, `step_trace`에 스텝별 디코드·프리필 행 수와 경과 시간이 들어갑니다. `tools/benchmark.py --profile-phases`는 한 회차를 실행해 각 유형의 시간을 층 종류별 GPU 시간으로 나누어 출력합니다. `--moe-exact-tiles`를 주면 실제 타일 수만 실행하는 경로를 같은 워크로드로 측정합니다. [스텝 유형별 측정](benchmarks/a100-bf16-performance.md#스텝-유형별-시간과-실제-타일-수-실행)

## 로그 확인

생성 결과는 표준 출력으로, 시작 시점의 슬롯·페이지 수와 회차별 시간·처리량은 표준 오류로 나옵니다. 새 실행의 결과와 로그를 각각 파일에 저장할 수 있습니다.

```sh
./qwen35 --model model --input requests.jsonl > completions.jsonl 2> run.log
```

다른 터미널에서 로그를 보려면 `tail -n +1 -f run.log`를 실행합니다. 이미 완료된 A100 측정 로그는 `cat benchmarks/a100-run.log`로 볼 수 있습니다. [A100 실행 로그](benchmarks/a100-run.log)

16행·8행 타일 실험 로그는 저장소 루트에서 `less benchmarks/a100-moe-tiles.log`로 엽니다. 회차별 시간과 처리량은 `rg '^\[|^Trial|output tokens/s' benchmarks/a100-moe-tiles.log`로 확인할 수 있습니다. [타일 실험 로그](benchmarks/a100-moe-tiles.log) · [수치 원본](benchmarks/a100-moe-tiles.json)
