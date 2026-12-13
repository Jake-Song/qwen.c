# S6에서 vLLM K=3이 22개 동시 실행에 머문 이유

[실험 결과](report.md) · [GDN 검증 순서](gdn-verification.md) · [실험 설계](../../docs/experiment-design-s4-s9.md#33-워크로드와-엔진-한도) · [측정 원자료](raw.tar.gz)

**Phase A에서 K=3의 실효 동시성을 제한한 주된 요인은 GDN의 초안 검증용 상태 블록이었다.** A100 80GB에서 같은 116슬롯을 지정해도 vLLM이 동시에 실행한 요청은 K=0 최대 103개, K=3 최대 22개였다. 아래 용량은 Phase A의 4,096토큰 배치 설정에 해당한다. 재시작한 Phase C의 풀 크기와 실행 수는 [서버 시작별 표](tables.md#서버-시작별-실제-자원)에 따로 기록했다.

## 실행 인자와 메모리 예산

| 항목 | vLLM | qwen.c |
|---|---|---|
| 실행 코드 | vLLM 0.34.0, 배포판의 Qwen3.5 컴파일 경로 | `2f9718d`, FlashAttention 2 |
| 최대 동시 요청 | `--max-num-seqs 116` | `--max-seqs 116` |
| 컨텍스트·배치 한도 | `--max-model-len 4096 --max-num-batched-tokens 4096` | `--max-context 4096 --max-batch-tokens 4096` |
| 엔진 메모리 예산 | `--gpu-memory-utilization 0.99` | `--memory-fraction 0.99` |
| 대기 한도 | `--max-num-queued-reqs 256` | `--max-pending 256 --max-waiting 128` |
| 캐시·상태 | `--disable-prefix-caching --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype float32` | prefix cache 끔, convolution BF16, GDN 상태 FP32 |
| K=3 | `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` | `--mtp-k 3` |
| 배치·그래프 | chunked prefill, Inductor, FULL_AND_PIECEWISE | `--prefill-batch-min 1536 --cuda-graphs 64`, mixed 그래프 끔 |

입력 512, 출력 256, TP=1, greedy, EOS 무시를 공통 적용했다. vLLM에 KV 바이트 수, GPU 블록 수 또는 별도 활성 요청 수를 강제하는 인자는 주지 않았다. `0.99`는 가중치, 런타임, 그래프와 작업 공간까지 포함하는 엔진 전체 메모리 예산이다. vLLM은 CUDA에서 본 79.25 GiB 중 78.46 GiB를 목표로 삼았다.

| vLLM 시작 로그 | K=0 | K=3 |
|---|---:|---:|
| 가중치와 PyTorch 외 할당 | 67.21 GiB | 68.84 GiB |
| 활성화 최대 사용량 | 0.73 GiB | 0.71 GiB |
| CUDA Graph 메모리 | 0.76 GiB | 0.90 GiB |
| 초기 KV 가용량 추정 | 10.53 GiB | 8.90 GiB |
| 워밍업 후 실제 KV 풀 | **413블록, 8.57 GiB** | **299블록, 6.83 GiB** |

초기 추정 이후 그래프 캡처와 워밍업을 거친다. 양쪽 모두 임시 활성화 할당을 위해 1.04 GiB를 남겼다. 아래 계산에는 `Extended KV cache to`에 기록된 최종 블록 수를 썼다. 원자료의 `logs/server-vllm-k0-b4096-p0-1797158222.log`와 `logs/server-vllm-k3-b4096-p0-1797164342.log` 첫 부분에서 실행 명령, 적용 인자, 커널과 할당을 확인할 수 있다.

## 블록 경계와 검증 위치의 차이

시작 로그의 `kv cache group sizes (4096, 4096, 4096, 1088)`에서 앞의 세 수는 GDN의 논리 블록 길이다. 마지막 수는 attention의 블록 길이다. 이 실행에서는 prefix caching을 껐고 Mamba 캐시 모드는 기본값 `none`이다. 1,088토큰 경계마다 GDN 스냅샷을 남기는 설정은 사용하지 않았다. 768토큰 요청은 그런 경계에 도달하지도 않는다.

K=3으로 확보한 GDN 상태 네 벌은 한 검증 라운드에서 읽는 확정 입력 1개와 초안 3개에 대응한다. 다음 라운드에 같은 자리를 다시 쓸 수 있다. 프롬프트가 길어질 때 경계마다 쌓이는 재사용용 체크포인트와는 수명과 용도가 다르다.

## 요청이 들어가고 대기하는 순서

1. Qwen3.5-35B-A3B 본체는 full attention 10개와 GDN 30개 레이어를 갖는다. K=3이면 MTP의 full attention 레이어가 하나 더 들어간다. 한 그룹의 크기가 K=0에서 10, K=3에서 11이 되므로 GDN은 각각 10개씩 3그룹, 11개씩 3그룹으로 묶인다. 후자는 빈 레이어 자리 3개를 패딩한다.
2. Attention은 1,088토큰 단위 블록을 쓴다. 토큰당 레이어별 KV는 K·V 2개 × KV 헤드 2개 × 헤드 차원 256 × BF16 2바이트 = 2,048바이트다. 레이어 하나의 페이지가 2.125 MiB다. 공용 풀 블록 크기는 K=0에서 21.25 MiB, K=3에서 23.375 MiB다. 입력과 출력을 합친 768토큰은 attention 블록 1개에 들어간다.
3. prefix cache를 꺼도 실행 중인 GDN 상태는 필요하다. 기본 경로는 각 GDN 그룹에 현재 상태 1개와 초안 검증용 상태 K개를 확보한다. 따라서 요청당 공용 블록 수는 `1 + 3 × (1 + K)`다. 초안이 실제로 채택되기 전에 공간을 잡는다.
4. 블록 풀은 null 블록 하나를 예약한다. 새 요청이 필요한 블록을 확보할 수 없으면 KV 관리자는 `None`을 반환하고 스케줄러는 대기열에서 새 요청을 올리는 루프를 끝낸다. 기존 요청이 완료되어 공간이 생기면 다시 시도한다. 이 경우 선점 없이도 큐가 길어진다.

| 기본 설정에서의 계산 | K=0 | K=3 |
|---|---:|---:|
| 요청당 블록 | 1 + 3 × 1 = 4 | 1 + 3 × 4 = 13 |
| 요청당 풀 점유 | 85.00 MiB | 303.875 MiB |
| 가용 블록 | 413 − 1 = 412 | 299 − 1 = 298 |
| 계산상 동시 실행 한도 | ⌊412 / 4⌋ = 103 | ⌊298 / 13⌋ = 22 |
| 실측 최대 실행 수 | **103** | **22** |
| 116개 동시 실행에 필요한 풀 크기¹ | 9.65 GiB | 34.45 GiB |

¹ 동일한 블록 배치에서 예약 블록 하나까지 더한 단순 하한이다. 추가 할당이나 그때의 처리 속도를 측정한 값은 아니다.

K=3에서 22개가 사용한 286블록은 가용 298블록의 **95.97%**다. 12블록이 남으므로 23번째 요청을 넣기에는 1블록이 부족하다. 실행 로그의 `Running: 22`, `Waiting: 94`, `GPU KV cache usage: 96.0%`가 함께 나타나는 이유다. 시작 로그의 최대 동시성 18.69는 4,096토큰을 꽉 채울 때의 추정치다. 이 계산은 attention 4블록과 GDN 12블록을 더한 뒤 예약 블록을 빼기 전의 299를 16으로 나눈다. 같은 방식으로 K=0의 시작 로그는 413 / 7 = 59.00을 표시한다.

## 같은 설정으로 재시작했을 때

배치 한도 4,096으로 다시 시작한 Phase C에서는 두 K 모두 `Directly load AOT compilation` 로그가 있었다. 메모리 프로파일도 달라졌다. 아래 표는 시작 로그의 모델 로드 크기, 가중치와 PyTorch 외 메모리의 합, 워밍업 직후 여유 공간을 GiB로 표시했다.

| K | 단계 | 모델 로드 | 가중치와 PyTorch 외 할당 | 워밍업 후 여유 | 최종 풀 블록 | 계산상 최대 실행 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A | 64.61 | 67.21 | 10.58 | 413 | 103 |
| 0 | C | 64.61 | 64.99 | 12.79 | 519 | 116 |
| 3 | A | 66.18 | 68.84 | 8.83 | 299 | 22 |
| 3 | C | 66.18 | 66.63 | 11.05 | 396 | 30 |

K=3의 요청당 블록 수는 여전히 13개다. 396블록이면 null 블록을 뺀 뒤 30개 요청을 넣고 5블록이 남는다. K=0에서는 518블록에 4블록씩 129개를 넣을 수 있으나 실행 인자의 116개 제한이 먼저 적용된다.

두 단계에서 모델 로드 크기는 같고, 가중치와 PyTorch 외 할당의 합은 약 2.2 GiB 차이가 났다. 컴파일 결과 재사용과 함께 관측한 차이다. 컴파일 캐시만 독립적으로 변경하는 대조군은 없다. 배치 한도 2,048과 8,192의 추가 실행도 실제 풀 크기와 함께 해석해야 한다.

공통 도착률은 Phase A를 마친 시점에 고정했다. 따라서 K=3에서 기준 100%는 두 엔진에 초당 5.621건을 보내는 조건이다. 재시작한 vLLM의 포화점도 정확히 이 값이라고 해석할 근거는 없다.

## qwen.c도 공용 풀을 쓰는데 차이가 나는 이유

qwen.c가 KV와 같은 풀에 넣는 GDN 데이터는 **prefix 재사용용 체크포인트**다. [활성 GDN 상태와 convolution 이력](../../src/engine.cu#L687)은 슬롯마다 따로 확보한다. [초안 검증](../../src/engine.cu#L563)에는 convolution 입력과 상태 변화량, 갱신 인자를 기록한다. [공용 풀 용량을 계산할 때](../../src/startup_profile.hpp#L29) 이미 이들에 필요한 메모리를 반영한다.

- 슬롯당 GDN 현재 상태와 이력은 `30 × (32 × 128 × 128 × 4 + 8,192 × 3 × 2)` = 64,389,120바이트, 약 61.41 MiB다. 116슬롯에 약 6.96 GiB다.
- K=3에서 위 세 개 초안 기록 배열의 슬롯당 크기는 `30 × 3 × (8,192 × 2 + 4,096 × 4 + 2 × (2,048 + 32) × 4)` = 약 4.24 MiB다. 이 값에는 MTP 가중치, 연산 버퍼와 KV가 포함되지 않는다.
- 이번 요청은 prefix cache가 꺼져 있고 1,088토큰 경계 전 끝난다. 남은 공용 풀에서 요청당 attention 블록 1개를 사용한다. qwen.c의 풀은 K=0에서 275블록, K=3에서 148블록이었고 두 조건 모두 116개 실행을 확인했다.

## 소스 확인 범위

벤치마크는 Colab에 설치한 vLLM 0.34.0(빌드 표기 `g62d4bc3c7`)을 실행했다. 로컬 저장소는 `5787df724f`였다. 원자료의 `logs/vllm-audit.json`과 `logs/gdn-audit.json`에 설치판의 버전 파일과 코드 19개의 해시 및 주요 행을 기록했다. 이 중 코드 15개는 로컬 Git 이력에서 같은 내용의 객체를 찾아 SHA-256까지 대조했다. [파일별 대조 결과](audit-provenance.json)의 revision은 각 파일의 일치 커밋이다. 아래 표는 설치판과 로컬 체크아웃의 위치를 구분한다.

| 코드 경로 | 배포판 0.34.0의 위치 | 로컬 vLLM에서 확인한 대응 코드 |
|---|---|---|
| MTP full attention | `qwen3_5_mtp.py:121–123` | [MTP 레이어](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/model_executor/models/qwen3_5_mtp.py#L107-L110) |
| GDN 그룹 크기 | `kv_cache_planning.py:567–588` | [그룹 계산](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/v1/core/kv_cache_planning.py#L390-L411) |
| 검증용 블록 수 | `mamba/abstract.py:94–98` | [초안 개수 전달](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/model_executor/layers/mamba/abstract.py#L103-L125) |
| 블록 요구량과 할당 | `single_type_kv_cache_manager.py:1718–1725, 1806–1811` | [요구량](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/v1/core/single_type_kv_cache_manager.py#L2274-L2279) · [실제 할당](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/v1/core/single_type_kv_cache_manager.py#L2351-L2357) |
| null 블록 | `block_pool.py:164` | [풀 초기화](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/v1/core/block_pool.py#L164) |
| 새 요청 대기 | `kv_cache_manager.py:605–609`, `scheduler.py:1497–1523` | [부족 판정](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/v1/core/kv_cache_manager.py#L638-L653) · [스케줄러](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/v1/core/sched/scheduler.py#L1563-L1589) |

두 버전 사이에 Mamba 캐시 설정과 할당 인터페이스가 바뀌었다. 배포판에서 `use_replayssm`은 기본값 false였고 이번 명령에서도 켜지 않았다. 로컬 버전의 [Qwen GDN ReplaySSM 검사](https://github.com/vllm-project/vllm/blob/5787df724f/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1113-L1121)는 speculative decoding을 명시적으로 거부한다. 이 옵션을 켜면 K=3 성능이 개선된다고 단정할 수 없다. 기본 설정의 관측값을 vLLM 전체 버전이나 다른 문맥 길이, 상태 정밀도의 한계로 일반화하지 않는다.
