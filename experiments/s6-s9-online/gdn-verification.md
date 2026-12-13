# GDN 초안 검증에서 되돌아갈 상태를 관리하는 방법

[실험 결과](report.md) · [vLLM 실행 용량 분석](vllm-capacity.md)

K=3에서 qwen.c는 마지막 확정 입력을 처리한 GDN 행렬 한 벌과 초안별 갱신에 필요한 벡터를 저장한다. 다음 스텝에서 채택된 초안만큼 갱신을 다시 적용한다. 이번 vLLM은 네 입력을 읽은 뒤의 행렬을 각각 저장하고 다음 스텝에 필요한 행렬 하나를 선택한다.

이 문서는 S6의 Qwen3.5-35B-A3B, greedy, prefix cache 끔, GDN recurrent state FP32 설정을 기준으로 한다. 저장 위치는 코드 분석으로 확인했으며 커널별 읽기·쓰기 바이트나 재적용 시간은 별도 프로파일링하지 않았다.

여기서 GDN 상태를 갱신하는 주체는 **초안을 검증하는 본 모델의 GDN 30개 레이어**다. [MTP 헤드의 추가 레이어](https://github.com/vllm-project/vllm/blob/dd5f5eebd7/vllm/model_executor/models/qwen3_5_mtp.py#L120-L126)는 full attention을 사용한다. 초안 토큰을 제안할 때는 MTP 헤드의 KV를 쓰고, 그 토큰들을 본 모델에 통과시킬 때는 잘못된 초안의 영향을 다음 GDN 상태에서 제외할 수 있어야 한다.

## 한 요청의 두 스텝

직전에 출력한 확정 토큰 A를 본 모델에 다시 입력해야 다음 토큰을 예측할 수 있다. MTP가 이어질 토큰으로 B, C, D를 제안했다고 하자. 아래에서 S(A), S(AB) 등은 각 입력을 읽고 난 직후의 GDN 행렬이다. 표에 앞선 프롬프트와 생성 이력은 생략했다.

| 본 모델 입력 | 갱신된 행렬 | 본 모델의 다음 토큰 예측 | 결과 |
|---|---|---|---|
| A | S(A) | B | 초안 B 일치 |
| B | S(AB) | C | 초안 C 일치 |
| C | S(ABC) | X | 초안 D 불일치, X 확정 |
| D | S(ABCD) | Y | 잘못된 이력에서 나온 Y 폐기 |

본 모델은 한 번의 검증에서 네 행을 모두 처리한다. GDN 점화식은 입력 순서대로 진행한다. 사용자에게 새로 보낼 토큰은 **B, C, X**다. X는 방금 예측했으므로 아직 본 모델이 읽지 않았다. 다음 검증 입력은 X와 그 이후의 새 초안들이고, 시작 상태는 **S(ABC)**다. D와 Y를 버리는 작업에 행렬의 역연산은 필요 없다.

| 채택한 초안 수 | 이번 출력 | 다음 스텝 시작 상태 | qwen.c 갱신 재적용 수 | vLLM의 num_accepted_tokens / 읽을 인덱스 |
|---:|---|---|---:|---:|
| 0 | 교정 토큰 | S(A) | 0 | 1 / 0 |
| 1 | B와 교정 토큰 | S(AB) | 1 | 2 / 1 |
| 2 | B, C와 교정 토큰 | S(ABC) | 2 | 3 / 2 |
| 3 | B, C, D와 추가 예측 토큰 | S(ABCD) | 3 | 4 / 3 |

출력 길이 한도에 여유가 있어 검증을 계속하는 경우다. 종료하면 다음 스텝을 준비할 필요 없이 자원을 돌려준다.

## qwen.c의 슬롯과 갱신 기록

슬롯은 스케줄러가 요청에 배정하는 상태 저장 위치다. [배치 생성 코드](../../src/scheduler.cpp#L543)는 이 위치와 한 스텝에서 처리할 행 수를 따로 관리한다. 첫 prefill에서 512행, 이후 검증에서 최대 4행을 쓰더라도 같은 슬롯을 유지한다. 슬롯이 있는 요청도 prefill이 잠시 보류되면 이번 스텝에 0행을 쓸 수 있다. 대기 중인 미입장 요청은 슬롯이 없다. 메모리 선점 시에는 상태를 내려놓을 수 있으며 이번 측정의 선점 수는 결과에 따로 기록했다.

### 갱신을 작은 벡터로 저장할 수 있는 이유

값 차원을 행, 키 차원을 열로 하는 한 값 헤드의 상태를 S라고 하자. GDN은 정규화된 키 k, 값 v, 감쇠값 g, 갱신 게이트 β를 이용해 다음과 같이 계산한다.

```text
D = g × S
Δ = β × (v − D k)
S' = D + Δ kᵀ
출력 = S' q
```

128×128 행렬을 갱신할 때 길이 128인 Δ와 k의 외적을 더한다. 예를 들어 한 원소의 이전 값이 0.2이고 g = 0.9, Δ의 해당 성분이 −0.1, k의 해당 성분이 0.5라면 새 값은 0.9 × 0.2 − 0.1 × 0.5 = 0.13이다. 이 식에 들어가는 g는 [감쇠 계수로 변환한 값](../../src/kernels.cuh#L1057-L1060)이다.

재적용할 때는 이미 기록한 g, Δ, k를 사용하므로 Δ를 구하기 위한 행렬·벡터 곱이나 기존 토큰의 projection과 MoE를 다시 계산할 필요가 없다. 다만 채택된 토큰마다 행렬의 모든 원소에 감쇠와 외적 덧셈을 적용하는 연산은 남는다. vLLM에서는 다음 스텝에 선택된 행렬을 바로 읽을 수 있는 대신 이전 스텝에 후보 행렬들을 저장한다.

1. [메모리 할당](../../src/engine.cu#L563)에서 초안 3개의 convolution 입력, Δ, k와 g를 저장할 공간을 만든다. 헤드 32개가 키 헤드 16개를 두 개씩 공유한다.
2. [검증 커널](../../src/kernels.cuh#L1169)이 A를 읽으면 행렬을 슬롯의 영구 버퍼에 쓴다. B, C, D는 레지스터에서 누적해 각각의 출력을 내고, 해당 입력에서 계산한 Δ를 `state_changes`, k와 g를 `state_factors`에 쓴다. 두 구간을 교대로 사용하는 배열은 `state_factors`다. 모든 기록 배열이 이중으로 할당되는 것은 아니다.
3. [결과 대조](../../src/scheduler.cpp#L629)에서 처음 일치하지 않은 위치의 본 모델 토큰까지 출력한다. 위 예는 `emitted=3`, `accepted_drafts=2`다. `accepted_journal`은 읽어야 할 직전 기록 위치를 가리킨다.
4. [다음 검증](../../src/kernels.cuh#L1142)에서 커널이 S(A)를 읽고 B와 C의 g, Δ, k로 두 번 갱신한다. 레지스터에 만들어진 S(ABC)로 X를 계산한다. D의 기록은 읽지 않는다. 다음 실행이 미뤄져도 채택된 기록은 슬롯에 남는다.
5. [Convolution](../../src/kernels.cuh#L830)은 길이 4인 커널에 필요한 직전 입력 세 개를 유지한다. A까지 읽은 이력과 초안별 원래 projection 입력을 담은 `conv_journal`에서 채택 수만큼 이동한다. 예를 들어 기존 이력이 [P,Q,A]이고 기록이 [B,C,D]라면 다음 이력은 [A,B,C]다.

왜 `state_factors`에만 두 구간이 필요할까? 여러 CUDA 워프가 값 차원별로 나뉘어 같은 키와 감쇠값을 읽는다. 먼저 계산을 마친 워프가 다음 초안의 키를 같은 곳에 쓰면 다른 워프가 읽고 있던 값이 바뀔 수 있다. [스케줄러](../../src/scheduler.cpp#L543-L553)는 직전에 채택된 기록과 새로 쓸 기록의 위치를 분리한다. 반면 Δ는 값 헤드와 값 차원별로, convolution 기록은 채널별로 자신이 쓸 위치를 먼저 읽고 나서 덮어쓴다.

마지막 검증에 남은 출력 예산이 적으면 새 초안 수가 줄어들 수 있다. 이때도 [직전 채택분이 있으면](../../src/engine.cu#L1475) 갱신 재적용 경로를 사용한다. 이번에 새로 검증할 초안이 0개인 경우까지 포함한다.

## vLLM의 검증 위치별 행렬

1. GDN 그룹마다 K+1개의 상태 블록을 확보한다. 이번 모델은 3그룹이다. 블록 테이블에서 한 요청의 [검증 위치별 인덱스](https://github.com/vllm-project/vllm/blob/aac1b2a4f3/vllm/v1/attention/backends/gdn_attn.py#L463-L485)를 얻는다. 위치별 블록 ID가 물리적으로 연속일 필요는 없다.
2. 예를 들어 한 그룹의 인덱스가 [17,41,52,88]이면 첫 입력 A를 처리한 행렬은 17, B까지는 41, C까지는 52, D까지는 88에 쓴다. [CUDA 커널의 저장 경로](https://github.com/vllm-project/vllm/blob/5787df724f/csrc/gdn/fused_gdn_decode_kernel.cu#L367-L380)가 각 입력의 인덱스를 사용한다.
3. 다음 호출에서 [출력 개수로 갱신된 카운터](https://github.com/vllm-project/vllm/blob/aac1b2a4f3/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L489-L500)는 3이다. [CUDA 커널의 시작 위치](https://github.com/vllm-project/vllm/blob/5787df724f/csrc/gdn/fused_gdn_decode_kernel.cu#L210-L215)는 `state_indices[3 − 1]`로 선택한 52번이다. S(ABC)에서 시작해 X를 처리한다. 잘못된 경로인 88번은 선택되지 않으며 검증 공간은 이후 덮어쓸 수 있다.
4. [Convolution](https://github.com/vllm-project/vllm/blob/690364833e/vllm/model_executor/layers/mamba/ops/causal_conv1d.py#L857-L893)은 첫 번째 블록을 가리키며 [길이 3의 이력에 K개만큼 여분](https://github.com/vllm-project/vllm/blob/750cad1973/vllm/model_executor/layers/mamba/mamba_utils.py#L279-L301)을 둔다. 예를 들어 [P,Q,A,B,C,D]에서 다음 시작 지점을 `num_accepted_tokens − 1`인 2만큼 이동하면 [A,B,C]를 얻는다. GDN 행렬을 고르는 동작과 convolution의 이력 이동은 별도다.

실제 vLLM 0.34.0의 GDN 모듈은 [이 소스](https://github.com/vllm-project/vllm/blob/8bb1147817/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2320-L2389)와 해시가 일치했다. 실행 로그에는 `GDN spec decode kernel: cuda`가 기록됐다. [최적화 경로](https://github.com/vllm-project/vllm/blob/8bb1147817/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2493-L2512)는 prefill이 없는 등 조건을 만족해야 한다. 위 CUDA 소스 링크는 로컬 체크아웃에서 읽기와 쓰기를 확인한 예다.

혼합 스텝에서 [일반 경로의 검증 분기](https://github.com/vllm-project/vllm/blob/8bb1147817/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1967-L1990)는 `fused_sigmoid_gating_delta_rule_update`를 호출한다. 이 [Triton 커널](https://github.com/vllm-project/vllm/blob/626c90b2d5/vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py#L102-L166)도 선택한 상태 하나에서 시작하고 입력 위치별로 각각 행렬을 저장한다. 관련 Python 소스는 설치판과 [해시를 대조](audit-provenance.json)했다. 설치된 CUDA 바이너리와 로컬 소스의 일치 여부나 각 경로의 호출 비중은 별도로 추적하지 않았다.

## 한 요청당 메모리

| 기준 | qwen.c | vLLM K=3 |
|---|---:|---:|
| FP32 recurrent 행렬 한 벌, 30 × 32 × 128 × 128 | 60 MiB | 60 MiB |
| 초안 3개용 추가 공간 | 변경 기록 4.24 MiB, 초안 convolution 포함 | 행렬만 180 MiB 추가 |
| convolution·패딩 포함 GDN 전체 | 현재 상태 61.41 + 변경 기록 4.24 = 65.65 MiB | 12 풀 블록 × 23.375 = 280.50 MiB |
| 해당 요청의 attention KV | 23.375 MiB | 23.375 MiB |

qwen.c에서 레이어별 초안 공간은 `conv_journal` 49,152바이트, `state_changes` 49,152바이트, `state_factors` 49,920바이트다. 30개 레이어에 4,446,720바이트다. vLLM의 280.50 MiB에는 행렬 240 MiB와 convolution용 공간 및 패딩이 포함된다. 가중치와 공통 작업 공간은 제외했다. 이 수치는 할당 크기이며 HBM 전송량을 나타내지 않는다.

여기서의 상태는 현재 요청의 검증에 쓴다. 과거 프롬프트를 다른 요청에서 재사용할 GDN 경계 체크포인트는 이번 S6 양쪽 모두 저장하지 않았다.
