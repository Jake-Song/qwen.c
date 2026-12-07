# A100 온라인 HTTP 벤치마크 계획

같은 A100 SXM4 80GB에서 qwen.c와 vLLM의 출력 처리량, 응답 지연, 과부하 동작을 비교한다. qwen.c의 HTTP 튜닝 설정을 기준으로 **80·106·116슬롯 × MTP K=0·3 × 엔진 2종**을 교차 측정한다. K=0은 MTP off, K=3은 검증당 최대 초안 3토큰이다.

기존 HTTP 결과의 80슬롯 설정은 어텐션, 배치 한도, 메모리 한도와 MTP도 다르다. 기존 vLLM 자료는 256요청 오프라인 배치다. 두 자료는 신규 측정의 재현 확인과 실행 설정을 정하는 데 쓴다. [80슬롯 HTTP](a100-serving-80.json) · [116슬롯 HTTP](a100-serving-tuned.json) · [106슬롯 오프라인 비교](a100-vllm-106-mtp.json) · [116슬롯 오프라인 비교](a100-vast-116-400w.json)

## 설정

| 변수 | qwen.c | vLLM |
|---|---|---|
| 모델 | Qwen3.5-35B-A3B BF16, 동일 체크포인트 리비전과 토크나이저 | 동일, TP=1, 텍스트 경로, SSM 상태 FP32 |
| 슬롯 | `--max-seqs 80/106/116` | `--max-num-seqs 80/106/116` |
| MTP off / on | `--mtp-k 0` / `--mtp-k 3` | speculative 옵션 생략 / `method=mtp`, `num_speculative_tokens=3` |
| 문맥 상한 / 배치 예산 | `--max-context 4096 --max-batch-tokens 4096` | `--max-model-len 4096 --max-num-batched-tokens 4096` |
| 메모리 한도 | `--memory-fraction 0.99` | `--gpu-memory-utilization 0.99` |
| 프리필 / 스케줄링 | `--prefill-batch-min 1536`, FIFO | chunked prefill, FCFS, prefix cache 끔 |
| CUDA 그래프 | `--flash-attention --cuda-graphs 64` | `VLLM_COMPILE` + `FULL_AND_PIECEWISE`, 실제 캡처 크기와 어텐션 백엔드 기록 |
| 과부하 정책 | API 최대 256건 진행 중, 워커 대기 128건, 초과 시 HTTP 429 | API 최대 256건 진행 중, 초과 시 HTTP 503, 내부 대기 정책 기록 |

체크포인트 리비전은 `59d61f3ce65a6d9863b86d2e96597125219dc754`로 고정한다. 같은 인스턴스에서 서버를 하나씩 띄우고 GPU 전력 한도, 드라이버, CUDA, qwen.c 커밋·바이너리 해시, vLLM·PyTorch 버전을 기록한다. vLLM은 이전 비교의 0.34.0으로 시작한다. 엔진별 프리필 정책, 실제 스텝당 토큰, CUDA 그래프 설정과 메모리 산정 방식은 각 엔진의 동작으로 기록한다. [vLLM 0.34.0 실행 옵션](https://docs.vllm.ai/en/v0.34.0/configuration/engine_args/) · [vLLM MTP 설정](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/)

## 실행 순서

1. **HTTP 호환성 확인.** 두 서버에 동일한 채팅 요청을 보내고, 워크로드 20개 행 모두에서 챗 템플릿을 적용한 입력 토큰 ID 또는 입력 토큰 수를 대조한다. 템플릿과 thinking 처리의 차이를 점검하고, `delta.content`, 종료 사유, 최종 `usage`, `[DONE]`을 확인한다. 길이 제한, temperature 0, EOS 동작을 맞추고 그룹별 실제 출력 길이도 남긴다. 출력 길이가 유의미하게 다르면 완료 req/s와 출력 길이 분포를 함께 해석한다.
2. **12개 설정 기동 점검.** 각 설정에서 메모리, 유효 슬롯·KV 용량, K, 그래프 모드를 확인한 뒤 짧은 요청과 긴 요청을 모두 워밍업한다. 워밍업 중 모델 로드·초기 컴파일·그래프 캡처를 끝내고, 본 측정에서 새 컴파일이나 캡처가 발생하면 횟수와 시간을 기록한다. 기동이나 워밍업에서 OOM이 나면 해당 셀을 `OOM`으로 기록하고 원본 로그를 보존한다. 메모리 한도를 바꾸는 대조가 필요하면 같은 한도로 양 엔진을 별도 실행한다.
3. **같은 HTTP 클라이언트로 부하 sweep.** `tools/benchmark_serving.py`의 고정 간격 open-loop 방식을 양쪽에 사용한다. `benchmarks/serving-mixed.jsonl`의 짧은 요청 17개·긴 요청 3개를 같은 순서로 반복한다. 같은 호스트에서 `/v1/chat/completions`에 스트리밍 요청을 보내고, 요청 건수와 클라이언트 동시성 상한을 같게 둬 서버까지 제시한 부하가 같도록 한다. 실제 전송률과 클라이언트 발송 지연 p95도 확인한다. 각 부하를 마치면 대기·실행 요청이 0으로 돌아온 뒤 다음 부하를 시작한다. [워크로드](serving-mixed.jsonl) · [HTTP 클라이언트](../tools/benchmark_serving.py)
4. **3회 반복.** 동일한 셀을 3회 측정하고 회차별 엔진·슬롯·K 실행 순서를 섞는다. 먼저 4·8·16·32 req/s에서 전체 설정을 한 번 훑어 설정 문제와 포화 구간을 찾는다. 유효한 첫 회차 결과를 보존하고, 아래 전송률을 모두 회차별 1회씩 채운다. 명목 발송 시간은 전체 3회 합계 약 59분이다. 모델 로드, 워밍업, 마지막 요청 완료 대기 시간은 별도로 잰다.

| 전송률 (req/s) | 회차당 요청 수 | 확인할 동작 |
|---:|---:|---|
| 4 | 100 | 낮은 부하의 지연과 MTP 효과 |
| 8 | 100 | 두 서버의 지연과 처리량 변화 |
| 16 | 320 | 기존 116슬롯 튜닝 설정의 전환 구간 |
| 24 | 480 | 16~32 req/s 사이의 대기 증가 |
| 32 | 320 | 전부 완료할 수 있는지, 지연과 실효 동시성 |
| 64 | 640 | 포화 처리량, 거절과 대기열 |

기존 HTTP 결과와 저부하까지 대조할 때는 1·2 req/s를 각 100건으로 추가한다. 32·64 req/s의 대기열이 발송 종료 직전까지 계속 커지면 경계에 있는 설정만 같은 전송률의 60초 발송으로 재확인한다. 고정 요청 수 sweep 결과와 60초 발송 결과는 각각 실행 시간을 붙여 제시한다.

## 명령 예시

`MODEL`은 같은 로컬 체크포인트 디렉터리, `SLOTS`는 80·106·116 중 하나, `K`는 0 또는 3이다. 두 서버를 번갈아 같은 포트에서 실행한다.

```bash
python -m serving --model "$MODEL" --served-model-name qwen35 \
  --binary ./qwen35 --port 8000 --max-pending 256 -- \
  --flash-attention --mtp-k "$K" --max-seqs "$SLOTS" \
  --max-context 4096 --max-batch-tokens 4096 --memory-fraction 0.99 \
  --cuda-graphs 64 --prefill-batch-min 1536 --max-waiting 128
```

```bash
spec_flags=()
if [[ "$K" == 3 ]]; then
  spec_flags=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}')
fi
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name qwen35 \
  --dtype bfloat16 --tensor-parallel-size 1 --language-model-only \
  --max-model-len 4096 --max-num-seqs "$SLOTS" --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.99 --enable-chunked-prefill --no-enable-prefix-caching \
  --scheduling-policy fcfs --max-num-queued-reqs 256 --stream-interval 1 \
  --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype float32 --generation-config vllm \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  "${spec_flags[@]}"
```

```bash
python tools/benchmark_serving.py --base-url http://127.0.0.1:8000/v1 \
  --model qwen35 --workload benchmarks/serving-mixed.jsonl \
  --rate "$RATE" --requests "$COUNT" --concurrency "$COUNT" --timeout 300 \
  > "$RESULT_JSON"
```

현재 클라이언트는 실패 요청이 하나라도 있으면 JSON을 출력한 뒤 종료 코드 1을 반환한다. 포화 테스트에서 이를 확인하고 JSON과 오류 집계를 보존하며 다음 조건으로 진행한다. 본 측정 전에 공통 클라이언트에 HTTP 상태별 집계와 요청별 종료 사유·출력 토큰 수 저장을 추가한다. 이렇게 하면 응답 본문의 오류 코드 형식과 관계없이 429와 503을 셀 수 있고, 그룹별 출력 길이도 비교할 수 있다.

qwen.c의 `tools/serving_sweep.py`는 qwen.c를 띄우는 러너다. vLLM은 별도로 기동하고 같은 클라이언트로 측정한다. 서버 진단은 양쪽 `/metrics`의 실행 전후 원본과 약 1초 간격 표본을 수집한다. qwen.c 클라이언트의 `--metrics-url` 요약은 `qwen_*` 지표를 읽는다. [qwen.c 러너](../tools/serving_sweep.py) · [vLLM 지표 정의](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/metrics/loggers/)

## 결과표와 판정

| 요청률 | 엔진 | 설정 슬롯 / 실제 실행 p95·최대 | MTP K | 출력 tok/s | 완료 / 전송 | 429 / 503 / 기타 | 첫 텍스트 p50·p95 | SSE 청크 간격 p50·p95 | E2E p95 | 회차 수 |
|---:|---|---|---:|---:|---:|---:|---|---|---|---:|
| 32 | qwen.c | 116 / 측정 예정 | 3 | — | — | — | — | — | — | 0 |
| 32 | vLLM | 116 / 측정 예정 | 3 | — | — | — | — | — | — | 0 |

- **클라이언트 지표.** 출력 tok/s는 정상 완료한 SSE의 `usage.completion_tokens` 합계를 발송 시작부터 마지막 요청 종료까지의 시간으로 나눈다. 완료 req/s, 완료율, 거절·타임아웃, 짧은 요청·긴 요청별 지연도 기록한다. 각 회차의 처리량과 지연 백분위수를 보존하고 회차 중앙값과 범위를 제시한다. SSE 청크 간격은 공통 사용자 체감 지표로 쓴다. MTP에서 한 스텝의 여러 토큰이 함께 전달될 수 있으므로 서버 ITL p50·p95 및 요청별 TPOT는 엔진별 정의와 함께 표기한다.
- **스케줄러 지표.** 설정 슬롯과 실제 run/wait p95·최대, KV 용량·최소 여유, vLLM preemption, GPU 피크 메모리, MTP 검증당 초안·채택 수를 나란히 남긴다. qwen.c는 순수 프리필·혼합·순수 디코드 스텝별 행과 시간을 집계한다. vLLM도 같은 분류가 가능한 원본 이벤트를 얻은 경우 두 엔진의 스텝을 대조한다. 기존 116슬롯 오프라인에서 vLLM K=3의 실제 최대 동시 실행은 23이었다. HTTP에서도 설정 대비 실행 수가 낮으면 대기열과 KV 여유, preemption을 함께 확인한다. [116슬롯 오프라인 원본](a100-vast-116-400w.json)
- **비교 축.** 같은 엔진·슬롯에서 K=0→3, 같은 엔진·K에서 80→106→116, 같은 슬롯·K·요청률에서 qwen.c↔vLLM을 비교한다. 실제 동시성이 크게 다르면 그 차이를 포함한 서비스 성능으로 보고하고, 원인 확인이 필요하면 관측된 동시성에 맞춰 양쪽 슬롯을 제한한 대조를 따로 실행한다. 과부하에서 두 엔진의 거절 규칙이 결과를 좌우하면 같은 외부 in-flight 한도와 동일한 거절 응답을 적용한 대조도 추가한다.
- **보존할 데이터.** 셀별 명령과 버전, 3회 원시 JSON, 서버 로그, `/metrics` 원본·표본, 모델·워크로드 해시를 보존한다. `OOM`, 기동 실패, 미측정은 사유와 함께 표시한다. 가까운 처리량끼리는 회차 편차와 완료율, 지연을 보고 판단한다.
