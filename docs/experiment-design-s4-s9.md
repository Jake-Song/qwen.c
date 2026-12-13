# S5 · S4 · S6~S9 상세 실험 설계

[실험 설계](./experiment-design.md) §5의 2~4순위 실험을 바로 실행할 수 있도록 구체화한 문서입니다. 실험마다 판별할 질문, 원자료에서 이미 확인한 사실, 가설별 예측, 측정 매트릭스, 판정 기준과 후속 조치를 순서대로 정리합니다.

- 관련 문서: [실험 설계](./experiment-design.md) · [레이어 세분화](./performance-layers.md) · [벤치마크 설계](./benchmark-design.md) · [S1 결과](../experiments/s1-layer9/report.md) · [P5 결과](../experiments/p5-moe256-bf16qk-attnvec/report.md)

---

## 0. 공통 전제

### 0.1 기준선 갱신: HEAD 재측정(R-base)을 먼저 한다

§5의 수치(`67.2%` vs `79.5%`, `-15.1%` → `-2.4%`)는 지연 할당 측정(`31567dd`, [보고서](../benchmarks/vast-a100-pi-coding-lazy-kv.md))에서 나왔습니다. 그 뒤 공용 캐시 풀 측정(`3004080`, [집계](../benchmarks/a100-pi-coding-shared-pool.json))이 있었습니다. 이어진 P0~P5 커널 최적화로 qwen.c는 S1 9개 케이스 전부에서 vLLM보다 빨라졌습니다. 디코드 B=1에서는 `5.81` vs `6.43 ms`, B=80에서는 `23.84` vs `25.56 ms`였습니다.

P0~P5와 캐시 정책 변경을 적용한 [`20a7e0b`의 Pi 재측정](../benchmarks/vast-a100-pi-coding-sparse.md)에서 qwen.c는 동시 4세션 네 번 모두 Phase 0 예측과 같은 470,016토큰을 재사용했습니다. 이 측정은 기본 풀 크기와 sparse 정책으로 `serial`, `sessions4`, `burst96`을 실행했습니다. 아래 R-base의 상한 16 대조군과 `burst32-fixed`는 별도 측정이 필요합니다.

공용 풀 측정의 Pi 결과(A100-SXM4-80GB, 2회 합산)입니다. 채택률은 채택된 초안 토큰 수를 제안한 초안 토큰 수로 나눈 값입니다.

| 부하 | K | qwen.c tok/s | vLLM tok/s | 차이 | 캐시 재사용 (qwen.c · vLLM) | 초안 채택률 (qwen.c · vLLM) |
|---|---:|---:|---:|---:|---:|---:|
| 단일 순차 | 0 | 89.63 | 109.57 | -18.2% | 16.1% · 16.1% | – |
| 단일 순차 | 3 | 121.27 | 136.99 | -11.5% | 16.1% · 16.1% | 86.8% · 85.1% |
| 동시 4세션 | 0 | 199.09 | 234.35 | -15.0% | 73.0% · 79.5% | – |
| 동시 4세션 | 3 | 305.70 | 323.48 | -5.5% | 74.7% · 79.5% | 89.1% · 88.7% |
| 96요청 버스트 | 0 | 216.70 | 289.82 | -25.2% | 38.8% · 48.7% | – |
| 96요청 버스트 | 3 | 314.90 | 412.14 | -23.6% | 35.0% · 52.9% | 86.7% · 91.2% |

세 실험 모두 HEAD(`b8ac5b2`)에서 같은 Pi 매트릭스({qwen.c, vLLM} × K∈{0, 3} × {`serial`, `sessions4`, `burst96`, `burst32-fixed`} × 2회)를 먼저 측정합니다. 이를 **R-base**라 부르고, S5의 상한 16 대조군과 S4의 온라인 확인 데이터로 함께 씁니다.

### 0.2 공통 통제 조건

[실험 설계 §1](./experiment-design.md#1-공통-통제-조건-control-variables)에 아래 조건을 더합니다.

- 측정 전 `nvidia-smi --query-gpu=power.limit,power.default_limit`로 400 W를 확인합니다. 전력 한도가 낮게 묶인 호스트는 교체합니다.
- qwen.c는 커밋과 실행 소스 SHA-256을, vLLM은 0.34.0과 의존 패키지 버전을 기록합니다.
- 캐시 상태가 결과에 영향을 주는 실험(S5, R-base)은 조건·프로파일·회차마다 서버를 새로 띄웁니다. I9를 구현하면 초기화 명령으로 대신합니다.
- 반복은 최소 2회, 오프라인 마이크로벤치는 3회입니다. 회차 간 편차보다 작은 엔진 간 차이는 "차이 없음"으로 판정합니다.
- 결과는 `experiments/s5-layer6/`, `experiments/s4-layer7/`, `experiments/s6-s9-online/`에 `report.md`, `results.json`, 원자료 tar.gz로 남깁니다.

### 0.3 필요한 계측 (정책 불변, 기본값은 꺼짐)

| ID | 위치 | 내용 | 사용 |
|---|---|---|---|
| I1 | `src/scheduler.cpp`, `src/serving.cpp`, `src/main.cpp` | `--prefix-trace FILE`: 조회·저장·퇴출 이벤트를 JSONL 파일로 기록. stdout 프로토콜과 분리 | S5 |
| I2 | `src/scheduler.cpp` `finish_mtp`, `src/serving.cpp` `Worker::step` | MTP 단계별 시간: verify 스텝, 초안 깊이별 `engine.draft()` 시간·행 수·그래프/직접 실행 횟수. `stats.mtp.seconds`와 오프라인 `step_trace` 열로 노출 | S4 |
| I3 | `src/engine.cu`, `src/serving.cpp` (`-DQWEN_NVTX`) | NVTX 범위 `read`, `schedule`, `step`, `draft[d]`, `emit` | S4, S7 |
| I4 | `serving/app.py`, `serving/worker.py`, `serving/metrics.py`, `tools/pi_coding/qwen_server.py` | API 계측: 템플릿 렌더 시간과 스레드 대기, 디토크나이즈·툴 파서 누적 시간, submit→accepted 지연, 워커 flush→API 수신 지연. 마지막 항목은 워커 옵션으로 스텝마다 `{"type":"step","t":…}` 한 줄을 보내 같은 호스트의 `CLOCK_MONOTONIC`으로 비교하며, `worker.py`가 이 이벤트를 받도록 함께 수정 | S7~S9 |
| I5 | `serving/app.py` | `/v1/completions`: `prompt`에 토큰 ID 배열을 받는 진입점 | S8 (R2) |
| I6 | `serving/app.py`, `tools/pi_coding/qwen_server.py` | `--sse-coalesce`: 큐에 이미 도착한 같은 요청의 토큰을 SSE 이벤트 하나로 병합 | S9 |
| I7 | `tools/worker_bench.py` (신규) | `qwen35 --serve`에 JSONL을 직접 쓰는 폐루프 드라이버. 요청별 submit·accepted·admitted·첫 토큰·끝 시각 기록 | S4, S7 |
| I8 | `tools/prefix_sim.py`, `tools/prefix_attrib.py` (신규) | qwen.c 캐시 정책 시뮬레이터와 미스 원인 귀속 | S5 |
| I9 | `src/serving.cpp`, `serving/app.py` (선택) | 유휴 상태에서만 받는 `reset_prefix_cache` 명령 | S5 |
| I10 | `tools/pi_coding/replay.py` | `burst32-fixed` 프로파일, 출력 길이 고정 재생(턴별 `max_tokens`와 EOS 무시) | S5, R-base |

계측을 끈 빌드는 기존과 같은 출력을 내야 합니다(`tests/prefix_cache.py --check-logits`, `tests/serving.py`). 계측을 켠 상태에서도 출력 ID가 같아야 하고, B=1과 B=32 디코드 스텝 시간 증가는 0.5% 이내여야 합니다.

---

## 1. S5 — Prefix 캐시: 상한 16인가, 공용 풀 퇴출인가 (2순위)

### 1.1 판별할 질문

동시 4세션의 캐시 재사용 차이(`73.0%` vs `79.5%`)가 아래 네 원인 중 무엇에서 오는지 정책 코드를 바꾸기 전에 판별합니다.

1. **GDN 그룹당 상한**: 그룹의 LRU 항목이 `--prefix-cache` 값(16)에 닿으면 가장 오래된 항목을 퇴출합니다. [`save_prefix`](../src/scheduler.cpp#L357-L363)
2. **공용 풀 용량과 회수 순서**: 새 블록은 free queue 앞(미해시 블록, 그다음 오래 대기한 해시 블록)에서 가져오고, 해시 블록이면 그 자리에서 퇴출합니다. [`allocate_block`](../src/scheduler.cpp#L168-L175) 빈 블록이 하나도 없으면 GDN 저장을 건너뜁니다. [L364-L365](../src/scheduler.cpp#L364-L365)
3. **조회 시점**: 요청이 슬롯에 들어오는 순간 한 번만 조회합니다. [`admit` → `start_slot`](../src/scheduler.cpp#L251-L280) 함께 입장한 요청은 서로 아직 계산 중인 공유 prefix를 쓰지 못합니다.
4. **MTP 가드(K=3)**: attention 항목은 구간 다음 토큰까지 일치해야 적중합니다.

### 1.2 원자료 재분석으로 이미 확인한 사실 (`3004080`, GPU 불필요)

- **qwen.c 12개 실행 모두 attention 퇴출이 0회**였습니다. GDN 퇴출 수는 세 그룹이 항상 같았습니다(동시 4세션 K=0 178회, K=3 160회, 2회 합계). 상한에 따른 LRU 퇴출이 세 그룹에서 같은 순서로 일어날 때 나오는 형태입니다.
- 풀 크기는 qwen.c 20,128페이지 = **296블록**(K=0 6,595,543,040바이트), vLLM **387블록**(8.05 GiB)입니다. 두 엔진 모두 1,088토큰 블록과 4개 그룹(attention 1 + GDN 3)을 썼습니다. 같은 `memory_fraction 0.96`에서 qwen.c 블록이 23.5% 적습니다.
  - 이 차이는 메모리 회계가 아니라 풀 크기 계산식에서 나왔습니다. 당시 qwen.c는 prefix 캐시를 켜도 풀을 `슬롯 수 × 요청당 블록 + 상한 × GDN 그룹` = 8 × 31 + 16 × 3 = 296블록에서 잘랐습니다(변경 전 [`PoolLimits::fit`](../src/startup_profile.hpp)).
  - 같은 실행의 시작 로그(`free before/after`)로 어림하면 K=0은 약 490블록, K=3은 약 370블록까지 잡을 수 있었습니다. 총 메모리를 81,920 MiB로 가정하고 슬롯 GDN 상태 8 × 30층 × 2,146,304바이트를 뺀 값입니다.
- 상한 16의 최대 점유를 어림하면 GDN 3×16 = 48블록, 활성 KV 4요청 × 최대 14블록 = 56블록, 8세션 prompt 체인의 attention 블록 최대 112블록으로 합계 216블록입니다. 활성 블록과 캐시 블록은 겹치므로 실제 점유는 더 작습니다. **상한 16에서는 풀 압박이 없고**, 상한 32(합계 264블록)까지도 없어야 합니다. 압박은 상한 64(합계 360블록) 부근부터 생길 수 있습니다. 이 값은 상한 추정이며, Phase 0 시뮬레이션에서는 상한이 없어도 296블록에서 풀 퇴출이 한 번도 없었습니다.
- vLLM의 동시 4세션 재사용 토큰은 4개 실행(2회 × K 2종) 모두 **468,928**이었습니다. 턴별 입력 길이로 근사한 prompt-only 이론 상한(471,104)보다 2블록 적고, 79턴 중 77턴이 이론값과 같습니다. vLLM은 사실상 이론 상한에 있습니다.
- qwen.c의 손실은 회차마다 **4~8개 턴에 몰려 있고**, 손실 턴은 각각 6~10블록, 즉 이전 턴 prefix의 대부분을 잃었습니다. 예를 들어 K=0 1회차에서 `flashtext-1/4`는 8블록, `schedule-2/9`는 10블록을 잃었습니다. 회차별 순손실은 14~54블록(15,232~58,752토큰)이고 손실 턴은 회차마다 다릅니다. 한 세션의 경계 체인 전체가 LRU 앞쪽에서 함께 밀려난 모양입니다.
- 첫 턴의 공통 시스템 prefix 1블록 손실은 회차당 qwen.c 1~2건, vLLM 1건입니다. 동시에 시작한 세션에서 생기는 조회 시점(가설 H3) 사례입니다.
- 단일 순차는 GDN 퇴출이 106회인데도 재사용률이 vLLM과 같습니다(16.1%). 퇴출 횟수만으로는 손실을 판단할 수 없으므로 Phase 1에서 미스마다 원인을 귀속합니다.

### 1.3 가설과 예측

| 가설 | 메커니즘 | 상한을 올릴 때의 예측 | 판별 신호 |
|---|---|---|---|
| **H1 상한** | 다른 세션의 새 경계가 LRU 16칸을 채워 한 세션의 가장 깊은 경계를 밀어냄 | 상한 32에서 sessions4 재사용이 vLLM(468,928) ±2블록에 도달하고 GDN 퇴출이 거의 사라짐. attention 퇴출은 계속 0 | 상한 16 손실 토큰 중 `cause=cap` 비중 |
| **H2 풀 정책·용량** | 296블록 풀에서 free queue 회수 순서가 아직 필요한 블록을 먼저 회수 | 상한 64 이상에서 `cause=pool` 퇴출이 생기고 재사용이 정체되거나 다시 떨어짐. vLLM과 블록 수를 맞췄을 때 차이가 남는지가 핵심 | `cause=pool` 퇴출, `skip_no_free` |
| **H3 조회 시점** | 함께 입장한 요청이 서로의 공유 prefix가 저장되기 전에 조회 | 상한과 무관하게 버스트에서만 손실. 손실이 첫 입장 무리에 몰림 | 조회 시점에는 없었고 다른 요청의 prefill로 뒤늦게 저장된 경계 |
| **H4 MTP 가드** | K=3에서 attention 항목의 다음 토큰 불일치 | K=3에서만 손실 | 조회 이벤트의 `why=guard` |

상한을 올린다고 항상 좋아지지는 않습니다. 3 × 상한이 남는 풀 블록을 넘으면 중간 경계의 GDN 상태가 attention 블록을 밀어낼 수 있습니다. 재사용 곡선의 최대점이 최적 상한입니다.

### 1.4 Phase 0 — 오라클과 정책 시뮬레이터 (GPU 불필요)

1. `qwen_server.py`의 `prompt_ids()`와 같은 토크나이저로 79턴을 토큰화하고 `tokenized_trace_sha256 = 09967d95…`을 확인합니다.
2. 요청별 prompt-only 이론 상한 $O(r)$을 계산합니다. $O(r)$은 $r$보다 먼저 입장한 prompt와 일치하는 가장 긴 1,088토큰 경계의 길이이며, 마지막 prompt 행 하나는 남깁니다. qwen.c는 prompt 구간의 경계만 저장하므로 이 값이 기준입니다. vLLM의 턴별 실측이 $O(r)$과 같은지 확인합니다.
3. [`tools/prefix_sim.py`](../tools/prefix_sim.py)로 qwen.c 정책을 재현합니다. 다음을 모두 포함합니다.
   - 그룹별 LRU와 상한
   - 296블록 공용 풀과 free queue 순서(미해시 블록은 앞, 해시 블록은 뒤, 깊은 블록 먼저)
   - 실행 중 요청의 블록 보유
   - 세 GDN 그룹과 attention 연속 적중을 모두 만족하는 가장 깊은 경계 선택
   - K=3 가드
   - `build_batch`의 배치 규칙(디코드 먼저, 입장 순서대로 2,048행, 경계에서 청크 절단)

   스텝 시간과 API 지연은 실측 TTFT에 맞춘 선형 모델로 정합니다. 클라이언트는 폐루프로 재생해, 앞 요청이 끝난 뒤 실측 간격을 두고 다음 턴을 보냅니다.
4. **합격 기준**: 처음에는 공용 풀 원자료의 sessions4 실행 4개(상한 16)에서 턴의 95% 이상을 정확히, 합계를 ±2블록 이내로 재현하는 것을 기준으로 삼았습니다. 그러나 상한 16은 경계선에 있어 작은 타이밍 차이가 퇴출 연쇄로 번집니다. 그래서 기준을 다음 세 가지로 바꿨습니다.
   - 실측 상태로 보정하며 입장마다 예측하는 한 단계 예측의 일치율이 95% 이상
   - GDN 퇴출 수가 실측과 일치
   - 지터를 준 타임라인 분포가 실측 4회를 포함

   Phase 1의 추적 로그가 생기면 실제 이벤트 순서로 다시 검증합니다.
5. **반사실 스윕**: 상한 {8, 12, 16, 20, 24, 32, 48, 64, ∞} × 풀 {120, 150, 200, 250, 296, 387} × 정책 {현행 LRU, 체인의 가장 깊은 경계만 보존}을 돌립니다. 곡선의 무릎 앞뒤 두 점을 Phase 2의 GPU 측정점에 추가합니다.

**결과** ([Phase 0 보고서](../experiments/s5-layer6/phase0.md)):

- **검증**: 한 단계 예측이 316번 입장 중 305번(96.5%) 일치했고, GDN 퇴출 수는 실측과 실행당 1~3회 차이였습니다. 단일 순차는 4회 모두 16/16 일치했습니다. 지터 80개 타임라인의 상한 16 재사용(376,448~462,400토큰)이 실측 4회(410,176~453,696토큰)를 포함합니다.
- **상한 곡선**: 재사용 비율은 상한 16 73.7%, 20 78.4%, 24 79.5%, 32 이상 79.7%(이론 상한, vLLM 실측 79.5%)입니다.
- **풀 크기**: 120~387블록에서 결과가 같습니다. sessions4의 손실은 H1(상한)으로 설명되고, H2(풀)는 기각됩니다.

### 1.5 Phase 1 — 퇴출 추적 로그 (I1)

이벤트는 한 줄 JSON이고 스텝 번호 `s`와 단조 시각 `t_us`를 포함합니다.

| 이벤트 | 기록 위치 | 필드 |
|---|---|---|
| `lookup` | `start_slot` | 요청 ID, prompt 길이, 키 수, attention 연속 적중 깊이, 최종 적중 깊이, 더 깊은 후보가 실패한 사유(`gdn_missing{g}`, `attn_missing`, `guard`) |
| `save` | `save_prefix` | 요청, 경계 깊이, 그룹, 블록 ID, `new` / `touch` / `skip_no_free` |
| `evict` | `save_prefix`(상한), `allocate_block`(풀) | 그룹, 경계 깊이, 키 해시, 블록 ID, `cause=cap` 또는 `cause=pool`, 생성 후와 마지막 접근 후 경과(스텝, 초), 누적 적중 수 |
| `pool` | 값이 바뀐 스텝 | `free_count`, `free_unhashed`, 그룹별 보유 블록, 활성 요청 블록 |

`PrefixKey`에 경계 깊이를 저장해 부모 체인을 따라가지 않고 기록합니다. 로그는 별도 파일에 버퍼링하고 스텝 끝에서 flush합니다.

**미스 원인 귀속** (`tools/prefix_attrib.py`): 요청 $r$을 조회할 때 이미 한 번이라도 저장된 가장 깊은 경계를 $D^*(r)$, 실제 적중 깊이를 $D(r)$이라 하면 손실 토큰은 $(D^* - D) \times 1088$입니다. 이 손실을 경계 $D^*$를 쓸 수 없게 만든 마지막 이벤트에 귀속합니다. 범주는 상한 퇴출, 풀 퇴출(그룹별), `skip_no_free`, attention 블록 퇴출, `guard`, 동시 계산 중(조회 뒤에 저장, H3)입니다. 범주별 합계가 손실 합계와 일치하는지 확인합니다.

### 1.6 Phase 2 — 그룹별 상한 제거 효과 (GPU)

Phase 0 결과에 따라 GDN 그룹별 상한을 없애고, prefix 캐시를 켜면 풀을 메모리 기준으로 잡도록 바꿨습니다. `--prefix-cache`는 값을 받지 않고, `--kv-blocks N`이 풀을 N블록으로 제한합니다. 저장할 경계를 줄이는 정책(vLLM `prefix_cache_retention_interval=0` 방식)은 이 측정 결과를 보고 정합니다. 상한 스윕 대신 아래 조건을 비교합니다.

| 조건 | 커밋 · 옵션 | 비교 |
|---|---|---|
| A 대조 | `a4e8d3f`, `--prefix-cache 16` (296블록) | R-base와 공유 |
| B 상한만 제거 | 상한 제거 커밋, `--prefix-cache --kv-blocks 296` | A→B: 상한 효과(H1). Phase 0 예측은 sessions4 470,016토큰 |
| C 기본값 | 상한 제거 커밋, `--prefix-cache` | B→C: 풀 크기 효과. 시작 로그의 블록 수를 기록(어림 K=0 약 490, K=3 약 370) |
| D 선택 | 상한 제거 커밋, `--prefix-cache --kv-blocks 387` | vLLM과 블록 수 일치(3a) |

| 축 | 값 |
|---|---|
| K | 0, 3 |
| 프로파일 | `sessions4`, `burst32-fixed`는 모든 조건. `serial`(음성 대조)과 `burst96`(이전 결과와의 연속성)은 A와 C만 |
| 출력 | (a) 기존 Pi 조건(EOS 허용, `max_tokens` 768) (b) 출력 길이 고정: R-base vLLM K=0 1회차의 턴별 출력 길이를 `max_tokens`로 주고 EOS 무시 |
| 반복 | 2회, 실행마다 서버 재기동, 추적 로그 켬 |

- `burst32-fixed`는 라운드로빈 순서의 앞 32건(8세션의 1~4번째 턴)을 동시에 보냅니다. qwen.c `--max-pending 32 --max-waiting 32`와 vLLM `--max-num-queued-reqs 32`에서 거절이 없으므로 **입장하는 요청 집합이 고정**됩니다. 기존 `burst96`은 매 회차 먼저 입장하는 32건이 달라져 상한 효과와 섞입니다.
- 출력 길이 고정(b)은 두 엔진과 모든 상한에서 디코드 길이를 같게 만들어, 요청 도착 순서가 흔들려 LRU 순서가 바뀌는 효과를 줄입니다. qwen.c는 워커 `--ignore-eos`, vLLM은 요청의 `ignore_eos: true`를 씁니다.
- **수집**: `replay.py` 요약과 턴별 `cached_tokens`, 실행 전후 `/metrics`, 1초 간격의 `qwen_worker_prefix_cache_blocks{group}`·`qwen_free_pages`·`qwen_worker_prefix_cache_entries`, 추적 로그를 남깁니다. vLLM은 `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total`, `vllm:prompt_tokens_cached_total`, `vllm:kv_cache_usage_perc`와 `--kv-cache-metrics --kv-cache-metrics-sample 0.1`의 `vllm:kv_block_lifetime_seconds`, `vllm:kv_block_idle_before_evict_seconds`, `vllm:kv_block_reuse_gap_seconds`를 수집합니다. qwen.c 추적 로그에서 같은 세 분포를 계산해 나란히 비교합니다.
- **GDN 복사 비용** (`nsys`, 상한 16, K=0 sessions4 60초, `--cuda-graph-trace=node`): `transfer_gdn_state`의 D2D 복사 합계를 prefill GPU 시간과 비교합니다. 경계 하나에 3그룹 × 10층 × 2,146,304바이트 = 64.4 MB를 복사하므로 경계당 약 70~90 µs, 1,088토큰 프리필 청크의 0.3% 이하로 예상합니다. 1%를 넘으면 최적화 대상입니다.

### 1.7 Phase 3 — 풀 용량과 정책 분리 (H2)

- **3a 블록 수 일치**: vLLM에 `--kv-cache-memory`로 qwen.c 풀 바이트(K=0 6,595,543,040)를 주고 시작 로그의 블록 수가 296인지 확인합니다. 블록 수를 맞춘 상태에서 상한 없는 qwen.c(`--kv-blocks 296`, Phase 2 조건 B)와 vLLM을 비교합니다. 이어서 두 엔진을 약 150블록으로 줄여 퇴출을 강제하고 다시 비교합니다. vLLM은 실행 중 요청의 GDN 상태도 풀 블록에 두고, qwen.c는 슬롯 메모리에 둡니다. 블록 수가 같아도 캐시에 쓸 수 있는 블록 수가 다를 수 있으므로 두 엔진의 사용 블록 게이지를 함께 기록해 보정합니다. Phase 0은 sessions4가 120블록에서도 손실이 없다고 예측하므로, 이 비교는 `burst32-fixed`와 3c의 긴 문맥 요청에서 봅니다.
- **3b 메모리 회계**: 296블록과 387블록의 차이는 풀 크기 계산식에서 나왔습니다(§1.2). 상한을 없앤 뒤 조건 C의 블록 수와 vLLM 387블록의 차이가 어디서 생기는지 항목별로 맞춥니다. qwen.c는 시작 프로파일의 여유 메모리, `memory_fraction` 예약분, 슬롯 GDN 상태(8 × 30층 × 2.15 MB ≈ 0.52 GB), 작업 버퍼, CUDA Graph 메모리를 봅니다. vLLM은 시작 로그의 가중치와 비 torch 메모리 66.97 GiB, 최대 활성 메모리 0.84 GiB, CUDA Graph 0.15 GiB, KV 8.28 GiB를 봅니다.
- **3c 최대 문맥 포화**: 30K 입력과 1K 출력(EOS 무시) 요청으로 `max-seqs` 8과 16에서 첫 선점 시각, 선점 수, 재계산 토큰, 실행 중 요청 수를 잽니다. [실험 설계](./experiment-design.md) S5 행의 "슬롯 포화·선점 시점" 항목에 해당합니다.

### 1.8 판정 기준과 후속 조치

| 결과 | 판정 | 후속 조치 |
|---|---|---|
| 상한 32 또는 64에서 sessions4가 vLLM ±2블록(두 회차, 두 K)이고, 상한 16 손실의 90% 이상이 `cause=cap` | **H1** | 기본 상한을 최대 문맥의 경계 수 이상(32K 문맥이면 31 이상)으로 올리거나, 그룹별 상한을 없애고 풀 LRU만 사용. Phase 0에서는 두 안 모두 이론 상한에 도달했습니다. '가장 깊은 경계만 보존'은 여러 요청이 공유하는 중간 경계를 저장하지 않으므로 후보에서 뺍니다 |
| 상한 65535에서도 vLLM에 못 미치고 손실이 `cause=pool` | **H2** → 3a로 분리 | 블록 수를 맞춰도 차이가 남으면 회수 순서 수정, 사라지면 3b에서 찾은 메모리 회계 수정 |
| `burst32-fixed` 손실의 80% 이상이 동시 계산 중이던 경계 | **H3** | 첫 prefill 스텝 직전 재조회, 또는 토큰 예산 기반 입장 제한. 시뮬레이터 반사실로 효과를 먼저 추정 |
| K=3에서만 `guard` 손실 | **H4** | 가드 키 설계 재검토 |

**영향 예측**: `3004080` 원자료에서, 같은 턴이 한 회차에서만 손실된 쌍을 비교하면 손실 1블록은 TTFT를 약 124 ms 늘렸습니다. 8블록을 잃은 턴은 TTFT가 0.13~0.30초에서 1.1~1.3초가 됩니다. 처음에는 P5의 오프라인 prefill 속도(토큰당 약 41 µs)로 블록당 약 45 ms를 예상했는데, 실측 비용은 그 세 배에 가깝습니다.

회차 간 처리량 차이로 보면 상한 16의 평균 손실(32블록)은 약 3%(K=0)~5%(K=3)에 해당합니다. sessions4 K=3의 vLLM 대비 격차(-5.5%)의 상당 부분일 수 있습니다. HEAD에서는 prefill이 빨라 블록당 비용이 줄어듭니다. 상한별 TTFT p95와 출력 tok/s로 확인합니다.

---

## 2. S4 — MTP K=3 라운드 시간과 채택률 분해 (3순위)

### 2.1 판별할 질문

K=3에서 엔진 간 격차가 줄어든 원인을 (a) 초안 채택률, (b) verify 배치 효율, (c) 초안 생성 비용, (d) 라운드당 호스트 동기화로 나눕니다. HEAD에서는 K=0 디코드 우열이 바뀌었으므로, 같은 분해로 qwen.c의 K=0 우위가 MTP 경로에서도 유지되는지, 줄어든다면 라운드의 어느 부분에서 줄어드는지를 봅니다.

### 2.2 원자료에서 추정한 출발점 (`3004080`, 단일 순차 ≈ B=1)

라운드 수는 제안한 초안 토큰 수를 3으로 나눠 근사했고, 디코드 시간은 ITL 평균에 ITL 표본 수를 곱했습니다.

| 항목 | qwen.c | vLLM |
|---|---:|---:|
| K=0 토큰당 시간 $T_0$ | 8.12 ms | 6.73 ms |
| K=3 라운드당 토큰 $1+\bar\alpha$ | 3.59 | 3.53 |
| K=3 라운드 시간 $T_3$ | 17.09 ms | 16.75 ms |
| 라운드 추가 시간 $T_3 - T_0$ | **+8.98 ms** | **+10.02 ms** |
| $M = T_3 / T_0$ | 2.11 | 2.49 |
| K=3 토큰당 시간 $T_3/(1+\bar\alpha)$ | 4.76 ms | 4.74 ms |

디코드 토큰당 격차는 K=0의 +20.5%에서 K=3의 +0.4%로 줄었습니다. E2E tok/s 격차가 이보다 덜 줄어든 것은 MTP로 줄지 않는 프리필 몫 때문입니다. 아래 분해식을 적용하면 $\ln(G_3/G_0) = 0.183$ 가운데 **약 59%는 K=0 스텝 격차가 라운드당 3.6토큰에 나뉘어 희석된 효과**, 약 32%는 qwen.c의 라운드 추가 시간이 1.04 ms 짧은 효과, 약 9%는 채택률 차이입니다. S4는 +8.98 ms와 +10.02 ms를 HEAD에서 verify, 초안, 호스트로 직접 나눕니다.

### 2.3 분해식

배치 $B$에서 엔진 $e$의 디코드 처리량은 다음과 같습니다.

$$X^{(0)}_e = \frac{B}{T_{0,e}(B)}, \qquad X^{(K)}_e = \frac{B\,(1+\bar\alpha_e)}{T_{K,e}(B)}, \qquad T_{K,e} = T^{\text{ver}}_e + \sum_{d=0}^{K-1} T^{\text{drf}}_{d,e} + T^{\text{host}}_e$$

격차 비율 $G_K = X^{(K)}_{q}/X^{(K)}_{v}$($q$ = qwen.c, $v$ = vLLM)는 다음처럼 나뉩니다.

$$\ln\frac{G_K}{G_0} = \underbrace{\ln\frac{1+\bar\alpha_q}{1+\bar\alpha_v}}_{\text{채택률}} + \ln M_v - \ln M_q, \qquad M_e = \frac{T_{K,e}}{T_{0,e}} = \underbrace{\frac{T^{\text{ver}}_e}{T_{0,e}}}_{V_e} + \underbrace{\frac{\sum_d T^{\text{drf}}_{d,e}}{T_{0,e}}}_{D_e} + \underbrace{\frac{T^{\text{host}}_e}{T_{0,e}}}_{H_e}$$

- **희석 효과 분리**: 라운드 추가 시간 $E_e = T_{K,e} - T_{0,e}$가 두 엔진에서 같다고 둔 반사실 $M'_q = 1 + E_v/T_{0,q}$를 써서 $\ln(M_v/M_q) = \ln(M_v/M'_q) + \ln(M'_q/M_q)$로 나눕니다. 앞 항이 희석 효과, 뒤 항이 추가 시간 차이입니다.
- **verify 효율 기준선**: $T^{\text{ver}}(B, K)$를 행 수가 같은 순수 디코드 $T_0(B(K+1))$와 비교합니다. 그 차이가 한 시퀀스에서 여러 행을 처리하는 추가 비용(GDN 저널 쓰기, 같은 문맥의 다중 쿼리)입니다.

### 2.4 측정 설계

**A. 오프라인 고정 배치 (주 실험)**

| 축 | 값 |
|---|---|
| 엔진 | qwen.c (`--prefix-cache 0`, CUDA Graph 256), vLLM (`enable_prefix_caching=False`) |
| K | 0, 1, 2, 3 (K=1, 2는 최적 K 곡선용) |
| B | 1, 2, 4, 8, 16, 32 |
| 입력 | Pi 단일 순차 16건(8세션의 첫 턴과 마지막 턴) 토큰 ID. B ≤ 16은 16건을 B개씩 묶어 차례로 실행하고, B=32는 복제 |
| 출력 | (T) 타이밍 모드: 256토큰, EOS 무시, 배치 고정 / (A) 채택률 모드: B=1, EOS 허용, 768토큰 |
| 반복 | 3회 |

- **qwen.c**: I7 드라이버로 `qwen35 --serve`에 B건을 동시에 넣고 모두 끝날 때까지 기다립니다. K마다 한 번만 기동합니다. I2로 스텝별 verify 시간, 초안 깊이별 시간과 행 수, 그래프·직접 실행 수를 기록합니다. 각 `engine.draft()`는 끝에서 D2H 복사로 동기화하므로([`engine.cu`](../src/engine.cu#L1556)) 벽시계 시간이 GPU 시간과 투입 오버헤드를 합한 값입니다. 시퀀스당 여러 행을 싣는 라운드 첫 초안은 CUDA Graph 없이 실행되는 경로입니다([L1546-L1552](../src/engine.cu#L1546-L1552)). K=3 라운드에는 verify 1회와 초안 3회로 호스트 동기화가 4번 있습니다.
- **vLLM**: 오프라인 `LLM(..., speculative_config={"method": "mtp", "num_speculative_tokens": K}, max_num_seqs=32, disable_log_stats=False)`에 B건을 한 번에 넣습니다. `LLM.get_metrics()`의 `vllm:iteration_tokens_total` 스텝 수와 디코드 구간 시간으로 평균 라운드 시간을 구하고, 깊이별 채택은 `vllm:spec_decode_num_accepted_tokens_per_pos_total`로 봅니다. 요청별 채택 분포는 온라인 확인(B)에서 `--per-request-spec-decode-metrics summary`의 `acceptance_histogram`으로 봅니다.
- **`nsys`** (B ∈ {1, 4, 16}, K ∈ {0, 3}, 두 엔진, `--cuda-graph-trace=node`, vLLM은 `--trace-fork-before-exec=true` 추가): 두 엔진의 커널 이름이 달라도 **어휘 크기(248,320열) LM head GEMM**을 표지로 라운드를 자릅니다. K=3 라운드에는 본 모델 LM head 1회(4B행)와 초안 LM head 3회(B행)가 있습니다. 라운드 시작부터 첫 표지 뒤의 샘플링·거절 처리까지가 $T^{\text{ver}}$, 이어지는 표지 사이가 $T^{\text{drf}}_d$, 라운드 안 GPU 유휴 구간의 합이 $T^{\text{host}}$입니다. qwen.c는 I3 NVTX 범위와 대조합니다.
- **프리필 MTP 비용 (보조)**: K>0이면 prompt 행에도 MTP 층을 실행합니다(`finish_mtp`의 `cache_draft_kv`). 2K와 8K 프리필의 $T_{\text{prefill}}(K{=}3) - T_{\text{prefill}}(K{=}0)$을 두 엔진에서 비교합니다. Pi처럼 프리필 비중이 큰 부하에서 TTFT에 더해지는 몫입니다.
- **산출 표 (B별)**: 깊이별 $\bar\alpha$, $T_0$, $T^{\text{ver}}$, $T^{\text{drf}}_{0..2}$, $T^{\text{host}}$, $M$, $X^{(3)}/X^{(0)}$, 최적 K.

**B. 온라인 확인**: R-base의 `serial`과 `sessions4`(K=0, 3)에서 A의 분해식이 예측한 E2E tok/s 비율과 실측이 ±3% 안에 드는지 확인합니다. 벗어나면 프리필·스케줄링 간섭으로 보고 S6에서 다룹니다.

### 2.5 판정 기준과 후속 조치

| 결과 | 판정 | 후속 조치 |
|---|---|---|
| $\lvert\ln A\rvert \ge 0.02$, $A = (1+\bar\alpha_q)/(1+\bar\alpha_v)$ | 채택률 차이 | 깊이별 채택률 비교, MTP 입력 경로(은닉 상태 정규화, BF16) 점검 |
| $V_v - V_q$가 $M_v - M_q$의 절반 이상 | verify 배치 효율 | 이점이 사라지는 B 확인 |
| $D_v - D_q$가 주원인 | vLLM 초안 비용 | qwen.c 조치 없음. 첫 초안 직접 실행 비중만 확인 |
| $D_q$에서 첫 초안(직접 실행) 비중이 큼 | qwen.c 초안 비용 | 첫 초안을 행 수 버킷별 CUDA Graph로 캡처 |
| $T^{\text{host}}_q$가 라운드의 5% 이상 | 라운드당 동기화 4회 | 초안 루프를 GPU 안에서 이어 실행(샘플 결과를 다음 초안 입력으로 직접 사용) |
| 큰 B에서 $X^{(3)} < X^{(1)}$ | 고정 K의 손해 | B에 따라 K를 바꾸는 정책. S6~S9 고동시성 결과와 연결 |

---

## 3. S6~S9 — 중·고동시성 온라인 스윕 (4순위)

### 3.1 판별할 질문

동시성 $C$를 1에서 116까지 올릴 때 스케줄링(L5), API↔워커 JSONL(L3), 토크나이저(L2), HTTP/SSE(L1) 각각이 처리량의 5% 이상 또는 지연의 10% 이상을 차지하기 시작하는 임계 동시성 $C^*_\ell$을 엔진별로 찾습니다.

### 3.2 계층 벗기기 사다리

같은 요청을 아래 진입점에서 각각 측정합니다. 인접한 두 단의 차이가 그 사이 레이어의 비용입니다.

| 단 | qwen.c 진입점 | vLLM 진입점 | 아래 단과의 차이가 나타내는 것 |
|---|---|---|---|
| R0 엔진 단독 | CLI `--input` (`--max-seqs C`, 요청 4C건) | 오프라인 `LLM.generate` (`max_num_seqs=C`) | 기준 (L4~L9) |
| R1 워커 직결 | I7 드라이버 → `qwen35 --serve` JSONL, 폐루프 C | `AsyncLLM` 직접 호출(토큰 ID 입력), 폐루프 C | serve 루프와 IPC (S7) |
| R2 HTTP · 토큰 ID | I5 `/v1/completions` 스트리밍 | `/v1/completions` 토큰 ID 스트리밍 | HTTP, SSE, 디토크나이즈 (S9) |
| R3 HTTP · 텍스트 | `/v1/chat/completions` | `/v1/chat/completions` | 채팅 템플릿과 토큰화 (S8) |
| R3c SSE 병합 | R3 + I6 `--sse-coalesce` | 해당 없음 (기본 동작이 병합) | 토큰별 SSE 직렬화 (S9) |
| R4 Pi 프런트엔드 | `/pi/v1/chat/completions` + tools | `/v1/chat/completions` + tools, `qwen3_coder` | 토큰별 툴 파서 (L1, L2) |

- R0은 실행 중 요청 수가 C인 정상 구간만 집계합니다.
- 부하 생성기는 서버와 다른 CPU 코어에 고정합니다. 측정 전에 목업 SSE 서버를 상대로 예상 최대 토큰률의 3배를 처리하는지 확인합니다. 현재 [`benchmark_serving.py`](../tools/benchmark_serving.py)는 스레드와 `urllib`을 써서 C=116에서 GIL 병목이 될 수 있습니다. 확인에 실패하면 클라이언트를 여러 프로세스로 나눕니다.

### 3.3 워크로드와 엔진 한도

| 워크로드 | 구성 | 주 대상 |
|---|---|---|
| W-A 고정 단문 | 입력 512 · 출력 256, EOS 무시, 요청마다 다른 prefix(캐시 적중 0), greedy | 전 레이어 |
| W-B 긴 입력 | 입력 8K/16K/30K · 출력 32, 8·16·32건 버스트 | L3 입력 (S7) |
| W-C 실전 | Pi 턴(툴 포함) | R4 |

- K ∈ {0, 3}입니다. K=3은 스텝당 토큰 이벤트를 최대 4배로 늘려 L1~L3에 부하를 겁니다.
- 한도는 이전 116슬롯 HTTP 측정과 같게 둡니다. qwen.c는 `--max-seqs 116 --max-batch-tokens 4096 --memory-fraction 0.99 --cuda-graphs 64 --prefill-batch-min 1536 --max-waiting 128`과 API `--max-pending 256`, vLLM은 `--max-num-seqs 116 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.99`입니다. EOS 무시는 qwen.c 워커 `--ignore-eos`, vLLM 요청의 `ignore_eos: true`로 맞춥니다.
- **실효 동시성 확인**: qwen.c는 슬롯마다 GDN 상태 64.4 MB를 풀 밖에 두므로 116슬롯이면 약 7.5 GB입니다. W-A 요청은 768토큰이라 attention 블록 하나로 충분합니다. vLLM은 실행 중 요청의 GDN 상태도 풀 블록에 두므로 116개 동시 실행이 가능한지 시작 로그와 `vllm:num_requests_running` 최대값으로 확인합니다. 어느 엔진이 C에 도달하지 못하면 그 점은 L6 용량 결과로 기록하고 상위 레이어 비교에서 뺍니다.

### 3.4 스윕 격자

1. **Phase A 폐루프 (모든 C)**: C ∈ {1, 4, 8, 16, 32, 48, 64, 96, 116}에서 R0과 R3을 K ∈ {0, 3}, 두 엔진, 3회 측정합니다. 각 점은 워밍업 20건 뒤 90초 또는 4C건 중 긴 쪽입니다. W-A는 캐시 적중이 없으므로 서버는 엔진·K마다 한 번 띄웁니다.
2. **Phase B 적응형**: C ∈ {16, 32, 64, 116}과 Phase A에서 $1 - X_{R3}/X_{R0} \ge 5\%$였던 C에서만 R1, R2, R3c, R4를 측정해 손실을 레이어별로 나눕니다. C ∈ {64, 116}에서는 API 프로세스를 `py-spy record`로 30초 기록해 `readline`·`json.loads`, `DecodeStream.step`, 툴 파서, `sse()`, uvicorn 전송의 CPU 비중을 구합니다. vLLM은 같은 점을 `--api-server-count 2`로 다시 측정해 프런트엔드 프로세스를 늘렸을 때 처리량이 오르는지 봅니다.
3. **Phase C 개루프 (S6 SLO)**: Phase A의 포화 처리량으로 $\lambda_{\text{sat}}$를 정하고, Poisson 도착률 {0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25} × $\lambda_{\text{sat}}$를 [`serving_sweep.py`](../tools/serving_sweep.py)로 측정합니다. goodput은 TTFT < 1 s이고 TPOT < 30 ms인 요청의 처리율입니다([벤치마크 설계](./benchmark-design.md) Axis C). 스케줄링 설정 `--max-batch-tokens` {2048, 4096, 8192} × `--prefill-batch-min` {0, 1536}은 0.75와 1.0 $\lambda_{\text{sat}}$에서만 스윕하고, vLLM은 `--max-num-batched-tokens`를 같은 값으로 맞춥니다.

### 3.5 레이어별 지표

| 레이어 | qwen.c (기존 지표, I4 추가 지표) | vLLM | 임계 신호 |
|---|---|---|---|
| L5 스케줄링 (S6) | `qwen_worker_steps_total{kind}`, `qwen_worker_engine_seconds_total{kind}`, `qwen_worker_rows_total{kind}`, `qwen_queue_wait_seconds`, 1초 간격 `qwen_requests_running`·`qwen_requests_waiting`, 선점 | `vllm:iteration_tokens_total`, `vllm:num_requests_running`·`waiting`, `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, `vllm:num_preemptions_total` | 스텝당 디코드 행 < 0.9C, ITL p99/p50 > 3(mixed 스텝 간섭), 큐 대기 p95 > TTFT의 10% |
| L3 IPC (S7) | `qwen_worker_host_seconds_total{phase}` ÷ 벽시계, submit→accepted, accepted→admitted, 워커 flush→API 수신 지연 | R1과 R0의 차이 | `host_seconds.output` ≥ 벽시계의 5%(파이프 역압), submit→accepted p95 ≥ 1스텝 |
| L2 토크나이저 (S8) | 템플릿 렌더 시간과 스레드 대기, 디토크나이즈·툴 파서 누적 시간, API `process_cpu_seconds_total` | `vllm:request_render_duration_seconds`, API 프로세스 CPU, `vllm:tool_call_parser_invocations_total` | R2→R3 TTFT p50 10% 이상 증가, API CPU 0.8코어 이상 |
| L1 HTTP/SSE (S9) | `qwen_api_event_loop_lag_seconds`, 클라이언트와 API의 TTFT·ITL 차이, SSE 이벤트 수 ÷ 토큰 수 | 클라이언트와 `vllm:time_to_first_token_seconds`·`vllm:inter_token_latency_seconds`의 차이, `multi_token_events` | 루프 지연 p99 ≥ 10 ms, 클라이언트−서버 ITL p95 차이 ≥ 1 ms |

### 3.6 코드에서 도출한 사전 가설

- **H-S7a 스텝당 입력 64 KiB**: 워커는 바쁜 동안 스텝마다 stdin을 최대 64 KiB만 읽습니다. [`serving.cpp`](../src/serving.cpp#L215-L236) `input_ids` JSON은 토큰당 약 6~7바이트이므로 16K 토큰 요청 한 줄(약 100 KB)은 2스텝, 32건 버스트(약 3.2~3.6 MB)는 50~55스텝에 걸쳐 접수됩니다. 예측: submit→accepted 지연이 파이프에 앞서 쌓인 바이트에 비례해 계단식으로 늘고, 기울기는 $T_{\text{step}}/64\,\text{KiB}$입니다. W-B로 검증합니다.
- **H-S7b 토큰당 JSON 한 줄**: 워커는 토큰마다 한 줄을 쓰고 스텝 끝에 flush합니다([L199](../src/serving.cpp#L199), [L208](../src/serving.cpp#L208)). API는 한 줄마다 `readline`, `json.loads`, 분배, `sleep(0)`을 실행합니다([`worker.py`](../serving/worker.py#L194-L197)). C=116, K=3이면 스텝당 최대 약 460줄입니다. 예측: API CPU가 먼저 포화되고 파이프가 차서 `host_seconds.output`이 늘어나며 GPU가 기다립니다.
- **H-S9 토큰별 SSE**: qwen.c는 토큰마다 SSE 이벤트를 하나씩 보냅니다. K=3에서는 vLLM보다 이벤트가 약 3.5배 많습니다. R3c가 이 몫을 직접 잽니다.
- **H-S8 템플릿 스레드 풀**: `asyncio.to_thread`는 기본 executor(최대 min(32, CPU 수 + 4) 스레드)를 쓰고 GIL을 공유합니다. C=116 버스트에서 렌더 대기가 TTFT에 더해지는지 R2와 R3로 확인합니다.
- **H-S6 프리필 지연 정책**: 디코드 우선 배치와 최대 2스텝 prefill 지연(`--prefill-batch-min`)은 높은 C에서 TTFT 꼬리와 mixed 스텝 ITL 스파이크를 맞바꿉니다. Phase C에서 설정별 goodput으로 비교합니다.

### 3.7 임계점 판정

레이어 $\ell$의 처리량 손실 비율과 임계 동시성은 다음과 같습니다. $R(\ell)$은 레이어 $\ell$이 더해지는 단, $R(\ell)-1$은 그 바로 아래 단입니다.

$$s_\ell(C) = 1 - \frac{X_{R(\ell)}(C)}{X_{R(\ell)-1}(C)}, \qquad C^*_\ell = \min\{\,C : s_\ell(C) - 2\sigma_\ell(C) \ge 5\%\,\}$$

$\sigma$는 3회 반복의 표준편차입니다. 지연은 같은 방식으로 TTFT p50과 ITL p95의 증가분이 10% 이상인 최소 C를 씁니다. 결과물은 엔진 × K × 레이어별 $C^*_\ell$ 표와, C마다 가장 큰 손실을 낸 레이어를 표시한 병목 지도입니다. qwen.c의 $C^*_\ell$이 vLLM보다 낮은 레이어가 다음 최적화 대상입니다.

---

## 4. 실행 순서와 비용

| 순서 | 내용 | 장비 | 예상 시간 |
|---|---|---|---|
| 0 | S5 Phase 0([완료](../experiments/s5-layer6/phase0.md)), 계측 I1~I10 구현과 기능 검증 | 로컬 (시뮬레이터, 귀속, 드라이버) | – |
| 1 | R-base, S5 Phase 1~3, S4-B | A100 1장 | 약 4~5시간 |
| 2 | S4-A 오프라인 분해와 `nsys` | A100 1장 | 약 2시간 |
| 3 | S6~S9 Phase A → B → C | A100 1장 (두 세션으로 분할 가능) | 약 8시간 |

시간은 공용 풀 측정에서 재기동을 포함해 실행당 약 1.7분이 걸린 실적으로 추정했습니다. Vast.ai A100 시간당 약 1.1달러 기준으로 총 16달러 안팎입니다. 유료 실행은 세션마다 승인을 받은 뒤 시작합니다.
