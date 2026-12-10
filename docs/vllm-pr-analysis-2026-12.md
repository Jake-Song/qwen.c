# vLLM 최근 3개월 PR 분석

2026년 9월 11일~12월 11일(KST) 동안의 `vllm-project/vllm` 개발 동향을 살펴봤다. 로컬 `origin/main`에서 12월 9일 `5787df724f`까지 first-parent 이력을 기준으로 PR 번호 **6,098개**를 집계했다. 주요 변경은 공식 릴리스 노트와 개별 PR 본문을 대조했다. 공개 PR 목록도 12월 9일까지 확인돼 **12월 10~11일 활동은 집계에 포함되지 않았다**. [집계 기준 커밋](https://github.com/vllm-project/vllm/commit/5787df724f3266bf70748575b2a407b8ea850054) · [공식 PR 목록](https://github.com/vllm-project/vllm/pulls)

이 기간의 가장 큰 변화는 **GPU 실행 경로를 Model Runner V2로 통합하고, KV 캐시와 speculative decoding을 함께 최적화한 것**이다. 새 모델 지원도 GPU별 전용 커널, 저정밀 KV, 분산 prefill/decode까지 이어졌다. [v0.34.0 릴리스](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) · [v0.35.0 릴리스](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)

## 분야별 PR 수

| 변경 경로 | 9/11~30 | 10월 | 11월 | 12/1~9 | 합계 |
|---|---:|---:|---:|---:|---:|
| 전체 PR 번호 | 1,132 | 2,030 | 2,239 | 697 | **6,098** |
| Python·Rust 서빙 프런트엔드 | 139 | 302 | 324 | 110 | 875 |
| 모델 구현 | 109 | 182 | 251 | 82 | 624 |
| GPU 실행기·그래프·컴파일 | 110 | 170 | 167 | 50 | 497 |
| KV 전송·오프로딩 | 66 | 150 | 164 | 73 | 453 |
| Attention 백엔드 | 98 | 140 | 150 | 55 | 443 |
| MoE·양자화 레이어 | 78 | 133 | 170 | 54 | 435 |
| KV 캐시·스케줄러 코어 | 57 | 68 | 86 | 20 | 231 |
| Speculative decoding | 41 | 76 | 80 | 15 | 212 |

커밋 메시지 끝의 `(#PR 번호)`를 추출해 중복을 제거했다. 월별 날짜는 커미터 시각을 KST로 변환했다. 분야별 행은 해당 소스 경로를 수정한 PR 수다. 한 PR이 여러 경로를 수정하면 각 행에 포함된다. 프런트엔드 875개 중 522개가 `rust/`를 수정했고, Rust 변경은 10월 161개에서 11월 210개로 늘었다.

## 병합된 주요 구현

### 실행기와 CUDA Graph

v0.34에서 Model Runner V1을 제거했다. V2에서 draft 모델 CUDA Graph와 speculative decoding·DCP를 포함한 dual-batch overlap을 지원한다. Qwen3.5는 breakable CUDA Graph와 명시적 fused kernel을 적용했다. 해당 PR의 GB200 서빙 비교에서 decode ITL은 **3.0~8.8%**, prefill TTFT는 **7.0~8.9%** 줄었다. [V1 제거 #63373](https://github.com/vllm-project/vllm/pull/63373) · [Qwen3.5 #51012](https://github.com/vllm-project/vllm/pull/51012) · [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)

### KV 용량과 요청 스케줄링

v0.34는 CUDA Graph 캡처와 워밍업 후 실제 여유 VRAM으로 KV 캐시 크기를 잡는 **extensible KV cache**를 기본화했다. 릴리스 예시에서 H200의 MiniMax-M3 캐시 용량은 43.3만→67.2만 토큰으로 늘었고, 일부 H200 모델은 동시성 128에서 TPOT가 6~18% 상승했다. 별도 opt-in 스케줄링은 대기열 일부를 미리 보고, 캐시가 있는 요청을 먼저 받아 곧 재사용할 prefix가 밀려나는 일을 줄인다. [KV 크기 산정 #56492](https://github.com/vllm-project/vllm/pull/56492) · [Cache-aware admission #54625](https://github.com/vllm-project/vllm/pull/54625) · [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)

### 장문과 멀티노드 서빙

v0.30의 **HiSparse**는 sparse MLA의 KV를 호스트 메모리에 보관하고 decode에 필요한 부분을 GPU 버퍼로 가져온다. v0.35에서는 GLM-5.3-Flash·HY4 Flash 등으로 적용 범위를 넓혔다. GPUDirect Storage를 통한 파일 오프로딩과 NIXL·Mooncake의 prefill/decode 간 KV 전송도 확장했다. [HiSparse #53781](https://github.com/vllm-project/vllm/pull/53781) · [GDS #66805](https://github.com/vllm-project/vllm/pull/66805) · [v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)

### Speculative decoding

DFlash·DSpark·MTP 등에서 draft 토큰의 수락 가능성을 추정해 검증 길이를 조절하는 **adaptive verification**을 확장했다. EAGLE/MTP는 lookahead hash로 draft 상태의 재사용 가능성까지 확인해 마지막 prefix hit 블록을 유지한다. v0.35에는 Qwen용 DSpine과 최대 16토큰을 검증하는 fused GDN 경로도 들어갔다. [Adaptive verification #52228](https://github.com/vllm-project/vllm/pull/52228) · [Lookahead hash #66234](https://github.com/vllm-project/vllm/pull/66234) · [GDN 검증 #70253](https://github.com/vllm-project/vllm/pull/70253) · [DSpine #67094](https://github.com/vllm-project/vllm/pull/67094)

### 모델별 커널과 저정밀 KV

9~10월에는 DeepSeek-V4.1의 FlashMLA·저정밀 KV를 최적화하고 NVFP4 KV 지원 GPU를 넓혔다. 12월에는 DeepSeek-V4.1-Flash용 A100/H100 CuTe DSL decode 경로와 Kimi K3.1·HY4·Inkling 2 지원이 들어갔다. 같은 모델도 GPU 세대와 배치 크기에 따라 별도 decode 경로를 두는 방향이다. [v0.31.0](https://github.com/vllm-project/vllm/releases/tag/v0.31.0) · [v0.32.0](https://github.com/vllm-project/vllm/releases/tag/v0.32.0) · [A100/H100 #66497](https://github.com/vllm-project/vllm/pull/66497) · [v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)

### Rust 프런트엔드

Responses API, tool-call 인자 스트리밍, gRPC 렌더링, 요청 큐 상한, 멀티모달 공유 메모리 캐시가 추가됐다. Python 프런트엔드와의 기능 격차를 줄이면서, 반복 이미지의 다운로드·디코딩을 캐시 hit에서 건너뛰는 경로도 구현했다. [v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · [멀티모달 캐시 PR 시리즈 #73144](https://github.com/vllm-project/vllm/pull/73144)

## qwen.c와 관련된 GDN·하이브리드 캐시 변경

- **Prefill 분할 감소.** Qwen GDN의 Triton/FLA 커널이 forward 도중 중간 recurrent state를 저장할 수 있게 됐다. 별도 Mamba PR은 블록 중간에서 재개하는 특정 경로를 **최대 3회 forward에서 1회**로 줄였다. 같은 수의 prefix 토큰이 hit해도 남은 prefill을 몇 번에 처리하느냐에 따라 TTFT가 달라진다. [GDN 상태 저장 #65186](https://github.com/vllm-project/vllm/pull/65186) · [Mamba 재개 #66938](https://github.com/vllm-project/vllm/pull/66938)
- **멀티턴 상태 퇴거.** 병합된 정책은 최신 상태보다 두 턴 이상 오래된 Mamba/GDN 상태를 우선 퇴거 대상으로 두고, 직전 턴과 공유 prefix 분기점은 일반 LRU에 둔다. 별도 Draft 두 건은 첫 후속 요청에서 프롬프트 끝부분이 수정돼도 재개할 수 있도록 fallback을 하나 보존하고, 마지막 chunk 이전에도 중간 checkpoint를 저장하는 범위를 넓힌다. 코딩 에이전트처럼 프롬프트 끝부분이 자주 바뀌는 부하에 직접 관련된다. [퇴거 정책 #69626](https://github.com/vllm-project/vllm/pull/69626) · [Fallback Draft #73145](https://github.com/vllm-project/vllm/pull/73145) · [Checkpoint Draft #70469](https://github.com/vllm-project/vllm/pull/70469)

## 12월 9일에 확인한 다른 진행 중 PR

| 분야 | 작업 | 근거 |
|---|---|---|
| Speculative decoding | LiteTree의 draft 후보를 LiLiCorr로 점수화 | [#73140](https://github.com/vllm-project/vllm/pull/73140) |
| KV 오프로딩 | ROCm UMBP에서 TP rank 간 복제된 KV를 블록마다 한 번만 저장 | [#73146](https://github.com/vllm-project/vllm/pull/73146) |
| ROCm 커널 | MI300용 네이티브 MXFP6 W6A16 선형 연산 | [#73138](https://github.com/vllm-project/vllm/pull/73138) |
| Rust 벤치마크 | 멀티모달 공유 메모리 캐시의 hit 비율을 조절해 성능 측정 | [#73144](https://github.com/vllm-project/vllm/pull/73144) |

이 작업들은 이미 들어간 speculative decoding, 오프로딩, 멀티모달 캐시를 더 많은 GPU와 반복 요청 부하에서 효율적으로 쓰는 방향을 보여 준다.
