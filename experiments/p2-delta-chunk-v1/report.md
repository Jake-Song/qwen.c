# P2 v1 실험 리포트: WY-split BF16 `delta_chunk` 1차 프로토타입 검증 및 회고 (롤백 완료)

`delta_chunk.cuh`의 1차 WY-split BF16 프로토타입(`prepare_wu` + `chunk_h<32>` + `chunk_o_intra`)을 동일 400W A100-SXM4-80GB 머신(`machine_id=150663`, 인스턴스 `65075810`, 총 비용 `$1.43`, 삭제 확인 완료)에서 검증했습니다.

**결론**:
- **정확도 검증 성공**: BF16 Tensor Core WY 청크의 2,048토큰 실제 모델 로짓 KL divergence가 **`mean_kl = 0.00901`**(`p99_kl = 0.045`)로 일반 BF16 배치 차이(`0.0622`)보다 **7배 더 정밀**함을 확인했습니다(3× TF32 에뮬레이션이 불필요함을 입증).
- **성능 회귀로 코드 롤백**: 1차 `wmma` 기반 `chunk_h<32>`가 **`100.8 ms`**(기존 `apply` `42.9 ms` 대비 2.35× 느림)로 회귀하여, **`src/delta_chunk.cuh`는 P0+P1 기준선으로 원복**하고 v2 재설계 원인을 확정했습니다.

- 원시 집계 데이터: [`results.json`](./results.json)
- P0+P1 기준선 리포트: [`../p0-p1-tile-offsets-multistream/report.md`](../p0-p1-tile-offsets-multistream/report.md)

---

## 1. 정확도 검증 결과 (핵심 성과)

### 단위 테스트 (`tests/delta_chunk.cu`, 12/12 통과)
- `dk=128, dv=128` (`L=1615`, 24 chunks): `output rel_l2 = 0.00467 (max_abs 0.000366)`, `state rel_l2 = 0.00283 (max_abs 0.00253)`
- `dk=256, dv=48` (`L=1615`, 24 chunks): `output rel_l2 = 0.00443 (max_abs 0.000122)`, `state rel_l2 = 0.00247 (max_abs 0.00167)`

### 실제 `Qwen3.5-35B-A3B` 2,048토큰 프롬프트 로짓 비교 (P2 BF16 chunk vs `--recurrent-delta` FP32)
| 지표 | P2 BF16 chunk vs FP32 recurrent | 참고: 일반 BF16 배치 변경 (`worklog.md`) |
|---|---:|---:|
| **Mean KL** | **0.00901** | 0.0622 |
| **p99 KL** | **0.0453** | 1.25 |
| **Max KL** | **0.0479** | - |
| **Argmax 일치** | **22/24** (고엔트로피 랜덤 프롬프트) | 98.94% |

---

## 2. 성능 측정 결과 및 `nsys` 원인 분석

### Prefill Wall Latency 비교
| 케이스 | `qwen P0+P1` (기존 3×TF32) | `qwen P2 v1` (롤백) | `vLLM 0.34.0` |
|---|---:|---:|---:|
| `prefill_b1_l512` | **60.15 ms** | 71.66 ms (+11.51) | 77.37 ms |
| `prefill_b1_l2048` | **164.21 ms** | 229.81 ms (+65.60) | 114.41 ms |
| `prefill_b1_l8192` | **582.47 ms** | 842.33 ms (+259.86) | 352.89 ms |

### `prefill_b1_l2048` `nsys` GDN 커널 상세 (30층 합계)
| 커널 | `P2 v1` (ms) | 기존 `delta_chunk` (ms) | `vLLM` FLA (ms) |
|---|---:|---:|---:|
| `prepare_wu` (1,024 blocks) | 9.06 | 9.03 (`prepare`) | 5.68 (`kkt`+`inv`+`wu`) |
| **`chunk_h<32>` (128 blocks, 2 waves)** | **100.84** | 42.86 (`apply`) | **3.89** (`chunk_h`) |
| `chunk_o_intra` (1,024 blocks) | 7.39 | *(apply 내부 포함)* | 2.97 (`chunk_o`) |
| **합계 (`delta_chunk`)** | **117.29** | **51.89** | **12.54** |

### 왜 `chunk_h<32>`가 `100.8 ms` (FLA `3.89 ms` 대비 26× 느림)가 나왔는가?
1. **초저점유율 (1 block/SM = 4 warps/SM, A100 최대 64 warps 대비 6%) + 2-wave 꼬리**:
   - `chunk_h<32>`의 SMEM이 `39.9 KB`에 달해 기본 48 KB carveout에서 **SM당 1블록(4워프)**만 상주했고, `128 blocks / 108 SMs`가 2개 웨이브로 갈려 HBM 지연을 전혀 숨기지 못했습니다.
2. **비벡터화 스칼라 로드 + 런타임 정수 나눗셈(`p / tk`, `p % tk`, `p / dk`) + 청크당 17회 `__syncthreads()`**:
   - `Q`, `K`를 FP32 스칼라 1원소씩 읽고 런타임 `/`·`%`를 돌면서 `cp.async` 파이프라이닝 없이 17번 동기화했습니다.
3. **`wmma` + 런타임 `dk`/`tk` + `reinterpret_cast` 제네릭 포인터**:
   - `src/moe_gemm.cuh`처럼 컴파일 타임 `dk=128` + `cp.async.cg`(16B) + XOR-swizzle `ldmatrix` + PTX `mma.sync.m16n8k16` + **레지스터 상주 FP32 상태 `S`**를 써야 하는데, `wmma`로 매 청크 `S_fp32`를 SMEM에서 왕복 로드/스토어했습니다.
4. **직렬 `chunk_h` 안에 `Q @ S^T`까지 포함**:
   - FLA는 `chunk_h`를 **2개 GEMM(`u - w@h`, `h += k^T@v_new`)**으로 최소화하고 `Q@H`는 `chunk_o`에서 전 청크 병렬 처리합니다.

---

## 3. P2 v2 재설계 방향

다음 P2 v2 구현 시 아래 4가지를 필수 적용합니다.
1. **`delta_inputs`에서 `q`, `k`를 BF16(또는 별도 BF16 버퍼)로 바로 저장** → `delta_chunk`의 `Q`/`K` HBM 대역폭 절반 + `cp.async.cg` 16B 벡터 로드 가능.
2. **`chunk_h`를 `src/moe_gemm.cuh` 스타일 PTX 커널로 작성 (`dk=128` 특화)**:
   - FP32 상태 `S`를 **레지스터에만 상주** (SMEM `S_fp32` 제거 → SMEM `< 16 KB`로 축소, SM당 점유율 3~4× 상승).
   - `cp.async` 더블 버퍼링 + `ldmatrix` + `mma.sync.m16n8k16`, 런타임 나눗셈 0회.
3. **FLA와 동일하게 `chunk_h`에서 `Q@S^T` 분리**: `chunk_h`는 `v_new = u - w@h`와 `h = decay*h + k^T@v_new` 2개 GEMM만 수행하고 `h_c`(BF16)를 저장, `chunk_o`가 전 청크 병렬로 `Q@H_c + (D⊙Q@K^T)@v_new` 계산.
4. **`prepare_wu` / `chunk_o` 역시 `cp.async` + `ldmatrix` + `mma.sync`** 적용.
