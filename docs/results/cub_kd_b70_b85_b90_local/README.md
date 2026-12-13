# CUB B70, B85, B90 Teacher Student KD (로컬 RTX 5070 Ti)

## 실험 목적

[T4 추가 가지치기 실험](../cub_taylor_pruning_extension_t4/README.md)에서 만든 B85, B90 Teacher로 Student KD를 진행하여, 가지치기 비율이 높아질 때 Student 성능이 어디서 떨어지는지(RQ4) 확인한다. 같은 환경에서 비교하기 위해 B70 Teacher도 함께 다시 학습한다.

## 실행 정보

- 실행 날짜: 2026-12-13 (9개 실행 모두 같은 날 완료)
- 상태: 완료 (9개 실행 모두 60 epoch, `COMPLETE.json` 확인)
- 코드: `experiments/cub_followup`의 `datasets`, `restore_payload`, `initial_student`, `fit`, `specification("kd", seed)`를 직접 호출하는 `run_kd_local.py`를 사용했다. 공식 `Experiment`는 L4 환경과 code_id를 요구하여 로컬에서 실행되지 않으므로 하위 함수를 호출했고, 학습 설정은 바꾸지 않았다.
- 기준 커밋: `2d83d98`
- 실행 환경: 로컬 Windows 11, NVIDIA GeForce RTX 5070 Ti 16GB, 드라이버 617.14
- 패키지: Python 3.13.17, torch 2.11.0+cu130, torchvision 0.26.0+cu130, numpy 2.1.3, Pillow 11.3.0
- 소요 시간: 실행당 약 19~23분, 최대 GPU 메모리 약 0.6GB
- 공통 설정에서 바꾼 변수: Teacher만 B70, B85, B90으로 바꿨다. 실행 환경은 L4에서 로컬 GPU로 바뀌었다.

## 학습 조건

- Teacher
  - B70: `outputs/checkpoints/B70_Taylor_CE_KL_from_B0/artifacts.json`의 `selected_teacher.pt` (SHA-256 `1cbbce98...`)
  - B85: T4 실험의 `teachers/B85/best.pt` (SHA-256 `83e567e7...`, 검증 정확도 68.75%, 16,544,942 parameters)
  - B90: T4 실험의 `teachers/B90/best.pt` (SHA-256 `2ac3274d...`, 검증 정확도 59.25%, 12,336,518 parameters)
- Student: MobileNetV3-Large (4,458,232 parameters), 초기 가중치는 [cub_b0_recovered](../cub_b0_recovered/inputs.json)의 `seed_42.pt`, `seed_43.pt`, `seed_44.pt`
- 데이터: CUB-200-2011, train 4,794장, validation 1,200장 (기존 분할 그대로)
- 60 epochs, batch 16, effective batch 64, AdamW, LR 3e-4, weight decay 1e-4, warmup 5 epoch 후 cosine, AMP
- Loss: `0.5 × CE + 0.5 × 4² × KL`, 온도 T=4
- 체크포인트 선택: validation 정확도가 가장 높은 epoch (`best.pt`)
- test 평가는 진행하지 않았다.

## 결과

Student validation 정확도(%)다. 괄호는 best epoch이며, 표준편차는 표본 표준편차(n−1)다.

| Teacher | seed 42 | seed 43 | seed 44 | 평균 ± 표준편차 |
|---|---:|---:|---:|---:|
| B70 | 73.75 (57) | 73.75 (41) | 73.25 (27) | 73.58 ± 0.29 |
| B85 | 73.25 (44) | 72.58 (41) | 73.50 (48) | 73.11 ± 0.47 |
| B90 | 70.92 (35) | 70.83 (38) | 71.92 (38) | 71.22 ± 0.60 |

같은 seed끼리 비교한 차이(%p)다.

| 비교 | seed 42 | seed 43 | seed 44 | 평균 |
|---|---:|---:|---:|---:|
| B85 − B70 | −0.50 | −1.17 | +0.25 | −0.47 |
| B90 − B85 | −2.33 | −1.75 | −1.58 | −1.89 |
| B90 − B70 | −2.83 | −2.92 | −1.33 | −2.36 |

실행별 상세 값은 `student_validation_summary.csv`, epoch별 기록은 `training_logs/{Teacher}/seed_{seed}/history.json`에 있다.

## 해석

- B85는 B70 대비 평균 −0.47%p로 하락 기준(0.5%p)에 미치지 않고, seed 44에서는 B70보다 높았다. Teacher 정확도는 B70에서 B85로 크게 떨어졌지만 Student 성능은 거의 유지되었다.
- B90은 세 seed 모두 B85보다 1.58~2.33%p 낮았다. 하락 폭이 seed 간 표준편차(0.29~0.60)보다 크므로, 로컬 결과 기준 하락 구간은 B85와 B90 사이다.
- B75, B80 Student KD는 진행하지 않았으므로 그 구간의 값은 비어 있다.

## 환경 차이 주의

- 같은 B70 조건에서 로컬 결과는 L4 결과(`experiments/cub_followup/reference/validation.json`: 72.92, 73.17, 73.50)와 seed별로 +0.83, +0.58, −0.25%p 달랐다. 차이가 일정하지 않으므로 L4 결과에 보정값을 더해 비교할 수 없다.
- 따라서 이 폴더의 결과는 로컬 결과끼리만 비교한다. B0 KD는 L4 결과만 있어 B0 대비 판정에는 사용하지 않았다.

## 실험 자료

- 실행 스크립트: `run_kd_local.py`
- 실행 기록: `training_logs/` (`contract.json`, `history.json`, `status.json`)
- Student 가중치(`best.pt`, `last_model.pt`)와 재개용 체크포인트는 Git에서 제외했다. 로컬 경로는 `outputs/kd_local/{Teacher}/seed_{seed}/`이며, 각 `best.pt`의 SHA-256은 `student_validation_summary.csv`에 있다.
- Drive 링크: 업로드 후 [Drive 권한 검사](../../../GIT_UPLOAD_GUIDE.md#drive-권한-검사)를 거쳐 추가한다.
