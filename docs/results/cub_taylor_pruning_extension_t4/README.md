## 실험 목적

기존 B70 LAST 체크포인트에서 추가적인 Taylor Pruning을 진행하여 높은 Pruning Ratio에서 Teacher의 성능 저하 추이를 확인하고, 후속 Student KD 실험에 필요한 모델을 확보하였습니다.

## 변경 사항

- T4 환경의 Teacher 전용 Pruning 노트북 추가
- B70 LAST에서 B75, B80, B85, B90, B95까지 Iterative Pruning 진행
- 각 단계에서 5 Epoch CE+KL Recovery 학습 수행
- 실험 설정, 학습 기록, 결과 CSV 및 체크포인트 정보 추가

## 실험 결과

| Teacher | Validation Accuracy | Parameters | 누적 Recovery Epoch |
|---|---:|---:|---:|
| B75 | 76.92% | 24.90M | 85 |
| B80 | 73.50% | 20.73M | 90 |
| B85 | 68.75% | 16.54M | 95 |
| B90 | 59.25% | 12.34M | 100 |
| B95 | 43.58% | 8.15M | 105 |

B85 이후 Teacher의 Validation Accuracy 하락 폭이 크게 증가하는 경향을 확인하였습니다.

## 실험 환경

Colab에서 L4 사용이 불가능하여 Tesla T4를 사용하였습니다. 라이브러리 버전, 데이터 분할, Taylor Pruning 방식 및 Recovery 학습 설정은 기존 조건을 유지하였습니다.

## 후속 실험

현재 Teacher 학습까지 완료하였으며, Student KD 및 Test 평가는 진행하지 않았습니다.

추후 각 Teacher에 대한 Student KD를 진행하여 Pruning Ratio에 따른 Student 성능의 최적점 및 하락 구간을 확인할 예정입니다.

## 실험 자료

- 실행 노트북: `notebooks/CUB_B70_T4_teacher_only.ipynb`
- 실험 결과: `docs/results/cub_taylor_pruning_extension_t4/`
- 체크포인트: [Google Drive](https://drive.google.com/drive/folders/18insBhXq_jgHK6yiPMFGXQBT1Uh_X4G1?usp=sharing)
