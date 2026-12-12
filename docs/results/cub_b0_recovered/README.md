# CUB-200-2011 · 채널 제거 없는 B0 회복과 지식 증류

Taylor 가지치기 실험에서는 채널을 줄이고 CE+KL로 추가 학습했다. 이 대조군은 같은 원본 B0에 같은 회복 일정을 적용하되 **채널을 0개 제거**했다. 원본 B0로 증류한 Student와 비교하면 회복 학습을 추가했을 때의 차이를 볼 수 있다. B70과 비교하면 같은 80 epoch 예산에서 가지치기 절차를 포함했을 때의 차이를 볼 수 있다. B30과 B50의 회복 예산은 각각 40, 60 epoch다.

## 어떤 노트북을 실행할지 고르기

| 목적 | GitHub 배포본 | 입력과 결과 |
|---|---|---|
| 원본 B0부터 회복 | [1. Teacher 회복](../../../notebooks/teacher_B0_recovered_CE_KL_colab.ipynb) | [B0 best.pth](https://drive.google.com/file/d/1xwR2mviCdrSYJ-n2eZuFbd14reVcXuiq/view) → [기존 완료 폴더](https://drive.google.com/drive/folders/1riX_EbEJ_IETV1CVE_11et7jbuDz27eA) |
| 저장된 Teacher로 Student 학습 | [2. Student KD](../../../notebooks/kd_B0_recovered_colab.ipynb) | [COMPLETE.json](https://drive.google.com/file/d/17aLgMDbMr0ldRA4A6PFROsMoytVhND1T/view)과 [epochs_61_80/best.pth](https://drive.google.com/file/d/1nAbaD8W3wq6ze7qcT1yDzRfx23BXGevl/view) → [기존 KD 결과](https://drive.google.com/drive/folders/17TH_AR8rlGl4QtKlMcLZZ0zJbow7_iLc) |
| Teacher 출력을 비교할 배열 생성 | [3. 로짓 추출](../../../notebooks/teacher_logits_export_colab.ipynb) | B0·B30·B50·B70·B0rec → [기존 배열과 MANIFEST](https://drive.google.com/drive/folders/1AMNCB6dzA-sblwxozW6bHDz93PPAsjus) |

**저장된 B0rec이 있으면 2번만 실행한다.** 2번은 학습 중 Teacher에 같은 증강 이미지를 직접 넣는다. 3번은 별도의 분석용 작업이다. 새 Teacher를 사용할 때만 1번 완료 후 2번 또는 3번으로 이동한다. 위 Drive 링크는 읽기용이다. 개인 사본에서 옵션을 수정하고 새 결과는 별도 폴더에 쓴다.

### Colab에서 실행하는 순서

1. 노트북마다 별도의 새 NVIDIA L4 세션을 연다. A 셀은 GPU와 Python 3.13을 먼저 확인한다. 설치가 필요하면 PyTorch cu130 인덱스와 PyPI를 사용한다. 이때 **런타임 → 세션 다시 시작** 후 A부터 다시 실행한다. A가 재시작을 요구하면 다음 셀로 진행하지 않는다.
2. B 셀에서 실제 import한 버전과 GPU를 출력하고 검증한다. 환경은 NVIDIA L4, Python 3.13(기록 3.13.18), CUDA 13.0, `torch==2.11.0+cu130`, `torchvision==0.26.0+cu130`, `numpy==2.1.3`, `Pillow==11.3.0`이다. 재설치 시 원본 셀에 맞춰 torchaudio도 2.11.0+cu130으로 맞춘다.
3. 1절에서 경로와 브랜치를 확인한다. PR 검토 중에는 `fix/b0-recovered-colab-repro`를 사용한다. 병합 후에는 수정본을 포함한 `dev`를 지정할 수 있다. 2절에서 같은 Google 계정으로 Drive 마운트와 API 인증을 허용한다. 저장소를 읽을 수 있어야 한다. 로컬 경로는 `/content/ondeviceAI`다. 동결 ZIP의 SHA-256, CRC, 소스 목록, 코드 ID와 실행 환경을 확인한다.
4. 준비만 할 때는 `STRICT_RUNTIME=True`, `START_TRAINING=False`, `START_EXPORT=False` 기본값을 유지한다. 1번·2번은 3절, 3번은 5절까지 실행한다. 1번의 원본 검증은 Validation 순전파 1회가 필요하다. 3번 준비 단계는 다섯 모델을 복원하고 배열을 만들지 않는다.
5. 실제로 새 실험을 시작할 때만 1절에서 해당 실행 스위치를 켜고 이후 셀을 순서대로 실행한다. 1번은 4~6절, 2번은 4~5절, 3번은 6절이다. 1번·2번은 학습이 완료된 경우에만 Test를 평가한다.

### 입력과 권한

- [공유 폴더](https://drive.google.com/drive/folders/1AXwO6dO8bEYLrVBhr4Cc6GzFCzZpFi1g)에서 아래 입력이 `/content/drive/MyDrive/온디바이스AI/` 기준으로 읽혀야 한다. 동결 코드에 경로가 고정돼 있다. [입력 파일별 링크·크기·SHA-256](inputs.json)과 [Teacher 파일별 링크·검증 기록](teacher/receipts.json)을 확인한다.
- [CUB 원본](https://drive.google.com/file/d/1KllOCSFM_5T3ALwnyrqCuATRzPnh7dHI/view)은 `TeacherSizeKD_NoPruning/inputs/cub200/CUB_200_2011.tgz`에 둔다. [공유 기준 자료](https://drive.google.com/drive/folders/1TiJ0Trkut1uCnyTd0JeIGmxbHMY4B-o2)는 `TeacherSizeKD_TeamCUB_851a48b_v1/results/`에서 읽는다. 이 안의 `data/cub200/splits.json`, `main/cub200/hard_classes.json`과 2번이 사용하는 [초기화 파일](https://drive.google.com/drive/folders/1mXCYKd0WuQ7ZlLjGk_FdQZWo9DpqTHZX) `main/cub200/student_initializations/seed_{42,43,44}.pt`가 필요하다.
- 기존 회복 Teacher 경로는 `B0_recovered_CE_KL_from_B0/`다. 원본 다운로드가 허용된 계정으로 실행한다. 새 실행에는 **본인의 내 드라이브에 실제 빈 폴더**를 만들고 팀원별로 공유한다. 출력 경로에는 바로가기를 쓰지 않는다. 실행자는 쓰기, 팀원은 읽기와 다운로드가 가능해야 한다. Colab 보안 비밀 `ONDEVICE_TEAM_EMAILS`에 본인 포함 전원의 이메일을 쉼표로 구분해 등록하고 노트북에 읽기를 허용한다. 공개 링크만으로는 팀원별 권한 검사를 통과하지 않는다.
- **공유 범위 주의**. 정리 시점에 확인한 기존 산출물과 일부 입력은 링크가 있는 누구나 편집 가능한 상태였다. 팀원별 공유를 요구하는 저장소 가이드보다 범위가 넓다. 기존 권한은 변경하지 않았다. 각 팀원 계정의 다운로드와 새 출력 폴더 접근은 실행 시 확인한다.

### 새 실행과 중단 후 재개

| 작업 | 새 실행 | 재개 |
|---|---|---|
| 1번 | 비어 있는 `TEACHER_OUTPUT`, 여유 공간 25 GiB 이상, `RESUME=False` | 이전 실행이 끝난 뒤 동일 폴더와 설정에 `RESUME=True`. 계획 중단 옵션은 None으로 되돌린다. 비정상 종료 후 이전 런타임이 사라진 것을 확인한 경우에만 `CONFIRM_PREVIOUS_RUNTIME_GONE=True`를 쓴다. |
| 2번 | 새 `KD_OUTPUT`, `RESUME=False`. 기존 Teacher는 `USE_PUBLISHED_TEACHER=True`로 두고, 직접 만든 Teacher는 False와 새 `TEACHER_OUTPUT`을 지정한다. | 동일한 Teacher·코드·설정·출력 폴더에 `RESUME=True`, `STOP_AFTER_EPOCH=None`. 완료한 seed의 계약과 best를 검사하고 진행 중이던 seed의 `last.pt`에서 이어간다. |
| 3번 | 새 `LOGIT_OUTPUT`, `START_EXPORT=True`. Teacher 선택은 2번과 같다. | 동일한 추출 폴더에만 `RESUME_EXPORT=True`. 저장된 파일과 Teacher의 SHA를 확인하고 빠진 split만 추출한다. |

## 조건과 선정 기준

CUB-200-2011의 Train 4,794장, Validation 1,200장, Test 5,794장을 사용했다. split ID는 `1292a6044619289af8f27b729d6fa20e7afbe8f6a382c359638c14d6caba28c9`다. RGB 이미지를 종횡비를 유지해 224에 맞춰 중앙 패딩하고 ImageNet 통계로 정규화한다. 학습에는 수평 반전 확률 0.5와 밝기 0.9~1.1을 사용한다. 평가에는 무작위 증강이 없다.

Hard40은 원본 Git B0의 Validation에서 클래스 간 상호 혼동이 큰 40개를 고정한 집합이다. [클래스 ID와 선정 순서](teacher/receipts.json)를 함께 확인한다. 전체 200개 중 top-1을 예측한 뒤 정답 라벨이 이 집합에 속하는 이미지에서 정확도를 계산한다. Validation은 240장, Test는 1,164장이다. 동결 코드가 확인하는 예전 Native 보조 Hard 목록과 구분한다. Test는 기존 실험에도 사용했으므로 새로운 독립 평가셋으로 해석할 수 없다.

### 1. Teacher 회복

DINOv3 ConvNeXt-Base 원본 B0의 10 epoch 가중치에서 시작해 87,771,464개 파라미터를 유지했다. seed 20261013, batch 16, 유효 batch 64, 평가 batch 8, AdamW, backbone/head 기준 LR 1e-5/1e-4, weight decay 0.05를 사용했다. 손실은 `CE + 0.5 × T² × KL(고정 B0 || 회복 모델)`, T=4다. 각 구간을 네 단계로 나눠 경계마다 optimizer와 scaler를 다시 만들고 2 epoch warmup과 cosine을 적용했다.

다음 구간은 이전 구간의 마지막 모델에서 시작한다. 각 구간의 마지막 1/4에서 Validation 전체 정확도가 가장 높은 모델을 고르며 동률이면 CE가 낮은 순, epoch가 이른 순으로 고른다. 내부 키 30·50·70은 일정 구분에 쓰인다. 원본의 최종 `B0rec`은 아래 표의 `B0rec80`이다. 2번과 3번은 77 epoch에서 선택한 동일한 best를 사용한다.

| 구간 | 선택 epoch | Val 전체 (%) | Val Hard (%) | Test 전체 (%) | Test Hard (%) | 구간 종료 Val 전체 / Hard (%) |
|---|---:|---:|---:|---:|---:|---:|
| B0rec40 | 35 | 84.7500 | 60.8333 | 83.7591 | 64.3471 | 84.4167 / 60.0000 |
| B0rec60 | 59 | 85.0000 | 60.4167 | 83.5174 | 63.9175 | 84.6667 / 60.4167 |
| B0rec80 | 77 | 85.0833 | 60.0000 | 83.5174 | 64.2612 | 84.6667 / 60.0000 |

![회복 구간별 Validation과 Test 전체 및 Hard 정확도](teacher/accuracy.png)

[회복 설정](teacher/config.json) · [80 epoch 학습 로그](teacher/history.csv) · [평가표](teacher/metrics.csv) · [구간별 선택·종료 업데이트 수와 best, last, 재개 파일 링크](teacher/receipts.json)

**원본 B0 검증 예외**. 기본 기준은 1,000/1,200과 CE 0.7331 ± 0.0005다. 기존 L4 실행에서 1,001/1,200과 CE 0.7330471684479227이 나왔다. 기존 실행의 좁은 예외를 재현하려면 1번에서 `ALLOW_KNOWN_B0_1001=True`를 명시한다. 이 옵션도 1,001건에 위 관측 CE 절대 오차 1e-7 이내만 추가 허용한다. 양쪽 모두 고정 파일 ID, 크기와 SHA, 모델 digest, split ID 및 검증 ID·라벨 순서, FP32 eval과 batch 8, 기본 CE 범위, Hard40 목록과 선정 순서가 일치해야 한다. 판정은 `/content/cub_b0_recovered/source/B0_VALIDATION.json`에 남기며 학습 시작 시 출력 폴더에 별도 기록한다.

### 2. Student KD

MobileNetV3-Large를 동일한 초기화 3개에서 각각 60 epoch 학습했다. batch 16, 유효 batch 64, 평가 batch 16, AdamW LR 3e-4, weight decay 1e-4, warmup 5와 cosine을 적용했다. 손실은 `0.5 × CE + 0.5 × T² × KL(Teacher || Student)`, T=4다. 60 epoch 전체에서 Validation 전체 정확도, CE, 이른 epoch 순으로 고른 각 best를 Test에서 평가했다.

| seed | 선택 epoch | 선택 Val 전체 (%) | 종료 Val 전체 (%) | Test 전체 (%) | Test Hard (%) |
|---|---:|---:|---:|---:|---:|
| 42 | 49 | 71.7500 | 71.1667 | 72.7994 | 52.7491 |
| 43 | 45 | 72.8333 | 72.0833 | 72.5923 | 53.1787 |
| 44 | 47 | 73.0000 | 72.3333 | 72.3507 | 51.0309 |
| 평균 ± 표본 SD | — | — | — | **72.5808 ± 0.2246** | **52.3196 ± 1.1365** |

![Student 검증 정확도와 seed별 Test 정확도](student/accuracy.png)

[설정](student/config.json) · [180 epoch 학습 로그](student/history.csv) · [선택 및 종료 Validation과 Test](student/metrics.csv) · [평균과 표본 표준편차](student/summary.json) · [완료 상태와 학습·재개 파일 링크](student/receipts.json)

#### 같은 split과 Hard40으로 평가한 비교값

세 seed의 평균 차이를 %p로 표시한다. 표준편차는 seed 3개의 표본 표준편차(n−1)다. 검증한 [기존 결과표](../cub_taylor_ce_kl_from_b0/student_metrics.csv)와 [이미지별 예측](../cub_taylor_ce_kl_from_b0/predictions)을 참조했다. 비교한 15개 실행 모두 동일한 Test ID와 라벨 순서, Hard40 포함 여부를 확인했다. 각 seed는 동일한 초기화에서 출발한다.

| 비교 조건 | 비교군 전체 (%) | 비교군 Hard (%) | B0rec KD − 비교군 전체 (%p) | B0rec KD − 비교군 Hard (%p) |
|---|---:|---:|---:|---:|
| Student-only | 67.4836 ± 0.4673 | 47.2509 ± 1.9685 | +5.0972 | +5.0687 |
| B0 KD | 72.2184 ± 0.4143 | 51.3173 ± 1.2867 | +0.3624 | +1.0023 |
| B30 KD | 72.4313 ± 0.2976 | 51.4605 ± 0.9908 | +0.1496 | +0.8591 |
| B50 KD | 72.7649 ± 0.1990 | 51.7468 ± 0.3472 | -0.1841 | +0.5727 |
| B70 KD | 72.8857 ± 0.1827 | 52.0619 ± 0.6819 | -0.3049 | +0.2577 |

B0rec40과 B0rec60의 Student는 학습하지 않았다. B30·B50의 Student 비교에는 회복 학습 예산 차이도 포함된다. 세 seed는 같은 Teacher를 사용한 Student 반복이며 Teacher를 독립적으로 세 번 학습한 결과로 해석할 수 없다.

### 3. Teacher 로짓

[배열별 링크·파일명·shape·dtype·크기·SHA-256](logits/arrays.csv) · [MANIFEST 기록](logits/MANIFEST.json) · [저장된 로짓에서 다시 집계한 정확도](logits/accuracy.csv)

B0, B30, B50, B70, B0rec의 train/val/test 로짓은 각각 float32 `(4794, 200)`, `(1200, 200)`, `(5794, 200)`이다. 15개 모두 FP32 eval, batch 8, 평가 전처리를 사용했다. split별 이미지 ID와 라벨은 같은 행 순서의 int64 1차원 배열 6개다. 데이터, 가중치, 재개 체크포인트와 모든 배열은 Drive에만 둔다.

B30·B50·B70 다운로드에서 Drive 메타데이터의 버전만 1에서 3으로 바뀌었다. [고정된 배포 목록](../cub_taylor_ce_kl_from_b0/artifacts.json)의 파일 ID·크기·SHA-256이 모두 일치해야 버전 차이를 허용한다. 전송 전후 메타데이터가 다르거나 로컬 바이트 검증이 실패하면 중단한다.

**B50 기록 차이**. 저장된 Test 로짓의 top-1은 4,772/5,794(82.3611%)이고 [기존 B50 예측표](../cub_taylor_ce_kl_from_b0/predictions/teacher_50.csv)는 4,771/5,794(82.3438%)다. ID 3723의 정답은 63이고 예측이 기존 58에서 저장 로짓 63으로 다르다. 이 한 건의 원인은 확인되지 않았다. 나머지 네 모델은 Test 예측이 모두 일치했다. 기존 평가표는 유지했다.

## 근거와 검증 범위

- [실행 당시 1번](https://colab.research.google.com/drive/1n5aiqaEKgw0xYD1oMbvlX8RX4CRxei9b), [2번](https://colab.research.google.com/drive/1Uo-cRwB_RDyzYNqLIDyqWxt5Rtq0Nlhl), [3번](https://colab.research.google.com/drive/151CotmD2i-bovNO2uos8w3m3X8naG6hG)은 당시 포크를 사용했다. 공유본은 팀 저장소를 사용하며 동결 ZIP은 그대로다. 1번의 런타임 함수 교체는 명시적 예외 판정으로 옮기고 3번의 버전 처리는 다운로드 함수에 한정했다. 기존 노트북과 결과는 변경하지 않았다.
- 기존 실행의 L4와 Python·torch·CUDA는 Colab 출력에서 확인했다. 1번은 고정 환경 대조 기록, 2번은 seed별 환경 파일로 나머지 라이브러리도 확인했다. 3번은 설치 명령과 저장 출력을 확인했다. 3번의 기존 출력에는 네 패키지의 실제 import 버전 전체가 없다.
- Teacher는 구간별 설정·완료 기록·학습 로그와 세 Test 예측표를 대조했다. Student는 세 seed의 상태·계약·환경·학습 로그, 60 epoch 완료와 선택 epoch, Test 예측표를 대조했다. 기존 통합 CSV에서는 각 실험의 세 행만 사용했다. 21개 배열은 저장 바이트의 SHA-256을 계산해 Drive와 MANIFEST에 맞춰 보고 헤더와 크기를 검사했다. ID·라벨은 동결 split에서 같은 순서로 만든 값과 일치했다. 가중치와 재개 파일은 Drive의 SHA-256을 기록했으며 로컬에 내려받아 복원하지 않았다.
- 수정본은 로컬에서 노트북 형식, 코드 셀 구문·출력 제거, 동결 ZIP, 정상·거부 조건과 집계값을 확인했다. 새 L4에서 수정본의 설치·재시작·Drive 인증·모델 복원까지는 실행하지 않았다. 결과 정리를 위한 재학습이나 로짓 재추출은 없었다.
- 학습 예산은 기존 고정 실험을 따랐다. Student 로그에는 실제 AMP 생략 횟수나 검증 Hard 지표가 없어 추정하지 않았다. 선택 epoch와 종료 epoch의 검증 성능을 구분했다.

저장소 루트에서 아래 명령을 실행한다. 기본 검증은 Git의 표와 목록만 읽는다. 21개 원본 파일이 있는 환경에서는 검증 명령에 `--arrays /경로/teacher_logits_CUB`를 붙이면 NumPy로 바이트와 예측까지 확인한다. 그림 생성은 Matplotlib이 필요하다.

```bash
python -m unittest experiments.cub_taylor_kd.test_recovered_checks experiments.test_drive_access
python docs/results/cub_b0_recovered/verify_results.py
python docs/results/cub_b0_recovered/plot_results.py
```
