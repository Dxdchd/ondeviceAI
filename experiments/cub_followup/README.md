# Colab 추가 실험

큰 Teacher를 계속 줄였을 때 학생의 성적이 어디서 내려가는지, 비슷한 크기의 Tiny Teacher와 비교하면 어떤 차이가 있는지 확인한다. Student는 모든 조건에서 200종 분류용 MobileNetV3-Large이며, 파라미터 수는 4,458,232개다.

## 업로드와 실행

저장소 루트에서 `python -m experiments.cub_followup.build_package --output outputs/colab_followup_team`을 실행한다. 생성된 `cub_followup_upload.zip`에는 기존 자료를 사용하는 노트북 세 개, 재생성 노트북 한 개, `cub_followup_runtime.zip`, 이 안내문과 `checksums.json`이 들어 있다. 같은 빌드의 노트북과 ZIP을 함께 사용한다. 모델 가중치와 원본 이미지는 포함하지 않는다.

Colab 보안 비밀 `ONDEVICE_TEAM_EMAILS`에 본인을 포함한 전원의 Google 계정을 쉼표로 구분해 등록한다. 입력 검사 후 각자의 `PROJECT_ROOT / RUN_NAME` 결과 폴더를 팀원 전원에게 공유한다. 학습을 시작할 때 권한이 확인되지 않으면 중단한다. `auto`는 기존 Teacher와 Student 원본의 다운로드 가능 여부도 조회한다. 실험 종료 후 실제 공유할 파일도 [Drive 권한 검사](../../GIT_UPLOAD_GUIDE.md#drive-권한-검사)를 거친다.

기존 실행의 코드 식별자가 다르면 새 ZIP으로 이어서 학습할 수 없다. 진행 중인 실험은 원래 노트북과 ZIP을 유지하고 공유 링크를 별도로 검사한다.

1. Colab에서 L4 GPU 런타임을 선택한다. 기존 학습 환경은 Python 3.13, torch 2.11.0+cu130, torchvision 0.26.0+cu130, NumPy 2.1.3, Pillow 11.3.0이다.
2. 노트북을 업로드하고 첫 설정 셀의 `PROJECT_ROOT`, `DATA_ROOT`, `TINY_WEIGHTS`를 실제 경로에 맞춘다. Drive 결과 폴더는 기존 `온디바이스AI` 폴더 아래 새 `cub_pruning_tiny_followup_v1`이다.
3. Drive 연결과 인증 셀을 실행한다. runtime 업로드 창이 뜨면 `cub_followup_runtime.zip`을 선택한다. 재접속할 때는 다시 업로드하거나 Drive에 둔 ZIP 경로를 `RUNTIME_ZIP`에 지정한다.
4. 환경과 입력 검사 결과를 확인한다. 기본 `START_TRAINING=False`에서는 학습하지 않는다. 다른 환경이면 설치할 버전과 GPU를 먼저 맞추고 새 세션에서 실행한다. 검사 조건을 제거해 통과시키지 않는다.
5. `START_TRAINING=True`, `STOP_AFTER_EPOCH=1`로 한 epoch를 실행한다. 실제 GPU 메모리, 시간과 저장 상태를 확인한다.
6. 문제가 없으면 `STOP_AFTER_EPOCH=None`으로 바꾸고 같은 실행 셀을 다시 실행한다. 마지막 완료 epoch부터 이어간다.

### 전체 자동 실행

`kd_compare_and_analyze_colab.ipynb`의 `ACTION="auto"`를 선택하면 Teacher 확장, Tiny 준비, seed 42 탐색, 필요한 추가 비율, 세 seed 확인, 조건 고정, 평가를 순서대로 실행한다. `STOP_AFTER_EPOCH=1`이면 첫 가지치기 Teacher의 한 epoch만 실행하고 멈춘다. `None`이면 전체 실험을 진행한다. 이미 고정한 실행은 평가만 재개한다.

### 단계별 실행

| 노트북 또는 ACTION | 하는 일 |
|---|---|
| teacher_pruning_extension_colab.ipynb | B-70 LAST에서 75, 80, 85, 90, 95%를 준비한다. 필요한 경우 97.5, 99%도 추가한다. |
| teacher_tiny_matched_colab.ipynb | 공식 DINOv3 Tiny를 B-0 원학습 설정으로 20 epoch 학습한다. |
| KD의 status | validation 점수와 다음 작업을 표시한다. |
| KD의 explore | 새 조건을 seed 42로 60 epoch 학습한다. |
| KD의 confirm | 고정된 규칙으로 고른 조건에 seed 43, 44를 추가하고 Tiny는 세 seed 모두 학습한다. |
| KD의 freeze | 필요한 학습이 완료됐는지 검사하고 Test 이전 선택을 고정한다. |
| KD의 evaluate | 고정된 모델만 평가해 CSV, 그래프와 보고서를 만든다. |

`explore` 뒤 추가 비율이 필요하다고 나오면 Teacher 확장 노트북과 `explore`를 다시 실행한다. 자동 실행에서는 이 왕복을 코드가 수행한다. 동시에 두 노트북에서 같은 결과 폴더에 쓰지 않는다.

## 필요한 입력

- CUB-200-2011 원본 11,788장과 네 메타데이터 파일이다. `DATA_ROOT`가 직접 `images`와 `classes.txt` 등을 포함하거나 CUB 폴더를 포함해야 한다. 공식 이미지 다운로드와 압축 해제는 기존 자료를 사용한다. 입력 검사에서 모든 이미지의 존재와 공유 split 순서를 확인한다.
- B-0, B-70 LAST와 기존 평가 모델은 동결한 Drive 파일 ID로 읽는다. 접근 가능한 Google 계정으로 인증해야 한다. 다운로드 후 원본 SHA-256과 파일 크기를 확인한다.
- Student 초기 가중치는 기존 `TeacherSizeKD_TeamCUB_851a48b_v1/results/main/cub200/student_initializations/seed_42.pt`와 seed 43, 44 파일이다. 초기 가중치를 새로 무작위 생성해 대체하지 않는다.
- Student-only baseline은 기존 `results/main/cub200/students/baseline/seed_*/best.pt`를 사용한다. 경로는 PROJECT_ROOT 아래에서 해석한다.
- Tiny는 `dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth` 원본이 필요하다. [DINOv3 공식 안내](https://github.com/facebookresearch/dinov3)에서 접근 권한이 있는 가중치를 준비한다. 파일명, SHA-256 접두사, backbone 구조를 확인하고 전체 SHA-256을 결과에 고정한다. [고정한 공식 소스](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/hub/backbones.py)의 Tiny와 같은 계열이다.

## 비교 조건

Teacher 회복 학습은 5 epoch마다 누적 제거율을 높인다. 75~95%는 5%포인트 간격이고, 이후는 97.5%, 99%다. `ceil(original_hidden × remaining_fraction)`으로 남길 폭을 정하고 실제 제거율도 기록한다. 원래 채널 번호를 계속 추적하며 새로 생긴 모델을 다시 무작위 초기화하지 않는다.

Taylor는 기존 동결 코드의 post-GELU gate에 대한 표본별 CE gradient 제곱 평균이다. Train에서 고정한 클래스별 2장, 총 400장을 사용한다. gradient는 FP32, 누적과 순위는 CPU FP64다. 회복은 B-0를 FP32 eval로 고정한 `CE + 0.5 × 4² × KL(B0 || pruned)`다. 배치 16, 유효 배치 64, AdamW weight decay 0.05, backbone/head LR 1e-5/1e-4를 사용하고 각 단계에서 optimizer와 scaler를 새로 만든다. 단계 안에서는 warmup 2 epoch와 기존 cosine 수식을 유지한다. 데이터 순서는 이전 80 epoch 뒤에서 이어간다.

각 단계의 BEST는 5 epoch 전체에서 validation 정확도, CE, 이른 epoch 순서로 선택한다. LAST는 다음 단계 시작용이다. 기존 마지막 quarter가 5 epoch였던 것과 같은 평가 길이를 사용하되, 확장 단계마다 별도 Teacher를 저장한다.

Tiny는 B-0 원학습과 같이 seed 0, 배치 8, 20 epoch, AdamW weight decay 0.01, backbone/head LR 1e-5/1e-4, scheduler 없음, CE, AMP FP16 학습을 사용한다. 검증은 FP32, 배치 8이다. Tiny 준비에 KL은 넣지 않는다. 원학습처럼 epoch별로 새 증강 seed를 지정하지 않고 학습 RNG와 shuffle generator 상태를 이어간다.

Student KD는 60 epoch, 배치 16, 유효 배치 64, AdamW LR 0.0003, weight decay 0.0001, warmup 5 epoch와 cosine이다. `0.5 × CE + 0.5 × 4² × KL(Teacher || Student)`를 사용한다. Teacher와 Student 학습 forward는 기존 KD처럼 AMP이고, 검증은 FP32, 배치 16이다. 동일 seed에서는 초기 가중치, 이미지 순서와 표본별 증강이 같다. 마지막 작은 누적 그룹도 실제 이미지 수로 gradient를 나눈다.

## 하락 판정과 Test 분리

seed 42의 validation으로 처음 감소한 지점과 앞선 최고점 또는 B-0보다 0.5%포인트 이상 낮아진 지점을 따로 찾는다. 95%까지는 반드시 탐색한다. 두 주요 하락 기준 중 하나라도 없거나 하락 뒤 두 지점이 없으면 97.5%, 99%까지 확장한다. 99%에서도 조건을 채우지 못하면 결과의 한계로 남긴다.

주요 하락 후보, 직전 지점, 이후 두 지점, 비교 최고점과 최종 최대 제거율은 세 seed로 확인한다. 후보가 없으면 새 조건 중 최고점과 마지막 지점을 확인한다. 같은 조건은 한 번만 작업 목록에 넣는다. 세 seed 평균이 0.5%포인트 이상 낮고 세 seed 모두 감소하면 일관된 평균 하락으로 표시한다. seed별 방향이 다르면 불확실하다고 표시한다. 이것은 통계적 유의성 검정이 아니다.

`FINAL_SELECTION.json`을 만든 뒤에는 같은 실행에 학습을 추가할 수 없다. `historical_test.json`은 최종 평가에서만 읽는다. 기존 Test 수치는 원본 기록을 재사용하고 새 모델만 Test 추론한다. validation 분석에는 모든 비교 모델을 다시 추론한다. 한 seed 결과의 SD는 빈 값이고, 세 seed의 SD는 표본 표준편차다. 같은 seed끼리 뺀 KD 개선량과 B-0 대비 차이를 평균한다.

Tiny와 B-70은 크기가 비슷하지만 구조, 사전학습 가중치, 회복 학습 이력이 다르다. 높은 가지치기 비율일수록 누적 회복 학습도 많다. 엔트로피, 확률 차이, KL, 오답 일치와 학습 곡선은 가능한 설명의 근거이며, 크기만의 인과 효과를 입증하지 않는다. 이미 본 Test를 사용하는 후속 실험이라는 사실도 보고서에 명시한다.

## 저장, 재개와 결과

매 epoch마다 모델, optimizer, scaler, RNG, shuffle generator, history와 BEST를 하나의 체크포인트에 저장한다. 저장과 checksum 확인이 끝나면 commit 포인터를 바꾼다. 중간에 종료되면 이전 완료 epoch에서 재개하며 부분 epoch는 반복한다. 두 저장 슬롯을 유지해 저장 중 종료에 대비한다. `BEST`만 먼저 갱신되는 상태를 만들지 않는다.

프로세스가 정상 종료되면 `WRITER_LOCK`을 해제한다. Colab 강제 종료 후에는 잠금이 남을 수 있다. Colab의 세션 관리에서 이전 실행이 끝난 것을 확인한 뒤 결과 폴더의 `active_operation/WRITER_LOCK`과 해당 작업 폴더의 `WRITER_LOCK`만 제거한다. 체크포인트와 COMMITTED.json은 지우지 않는다. 코드나 라이브러리가 달라진 실행을 같은 결과 폴더에 섞지 않는다.

| 파일 | 의미 |
|---|---|
| EXPERIMENT.json, PREFLIGHT.json | 데이터, 환경, 코드와 원본 검사 기록이다. |
| teachers/*/PRUNING.json | 제거율, 중요도, 남긴 원래 채널 번호와 실제 크기다. |
| teachers 또는 students 아래 history.json | epoch별 성능, loss, 적용한 update와 AMP skip, 시간과 메모리다. |
| EXPLORATION.json, CONFIRMATION_PLAN.json | validation 기반 탐색과 반복 계획이다. |
| FINAL_SELECTION.json | Test 전에 고정한 체크포인트 목록이다. |
| evaluation/REPORT.md | 관찰, 가능한 설명, 미확인 원인으로 나눈 보고서다. |
| evaluation/*metrics.csv, student_summary.csv | 반복별 수치와 평균, 표준편차다. |
| evaluation/validation_diagnostics.csv | 엔트로피, 확률 차이, KL과 정오답 일치 지표다. |
| evaluation/validation/ | 클래스별 정확도와 혼동행렬이다. |
| evaluation/predictions/ | 새 조건의 Test 예측 원문이다. |
| evaluation/figures/ | 제거율, 크기, 학습 곡선 그림이다. |

## 로컬 검증과 재패키징

저장소 루트에서 실행한다.

```bash
python -m unittest experiments.cub_followup.tests.test_followup -v
python -m experiments.cub_followup.build_package
```

테스트는 CPU의 작은 모델로 중단과 재개 일치, 동결된 기존 KD 학습 루프와 동일한 update, 마지막 작은 누적 그룹, Taylor 제거와 복원, 실제 구조의 파라미터 수, 탐색 규칙과 metric 계산을 확인한다. 이 검증을 실제 L4 실행이나 추가 실험 완료로 해석하지 않는다. runtime ZIP은 코드와 메타데이터만 포함한다. 실제 모델 forward, GPU 메모리와 소요 시간은 Colab에서 첫 epoch를 실행해 확인한다.

원본 동결 runtime ZIP과 그 안의 DINOv3 라이선스는 변경하지 않는다. 추가 실행 코드에는 별도 code ID를 부여한다. 기존 노트북과 결과 파일도 덮어쓰지 않는다.
# 원본 파일에 접근할 수 없는 경우

`cub_reproduction_autorun_colab.ipynb`는 누락된 원본을 재생성하는 별도 실행 경로다. 앞의 세 노트북은 원본 조건을 엄격하게 검사하는 경로로 유지한다.

- 원본 B-0는 SHA-256으로 검증한다. CUB는 공식 Caltech 아카이브의 MD5와 기존 분할을 검증한다.
- Tiny는 [timm의 DINOv3 LVD1689M 배포본](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m)을 고정 revision과 SHA-256으로 받는다. 이름만 변환해 원래 DINOv3 모듈에 strict 로드한다. 원본 .pth와 바이트가 같다는 주장은 하지 않는다.
- B-70 LAST 대신 B-0부터 Taylor iterative 가지치기를 재실행한다. 0부터 30%는 7.5%포인트씩, 이후 95%는 5%포인트씩 제거하고 매 단계 5 epoch 회복한다. 97.5%, 99% 확장 규칙은 유지한다.
- Student 초기 가중치를 seed별로 재생성하고 모든 Teacher 조건에서 공유한다. 원래 tensor digest와 일치 여부를 기록한다.
- 현재 CUDA GPU를 고정 기록한다. 배치, 유효 배치, optimizer, 학습률, epoch, KD loss는 유지한다.
- Student-only, B0, B30, B50, B70도 재학습한다. 기존 정확도를 새 실험 평균에 섞지 않는다.
- 재생성 비교는 새로운 실행 폴더에서 시작한다. 코드나 GPU가 달라진 상태로 이어 학습하지 않는다.
