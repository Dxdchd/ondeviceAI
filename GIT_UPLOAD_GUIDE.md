# CUB 실험 Git 업로드 안내

## Drive 권한 검사

각자 사용하는 실험 결과 폴더만 공유한다. 개인 Drive 전체를 공유하거나 인터넷에 공개할 필요가 없다. 검사 도구는 폴더를 만들거나 권한을 변경하지 않는다.

1. **명단 등록** — 팀에서 한 명단을 정하고 각자 Colab의 열쇠 아이콘에서 보안 비밀 `ONDEVICE_TEAM_EMAILS`를 등록한다. 본인 포함 전원의 Google 계정을 쉼표로 구분해 같은 순서로 입력하고 해당 노트북에만 액세스를 허용한다. 실제 명단은 코드, 실행 출력, Git에 남기지 않는다.
2. **결과 폴더 공유** — Drive에서 해당 실험의 결과 폴더를 선택하고 팀원 각 계정에 뷰어 이상 권한을 부여한다. 일반 액세스는 제한됨으로 유지하고 뷰어의 다운로드를 허용한다. Drive 마운트와 API 인증에는 같은 계정을 사용한다.
3. **실행 전 확인** — CUB Taylor Teacher와 KD, B0 회복 대조군 Teacher와 KD, 로그잇 추출, [후속 실험](experiments/cub_followup/README.md)의 Colab 노트북에서 학습 또는 추출 셀을 실행하면 자동 검사한다. 실행 계정에 쓰기 권한이 없거나 명단 중 한 명이라도 권한을 확인할 수 없으면 중단한다. 표시된 순번의 계정에 권한을 부여하고 같은 셀을 다시 실행한다.
4. **결과 공유 전 확인** — 아래 명령으로 실제 공유할 파일과 폴더 링크를 각각 검사한다. 다른 팀원이 해당 계정으로 최종 파일을 열고 다운로드를 확인한 뒤 [실험 기록](docs/실험기록양식.md)에 링크와 확인 결과를 남긴다. 로컬 실험과 이전 버전 노트북도 이 단계를 거친다.

로컬에서는 `google-auth`, `google-api-python-client`, Drive 메타데이터 조회가 가능한 Google 사용자 기본 인증과 같은 이름의 환경 변수를 사용한다. 저장소 루트에서 링크 또는 ID를 공백으로 구분해 전달한다.

```bash
python -m experiments.drive_access "결과_폴더_링크" "모델_파일_링크"
```

Colab에서 저장소를 불러온 경우 인증 셀 실행 후 같은 커널에서 다음과 같이 확인한다. 후속 실험 ZIP에서는 첫 줄의 `experiments.drive_access`를 `ondevice_drive_access`로 바꾼다.

```python
from experiments.drive_access import check_team, drive_id, drive_service, team_emails
check_team(drive_service(), drive_id("최종_파일_링크"), team_emails())
```

**검사 범위** — 등록한 명단에 있는 개별 계정의 직접 또는 상속 권한을 확인한다. 명단 자체의 누락, 그룹 구성원, 기관 정책과 나중에 변경된 권한은 보장하지 않는다. 공개 링크만으로는 통과하지 않는다. 폴더 검사는 하위 파일마다 별도로 적용된 제한을 모두 확인하지 않는다.

- Colab의 내 드라이브 경로에서는 같은 이름의 폴더와 바로가기를 피한다. 기존 동결 실행 코드가 새 실행 폴더를 만들기 전에는 그 결과를 상속할 상위 실행 폴더를 검사한다.
- 권한 확인이 안 되면 계정, 링크, 휴지통과 공유 설정을 확인한다. 입력 파일이 보이지 않으면 소유자에게 해당 계정의 다운로드 권한을 요청한다.

## 기존 CUB 실험 업로드 기록

기준 브랜치는 `dev`, 원래 기준 커밋은 `096e1f12185dca70c51296596499706b3378e1e7`이다. CUB 노트북과 결과 자료를 별도 원격 브랜치 없이 `dev`에 직접 반영한다.

## 포함할 파일

- `.gitignore`, `README.md`, 이 안내문.
- `notebooks/teacher_B30_50_70_Taylor_CE_KL_from_B0_colab.ipynb`.
- `notebooks/kd_Taylor_CE_KL_from_B0_colab.ipynb`.
- `experiments/cub_taylor_kd/`: bootstrap, 복원 helper, 동결 실행 코드 ZIP 두 개와 manifest.
- `docs/results/cub_taylor_ce_kl_from_b0/`: 완료 근거, 결과 요약, 예측 CSV, 검증과 다운로드 목록.
- `outputs/checkpoints/B30_Taylor_CE_KL_from_B0/`, `B50_Taylor_CE_KL_from_B0/`, `B70_Taylor_CE_KL_from_B0/`: Teacher 설정, history, 실제 pruning spec, metrics와 모델 링크.
- `outputs/checkpoints/KD_Taylor_CE_KL_from_B0/`: Student 12개 작업의 설정, history, metrics와 모델 링크.
- `tools/download_cub_checkpoints.py`: 기본 목록 조회, 요청 시 checksum 검증 다운로드.

기존 저장소는 `.pt`, `.pth` 가중치를 Git에서 제외하고 결과 JSON과 Drive 링크를 공유한다. 이 방식을 유지했다. 새 selected 모델은 Teacher 3개와 Student 12개다. 원본 B-0는 기존 체크포인트를 참조한다. 최종 모델은 선택된 best이며, 다음 목표를 잇는 LAST와 optimizer resume 링크는 별도 메타데이터에 있다.

## 로컬 저장소에서 올리기

현재 준비 폴더를 그대로 사용할 경우 다음 순서로 검토하고 실행한다.

```powershell
git status --short
git add -- .gitignore README.md GIT_UPLOAD_GUIDE.md notebooks/teacher_B30_50_70_Taylor_CE_KL_from_B0_colab.ipynb notebooks/kd_Taylor_CE_KL_from_B0_colab.ipynb experiments/cub_taylor_kd docs/results/cub_taylor_ce_kl_from_b0 outputs/checkpoints/B30_Taylor_CE_KL_from_B0 outputs/checkpoints/B50_Taylor_CE_KL_from_B0 outputs/checkpoints/B70_Taylor_CE_KL_from_B0 outputs/checkpoints/KD_Taylor_CE_KL_from_B0 tools/download_cub_checkpoints.py
git diff --cached --stat
git commit -m "feat(cub): B0 기반 Taylor 가지치기와 KD 결과 추가"
git push origin dev
```

이 명령은 현재 로컬 `dev`의 커밋을 GitHub의 `dev`에 반영한다. 사용자 저장소의 Git 인증으로 실행하며 강제 push를 사용하지 않는다. 원격 `dev`가 달라졌으면 먼저 최신 변경을 확인하고 통합한다. 다른 작업 폴더에 변경분 ZIP을 적용할 때는 기준 커밋과 기존 변경을 확인하고 README와 `.gitignore` 변경을 검토한다. 기존 사용자 변경을 덮어쓰지 않는다.

## 검증 범위

노트북 형식과 AST, 비어 있는 실행 출력, 정확한 runtime ZIP SHA와 코드 manifest, 별도 process의 Native 초기화와 계획 조회를 확인했다. Teacher 3개와 Student 12개 history의 선택 규칙, Test CSV 19개와 각 5,794개 ordered ID, 정확도와 CE, Hard 지표를 다시 계산했다. Student 5조건의 세 seed 평균과 표본 SD도 대조했다.

가중치는 이번 준비 작업에서 다운로드하지 않았다. 모델 SHA는 완료 영수증의 값을 보존하고, Drive에서 selected 15개 파일의 ID와 크기, 계정 접근 가능 상태를 확인했다. 새 모델 tensor 복원과 GPU 추론 검증은 하지 않았다. 저장 결과 검증과 새 노트북의 GPU 재실행을 구분한다.

현재 새 selected 모델의 Drive 파일은 공개 공유 상태가 아니다. 다운로드에는 해당 파일에 접근 가능한 Google 계정이 필요하다. 공유 권한을 바꾸지 않았다. 문서 링크와 모델 접근 범위는 별개다.

원본 학습 노트북과 완료 결과는 그대로 보존했다. 새 노트북의 기본값은 학습을 시작하지 않으며, 단순히 결과를 보기 위해 학습 셀을 다시 실행할 필요가 없다. [완료 결과](docs/results/cub_taylor_ce_kl_from_b0/README.md)와 [실행 안내](experiments/cub_taylor_kd/README.md)를 참고한다.
