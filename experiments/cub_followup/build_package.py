"""네 Colab 노트북과 검증 가능한 업로드 ZIP을 생성한다."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
NAMES = ("teacher_pruning_extension_colab", "teacher_tiny_matched_colab", "kd_compare_and_analyze_colab")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def zip_files(destination, files):
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 28, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)


def cell(kind, source):
    value = {"cell_type": kind, "metadata": {}, "source": source.strip().splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def notebooks(runtime_sha, scaffold=None):
    titles = ["B-70 이후 Taylor 가지치기", "B-0 조건에 맞춘 Tiny Teacher", "KD 탐색과 Tiny 비교"]
    explanations = [
        "75, 80, 85, 90, 95% Teacher를 먼저 만든다. KD 탐색 결과에서 추가 비율이 필요하면 이 노트북을 다시 실행한다.",
        "DINOv3 ConvNeXt-Tiny를 20 epoch 학습한다. B-0의 원학습과 같은 설정을 사용하며 KL은 추가하지 않는다.",
        "seed 42로 전체 추이를 본 뒤 필요한 조건을 세 seed로 확인한다. 선택을 고정한 다음에만 Test를 평가한다."]
    setup = '''from pathlib import Path
import hashlib
import json
import sys
import tempfile
import zipfile

archive_path = Path(RUNTIME_ZIP)
if not archive_path.is_file():
    from google.colab import files
    print("cub_followup_runtime.zip 파일을 업로드하세요.")
    uploaded = files.upload()
    archive_path = Path("/content/cub_followup_runtime.zip")
    if not archive_path.is_file():
        raise FileNotFoundError("파일 이름이 cub_followup_runtime.zip인지 확인하세요.")
    del uploaded
expected_sha = "RUNTIME_SHA_PLACEHOLDER"
if hashlib.sha256(archive_path.read_bytes()).hexdigest() != expected_sha:
    raise ValueError("노트북과 runtime ZIP의 버전이 다릅니다.")
if "cub_followup" in sys.modules:
    import cub_followup
    package_parent = Path(cub_followup.__file__).parent.parent
else:
    package_parent = Path(tempfile.mkdtemp(prefix="cub_followup_package_", dir="/content")).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            target = (package_parent / item.filename).resolve()
            if not target.is_relative_to(package_parent):
                raise ValueError("허용하지 않는 ZIP 경로입니다.")
        archive.extractall(package_parent)
    sys.path.insert(0, str(package_parent))
manifest = json.loads((package_parent / "PACKAGE_MANIFEST.json").read_text())
for relative, wanted in manifest["sha256"].items():
    path = package_parent / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != wanted:
        raise ValueError("압축 해제한 코드가 다릅니다: " + relative)
from cub_followup.experiment import Experiment
from cub_followup.runtime import check_environment
experiment = Experiment(PROJECT_ROOT, DATA_ROOT, run_name=RUN_NAME)
print("패키지 검증 완료:", experiment.code_id)
'''.replace("RUNTIME_SHA_PLACEHOLDER", runtime_sha)
    output = []
    sharing = ("각자 사용하는 결과 폴더에 팀원 전원을 뷰어 이상으로 공유한다. "
               "Colab 보안 비밀 ONDEVICE_TEAM_EMAILS에 본인을 포함한 팀원 전원의 Google 계정을 쉼표로 구분해 "
               "등록하고 노트북 액세스를 허용한다. Drive 마운트와 인증에 같은 계정을 사용한다. "
               "권한 검사는 공유 설정을 변경하지 않는다.")
    for index, (name, title) in enumerate(zip(NAMES, titles)):
        destination = REPO / "notebooks" / (name + ".ipynb")
        if scaffold:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "base.ipynb"
                subprocess.run([sys.executable, str(scaffold), "--kind", "experiment", "--title", title,
                                "--out", str(path)], check=True, capture_output=True)
                notebook = json.loads(path.read_text())
        else:
            notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}}
        config = '''PROJECT_ROOT = "/content/drive/MyDrive/온디바이스AI"
DATA_ROOT = "/content/CUB_200_2011"
RUN_NAME = "cub_pruning_tiny_followup_v1"
RUNTIME_ZIP = "/content/cub_followup_runtime.zip"
TINY_WEIGHTS = PROJECT_ROOT + "/weights/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
START_TRAINING = False
STOP_AFTER_EPOCH = 1
'''
        if index == 2:
            config += 'ACTION = "status"\n'
        cells = [cell("markdown", f"# {title}\n\n{explanations[index]}\n\n"
                      "가중치와 데이터는 이 노트북에 포함하지 않는다. 같은 실험의 노트북은 순차 실행하고 같은 Drive 결과 폴더를 사용한다. "
                      "처음에는 설정과 입력을 확인하고 짧게 실행한 뒤 전체 학습으로 넘어간다.\n\n" + sharing),
                 cell("markdown", "## 1. 실행 설정\n\n"
                      "`PROJECT_ROOT`는 기존 실험 파일이 있는 Drive 폴더다. `DATA_ROOT`는 CUB 메타데이터와 images 폴더가 있는 위치다. "
                      "`RUN_NAME`은 새 결과 폴더 이름이다. `RUNTIME_ZIP`이 없으면 업로드 창이 열린다. "
                      "`START_TRAINING=False`에서는 학습하지 않는다. `STOP_AFTER_EPOCH=1`은 첫 epoch 뒤 저장하고 멈춘다. "
                      "첫 실행 확인 후 `None`으로 바꾸면 끝까지 학습한다."),
                 cell("code", config),
                 cell("markdown", "## 2. Drive와 원본 파일 접근\n\n"
                      "`drive.mount`는 학습 결과를 영구 저장할 Drive를 연결한다. `authenticate_user`는 기존 체크포인트를 "
                      "파일 ID로 읽을 수 있도록 Google 인증을 연결한다. 처음 실행하면 계정 선택과 접근 허용 창이 나타난다."),
                 cell("code", 'from google.colab import drive, auth\ndrive.mount("/content/drive")\nauth.authenticate_user()'),
                 cell("markdown", "## 3. 공통 runtime 불러오기\n\n"
                      "`pathlib`은 경로를, `hashlib`은 파일이 원본과 같은지 확인하는 SHA-256을, `zipfile`은 패키지 압축 해제를 담당한다. "
                      "노트북에 고정된 checksum과 일치하는 코드만 불러온다. 코드가 이미 로드된 세션에서 다른 버전으로 교체하지 않는다."),
                 cell("code", setup),
                 cell("markdown", "## 4. 기존 실험과 환경 비교\n\n"
                      "L4, Python 3.13, torch 2.11.0+cu130, torchvision 0.26.0+cu130, NumPy 2.1.3, Pillow 11.3.0을 기준으로 검사한다. "
                      "환경이 다르면 차이를 표시하고 학습을 중단한다. 배치나 정밀도를 자동으로 바꾸지 않는다. "
                      "패키지 버전을 설치하거나 변경한 경우 런타임을 재시작하고 위 셀부터 실행한다."),
                 cell("code", 'environment = check_environment()\nprint(json.dumps(environment, ensure_ascii=False, indent=2))'),
                 cell("markdown", "## 5. 데이터와 초기 가중치 검사\n\n"
                      "공유 split의 이미지 ID, 라벨, 클래스 이름과 파일 존재를 확인한다. Student의 세 초기 가중치는 원래 파일을 사용한다. "
                      "출력에 train 4,794장, validation 1,200장, test 5,794장이 나타나야 한다. Test 사진으로 학습 조건을 고르지는 않는다."),
                 cell("code", 'preflight = experiment.preflight()\nprint(json.dumps(preflight, ensure_ascii=False, indent=2))')]
        if index == 0:
            action = '''if START_TRAINING:
    result = experiment.prepare_pruned(stop_after_epoch=STOP_AFTER_EPOCH)
    print(json.dumps(result, ensure_ascii=False, indent=2))
else:
    print(json.dumps(experiment.plan(), ensure_ascii=False, indent=2))'''
            help_text = "B-70 LAST에서 시작해 각 단계마다 Taylor로 조금 제거하고 5 epoch 회복한다. "
            help_text += "BEST는 평가용이고 LAST는 다음 단계의 출발점이다. 95% 이후는 KD 탐색 계획에 따라 추가한다."
        elif index == 1:
            action = '''if START_TRAINING:
    result = experiment.prepare_tiny(TINY_WEIGHTS, stop_after_epoch=STOP_AFTER_EPOCH)
    print(json.dumps(result, ensure_ascii=False, indent=2))
else:
    print("준비 상태입니다. 공식 Tiny 가중치 경로와 학습 설정을 확인하세요.")'''
            help_text = "공식 LVD-1689M Tiny 가중치가 필요하다. B-0와 같은 seed 0, 배치 8, 20 epoch CE 학습을 수행한다. "
            help_text += "같은 validation 기준으로 Teacher를 고르고, 뒤의 KD에서는 Student 설정을 변경하지 않는다."
        else:
            action = '''if not START_TRAINING:
    print(json.dumps(experiment.plan(), ensure_ascii=False, indent=2))
elif ACTION == "auto":
    print(experiment.automatic(TINY_WEIGHTS, stop_after_epoch=STOP_AFTER_EPOCH))
elif ACTION == "explore":
    print(experiment.explore(stop_after_epoch=STOP_AFTER_EPOCH))
elif ACTION == "confirm":
    print(experiment.confirm(stop_after_epoch=STOP_AFTER_EPOCH))
elif ACTION == "freeze":
    print(experiment.freeze())
elif ACTION == "evaluate":
    print(experiment.evaluate())
elif ACTION == "status":
    print(json.dumps(experiment.plan(), ensure_ascii=False, indent=2))
else:
    raise ValueError("ACTION 값을 확인하세요.")'''
            help_text = "`explore`는 seed 42 탐색, `confirm`은 필요한 추가 seed와 Tiny KD, `freeze`는 최종 조건 고정, "
            help_text += "`evaluate`는 Test 평가와 그래프 작성이다. `auto`는 Teacher 준비부터 최종 평가까지 순차 진행한다. "
            help_text += "auto도 첫 실행에서는 STOP_AFTER_EPOCH=1로 짧게 확인한다. 확인 후 None으로 바꾸면 저장 지점부터 이어간다."
        mode = ('"prune"', '"tiny"', 'ACTION')[index]
        run_check = 'START_TRAINING and ACTION != "status"' if index == 2 else 'START_TRAINING'
        guard = ('from ondevice_drive_access import check_followup\n'
                 f'if {run_check}:\n'
                 f'    check_followup(experiment, {mode})\n')
        cells += [cell("markdown", "## 6. 실행\n\n" + help_text), cell("code", guard + action),
                  cell("markdown", "## 7. 소요 시간과 다음 단계\n\n"
                       "시간은 실제 완료 epoch로 추정한다. 데이터 다운로드, Taylor calibration, 체크포인트 저장 시간은 별도다. "
                       "재개할 때 같은 설정 셀을 사용한다. 강제 종료로 WRITER_LOCK이 남았으면 이전 세션이 종료됐는지 확인하고 "
                       "해당 잠금 폴더만 제거한 뒤 재개한다. 실제 GPU 검증 전에는 CPU 시험 통과를 전체 학습 완료로 해석하지 않는다."),
                  cell("code", 'print(json.dumps(experiment.timing(), ensure_ascii=False, indent=2))'),
                  cell("markdown", "결과는 `PROJECT_ROOT / RUN_NAME`에 저장된다. 최종 보고서는 `evaluation/REPORT.md`, "
                       "수치 표는 `evaluation/*.csv`, 그래프는 `evaluation/figures`에 생성된다. 아직 학습하지 않은 정확도는 만들지 않는다.")]
        for i, value in enumerate(cells):
            value["id"] = f"cell-{i:02d}"
            if value["cell_type"] == "code":
                ast.parse("".join(value["source"]))
        notebook.update(cells=cells, nbformat=4, nbformat_minor=5)
        notebook["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                "language_info": {"name": "python"}, "colab": {"provenance": []}, "accelerator": "GPU"}
        destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        output.append(destination)
    destination = REPO / "notebooks/cub_reproduction_autorun_colab.ipynb"
    reproduction_setup = setup[:setup.index("from cub_followup.experiment import Experiment")]
    reproduction_setup += 'print("재생성 runtime 검증 완료")\n'
    repro_cells = [
        cell("markdown", "# 원본 파일 없이 재생성하는 KD 비교\n\n"
             "누락된 체크포인트와 초기 가중치를 재생성한다. 기존 B-0 원본과 동일한 CUB 분할을 사용한다. "
             "현재 CUDA GPU를 기록하고 Student-only, B0, B30, B50, B70도 다시 학습하므로 원본 결과와 섞지 않는다. "
             "Tiny는 공개 timm DINOv3 LVD1689M tensor를 원래 DINOv3 구조로 변환한다.\n\n" + sharing),
        cell("code", 'PROJECT_ROOT = "/content/drive/MyDrive/CUB_KD_Reproduction"\n'
             'DATA_ROOT = "/content/CUB_200_2011"\n'
             'RUN_NAME = "cub_pruning_tiny_followup_reproduced_v1"\n'
             'RUNTIME_ZIP = "/content/cub_followup_runtime.zip"\n'
             'START_TRAINING = False\nSTOP_AFTER_EPOCH = 1'),
        cell("code", 'from google.colab import drive, auth\ndrive.mount("/content/drive")\nauth.authenticate_user()'),
        cell("code", reproduction_setup),
        cell("markdown", "## 입력 준비와 검증\n\n"
             "공개 CUB 아카이브, 접근 가능한 B-0 원본, 고정한 Tiny 배포본을 받아 checksum을 검사한다. "
             "파일은 별도 inputs 폴더에 보관한다. 세 Student 초기 상태는 한 번 생성해 모든 Teacher 조건에 공유한다."),
        cell("code", 'from ondevice_drive_access import preflight\n'
             'from cub_followup.assets import prepare_assets\n'
             'prepare_assets(PROJECT_ROOT)\n'
             'import subprocess\n'
             'command = [sys.executable, "-u", "-m", "cub_followup.reproduce", '
             '"--project-root", PROJECT_ROOT, "--data-root", DATA_ROOT, "--run-name", RUN_NAME]\n'
             'subprocess.run(command + ["--preflight-only"], cwd=package_parent, check=True)'),
        cell("markdown", "## 학습과 최종 분석\n\n"
             "START_TRAINING=True, STOP_AFTER_EPOCH=1은 B-0 KD의 첫 epoch만 실행한다. "
             "확인 후 STOP_AFTER_EPOCH=None으로 설정하면 저장 지점부터 전체 실험을 수행한다. "
             "75%에서 95%까지 모두 탐색하고 필요하면 97.5%, 99%를 추가한다. "
             "추가 seed를 validation으로 고른 뒤 Test를 평가한다. 체크포인트는 epoch마다 Drive에 저장한다."),
        cell("code", '''if START_TRAINING:
    preflight(Path(PROJECT_ROOT) / RUN_NAME)
    if STOP_AFTER_EPOCH not in (1, None):
        raise ValueError("STOP_AFTER_EPOCH는 1 또는 None이어야 합니다.")
    run_command = command + (["--short"] if STOP_AFTER_EPOCH == 1 else [])
    log_path = Path(PROJECT_ROOT) / RUN_NAME / "console.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        with subprocess.Popen(run_command, cwd=package_parent, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise RuntimeError("학습이 중단됐습니다. console.log의 마지막 오류를 확인하세요.")
else:
    print("입력 검증 완료. 아직 학습하지 않았습니다.")'''),
        cell("markdown", "최종 결과는 RUN_NAME/evaluation/REPORT.md와 CSV, figures에 생성된다. "
             "완료되지 않은 조건의 정확도는 생성하지 않는다. 원본 실험과의 차이는 EXPERIMENT.json에 기록한다.")]
    for i, value in enumerate(repro_cells):
        value["id"] = f"reproduction-{i:02d}"
        if value["cell_type"] == "code":
            ast.parse("".join(value["source"]))
    destination.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5,
        "metadata": notebook["metadata"], "cells": repro_cells}, ensure_ascii=False, indent=2) + "\n")
    output.append(destination)
    return output


def build(destination, scaffold=None):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    files = {"cub_followup/" + path.relative_to(ROOT).as_posix(): path.read_bytes()
             for path in sorted(ROOT.rglob("*")) if path.is_file() and path.suffix in (".py", ".json", ".md")
             and "__pycache__" not in path.parts}
    files["cub_followup/frozen.zip"] = (ROOT.parent / "cub_taylor_kd/runtime/KD_OFFICIAL_FOLLOWUP_v1.zip").read_bytes()
    files["ondevice_drive_access.py"] = (ROOT.parent / "drive_access.py").read_bytes()
    manifest = {"schema": "cub.followup.package.v1", "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    files["PACKAGE_MANIFEST.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    runtime = destination / "cub_followup_runtime.zip"
    zip_files(runtime, files)
    books = notebooks(digest(runtime), scaffold)
    for book in books:
        shutil.copyfile(book, destination / book.name)
    shutil.copyfile(ROOT / "README.md", destination / "README.md")
    delivered = [runtime, destination/"README.md"] + [destination/book.name for book in books]
    checksums = {path.name: digest(path) for path in delivered}
    (destination / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")
    zip_files(destination / "cub_followup_upload.zip", {p.name: p.read_bytes() for p in delivered + [destination/"checksums.json"]})
    print(json.dumps({"output": str(destination.resolve()), "sha256": checksums}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(REPO / "outputs/colab_followup"))
    parser.add_argument("--scaffold", type=Path)
    args = parser.parse_args()
    build(args.output, args.scaffold)
