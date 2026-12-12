"""기존 동결 코드를 검증하고 추가 실험의 입력을 준비한다."""

from functools import cache
import importlib
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
import zipfile

from .storage import identity, read_json, sha256

ROOT = Path(__file__).resolve().parent
FROZEN_SHA = "01deade762a60f0a2531e07400f8be352d3a907170fc08b6e4a96809c68d46f8"


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or bundle.testzip() is not None:
            raise ValueError("ZIP 중복 경로 또는 CRC 오류입니다.")
        for item in bundle.infolist():
            path = PurePosixPath(item.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in item.filename
                    or stat.S_ISLNK(item.external_attr >> 16)
                    or not (destination / item.filename).resolve().is_relative_to(destination)):
                raise ValueError("허용하지 않는 ZIP 경로입니다.")
        bundle.extractall(destination)


@cache
def native():
    packed = ROOT / "frozen.zip"
    original = ROOT.parent / "cub_taylor_kd/runtime/KD_OFFICIAL_FOLLOWUP_v1.zip"
    archive = packed if packed.exists() else original
    if sha256(archive) != FROZEN_SHA:
        raise ValueError("기존 KD runtime의 SHA-256이 다릅니다.")
    if any(name in sys.modules for name in ("phaseb", "lightio", "followup_iterative_v2")):
        raise RuntimeError("다른 실험 모듈이 없는 새 Colab 세션에서 실행하세요.")
    parent = "/content" if Path("/content").is_dir() else tempfile.gettempdir()
    extracted = Path(tempfile.mkdtemp(prefix="cub_followup_frozen_", dir=parent)).resolve()
    safe_extract(archive, extracted)
    manifest = read_json(extracted / "SOURCE_MANIFEST.json")
    for name, expected in manifest["sha256"].items():
        path = (extracted / name).resolve()
        if not path.is_relative_to(extracted) or sha256(path) != expected:
            raise ValueError("동결 소스가 다릅니다: " + name)
    sys.path[:0] = [str(extracted), str(extracted / "vendor_base")]
    loader = importlib.import_module("phaseb.native")
    cfg = loader.config("cub200")
    modules = {name: loader.module("cub200", name)
               for name in ("models", "io", "train", "data", "metrics", "team_cub")}
    pin = read_json(extracted / "vendor_base/configs/readonly_inputs.json")["datasets"]["cub200"]
    return {**modules, "config": cfg, "pin": pin, "root": extracted,
            "surgery": importlib.import_module("followup_iterative_v2.surgery"),
            "taylor": importlib.import_module("lightio.taylor")}


def reference():
    return read_json(ROOT / "reference/validation.json")


def code_identity():
    files = sorted(ROOT.glob("*.py")) + sorted((ROOT / "reference").glob("*.json"))
    return identity({p.relative_to(ROOT).as_posix(): sha256(p) for p in files})


def check_environment():
    n = native()
    from b1kd.runtime import current_training_runtime
    expected = n["pin"]["baseline_execution_runtime"]
    observed = current_training_runtime()
    differences = {key: {"expected": expected[key], "observed": observed.get(key)}
                   for key in expected if expected[key] != observed.get(key)}
    return {"matches": not differences, "expected": expected, "observed": observed,
            "differences": differences}


def require_environment():
    report = check_environment()
    if not report["matches"]:
        raise RuntimeError("기존 L4 환경과 다릅니다. 환경 비교 셀을 확인하세요: " + str(report["differences"]))
    return report["observed"]


def datasets(data_root, *, include_test=False, tiny=False):
    n = native()
    manifest = n["team_cub"].build_manifest(data_root, require_images=True)
    expected = read_json(n["root"] / "vendor_base/reference_data/cub200/splits.json")
    for split in ("train", "val", "test"):
        if [(r["image_id"], r["label"]) for r in manifest[split]] != [
                (r["image_id"], r["label"]) for r in expected[split]]:
            raise ValueError("이미지 ID, 라벨 또는 순서가 다릅니다.")
    if manifest["classes"] != expected["classes"]:
        raise ValueError("클래스 이름과 번호가 다릅니다.")
    splits = ("train", "val", "test") if include_test else ("train", "val")
    sets = {split: n["data"].ImageDataset(data_root, manifest[split],
                                        n["data"].make_transforms(n["config"], split == "train"))
            for split in splits}
    return sets, manifest


def relocated(path, project_root):
    prefix = Path("/content/drive/MyDrive/온디바이스AI")
    return Path(project_root) / Path(path).relative_to(prefix)


def initial_student(seed, project_root):
    n = native()
    ref = reference()["initializations"][str(seed)]
    path = relocated(ref["path"], project_root)
    from .storage import load_tensor_file
    value = load_tensor_file(path, ref["sha256"])
    if (n["io"].identity(value["contract"]) != ref["contract_id"]
            or n["io"].model_state_identity(value["model_state"]) != ref["model_digest"]
            or value["model_spec"] != reference()["student_spec"]):
        raise ValueError("기존 Student 초기 상태가 다릅니다.")
    model = n["models"].build_from_spec(value["model_spec"])
    model.load_state_dict(value["model_state"], strict=True)
    return model, ref


def fetch_checkpoint(ref, cache, *, service=None):
    """명시된 기존 Drive 파일만 받아 크기와 checksum을 확인한다."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (ref["sha256"] + ".pt")
    if path.exists():
        if sha256(path) != ref["sha256"]:
            raise ValueError("기존 캐시가 손상되었습니다: " + str(path))
        return path
    if service is None:
        import google.auth
        from googleapiclient.discovery import build
        credentials, _ = google.auth.default()
        service = build("drive", "v3", credentials=credentials, cache_discovery=False)
    from googleapiclient.http import MediaIoBaseDownload
    metadata = service.files().get(fileId=ref["file_id"],
                                   fields="id,size,sha256Checksum,version,trashed").execute()
    if metadata.get("trashed") or int(metadata["size"]) != ref["bytes"]:
        raise ValueError("원본 파일 크기 또는 상태가 다릅니다.")
    if metadata.get("sha256Checksum", ref["sha256"]) != ref["sha256"]:
        raise ValueError("원본 파일 checksum이 다릅니다.")
    part = path.with_suffix(".part")
    with part.open("wb") as stream:
        download = MediaIoBaseDownload(stream, service.files().get_media(fileId=ref["file_id"]),
                                      chunksize=8 * 1024**2)
        done = False
        while not done:
            _, done = download.next_chunk(num_retries=3)
    if part.stat().st_size != ref["bytes"] or sha256(part) != ref["sha256"]:
        raise ValueError("다운로드한 모델이 원본과 다릅니다.")
    os.replace(part, path)
    return path


def restore_payload(value):
    n = native()
    state = value["model_state"]
    if n["io"].model_state_identity(state) != value["model_digest"]:
        raise ValueError("모델 tensor digest가 다릅니다.")
    spec = value.get("model_spec", reference()["base_spec"])
    factory = lambda: n["models"].build_from_spec(spec)
    if value.get("layout") is not None:
        return n["surgery"].restore(factory, state, value["layout"], digest=value["model_digest"],
                                     state_identity=n["io"].model_state_identity)
    model = factory()
    n["models"]._check_norm_aliases(state)
    model.load_state_dict(state, strict=True)
    return model


def old_teacher(name, cache):
    from .storage import load_tensor_file
    n = native()
    ref = reference()["teachers"][name]
    path = fetch_checkpoint(ref, cache)
    value = load_tensor_file(path, ref["sha256"])
    if name == "B0":
        from lightio.github_source import validate_payload
        model, _ = validate_payload(value, n["models"], n["io"], reference()["class_names"])
        value = {"model_state": model.state_dict(), "model_digest": n["io"].model_state_identity(model.state_dict()),
                 "model_spec": reference()["base_spec"], "layout": n["surgery"].dense_layout(model)}
    else:
        model = restore_payload(value)
    return model, value, ref
