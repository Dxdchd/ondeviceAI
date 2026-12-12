"""완료된 epoch와 출처를 checksum으로 검증해 저장한다."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from contextlib import contextmanager


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"고정한 실험 기록이 달라졌습니다: {path}")
    else:
        atomic_json(path, value)


def save_tensor_file(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, name)
        digest = sha256(name)
        os.replace(name, path)
        if sha256(path) != digest:
            raise IOError("저장 후 체크포인트 checksum이 다릅니다.")
        return {"file": path.name, "sha256": digest, "bytes": path.stat().st_size}
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_tensor_file(path, expected_sha=None):
    import torch
    if expected_sha is not None and sha256(path) != expected_sha:
        raise ValueError(f"체크포인트 checksum이 다릅니다: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


class EpochStore:
    """두 저장 슬롯과 마지막 commit 포인터로 이전 완료 epoch를 보존한다."""

    def __init__(self, directory, contract):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.contract = contract
        immutable_json(self.directory / "contract.json", contract)

    def load(self):
        pointer = self.directory / "COMMITTED.json"
        if not pointer.exists():
            return None
        record = read_json(pointer)
        if record["file"] not in ("epoch_0.pt", "epoch_1.pt"):
            raise ValueError("저장 슬롯 경로가 다릅니다.")
        value = load_tensor_file(self.directory / record["file"], record["sha256"])
        if value["contract"] != self.contract or value["next_epoch"] != record["next_epoch"]:
            raise ValueError("재개 계약 또는 epoch가 다릅니다.")
        return value

    def commit(self, value):
        if value["contract"] != self.contract:
            raise ValueError("다른 실행의 체크포인트를 저장할 수 없습니다.")
        record = save_tensor_file(self.directory / f"epoch_{value['next_epoch'] % 2}.pt", value)
        atomic_json(self.directory / "COMMITTED.json", {**record, "next_epoch": value["next_epoch"]})
        atomic_json(self.directory / "history.json", value["history"])


@contextmanager
def writer(directory):
    """같은 결과 폴더에 동시 실행하는 것을 막는다."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "WRITER_LOCK"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"동시 실행 또는 종료되지 않은 실행 기록입니다: {lock}. "
                           "이전 Colab이 종료된 것을 확인한 뒤 이 잠금 폴더만 제거하세요.") from error
    atomic_json(lock / "owner.json", {"pid": os.getpid()})
    try:
        yield
    finally:
        (lock / "owner.json").unlink()
        lock.rmdir()
