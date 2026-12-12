"""접근할 수 없는 원본을 재생성한 별도 비교 실험을 수행한다."""

from copy import deepcopy
from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path
import math
import re

import torch

from .engine import fit, specification, _cpu
from .experiment import Experiment, verify_completed, exclusive
from .protocol import (BASE_GRID, TAIL_GRID, OLD_GRID, SEEDS, EXPECTED_PARAMETERS,
                       condition, model_size, confirmation_plan, exploration_plan)
from .runtime import (native, reference, datasets, check_environment, code_identity,
                      restore_payload)
from .storage import (atomic_json, immutable_json, identity, read_json, sha256,
                      save_tensor_file, load_tensor_file)

TINY_REVISION = "39c7bb32f83c11bbb13cb23058f8852a4dac88ed"
TINY_SHA = "a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f"
REBUILD_GRID = (7.5, 15, 22.5, 30, 35, 40, 45, 50, 55, 60, 65, 70)
ALL_GRID = REBUILD_GRID + BASE_GRID + TAIL_GRID


@dataclass(frozen=True)
class RebuildBoundary:
    target_percent: float
    start_percent: float
    stream_offset: int
    seed: int = 20261013
    epochs: int = 5

    def width(self, original_hidden, stage=0):
        if stage != 0 or not 0 < self.target_percent < 100:
            raise ValueError("재생성 제거 단계가 잘못되었습니다.")
        return max(1, math.ceil(Fraction(original_hidden) *
                               (100 - Fraction(str(self.target_percent))) / 100))

    def to_dict(self):
        return asdict(self)


def convert_timm_tiny(weights_path):
    """공개된 timm DINOv3 tensor를 원래 DINOv3 모듈 이름으로 옮긴다."""
    from safetensors.torch import load_file
    if sha256(weights_path) != TINY_SHA:
        raise ValueError("고정한 timm LVD1689M 가중치 checksum이 다릅니다.")
    source = load_file(str(weights_path))
    converted = {}
    for key, value in source.items():
        target = key
        if key.startswith("stem."):
            target = key.replace("stem.", "downsample_layers.0.", 1)
        elif key.startswith("head.norm."):
            target = key.replace("head.norm.", "norm.", 1)
        elif ".downsample." in key:
            target = re.sub(r"stages\.(\d+)\.downsample\.", r"downsample_layers.\1.", key)
        else:
            target = re.sub(r"stages\.(\d+)\.blocks\.(\d+)\.", r"stages.\1.\2.", key)
            target = target.replace(".conv_dw.", ".dwconv.")
            target = target.replace(".mlp.fc1.", ".pwconv1.").replace(".mlp.fc2.", ".pwconv2.")
        if target in converted:
            raise ValueError("변환한 tensor 이름이 중복됩니다.")
        converted[target] = value
    for suffix in ("weight", "bias"):
        converted["norms.3." + suffix] = converted["norm." + suffix]
    n = native()
    n["io"].seed_everything(0)
    model = n["models"].build_teacher("tiny", 200, allow_random=True)
    head_state = {k: v for k, v in model.state_dict().items() if k.startswith("head.")}
    model.load_state_dict({**converted, **head_state}, strict=True)
    torch.manual_seed(0)
    model.head = torch.nn.Linear(model.embed_dim, 200)
    if model_size(model)["parameters"] != EXPECTED_PARAMETERS["Tiny"]:
        raise ValueError("Tiny 전체 파라미터 수가 다릅니다.")
    return model


def compact_completed(directory):
    """검증한 BEST와 LAST를 남기고 완료 작업의 재개용 중복 tensor를 정리한다."""
    directory = Path(directory)
    verify_completed(directory)
    for name in ("epoch_0.pt", "epoch_1.pt", "post_prune.pt"):
        (directory / name).unlink(missing_ok=True)


class Reproduction(Experiment):
    """원본 수치를 섞지 않고 현재 GPU와 재생성 초기 상태로 모든 KD를 비교한다."""

    reconstructed = True

    def __init__(self, project_root, data_root, *, run_name="cub_pruning_tiny_followup_reproduced_v1"):
        super().__init__(project_root, data_root, run_name=run_name)
        self.original_ref = deepcopy(self.ref)
        self.ref["students"] = {}
        self.ref["baselines"] = {}
        self.ref["teachers"] = {"B0": self.original_ref["teachers"]["B0"]}
        self.inputs = self.project_root / "inputs"

    def _directory(self, percent):
        bank = "teachers" if percent in OLD_GRID + BASE_GRID + TAIL_GRID else "rebuild_stages"
        return self.output / bank / condition(percent)

    def initial(self, seed):
        directory = self.output / "initializations"
        path, receipt = directory / f"seed_{seed}.pt", directory / f"seed_{seed}.json"
        if receipt.exists():
            ref = read_json(receipt)
            value = load_tensor_file(path, ref["sha256"])
            return restore_payload(value), ref
        self.n["io"].seed_everything(seed)
        model = self.n["models"].build_student(200, pretrained=True)
        state = _cpu(model.state_dict())
        value = {"model_state": state, "model_digest": self.n["io"].model_state_identity(state),
                 "model_spec": self.ref["student_spec"], "layout": None}
        ref = save_tensor_file(path, value)
        ref.update(seed=seed, model_digest=value["model_digest"],
                   source="torchvision MobileNetV3-Large IMAGENET1K_V2; regenerated once per seed",
                   matches_original_tensor_digest=value["model_digest"] ==
                       self.original_ref["initializations"][str(seed)]["model_digest"])
        atomic_json(receipt, ref)
        return model, ref

    def preflight(self, **unused):
        report = check_environment()
        if report["observed"]["device_type"] != "cuda":
            raise RuntimeError("재생성 실험에도 CUDA GPU가 필요합니다.")
        self._sets, manifest = datasets(self.data_root)
        b0 = self.inputs / "b0_original.pth"
        tiny = self.inputs / "tiny_timm_lvd1689m.safetensors"
        if sha256(b0) != self.ref["teachers"]["B0"]["sha256"] or sha256(tiny) != TINY_SHA:
            raise ValueError("입력 가중치가 고정한 출처와 다릅니다.")
        initials = []
        for seed in SEEDS:
            model, record = self.initial(seed)
            initials.append(record)
            del model
        changes = {
            "authorization": "사용자가 없는 파일은 재생성하고 최대한 비슷한 조건으로 실행하도록 요청함",
            "gpu": report["differences"],
            "B0": "기존 원본 SHA-256 일치, 재학습하지 않음",
            "pruned_teachers": "접근할 수 없는 B70 LAST 대신 B0부터 Taylor iterative를 재실행함",
            "pruning_grid": list(ALL_GRID), "recovery_epochs_per_step": 5,
            "rebuild_seed": 20261013, "stream_offset_at_70": 55,
            "initials": initials,
            "Tiny": {"repository": "timm/convnext_tiny.dinov3_lvd1689m",
                     "revision": TINY_REVISION, "sha256": TINY_SHA,
                     "change": "공개 timm 배포본의 tensor를 원래 DINOv3 구조에 strict 변환함"},
            "comparison": "기존 정확도와 합산하지 않고 B0, B30, B50, B70, Student-only도 다시 학습함",
        }
        contract = {"schema": "cub.followup.reproduced.v1", "code_id": code_identity(),
                    "reference_id": identity(self.ref), "runtime": report["observed"],
                    "split_ids": {s: [r["image_id"] for r in manifest[s]] for s in ("train", "val", "test")},
                    "data_root": str(self.data_root), "hard_id": identity(self.ref["hard"]),
                    "changes": changes, "selection_basis": "validation_only", "test_previously_exposed": True}
        immutable_json(self.output / "EXPERIMENT.json", contract)
        atomic_json(self.output / "PREFLIGHT.json", {"state": "pass_reproduction",
                    "image_counts": {s: len(manifest[s]) for s in ("train", "val", "test")}})
        return {"state": "ready_reproduction", "output": str(self.output), "changes": changes}

    def _ready(self, *, mutable=True):
        saved = read_json(self.output / "EXPERIMENT.json")
        if (saved["code_id"] != code_identity() or saved["runtime"] != check_environment()["observed"]
                or saved["reference_id"] != identity(self.ref)):
            raise ValueError("재생성 실행의 코드, GPU 또는 입력 조건이 달라졌습니다.")
        if mutable and (self.output / "FINAL_SELECTION.json").exists():
            raise ValueError("최종 선택 후 학습을 추가할 수 없습니다.")
        if self._sets is None:
            self._sets, _ = datasets(self.data_root)

    def teacher(self, name):
        if name == "B0":
            from lightio.github_source import validate_payload
            ref = self.ref["teachers"]["B0"]
            value = load_tensor_file(self.inputs / "b0_original.pth", ref["sha256"])
            model, _ = validate_payload(value, self.n["models"], self.n["io"], self.ref["class_names"])
            payload = {"model_state": model.state_dict(), "model_spec": self.ref["base_spec"],
                       "model_digest": self.n["io"].model_state_identity(model.state_dict()),
                       "layout": self.n["surgery"].dense_layout(model)}
            return model, payload, ref
        directory = self.output / "teachers" / name
        done = verify_completed(directory)
        value = load_tensor_file(directory / done["best"]["file"], done["best"]["sha256"])
        return restore_payload(value), value, done["best"]

    def points(self):
        result = []
        for percent in OLD_GRID + BASE_GRID + TAIL_GRID:
            directory = self.output / "students" / condition(percent) / "seed_42"
            if (directory / "COMPLETE.json").exists():
                done = verify_completed(directory)
                result.append({"percent": percent, "condition": condition(percent), "seed": 42,
                               "split": "validation", "accuracy_pct": done["validation"]["accuracy_pct"]})
        return result

    @exclusive
    def prepare_to(self, target, *, stop_after_epoch=None):
        self._ready()
        for index, percent in enumerate(ALL_GRID):
            if percent > target:
                break
            directory = self._directory(percent)
            if (directory / "COMPLETE.json").exists():
                verify_completed(directory)
                continue
            previous = ALL_GRID[index - 1] if index else 0
            boundary = RebuildBoundary(percent, previous, index * 5)
            if index:
                parent = self._directory(previous)
                source = verify_completed(parent)["last"]
                payload = load_tensor_file(parent / source["file"], source["sha256"])
                model = restore_payload(payload)
            else:
                model, payload, source = self.teacher("B0")
            layout = payload["layout"]
            del payload
            directory.mkdir(parents=True, exist_ok=True)
            receipt_path = directory / "PRUNING.json"
            if receipt_path.exists():
                receipt = read_json(receipt_path)
                if receipt["source_sha256"] != source["sha256"] or receipt["boundary"] != boundary.to_dict():
                    raise ValueError("재생성 가지치기의 출처가 다릅니다.")
                payload = load_tensor_file(directory / "post_prune.pt", receipt["post"]["sha256"])
                del model
                model, layout = restore_payload(payload), payload["layout"]
                del payload
            else:
                model.to("cuda")
                self.n["io"].seed_everything(boundary.seed + boundary.stream_offset * 100003)
                calibrator = self.n["taylor"].TaylorCalibrator(self._sets["train"], self.n["io"], 200,
                                                             directory=directory)
                audit = []
                layout = calibrator.prune(model, layout, boundary, 0, audit=audit)
                self.n["surgery"].assert_stage_widths(model, layout, boundary, 0)
                state = _cpu(model.state_dict())
                payload = {"model_state": state, "model_digest": self.n["io"].model_state_identity(state),
                           "model_spec": self.ref["base_spec"], "layout": layout}
                post_ref = save_tensor_file(directory / "post_prune.pt", payload)
                receipt = {"boundary": boundary.to_dict(), "source_sha256": source["sha256"],
                           "post": post_ref, "audit": audit, "size": model_size(model, layout)}
                atomic_json(receipt_path, receipt)
                del state, payload, calibrator
            teacher, _, b0_ref = self.teacher("B0")
            print("TEACHER_RECOVERY", condition(percent), flush=True)
            done = fit(model, self._sets["train"], self._sets["val"], directory,
                       specification("recovery", stream_offset=boundary.stream_offset),
                       self._contract("teacher_" + condition(percent), {"last": source, "B0": b0_ref,
                                                                        "pruning": receipt}),
                       self.ref["base_spec"], teacher=teacher, layout=layout, stop_after_epoch=stop_after_epoch)
            atomic_json(directory / "SIZE.json", {"condition": condition(percent), "target_percent": percent,
                                                   **model_size(model, layout)})
            del model, teacher
            self._clean()
            if done["state"] != "complete":
                return done
            compact_completed(directory)
        return {"state": "complete", "target": target}

    @exclusive
    def prepare_tiny(self, weights_path=None, *, stop_after_epoch=None):
        self._ready()
        directory = self.output / "teachers/Tiny"
        if (directory / "COMPLETE.json").exists():
            return verify_completed(directory)
        model = convert_timm_tiny(self.inputs / "tiny_timm_lvd1689m.safetensors")
        sets = deepcopy(self._sets)
        print("TINY_FINETUNE", flush=True)
        done = fit(model, sets["train"], sets["val"], directory, specification("tiny"),
                   self._contract("teacher_Tiny", {"revision": TINY_REVISION, "sha256": TINY_SHA}),
                   self.n["models"].model_spec(model), stop_after_epoch=stop_after_epoch)
        atomic_json(directory / "SIZE.json", {"condition": "Tiny", "target_percent": None, **model_size(model)})
        del model, sets
        self._clean()
        if done["state"] == "complete":
            compact_completed(directory)
        return done

    def _kd_job(self, name, seed, stop_after_epoch=None):
        directory = self.output / "students" / name / f"seed_{seed}"
        if (directory / "COMPLETE.json").exists():
            return verify_completed(directory)
        teacher, teacher_ref = None, None
        if name != "Student_only":
            teacher, _, teacher_ref = self.teacher(name)
        model, initial = self.initial(seed)
        print("STUDENT", name, seed, flush=True)
        done = fit(model, self._sets["train"], self._sets["val"], directory,
                   specification("baseline" if name == "Student_only" else "kd", seed=seed),
                   self._contract(f"student_{name}_{seed}", {"teacher": teacher_ref, "initial": initial}),
                   self.ref["student_spec"], teacher=teacher, stop_after_epoch=stop_after_epoch)
        del model, teacher
        self._clean()
        if done["state"] == "complete":
            compact_completed(directory)
        return done

    @exclusive
    def student(self, name, seed, *, stop_after_epoch=None):
        self._ready()
        return self._kd_job(name, seed, stop_after_epoch)

    def automatic(self, tiny_weights=None, *, stop_after_epoch=None):
        if (self.output / "FINAL_SELECTION.json").exists():
            return self.evaluate()
        self.student("B0", 42, stop_after_epoch=stop_after_epoch)
        if stop_after_epoch is not None:
            return {"state": "short_run", "timing": self.timing()}
        self.prepare_tiny()
        for percent in (30, 50, 70) + BASE_GRID:
            self.prepare_to(percent)
            self.student(condition(percent), 42)
        while exploration_plan(self.points())["required_exploration"]:
            target = exploration_plan(self.points())["required_exploration"][0]
            self.prepare_to(target)
            self.student(condition(target), 42)
        for seed in SEEDS:
            for name in ("Student_only", "B0", "B30", "B50", "B70"):
                self.student(name, seed)
        self.confirm()
        self.freeze()
        return self.evaluate()


def main():
    import argparse
    import json
    from .storage import writer
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--data-root", default="/content/CUB_200_2011")
    parser.add_argument("--run-name", default="cub_pruning_tiny_followup_reproduced_v1")
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    experiment = Reproduction(args.project_root, args.data_root, run_name=args.run_name)
    with writer(experiment.output / "orchestrator"):
        print(json.dumps(experiment.preflight(), ensure_ascii=False, indent=2), flush=True)
        if not args.preflight_only:
            result = experiment.automatic(stop_after_epoch=1 if args.short else None)
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
