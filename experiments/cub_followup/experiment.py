"""Colab에서 Teacher 준비, KD 탐색과 최종 조건 고정을 연결한다."""

from copy import deepcopy
from functools import wraps
from pathlib import Path
import gc

import torch

from .engine import fit, specification
from .protocol import (BASE_GRID, OLD_GRID, SEEDS, EXPECTED_PARAMETERS, STUDENT_PARAMETERS,
                       boundaries, condition, confirmation_plan, exploration_plan, model_size)
from .runtime import (ROOT, native, reference, code_identity, require_environment, datasets,
                      initial_student, old_teacher, restore_payload, fetch_checkpoint, relocated)
from .storage import (atomic_json, immutable_json, read_json, identity, sha256,
                      load_tensor_file, save_tensor_file, writer)


def exclusive(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with writer(self.output / "active_operation"):
            return method(self, *args, **kwargs)
    return wrapped


def verify_completed(directory):
    directory = Path(directory)
    result = read_json(directory / "COMPLETE.json")
    if result["state"] != "complete" or result["completed_epochs"] != result["planned_epochs"]:
        raise ValueError("완료되지 않은 학습 결과입니다.")
    for key in ("best", "last"):
        ref = result[key]
        if Path(ref["file"]).name != ref["file"] or sha256(directory / ref["file"]) != ref["sha256"]:
            raise ValueError("완료 체크포인트가 변경되었습니다.")
    return result


class Experiment:
    def __init__(self, project_root, data_root, *, run_name="cub_pruning_tiny_followup_v1",
                 cache_root="/content/cub_followup_cache"):
        if not run_name.startswith("cub_pruning_tiny_followup_") or Path(run_name).name != run_name:
            raise ValueError("새 결과 폴더 이름은 cub_pruning_tiny_followup_으로 시작해야 합니다.")
        self.project_root = Path(project_root).expanduser().resolve()
        self.data_root = Path(data_root).expanduser().resolve()
        self.output = self.project_root / run_name
        self.cache = Path(cache_root).expanduser().resolve()
        self.n = native()
        self.ref = reference()
        self.code_id = code_identity()
        self._sets = None

    def preflight(self, *, check_initials=True):
        runtime = require_environment()
        self._sets, manifest = datasets(self.data_root)
        if [c["name"] for c in manifest["classes"]] != self.ref["class_names"]:
            raise ValueError("B-0 클래스 이름과 데이터셋 이름이 다릅니다.")
        if (self.ref["hard"]["baseline_sha256"] != self.ref["teachers"]["B0"]["sha256"]
                or self.ref["hard"]["count"] != 40):
            raise ValueError("Hard-class 기준이 다릅니다.")
        initial_checks = []
        if check_initials:
            for seed in SEEDS:
                model, ref = initial_student(seed, self.project_root)
                if sum(p.numel() for p in model.parameters()) != STUDENT_PARAMETERS:
                    raise ValueError("Student 크기가 다릅니다.")
                initial_checks.append({"seed": seed, "sha256": ref["sha256"]})
                del model
        common = {"schema": "cub.followup.v1", "code_id": self.code_id,
                  "reference_id": identity(self.ref), "runtime": runtime,
                  "split_ids": {s: [r["image_id"] for r in manifest[s]] for s in ("train", "val", "test")},
                  "data_root": str(self.data_root), "hard_id": identity(self.ref["hard"]),
                  "source_teacher_sequence": self.ref["source_teacher_sequence"],
                  "selection_basis": "validation_only", "test_previously_exposed": True}
        immutable_json(self.output / "EXPERIMENT.json", common)
        atomic_json(self.output / "PREFLIGHT.json", {"state": "pass", "initials": initial_checks,
                                                    "image_counts": {s: len(manifest[s]) for s in ("train", "val", "test")}})
        return {"output": str(self.output), "environment": runtime,
                "counts": {s: len(manifest[s]) for s in ("train", "val", "test")},
                "initials_checked": initial_checks, "state": "ready_no_training"}

    def _ready(self, *, mutable=True):
        current = require_environment()
        saved = read_json(self.output / "EXPERIMENT.json")
        if saved["code_id"] != self.code_id or saved["runtime"] != current or saved["reference_id"] != identity(self.ref):
            raise ValueError("실행 코드, 환경 또는 원본 자료가 달라졌습니다.")
        if mutable and (self.output / "FINAL_SELECTION.json").exists():
            raise ValueError("최종 조건이 고정됐습니다. 이 실행에 학습을 추가할 수 없습니다.")
        if self._sets is None:
            self._sets, _ = datasets(self.data_root)

    def _contract(self, job, source):
        return {"experiment": identity(read_json(self.output / "EXPERIMENT.json")),
                "job": job, "source": source, "code_id": self.code_id}

    def _clean(self):
        gc.collect()
        torch.cuda.empty_cache()

    def points(self):
        result = [{"percent": p, "condition": condition(p), "seed": 42, "split": "validation",
                   "accuracy_pct": self.ref["students"][condition(p)]["42"]["validation"]["accuracy_pct"]}
                  for p in OLD_GRID]
        for boundary in boundaries():
            directory = self.output / "students" / condition(boundary.target_percent) / "seed_42"
            if (directory / "COMPLETE.json").exists():
                record = verify_completed(directory)
                result.append({"percent": boundary.target_percent, "condition": condition(boundary.target_percent),
                               "seed": 42, "split": "validation", "accuracy_pct": record["validation"]["accuracy_pct"]})
        return result

    def plan(self):
        points = self.points()
        result = exploration_plan(points)
        if not result["required_exploration"]:
            result = confirmation_plan(points)
        return {**result, "points": points}

    def teacher(self, name):
        if name in self.ref["teachers"]:
            return old_teacher(name, self.cache)
        directory = self.output / "teachers" / name
        done = verify_completed(directory)
        value = load_tensor_file(directory / done["best"]["file"], done["best"]["sha256"])
        return restore_payload(value), value, done["best"]

    @exclusive
    def prepare_pruned(self, *, stop_after_epoch=None):
        self._ready()
        plan = self.plan()
        needed = plan["required_exploration"]
        targets = list(BASE_GRID) if any(p in BASE_GRID for p in needed) else needed
        results = {}
        for boundary in boundaries():
            if boundary.target_percent not in targets:
                continue
            name = condition(boundary.target_percent)
            directory = self.output / "teachers" / name
            if (directory / "COMPLETE.json").exists():
                results[name] = verify_completed(directory)
                continue
            if boundary.start_percent == 70:
                model, payload, source = old_teacher("B70_LAST", self.cache)
            else:
                parent = self.output / "teachers" / condition(boundary.start_percent)
                previous = verify_completed(parent)
                source = previous["last"]
                payload = load_tensor_file(parent / source["file"], source["sha256"])
                model = restore_payload(payload)
            layout = payload["layout"]
            from fractions import Fraction
            import math
            expected_widths = [math.ceil(Fraction(row["original_hidden"]) *
                                        (100 - Fraction(str(boundary.start_percent))) / 100) for row in layout]
            if [row["hidden"] for row in layout] != expected_widths:
                raise ValueError("이전 단계 LAST의 누적 제거율이 다릅니다.")
            post_path = directory / "post_prune.pt"
            receipt_path = directory / "PRUNING.json"
            directory.mkdir(parents=True, exist_ok=True)
            if receipt_path.exists():
                receipt = read_json(receipt_path)
                if receipt["source_sha256"] != source["sha256"] or receipt["boundary"] != boundary.to_dict():
                    raise ValueError("제거 단계의 원본 또는 조건이 다릅니다.")
                post = load_tensor_file(post_path, receipt["post"]["sha256"])
                del model
                model, layout = restore_payload(post), post["layout"]
            else:
                model.to("cuda")
                self.n["io"].seed_everything(boundary.seed + boundary.stream_offset * 100003)
                calibrator = self.n["taylor"].TaylorCalibrator(self._sets["train"], self.n["io"], 200,
                                                             directory=directory)
                audit = []
                layout = calibrator.prune(model, layout, boundary, 0, audit=audit)
                self.n["surgery"].assert_stage_widths(model, layout, boundary, 0)
                from .engine import _cpu
                state = _cpu(model.state_dict())
                post = {"model_state": state, "model_digest": self.n["io"].model_state_identity(state),
                        "model_spec": self.ref["base_spec"], "layout": layout}
                post_ref = save_tensor_file(post_path, post)
                receipt = {"boundary": boundary.to_dict(), "source_sha256": source["sha256"],
                           "post": post_ref, "audit": audit, "size": model_size(model, layout)}
                atomic_json(receipt_path, receipt)
            del payload, post
            b0, _, b0_ref = old_teacher("B0", self.cache)
            result = fit(model, self._sets["train"], self._sets["val"], directory,
                         specification("recovery", stream_offset=boundary.stream_offset),
                         self._contract("teacher_" + name, {"last": source, "B0": b0_ref,
                                                           "pruning": receipt}),
                         self.ref["base_spec"], teacher=b0, layout=layout, stop_after_epoch=stop_after_epoch)
            atomic_json(directory / "SIZE.json", {"condition": name, "target_percent": boundary.target_percent,
                                                   **model_size(model, layout)})
            results[name] = result
            del model, b0
            self._clean()
            if result["state"] != "complete":
                break
        return {"completed_or_paused": {key: value["state"] for key, value in results.items()},
                "next": self.plan(), "timing": self.timing()}

    @exclusive
    def prepare_tiny(self, weights_path, *, stop_after_epoch=None):
        self._ready()
        weights_path = Path(weights_path)
        digest = sha256(weights_path)
        expected_name = "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
        if weights_path.name != expected_name or not digest.startswith("21b726bb"):
            raise ValueError("공식 LVD-1689M Tiny 파일명과 SHA-256 접두사가 필요합니다: " + expected_name)
        directory = self.output / "teachers/Tiny"
        if (directory / "COMPLETE.json").exists():
            return verify_completed(directory)
        self.n["io"].seed_everything(0)
        model = self.n["models"].build_teacher("tiny", 200, weights_path=weights_path)
        torch.manual_seed(0)
        model.head = torch.nn.Linear(model.embed_dim, 200)
        if model_size(model)["parameters"] != EXPECTED_PARAMETERS["Tiny"]:
            raise ValueError("Tiny 모델 구조 또는 분류층이 다릅니다.")
        spec = self.n["models"].model_spec(model)
        sets = deepcopy(self._sets)
        source = {"sha256": digest, "filename": weights_path.name,
                  "family": "DINOv3 ConvNeXt-Tiny", "pretraining": "LVD1689M",
                  "CUB_recipe": "B0 original supervised20; no KL"}
        result = fit(model, sets["train"], sets["val"], directory, specification("tiny"),
                     self._contract("teacher_Tiny", source), spec, stop_after_epoch=stop_after_epoch)
        atomic_json(directory / "SIZE.json", {"condition": "Tiny", "target_percent": None, **model_size(model)})
        del model
        self._clean()
        return {"state": result["state"], "completed_epochs": result["completed_epochs"], "timing": self.timing()}

    def _kd_job(self, name, seed, stop_after_epoch):
        directory = self.output / "students" / name / f"seed_{seed}"
        if (directory / "COMPLETE.json").exists():
            return verify_completed(directory)
        teacher, _, teacher_ref = self.teacher(name)
        model, initial = initial_student(seed, self.project_root)
        result = fit(model, self._sets["train"], self._sets["val"], directory,
                     specification("kd", seed=seed),
                     self._contract(f"KD_{name}_{seed}", {"teacher": teacher_ref, "initial": initial}),
                     self.ref["student_spec"], teacher=teacher, stop_after_epoch=stop_after_epoch)
        del model, teacher
        self._clean()
        return result

    @exclusive
    def explore(self, *, stop_after_epoch=None):
        self._ready()
        result = {}
        for percent in self.plan()["required_exploration"]:
            name = condition(percent)
            if not (self.output / "teachers" / name / "COMPLETE.json").exists():
                result[name] = "teacher_required"
                break
            done = self._kd_job(name, 42, stop_after_epoch)
            result[name] = done["state"]
            if done["state"] != "complete":
                break
        atomic_json(self.output / "EXPLORATION.json", self.plan())
        return {"jobs": result, "next": self.plan(), "timing": self.timing()}

    @exclusive
    def confirm(self, *, stop_after_epoch=None):
        self._ready()
        plan = confirmation_plan(self.points())
        immutable_json(self.output / "CONFIRMATION_PLAN.json", plan)
        result = {}
        for job in plan["additional_jobs"] + plan["tiny_jobs"]:
            done = self._kd_job(job["condition"], job["seed"], stop_after_epoch)
            result[f"{job['condition']}/{job['seed']}"] = done["state"]
            if done["state"] != "complete":
                break
        return {"jobs": result, "timing": self.timing()}

    @exclusive
    def freeze(self):
        self._ready(mutable=False)
        plan = confirmation_plan(self.points())
        if read_json(self.output / "CONFIRMATION_PLAN.json") != plan:
            raise ValueError("반복 확인 계획이 변경되었습니다.")
        for job in plan["additional_jobs"] + plan["tiny_jobs"]:
            verify_completed(self.output / "students" / job["condition"] / f"seed_{job['seed']}")
        records = {}
        for path in sorted((self.output / "students").glob("*/seed_*/COMPLETE.json")):
            done = verify_completed(path.parent)
            records[path.parent.relative_to(self.output).as_posix()] = {
                "best": done["best"], "validation": done["validation"], "contract_id": identity(done["contract"])}
        teacher_records = {}
        for path in sorted((self.output / "teachers").glob("*/COMPLETE.json")):
            done = verify_completed(path.parent)
            teacher_records[path.parent.name] = {"best": done["best"], "validation": done["validation"],
                                                  "size": read_json(path.parent / "SIZE.json")}
        lock = {"schema": "cub.followup.final_selection.v1", "experiment_id": identity(read_json(self.output / "EXPERIMENT.json")),
                "plan": plan, "students": records, "teachers": teacher_records,
                "source_reference_id": identity(self.ref), "selection_basis": "validation_only",
                "test_previously_exposed": True, "independent_holdout_claim": False}
        if getattr(self, "reconstructed", False):
            lock["reconstruction"] = read_json(self.output / "EXPERIMENT.json")["changes"]
        lock["selection_id"] = identity(lock)
        immutable_json(self.output / "FINAL_SELECTION.json", lock)
        return {"selection_id": lock["selection_id"], "student_jobs": len(records), "state": "frozen_test_not_run"}

    def timing(self):
        rows = []
        for path in sorted(self.output.glob("**/history.json")):
            history = read_json(path)
            if not history:
                continue
            contract = read_json(path.parent / "contract.json")
            epochs = contract["train_spec"]["epochs"]
            seconds = sum(r["train_seconds"] + r["validation_seconds"] for r in history) / len(history)
            rows.append({"job": path.parent.relative_to(self.output).as_posix(), "measured_epochs": len(history),
                         "mean_epoch_seconds": seconds, "remaining_estimated_hours": (epochs - len(history)) * seconds / 3600,
                         "peak_gpu_memory_bytes": max((r["peak_gpu_memory_bytes"] or 0) for r in history),
                         "excludes": "checkpoint I/O, calibration, downloads"})
        return rows

    @exclusive
    def evaluate(self):
        self._ready(mutable=False)
        from .analysis import evaluate
        return evaluate(self)

    def automatic(self, tiny_weights, *, stop_after_epoch=None):
        """고정한 탐색, 추가 반복, 최종 평가를 순차 실행한다."""
        if (self.output / "FINAL_SELECTION.json").exists():
            return self.evaluate()
        self.prepare_pruned(stop_after_epoch=stop_after_epoch)
        if stop_after_epoch is not None:
            return {"state": "short_run", "timing": self.timing(), "next": self.plan()}
        self.prepare_tiny(tiny_weights)
        self.explore()
        while self.plan()["required_exploration"]:
            before = len(self.points())
            self.prepare_pruned()
            self.explore()
            if len(self.points()) <= before:
                raise RuntimeError("탐색이 진행되지 않았습니다. 필요한 Teacher와 완료 기록을 확인하세요.")
        self.confirm()
        self.freeze()
        return self.evaluate()
