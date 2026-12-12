from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from experiments.cub_followup import protocol
from experiments.cub_followup.analysis import diagnostics, summarize, confirm_events
from experiments.cub_followup.engine import fit, specification
from experiments.cub_followup.runtime import native, reference, restore_payload
from experiments.cub_followup.storage import EpochStore, load_tensor_file, read_json


class Samples:
    def __init__(self, count=11, image=False):
        generator = torch.Generator().manual_seed(8)
        self.images = torch.randn((count, 3, 32, 32) if image else (count, 4), generator=generator)
        self.labels = torch.arange(count) % 3
        self.records = [{"image_id": i + 1, "label": int(self.labels[i])} for i in range(count)]
        self.epoch = self.seed = None

    def __len__(self):
        return len(self.images)

    def set_epoch(self, epoch, seed):
        self.epoch, self.seed = epoch, seed

    def __getitem__(self, index):
        return self.images[index], self.labels[index], index + 1


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(4, 7), nn.ReLU(), nn.Dropout(.2))
        self.head = nn.Linear(7, 3)

    def forward(self, x):
        return self.head(self.backbone(x))


def points(values):
    return [{"percent": p, "seed": 42, "split": "validation", "accuracy_pct": accuracy}
            for p, accuracy in values]


class ProtocolTests(unittest.TestCase):
    def test_base_grid_never_stops_at_first_decline(self):
        rows = points([(0, 72), (30, 73), (50, 72), (70, 71), (75, 69)])
        self.assertEqual(protocol.exploration_plan(rows)["required_exploration"], [80, 85, 90, 95])

    def test_peak_and_b0_are_separate_and_rebound_is_allowed(self):
        rows = points([(0, 72), (30, 73), (50, 73.4), (70, 73.3), (75, 72.8),
                       (80, 73.1), (85, 71.5), (90, 72.1), (95, 71.8)])
        plan = protocol.confirmation_plan(rows)
        self.assertEqual(plan["first_decrease"]["percent"], 70)
        self.assertEqual(plan["peak_drop"]["percent"], 75)
        self.assertEqual(plan["b0_drop"]["percent"], 85)
        self.assertEqual(plan["required_exploration"], [])
        self.assertTrue({50, 70, 75, 80, 85, 90, 95}.issubset(plan["confirm_percentages"]))
        self.assertEqual(len(plan["additional_jobs"]), len({(j['condition'], j['seed']) for j in plan['additional_jobs']}))

    def test_tail_is_adaptive_and_bounded(self):
        rows = points([(p, 72 + p / 100) for p in (0, 30, 50, 70, 75, 80, 85, 90, 95)])
        self.assertEqual(protocol.exploration_plan(rows)["required_exploration"], [97.5])
        rows += points([(97.5, 72)])
        self.assertEqual(protocol.exploration_plan(rows)["required_exploration"], [99])
        rows += points([(99, 71.4)])
        plan = protocol.confirmation_plan(rows)
        self.assertTrue(plan["upper_limit_reached"])
        self.assertEqual(plan["required_exploration"], [])

    def test_selection_refuses_test_and_other_seeds(self):
        for field, value in (("split", "test"), ("seed", 43)):
            rows = points([(0, 72), (30, 73)])
            rows[0][field] = value
            with self.assertRaises(ValueError):
                protocol.discover(rows)

    def test_width_uses_original_channels_and_ceil(self):
        for boundary in protocol.boundaries():
            self.assertGreaterEqual(boundary.width(512), 1)
        self.assertEqual(protocol.boundaries()[-1].width(512), 6)
        self.assertEqual(protocol.boundaries()[0].width(2048), 512)
        self.assertAlmostEqual(protocol.learning_factor("recovery", 0, 5), .5)
        self.assertEqual(protocol.learning_factor("tiny", 19, 20), 1)


class StorageTests(unittest.TestCase):
    def test_crash_before_pointer_preserves_previous_epoch(self):
        with tempfile.TemporaryDirectory() as root:
            store = EpochStore(root, {"job": "a"})
            store.commit({"contract": {"job": "a"}, "next_epoch": 1, "history": [{"epoch": 1}]})
            from experiments.cub_followup import storage
            real = storage.atomic_json

            def fail_pointer(path, value):
                if Path(path).name == "COMMITTED.json":
                    raise IOError("simulated interruption")
                return real(path, value)

            with patch.object(storage, "atomic_json", fail_pointer):
                with self.assertRaises(IOError):
                    store.commit({"contract": {"job": "a"}, "next_epoch": 2, "history": [{"epoch": 2}]})
            self.assertEqual(store.load()["next_epoch"], 1)
            with self.assertRaises(ValueError):
                EpochStore(root, {"job": "different"})

    def test_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            store = EpochStore(root, {})
            store.commit({"contract": {}, "next_epoch": 1, "history": []})
            (Path(root) / "epoch_1.pt").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                store.load()


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.n = native()

    def test_resume_matches_uninterrupted_with_dropout(self):
        torch.manual_seed(17)
        original, teacher = SmallModel(), SmallModel()
        for mode in ("kd", "baseline", "tiny", "recovery"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                spec = replace(specification(mode), epochs=3, batch_size=3,
                               effective_batch_size=3 if mode == "tiny" else 6,
                               num_workers=0, amp=False, eval_batch_size=3)
                full, resumed = deepcopy(original), deepcopy(original)
                kwargs = dict(spec=spec, contract={"job": "fixture"}, model_spec={"fixture": True},
                              teacher=None if mode == "tiny" else deepcopy(teacher), device="cpu", fixture=True)
                fit(full, Samples(), Samples(7), Path(root)/"full", **kwargs)
                fit(resumed, Samples(), Samples(7), Path(root)/"resume", stop_after_epoch=1, **kwargs)
                fit(resumed, Samples(), Samples(7), Path(root)/"resume", **kwargs)
                a, b = load_tensor_file(Path(root)/"full/last_model.pt"), load_tensor_file(Path(root)/"resume/last_model.pt")
                self.assertEqual(a["model_digest"], b["model_digest"])
                self.assertEqual(load_tensor_file(Path(root)/"full/best.pt")["model_digest"],
                                 load_tensor_file(Path(root)/"resume/best.pt")["model_digest"])
                if kwargs["teacher"] is not None:
                    self.assertTrue(all(p.grad is None for p in kwargs["teacher"].parameters()))

    def test_student_matches_frozen_native_loop_with_short_accumulation(self):
        torch.manual_seed(23)
        original, teacher = SmallModel(), SmallModel()
        ours, baseline = deepcopy(original), deepcopy(original)
        spec = replace(specification("kd"), epochs=2, batch_size=3, effective_batch_size=6,
                       num_workers=0, amp=False, eval_batch_size=3)
        cfg = {"batch_size": 3, "effective_batch_size": 6, "student_lr": spec.lr,
               "student_weight_decay": spec.weight_decay, "amp": False, "num_workers": 0,
               "temperature": 4., "kd_alpha": .5, "num_classes": 3, "warmup_epochs": 5}
        with tempfile.TemporaryDirectory() as root:
            fit(ours, Samples(), Samples(7), Path(root)/"ours", spec, {"job": "parity"}, {},
                teacher=deepcopy(teacher), device="cpu", fixture=True)
            self.n["train"].fit(baseline, Samples(), Samples(7), Path(root)/"native", 2, spec.seed, cfg,
                                {"job": "parity"}, {}, teacher=deepcopy(teacher), device="cpu")
            for key, value in ours.state_dict().items():
                torch.testing.assert_close(value, baseline.state_dict()[key], rtol=0, atol=0)

    def test_taylor_surgery_restores_and_preserves_original_indices(self):
        models, surgery = self.n["models"], self.n["surgery"]
        model = models.build_test_teacher(3)
        layout = surgery.dense_layout(model)
        with tempfile.TemporaryDirectory() as root:
            calibrator = self.n["taylor"].TaylorCalibrator(Samples(9, image=True), self.n["io"], 3,
                                                         directory=Path(root), fixture=True)
            first = protocol.boundaries()[0]
            layout = calibrator.prune(model, layout, first, 0)
            previous = deepcopy(layout)
            other = self.n["taylor"].TaylorCalibrator(Samples(9, image=True), self.n["io"], 3,
                                                     directory=Path(root)/"next", fixture=True)
            (Path(root)/"next").mkdir()
            layout = other.prune(model, layout, protocol.boundaries()[1], 0)
            for row, before in zip(layout, previous):
                self.assertTrue(set(row["retained_indices"]).issubset(before["retained_indices"]))
            payload = {"model_state": model.state_dict(), "model_spec": models.model_spec(models.build_test_teacher(3)),
                       "model_digest": self.n["io"].model_state_identity(model.state_dict()), "layout": layout}
            restored = restore_payload(payload)
            x = torch.randn(2, 3, 32, 32)
            model.eval(); restored.eval()
            torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)

    def test_real_architecture_parameter_counts(self):
        for name, variant in (("Tiny", "tiny"), ("B0", "base")):
            model = self.n["models"].build_teacher(variant, 200, allow_random=True)
            self.assertEqual(protocol.model_size(model)["parameters"], protocol.EXPECTED_PARAMETERS[name])
            del model
        student = self.n["models"].build_student(200, pretrained=False)
        self.assertEqual(sum(p.numel() for p in student.parameters()), protocol.STUDENT_PARAMETERS)


class AnalysisTests(unittest.TestCase):
    def test_metrics_hard_labels_and_identical_kl(self):
        logits = torch.tensor([[4., 1., 0.], [0., 3., 1.], [0., 3., 1.]])
        labels = torch.tensor([0, 1, 2])
        metrics, classes, matrix = diagnostics(logits, labels, [2], logits)
        self.assertEqual(metrics["accuracy_pct"], 200/3)
        self.assertEqual(metrics["hard_accuracy_pct"], 0)
        self.assertAlmostEqual(metrics["kl_teacher_student_t4"], 0, places=6)
        self.assertEqual(matrix[2][1], 1)
        self.assertEqual(classes[2]["correct"], 0)

    def test_single_seed_summary_uses_paired_baseline_and_has_no_sd(self):
        rows = [{"condition": name, "seed": seed, "accuracy_pct": accuracy, "hard_accuracy_pct": accuracy - 10, "ce": 1.}
                for name, values in (("Student_only", [60, 70, 80]), ("B0", [65, 75, 85]), ("B75", [66]))
                for seed, accuracy in zip((42, 43, 44), values)]
        result = summarize(rows, {"B0": {}, "B75": {}})
        found = next(r for r in result if r["condition"] == "B75")
        self.assertEqual(found["kd_gain_pp"], 6)
        self.assertEqual(found["vs_b0_pp"], 1)
        self.assertIsNone(found["accuracy_pct_sd"])

    def test_mean_drop_with_disagreeing_seeds_is_uncertain(self):
        rows = [{"condition": c, "seed": s, "accuracy_pct": a}
                for c, vals in (("B0", [72, 72, 72]), ("B75", [70, 70, 73]))
                for s, a in zip((42, 43, 44), vals)]
        plan = {"peak_drop": {"percent": 75, "reference_percent": 0}, "b0_drop": None}
        events = confirm_events(plan, rows, {"B75": {}})
        self.assertTrue(events["peak_drop"]["mean_exceeds_threshold"])
        self.assertEqual(events["peak_drop"]["state"], "uncertain_or_not_confirmed")


if __name__ == "__main__":
    unittest.main()
