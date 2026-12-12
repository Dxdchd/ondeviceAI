"""고정한 조건의 평가, 확률 분석과 결과 보고서를 생성한다."""

import csv
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F

from .protocol import EXPECTED_PARAMETERS, STUDENT_PARAMETERS, OLD_GRID, condition, model_size
from .runtime import ROOT, datasets, fetch_checkpoint, relocated, restore_payload
from .storage import read_json, atomic_json, identity, load_tensor_file, save_tensor_file, sha256


def diagnostics(logits, labels, hard_ids, teacher_logits=None):
    logits, labels = logits.float().cpu(), labels.long().cpu()
    if logits.ndim != 2 or len(logits) != len(labels) or not len(labels) or not bool(torch.isfinite(logits).all()):
        raise ValueError("평가 logits 또는 라벨이 잘못되었습니다.")
    prediction = logits.argmax(1)
    correct = prediction.eq(labels)
    hard = torch.tensor([int(label) in hard_ids for label in labels])
    losses = F.cross_entropy(logits, labels, reduction="none")
    log_p = F.log_softmax(logits, dim=1)
    p = log_p.exp()
    log_p4 = F.log_softmax(logits / 4, dim=1)
    p4 = log_p4.exp()
    top = p.topk(2, dim=1).values
    metrics = {"num_samples": len(labels), "correct": int(correct.sum()),
               "accuracy_pct": 100 * int(correct.sum()) / len(labels), "ce": float(losses.mean()),
               "hard_samples": int(hard.sum()), "hard_correct": int(correct[hard].sum()),
               "hard_accuracy_pct": 100 * int(correct[hard].sum()) / int(hard.sum()) if hard.any() else None,
               "entropy_t1": float(-(p * log_p).sum(1).mean()),
               "entropy_t4": float(-(p4 * log_p4).sum(1).mean()),
               "top2_probability_margin": float((top[:, 0] - top[:, 1]).mean()),
               "non_target_mass_t4": float((1 - p4[torch.arange(len(labels)), labels]).mean())}
    if teacher_logits is not None:
        if teacher_logits.shape != logits.shape:
            raise ValueError("Teacher와 Student 출력 크기가 다릅니다.")
        t = teacher_logits.float().cpu()
        tp = t.argmax(1)
        agree = prediction.eq(tp)
        teacher_wrong = tp.ne(labels)
        metrics.update(kl_teacher_student_t4=float(F.kl_div(log_p4, F.softmax(t / 4, dim=1), reduction="batchmean")),
                       kl_teacher_student_t4_scaled=float(F.kl_div(log_p4, F.softmax(t / 4, dim=1), reduction="batchmean") * 16),
                       prediction_agreement_pct=100 * float(agree.float().mean()),
                       both_correct_pct=100 * float((correct & tp.eq(labels)).float().mean()),
                       same_wrong_answer_pct=100 * float((agree & teacher_wrong).float().mean()),
                       copy_wrong_given_teacher_wrong_pct=100 * float(agree[teacher_wrong].float().mean()) if teacher_wrong.any() else None)
    per_class = []
    for label in range(logits.shape[1]):
        mask = labels.eq(label)
        per_class.append({"label": label, "samples": int(mask.sum()), "correct": int(correct[mask].sum()),
                          "accuracy_pct": 100 * int(correct[mask].sum()) / int(mask.sum()) if mask.any() else None})
    matrix = torch.bincount(labels * logits.shape[1] + prediction,
                           minlength=logits.shape[1]**2).reshape(logits.shape[1], logits.shape[1])
    return metrics, per_class, matrix.tolist()


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, teacher_sizes):
    groups = {}
    for row in rows:
        groups.setdefault(row["condition"], []).append(row)
    output = []
    for name, group in groups.items():
        seeds = sorted(row["seed"] for row in group)
        record = {"condition": name, "seeds": ",".join(map(str, seeds)), "n": len(group),
                  "result_kind": "three_seed_confirmation" if len(group) == 3 else "one_seed_exploration"}
        for metric in ("accuracy_pct", "hard_accuracy_pct", "ce"):
            values = [row[metric] for row in group]
            record[metric + "_mean"] = statistics.mean(values)
            record[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        if name != "Student_only":
            for reference, key in (("Student_only", "kd_gain_pp"), ("B0", "vs_b0_pp")):
                baseline = {r["seed"]: r["accuracy_pct"] for r in groups[reference]}
                differences = [r["accuracy_pct"] - baseline[r["seed"]] for r in group]
                record[key] = statistics.mean(differences)
            record.update(teacher_sizes[name])
        output.append(record)
    return output


def confirm_events(plan, validation_rows, sizes):
    lookup = {(row["condition"], row["seed"]): row["accuracy_pct"] for row in validation_rows}
    result = {}
    for key in ("peak_drop", "b0_drop"):
        event = plan[key]
        if event is None:
            result[key] = {"state": "not_found_in_exploration"}
            continue
        name, before = condition(event["percent"]), condition(event["reference_percent"])
        pairs = [lookup[(before, seed)] - lookup[(name, seed)] for seed in (42, 43, 44)]
        mean = statistics.mean(pairs)
        result[key] = {"condition": name, "reference": before, "mean_drop_pp": mean,
                       "per_seed_drop_pp": dict(zip((42, 43, 44), pairs)),
                       "mean_exceeds_threshold": mean >= .5 - 1e-9,
                       "all_seeds_decrease": all(value > 0 for value in pairs),
                       "state": "consistent_mean_drop" if mean >= .5 - 1e-9 and all(v > 0 for v in pairs)
                       else "uncertain_or_not_confirmed", **sizes[name]}
    return result


def evaluate(experiment):
    from .experiment import verify_completed
    exp = experiment
    lock = read_json(exp.output / "FINAL_SELECTION.json")
    if identity({k: v for k, v in lock.items() if k != "selection_id"}) != lock["selection_id"]:
        raise ValueError("최종 선택 기록이 손상되었습니다.")
    if lock["experiment_id"] != identity(read_json(exp.output / "EXPERIMENT.json")):
        raise ValueError("다른 실험의 최종 선택 기록입니다.")
    for relative, frozen in lock["students"].items():
        done = verify_completed(exp.output / relative)
        if (done["best"] != frozen["best"] or done["validation"] != frozen["validation"]
                or identity(done["contract"]) != frozen["contract_id"]):
            raise ValueError("고정한 Student 결과가 달라졌습니다.")
    for name, frozen in lock["teachers"].items():
        done = verify_completed(exp.output / "teachers" / name)
        if done["best"] != frozen["best"] or done["validation"] != frozen["validation"]:
            raise ValueError("고정한 Teacher 결과가 달라졌습니다.")
    sets, manifest = datasets(exp.data_root, include_test=True)
    output = exp.output / "evaluation"
    hard = exp.ref["hard"]["class_ids"]
    expected_ids = {split: [r["image_id"] for r in manifest[split]] for split in ("val", "test")}
    historical = read_json(ROOT / "reference/historical_test.json")
    teacher_rows, student_rows, val_rows, diagnostic_rows = [], [], [], []
    sizes, teacher_logits = {}, {}

    def predict_cached(model, name, split, checkpoint_sha, batch):
        path = output / "logits" / f"{name}_{split}.pt"
        meta = {"selection_id": lock["selection_id"], "checkpoint_sha256": checkpoint_sha,
                "split": split, "batch_size": batch, "image_ids": expected_ids[split]}
        if path.exists():
            payload = load_tensor_file(path)
            if payload["metadata"] != meta or exp.n["io"].model_state_identity({"logits": payload["logits"], "labels": payload["labels"]}) != payload["digest"]:
                raise ValueError("평가 캐시의 조건 또는 내용이 다릅니다.")
        else:
            model.to("cuda").eval()
            logits, labels, ids = exp.n["train"].predict(model, sets[split], batch, 2, "cuda")
            if ids != expected_ids[split] or labels.tolist() != [r["label"] for r in manifest[split]]:
                raise ValueError("평가 이미지 순서 또는 라벨이 다릅니다.")
            payload = {"metadata": meta, "logits": logits, "labels": labels,
                       "digest": exp.n["io"].model_state_identity({"logits": logits, "labels": labels})}
            save_tensor_file(path, payload)
        return payload["logits"], payload["labels"]

    def record_diagnostics(name, logits, labels, target=None):
        metrics, classes, confusion = diagnostics(logits, labels, hard, target)
        diagnostic_rows.append({"model": name, **metrics})
        for row in classes:
            row["class_name"] = exp.ref["class_names"][row["label"]]
        write_csv(output / "validation" / f"{name}_classes.csv", classes)
        atomic_json(output / "validation" / f"{name}_confusion.json", confusion)
        return metrics

    def test_model(model, name, checkpoint_sha, batch):
        logits, labels = predict_cached(model, name, "test", checkpoint_sha, batch)
        metrics, _, _ = diagnostics(logits, labels, hard)
        pred = logits.argmax(1)
        ce = F.cross_entropy(logits, labels, reduction="none")
        rows = [{"image_id": image_id, "label": int(label), "prediction": int(p),
                 "correct": int(label == p), "ce": float(loss)}
                for image_id, label, p, loss in zip(expected_ids["test"], labels, pred, ce)]
        if sum(r["correct"] for r in rows) != metrics["correct"]:
            raise AssertionError("예측 CSV와 정답 수가 다릅니다.")
        write_csv(output / "predictions" / f"{name}.csv", rows)
        return metrics

    reconstructed = bool(lock.get("reconstruction"))
    teacher_names = (["B0"] if reconstructed else [condition(p) for p in OLD_GRID]) + sorted(lock["teachers"],
                         key=lambda name: float(name[1:]) if name != "Tiny" else float("inf"))
    for name in teacher_names:
        model, payload, ref = exp.teacher(name)
        sizes[name] = model_size(model, payload.get("layout"))
        if name in EXPECTED_PARAMETERS and sizes[name]["parameters"] != EXPECTED_PARAMETERS[name]:
            raise ValueError("실제 Teacher 파라미터 수가 다릅니다.")
        logits, labels = predict_cached(model, "teacher_" + name, "val", ref["sha256"], 8)
        teacher_logits[name] = logits
        val = record_diagnostics("teacher_" + name, logits, labels)
        if not reconstructed and name in [condition(p) for p in OLD_GRID]:
            old = historical["teacher_test"][name[1:]]
            metrics = {"accuracy_pct": old["accuracy_pct"], "hard_accuracy_pct": old["hard_accuracy_pct"],
                       "ce": old["loss"], "num_samples": old["num_samples"], "source": "verified_historical_test"}
        else:
            metrics = {**test_model(model, "teacher_" + name, ref["sha256"], 8), "source": "new_test"}
        teacher_rows.append({"condition": name, "target_percent": float(name[1:]) if name != "Tiny" else None,
                             **sizes[name], "validation_accuracy_pct": val["accuracy_pct"], **metrics})
        del model, payload
        exp._clean()

    jobs = [(name, int(seed), "old", value) for name, seeds in exp.ref["students"].items() for seed, value in seeds.items()]
    jobs += [("Student_only", int(seed), "baseline", value) for seed, value in exp.ref["baselines"].items()]
    jobs += [(Path(relative).parts[1], int(Path(relative).name.removeprefix("seed_")), "new", (relative, value))
             for relative, value in lock["students"].items()]
    for name, seed, origin, value in jobs:
        if origin == "old":
            ref = value["best"]
            payload = load_tensor_file(fetch_checkpoint(ref, exp.cache), ref["sha256"])
            selected_validation = value["validation"]["accuracy_pct"]
        elif origin == "baseline":
            ref = value["checkpoint"]
            payload = load_tensor_file(relocated(ref["path"], exp.project_root), ref["sha256"])
            selected_validation = payload["val_metrics"]["accuracy_pct"]
            if exp.n["io"].identity(payload["contract"]) != ref["contract_id"]:
                raise ValueError("Student-only baseline 계약이 다릅니다.")
        else:
            relative, frozen = value
            ref = frozen["best"]
            payload = load_tensor_file(exp.output / relative / ref["file"], ref["sha256"])
            selected_validation = frozen["validation"]["accuracy_pct"]
        model = restore_payload(payload)
        tag = f"student_{name}_{seed}"
        logits, labels = predict_cached(model, tag, "val", ref["sha256"], 16)
        record_diagnostics(tag, logits, labels, teacher_logits.get(name))
        val_rows.append({"condition": name, "seed": seed, "accuracy_pct": selected_validation})
        if origin in ("old", "baseline"):
            old_key = "baseline" if origin == "baseline" else ("B0" if name == "B0" else name[1:])
            old = historical["student_test"][old_key]
            index = (42, 43, 44).index(seed)
            metrics = {"accuracy_pct": old["accuracy_pct"]["values"][index],
                       "hard_accuracy_pct": old["hard_accuracy_pct"]["values"][index],
                       "ce": old["loss"]["values"][index], "source": "verified_historical_test"}
        else:
            metrics = {**test_model(model, tag, ref["sha256"], 16), "source": "new_test"}
        student_rows.append({"condition": name, "seed": seed, "validation_accuracy_pct": selected_validation, **metrics})
        del model, payload
        exp._clean()
    summary = summarize(student_rows, sizes)
    events = confirm_events(lock["plan"], val_rows, sizes)
    write_csv(output / "teacher_metrics.csv", teacher_rows)
    write_csv(output / "student_metrics.csv", student_rows)
    write_csv(output / "student_summary.csv", summary)
    write_csv(output / "validation_diagnostics.csv", diagnostic_rows)
    atomic_json(output / "drop_confirmation.json", events)
    figures = make_figures(output, teacher_rows, student_rows, summary, exp)
    write_report(output, lock, teacher_rows, summary, events, diagnostic_rows, figures)
    atomic_json(output / "COMPLETE.json", {"selection_id": lock["selection_id"], "state": "complete",
                "test_samples": len(sets["test"]), "teacher_conditions": len(teacher_rows),
                "student_jobs": len(student_rows), "test_previously_exposed": True,
                "files": {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*"))
                          if p.is_file() and p.name != "COMPLETE.json"}})
    return {"state": "complete", "report": str(output / "REPORT.md"), "figures": figures}


def make_figures(output, teachers, students, summary, exp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    names = {r["condition"]: r for r in summary}
    pruned = sorted((r for r in teachers if r["condition"] != "Tiny"), key=lambda r: r["target_percent"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    axes[0].plot([r["target_percent"] for r in pruned], [r["accuracy_pct"] for r in pruned], "o-")
    axes[0].set_ylabel("Teacher test accuracy (%)")
    seed42 = {r["condition"]: r for r in students if r["seed"] == 42}
    axes[1].plot([r["target_percent"] for r in pruned],
                 [seed42[r["condition"]]["accuracy_pct"] for r in pruned], "o--", label="Seed 42 exploration")
    confirmed = [r for r in pruned if names[r["condition"]]["n"] == 3]
    axes[1].errorbar([r["target_percent"] for r in confirmed],
                     [names[r["condition"]]["accuracy_pct_mean"] for r in confirmed],
                     yerr=[names[r["condition"]]["accuracy_pct_sd"] for r in confirmed],
                     fmt="s", capsize=4, label="3 seeds: mean +/- sample SD")
    axes[1].set(xlabel="Target MLP hidden-channel removal (%)", ylabel="Student test accuracy (%)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(figures / "pruning_accuracy.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in summary:
        if row["condition"] == "Student_only":
            ax.axhline(row["accuracy_pct_mean"], color="grey", linestyle=":", label="Student-only")
            continue
        ax.errorbar(row["parameters"] / 1e6, row["accuracy_pct_mean"],
                    yerr=row["accuracy_pct_sd"] if row["n"] == 3 else None,
                    fmt="*" if row["condition"] == "Tiny" else ("s" if row["n"] == 3 else "o"),
                    capsize=4, label=f"{row['condition']} (n={row['n']})")
    ax.set(xlabel="Teacher parameters (millions)", ylabel="Student test accuracy (%)")
    ax.grid(alpha=.2); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(figures / "size_accuracy.png", dpi=180); plt.close(fig)
    histories = {} if getattr(exp, "reconstructed", False) else read_json(ROOT / "reference/historical_histories.json")
    for key, rows in histories.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([r["epoch"] for r in rows], [100*r["train_accuracy"] for r in rows], label="train")
        ax.plot([r["epoch"] for r in rows], [100*r["validation_accuracy"] for r in rows], label="validation")
        ax.set(title=key, xlabel="Epoch", ylabel="Accuracy (%)"); ax.legend(); fig.tight_layout()
        fig.savefig(figures / ("history_" + key.replace("/", "_") + ".png"), dpi=140); plt.close(fig)
    for path in sorted(exp.output.glob("**/history.json")):
        rows = read_json(path)
        if not rows:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        x = [r["epoch"] for r in rows]
        for key in ("train_accuracy_pct", "val_accuracy_pct"):
            axes[0].plot(x, [r[key] for r in rows], label=key)
        for key in ("train_ce", "train_kl_t2", "val_loss"):
            axes[1].plot(x, [r[key] for r in rows], label=key)
        for ax in axes:
            ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
        tag = path.parent.relative_to(exp.output).as_posix().replace("/", "_")
        fig.suptitle(tag); fig.tight_layout()
        fig.savefig(figures / ("history_" + tag + ".png"), dpi=140); plt.close(fig)
    return [p.relative_to(output).as_posix() for p in sorted(figures.glob("*.png"))]


def write_report(output, lock, teachers, summary, events, diagnostic_rows, figures):
    table = ["| Teacher | 파라미터 | T:S | 학생 Test 평균 | 표본 SD | 반복 수 | B-0 대비 %p |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        if r["condition"] == "Student_only":
            continue
        sd = f"{r['accuracy_pct_sd']:.4f}" if r["accuracy_pct_sd"] is not None else "미측정"
        table.append(f"| {r['condition']} | {r['parameters']:,} | {r['teacher_student_ratio']:.3f}:1 | "
                     f"{r['accuracy_pct_mean']:.4f}% | {sd} | {r['n']} | {r['vs_b0_pp']:+.4f} |")
    text = ["# CUB 가지치기 확장과 Tiny 비교 결과", "", "## 관찰된 사실", "", *table, "",
            "반복이 한 번인 조건은 탐색 결과다. 세 번인 조건의 오차 막대는 표본 표준편차이며 신뢰구간이 아니다.", "",
            "KD 개선량과 B-0 대비 차이는 같은 seed끼리 뺀 뒤 평균했다. T:S는 분류층을 포함한 파라미터 수 비율이다.", "",
            "### 하락 지점", "", f"seed 42의 첫 감소: {lock['plan']['first_decrease']}", ""]
    for name, value in events.items():
        text.append(f"- {name}: {value}")
    if lock["plan"].get("upper_limit_reached"):
        text += ["", "99%까지의 범위에서도 두 하락 기준 또는 하락 뒤 두 지점이 모두 확보되지는 않았다."]
    by_name = {r["condition"]: r for r in summary}
    tiny, b70 = by_name["Tiny"], by_name["B70"]
    delta = tiny["accuracy_pct_mean"] - b70["accuracy_pct_mean"]
    diag = {r["model"]: r for r in diagnostic_rows}
    t, b = diag["teacher_Tiny"], diag["teacher_B70"]
    text += ["", "### Tiny와 B-70", "",
             f"Tiny Teacher는 B-70보다 파라미터가 {100*(1-tiny['parameters']/b70['parameters']):.2f}% 적다. "
             f"Tiny KD 학생의 평균 Test 정확도는 B-70 KD보다 {delta:+.4f}%포인트 차이가 난다.", "",
             f"Validation Teacher 정확도는 Tiny {t['accuracy_pct']:.4f}%, B-70 {b['accuracy_pct']:.4f}%다. "
             f"T=4 엔트로피는 각각 {t['entropy_t4']:.4f}, {b['entropy_t4']:.4f}다.", "",
             "## 가능한 설명", "",
             "정답률은 선생님 답의 정확성을, 엔트로피와 확률 차이는 확신의 정도를 나타낸다. "
             "Student와 Teacher의 KL은 답 분포를 얼마나 비슷하게 따라갔는지 나타낸다. "
             "같은 오답 비율까지 함께 보아 잘못된 답을 따라 배웠는지 확인한다. "
             "엔트로피가 높다는 이유만으로 더 좋은 Teacher라고 결론내리지 않는다.", "",
             "validation_diagnostics.csv와 클래스별 표, 혼동행렬, 학습 곡선을 함께 읽는다. "
             "학습 정확도만 오르고 검증 정확도가 멈추는 경우 과적합 가능성을 검토한다.", "",
             "## 아직 확인하지 못한 원인", "",
             "Tiny와 가지치기 Base는 구조와 사전학습 가중치, CUB 회복 학습 이력이 다르다. "
             "가지치기 비율이 높을수록 누적 회복 학습도 늘어난다. 모델 크기만의 인과 효과를 입증한 실험은 아니다. "
             "한 Teacher 계열과 한 데이터 분할에 조건부이며, 반복 seed는 Student 학습의 변동을 측정한다. "
             "기존에 관찰한 Test를 사용한 후속 실험으로 새로운 독립 holdout은 아니다.", "",
             "## 그래프", ""]
    text += ["![가지치기 정확도](figures/pruning_accuracy.png)", "",
             "![Teacher 크기와 학생 정확도](figures/size_accuracy.png)", "",
             "학습 곡선은 figures/history_*.png에 저장했다. 기존 Test 결과는 원본 기록을 재사용했고 새 조건만 Test 추론했다."]
    if lock.get("reconstruction"):
        text[-1] = "학습 곡선은 figures/history_*.png에 저장했다. 이 표의 모든 Student는 재학습하고 Test를 새로 평가했다."
        text += ["", "## 원본 실험과 달라진 조건", "",
                 "원본 B70 LAST와 Student 초기 파일에 접근할 수 없어 별도로 재생성했다. "
                 "기존 결과와 평균하거나 원본을 정확히 재현했다고 주장하지 않는다.", "",
                 "```json", __import__("json").dumps(lock["reconstruction"], ensure_ascii=False, indent=2), "```"]
    (output / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf8")
