"""저장된 평가표에서 비교 그림을 재생성한다. 모델이나 로짓을 읽지 않는다."""

import csv
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent


def plot_teacher():
    with (ROOT / "teacher/metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    fig.subplots_adjust(top=.73, left=.085, bottom=.22, right=.97, wspace=.22)
    fig.text(.045, .92, "CUB-200-2011   /   B0 recovery without pruning",
             fontsize=16, fontweight="bold", color="#142a47")
    fig.text(.045, .845, "Validation-selected checkpoints at epochs 35, 59 and 77", fontsize=11, color="#435472")
    styles = [("Validation", "validation", "#1853a2", "o", "-"),
              ("Test", "test", "#a53e0d", "s", "--")]
    for ax, title, suffix, limits in zip(axes, ["(a) Overall", "(b) Hard 40"], ["", "_hard"],
                                         [(82.9, 85.7), (58.4, 65.8)]):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#142a47")
        ax.set(xlim=(-.27, 2.27), ylim=limits, xticks=[0, 1, 2],
               xticklabels=[r["condition"] for r in rows], ylabel="Top-1 accuracy (%)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor="#344560")
        ax.grid(axis="y", color="#e0e6ef")
        ax.set_axisbelow(True)
        for label, field, color, marker, line in styles:
            y = [float(r[field + suffix + "_accuracy_pct"]) for r in rows]
            ax.plot(range(3), y, color=color, marker=marker, linestyle=line, lw=2, ms=7)
            above = (field == "validation") == (not suffix)
            for i, v in enumerate(y):
                ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 9 if above else -18),
                            textcoords="offset points", ha="center", color=color, weight="bold")
    fig.legend([Line2D([], [], color=c, marker=m, linestyle=l) for _, _, c, m, l in styles],
               [s[0] for s in styles], loc="lower center", bbox_to_anchor=(.49, .055),
               ncol=2, frameon=False)
    fig.text(.5, .025, "Validation / Test samples      Overall  1,200 / 5,794      Hard 40  240 / 1,164",
             fontsize=9, ha="center", color="#435472")
    fig.savefig(ROOT / "teacher/accuracy.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_students():
    with (ROOT / "student/metrics.csv").open(encoding="utf-8", newline="") as handle:
        scores = list(csv.DictReader(handle))
    with (ROOT / "student/history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    fig.subplots_adjust(top=.73, left=.085, bottom=.22, right=.97, wspace=.26)
    fig.text(.045, .92, "MobileNetV3-Large   /   KD from B0rec80", fontsize=16, weight="bold", color="#142a47")
    fig.text(.045, .845, "One validation-selected checkpoint per seed. Test scores use all 200 classes.",
             fontsize=11, color="#435472")
    styles = [("#1853a2", "o", "-"), ("#a53e0d", "s", "--"), ("#08806b", "^", ":")]
    for row, (color, marker, style) in zip(scores, styles, strict=True):
        seed = row["seed"]
        rows = [r for r in history if r["seed"] == seed]
        axes[0].plot([int(r["epoch"]) for r in rows], [float(r["val_accuracy_pct"]) for r in rows],
                     color=color, lw=1.7, linestyle=style)
        axes[0].plot(int(row["selected_epoch"]), float(row["validation_accuracy_pct"]),
                     color=color, marker=marker, ms=8)
    axes[0].set(xlabel="Training epoch", ylabel="Top-1 accuracy (%)", xticks=[1, 15, 30, 45, 60])
    for i, field in enumerate(["test_accuracy_pct", "test_hard_accuracy_pct"]):
        values = [float(r[field]) for r in scores]
        mean = statistics.mean(values)
        std = statistics.stdev(values)
        axes[1].plot([i - .24, i + .24], [mean, mean], lw=1.6, color="#27344e")
        for j, (v, (color, marker, _)) in enumerate(zip(values, styles, strict=True)):
            axes[1].plot(i + (j-1)*.15, v, color=color, marker=marker, ms=8)
        axes[1].annotate(f"{mean:.2f} ± {std:.2f}", (i, max(values)), xytext=(0, 12),
                         textcoords="offset points", ha="center", color="#142a47", weight="bold")
    all_scores = [float(r[f]) for r in scores for f in ("test_accuracy_pct", "test_hard_accuracy_pct")]
    axes[1].set(ylabel="Top-1 accuracy (%)", xticks=[0, 1], xticklabels=["Overall", "Hard 40"],
                xlim=(-.5, 1.5), ylim=(min(all_scores)-3, max(all_scores)+5))
    for ax, title in zip(axes, ["(a) Validation and selected epochs", "(b) Test by seed"]):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#142a47")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor="#344560")
        ax.grid(axis="y", color="#e0e6ef")
        ax.set_axisbelow(True)
    fig.legend([Line2D([], [], color=c, marker=m, linestyle=l) for c, m, l in styles],
               [f"Seed {r['seed']}" for r in scores], loc="lower center", bbox_to_anchor=(.5, .057),
               ncol=3, frameon=False)
    fig.text(.5, .025, "Test labels show mean ± sample SD across three seeds. Horizontal lines mark means.",
             fontsize=9, ha="center", color="#435472")
    fig.savefig(ROOT / "student/accuracy.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot_teacher()
    plot_students()
