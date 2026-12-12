"""학습 전에 고정한 탐색 규칙과 모델 크기 기준을 정의한다."""

from dataclasses import asdict, dataclass
from fractions import Fraction
import math

BASE_GRID = (75, 80, 85, 90, 95)
TAIL_GRID = (97.5, 99)
OLD_GRID = (0, 30, 50, 70)
SEEDS = (42, 43, 44)
THRESHOLD_PP = 0.5
STUDENT_PARAMETERS = 4_458_232
EXPECTED_PARAMETERS = {"B0": 87_771_464, "B30": 62_640_062,
                       "B50": 45_857_864, "B70": 29_111_798,
                       "Tiny": 27_973_928}


def condition(percent):
    return "B" + format(float(percent), "g")


@dataclass(frozen=True)
class Boundary:
    target_percent: float
    start_percent: float
    stream_offset: int
    seed: int = 20261013
    epochs: int = 5

    def __post_init__(self):
        grid = (70,) + BASE_GRID + TAIL_GRID
        if self.target_percent not in grid[1:]:
            raise ValueError("고정된 확장 제거율만 사용할 수 있습니다.")
        index = grid.index(self.target_percent)
        if (self.start_percent != grid[index - 1] or self.stream_offset != 80 + 5 * (index - 1)
                or self.seed != 20261013 or self.epochs != 5):
            raise ValueError("제거율 순서, 데이터 순서 또는 회복 예산이 다릅니다.")

    def width(self, original_hidden, stage=0):
        if stage != 0 or type(original_hidden) is not int or original_hidden < 1:
            raise ValueError("채널 폭 또는 단계가 잘못되었습니다.")
        value = Fraction(original_hidden) * (100 - Fraction(str(self.target_percent))) / 100
        width = math.ceil(value)
        if width < 1:
            raise ValueError("최소 채널 폭을 유지할 수 없습니다.")
        return width

    def to_dict(self):
        return asdict(self)


def boundaries():
    grid = (70,) + BASE_GRID + TAIL_GRID
    return [Boundary(target, grid[i], 80 + 5 * i) for i, target in enumerate(grid[1:])]


def learning_factor(mode, epoch, epochs):
    if mode == "tiny":
        return 1.0
    warmup = 2 if mode == "recovery" else min(5, max(1, epochs))
    return min(1.0, (epoch + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * epoch / epochs))


def model_size(model, layout=None):
    count = sum(p.numel() for p in model.parameters())
    result = {"parameters": count, "teacher_student_ratio": count / STUDENT_PARAMETERS,
              "fp32_weight_bytes": 4 * count, "fp32_weight_mib": 4 * count / 1024**2,
              "actual_hidden_removal_pct": None}
    if layout:
        original = sum(row["original_hidden"] for row in layout)
        retained = sum(row["hidden"] for row in layout)
        result["actual_hidden_removal_pct"] = 100 * (1 - retained / original)
    return result


def discover(points):
    """seed 42의 validation만 사용해 첫 감소와 두 주요 하락을 찾는다."""
    rows = sorted(points, key=lambda r: r["percent"])
    if not rows or rows[0]["percent"] != 0:
        raise ValueError("B-0 validation 기준값이 필요합니다.")
    if len({r["percent"] for r in rows}) != len(rows):
        raise ValueError("중복 제거율입니다.")
    if any(r.get("split") != "validation" or r.get("seed") != 42
           or not math.isfinite(r["accuracy_pct"]) for r in rows):
        raise ValueError("탐색에는 seed 42의 유한한 validation 정확도만 허용합니다.")
    first = peak_drop = b0_drop = None
    best = rows[0]
    for index, row in enumerate(rows[1:], 1):
        previous = rows[index - 1]
        if first is None and row["accuracy_pct"] < previous["accuracy_pct"] - 1e-9:
            first = {"percent": row["percent"], "reference_percent": previous["percent"]}
        if peak_drop is None and best["accuracy_pct"] - row["accuracy_pct"] >= THRESHOLD_PP - 1e-9:
            peak_drop = {"percent": row["percent"], "reference_percent": best["percent"]}
        if b0_drop is None and rows[0]["accuracy_pct"] - row["accuracy_pct"] >= THRESHOLD_PP - 1e-9:
            b0_drop = {"percent": row["percent"], "reference_percent": 0}
        if row["accuracy_pct"] > best["accuracy_pct"]:
            best = row
    return {"first_decrease": first, "peak_drop": peak_drop, "b0_drop": b0_drop,
            "best_percent": best["percent"], "threshold_pp": THRESHOLD_PP}


def exploration_plan(points):
    result = discover(points)
    available = {r["percent"] for r in points}
    missing = [p for p in BASE_GRID if p not in available]
    result["required_exploration"] = missing
    result["tail_needed"] = False
    if missing:
        return result
    ordered = sorted(available)
    needs_tail = any(result[key] is None or sum(p > result[key]["percent"] for p in ordered) < 2
                     for key in ("peak_drop", "b0_drop"))
    remaining_tail = [p for p in TAIL_GRID if p not in available]
    result["tail_needed"] = needs_tail
    result["required_exploration"] = remaining_tail[:1] if needs_tail else []
    result["upper_limit_reached"] = needs_tail and not remaining_tail
    return result


def confirmation_plan(points):
    result = exploration_plan(points)
    if result["required_exploration"]:
        raise ValueError("seed 42 탐색을 먼저 완료하세요.")
    ordered = sorted(r["percent"] for r in points)
    chosen = {ordered[-1]}
    found = False
    for key in ("peak_drop", "b0_drop"):
        event = result[key]
        if event is None:
            continue
        found = True
        index = ordered.index(event["percent"])
        chosen.update(ordered[max(0, index - 1):index + 3])
        chosen.add(event["reference_percent"])
    if not found:
        new = [r for r in points if r["percent"] > 70]
        chosen.add(min(new, key=lambda r: (-r["accuracy_pct"], r["percent"]))["percent"])
    result["confirm_percentages"] = sorted(chosen)
    result["additional_jobs"] = [{"condition": condition(p), "seed": seed}
                                 for p in sorted(chosen) if p > 70 for seed in (43, 44)]
    result["tiny_jobs"] = [{"condition": "Tiny", "seed": seed} for seed in SEEDS]
    return result
