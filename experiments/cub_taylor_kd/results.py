"""결과 CSV를 기존 형식으로 갱신하고 config 차이를 비교한다. torch와 동결 ZIP 없이 동작한다."""
import csv
from pathlib import Path

TEACHER_FIELDS = ['condition', 'parameters', 'validation_accuracy_pct', 'num_samples', 'accuracy_pct',
                  'macro_accuracy_pct', 'loss', 'hard_samples', 'hard_accuracy_pct',
                  'hard_macro_accuracy_pct', 'hard_ce', 'evaluation_batch_size']
STUDENT_FIELDS = ['condition', 'seed', 'selected_epoch_1based', 'num_samples', 'accuracy_pct',
                  'macro_accuracy_pct', 'loss', 'hard_samples', 'hard_accuracy_pct',
                  'hard_macro_accuracy_pct', 'hard_ce', 'evaluation_batch_size']


def upsert_metrics(path, rows, fields):
    """같은 condition과 seed 행은 바꾸고 나머지 기존 행은 순서대로 유지한다."""
    path = Path(path)
    key = lambda row: (row['condition'], str(row.get('seed', '')))
    old = list(csv.DictReader(path.open(newline=''))) if path.exists() else []
    new = {key(r): r for r in rows}
    merged = [new.pop(key(r), r) for r in old] + list(new.values())
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)


def config_diff(produced, reference):
    """두 config의 다른 leaf 경로와 값을 돌려준다."""
    def leaves(value, prefix=''):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from leaves(v, f'{prefix}.{k}' if prefix else str(k))
        else:
            yield prefix, value
    a, b = dict(leaves(produced)), dict(leaves(reference))
    return {k: (a.get(k, '<없음>'), b.get(k, '<없음>')) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
