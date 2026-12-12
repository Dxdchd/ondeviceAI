"""Validate the published summaries without running a model or writing to Drive."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
PRIOR = ROOT.parent / 'cub_taylor_ce_kl_from_b0'


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same(a, b, name):
    check(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9), name)


def verify_tables():
    receipt = read_json(ROOT / 'teacher/receipts.json')
    hard = read_json(PRIOR / 'hard_classes.json')
    check(hard['class_ids'] == receipt['hard_class_ids']
          and hard['selection_order'] == receipt['hard_selection_order'], 'Hard40')
    rows = read_csv(ROOT / 'teacher/history.csv')
    scores = read_csv(ROOT / 'teacher/metrics.csv')
    check([int(r['epoch']) for r in rows] == list(range(1, 81)), 'Teacher history')
    check([r['condition'] for r in scores] == ['B0rec40', 'B0rec60', 'B0rec80'], 'Teacher conditions')
    for row, start, end in zip(scores, [0, 40, 60], [40, 60, 80]):
        segment = rows[start:end]
        best = min(segment[3 * len(segment) // 4:],
                   key=lambda r: (-float(r['val_accuracy_pct']), float(r['val_loss']), int(r['epoch'])))
        check(all(r['condition'] == row['condition'] for r in segment), 'Teacher segment')
        check([r for r in segment if int(r['selected'])] == [best], 'Teacher selection')
        check(row['selected_epoch'] == best['epoch'] and int(row['budget']) == end, 'Teacher epoch')
        for prefix, r in [('', best), ('last_', segment[-1])]:
            same(row[prefix + 'validation_accuracy_pct'], r['val_accuracy_pct'], 'Teacher OA')
            same(row[prefix + 'validation_hard_accuracy_pct'], r['hard_accuracy_pct'], 'Teacher Hard')
            same(row[prefix + 'validation_ce'], r['val_loss'], 'Teacher CE')
        same(row['segment_applied_steps'], sum(int(r['applied_optimizer_steps']) for r in segment), 'updates')
        same(row['segment_amp_skips'], sum(int(r['skipped_optimizer_steps']) for r in segment), 'AMP skips')

    history = read_csv(ROOT / 'student/history.csv')
    results = read_csv(ROOT / 'student/metrics.csv')
    summary = read_json(ROOT / 'student/summary.json')
    status = read_json(ROOT / 'student/receipts.json')['seeds']
    cfg = read_json(ROOT / 'student/config.json')
    check(cfg['split_id'] == receipt['split_id'], 'Student split')
    check(cfg['teacher']['sha256'] == receipt['segments']['B0rec80']['best']['sha256'], 'KD Teacher')
    check(len(history) == 180 and [int(r['seed']) for r in results] == [42, 43, 44], 'Student seeds')
    check(all(x['condition'] == 'KD_B0rec' for x in history + results), 'Student condition')
    for row in results:
        seed = row['seed']
        log = [r for r in history if r['seed'] == seed]
        check([int(r['epoch']) for r in log] == list(range(1, 61)), 'Student history')
        check(status[seed]['status']['state'] == 'complete'
              and status[seed]['status']['completed_epochs'] == 60, 'Student completion')
        best = min(log, key=lambda r: (-float(r['val_accuracy_pct']), float(r['val_loss']), int(r['epoch'])))
        check([r for r in log if int(r['selected'])] == [best], 'Student selection')
        check(row['selected_epoch'] == best['epoch'], 'Student epoch')
        for prefix, r in [('', best), ('last_', log[-1])]:
            same(row[prefix + 'validation_accuracy_pct'], r['val_accuracy_pct'], 'Student OA')
            same(row[prefix + 'validation_ce'], r['val_loss'], 'Student CE')
    for field in ('test_accuracy_pct', 'test_hard_accuracy_pct', 'test_ce', 'test_hard_ce'):
        data = summary['metrics'][field]
        values = [float(r[field]) for r in results]
        check(data['values'] == values, 'Test values')
        same(data['mean'], statistics.mean(values), 'Test mean')
        same(data['sample_std'], statistics.stdev(values), 'Test SD')
    print('Teacher 80 epochs, Student 3 x 60 epochs, selections, means and sample SD verified.')


def verify_arrays(folder=None):
    manifest = read_json(ROOT / 'logits/MANIFEST.json')
    listing = read_csv(ROOT / 'logits/arrays.csv')
    accuracy = read_csv(ROOT / 'logits/accuracy.csv')
    receipt = read_json(ROOT / 'teacher/receipts.json')
    hard = set(receipt['hard_class_ids'])
    teachers = {'B0', 'B30', 'B50', 'B70', 'B0rec'}
    sizes = {'train': 4794, 'val': 1200, 'test': 5794}
    expected = {f'{s}_{key}.npy' for s in sizes for key in ('image_ids', 'labels')}
    expected.update(f'{name}_{s}_logits.npy' for s in sizes for name in teachers)
    check(len(listing) == 21 and set(manifest['files']) == {r['file'] for r in listing} == expected, '21 arrays')
    check(len(accuracy) == 15 and set(manifest['teachers']) == teachers, 'Teacher coverage')
    for name in teachers:
        check(manifest['teachers'][name]['sha256'] == receipt['inputs']['logits_input_' + name]['sha256'],
              'Teacher checksum')
    if folder:
        import numpy as np
        package = REPO / 'experiments/cub_taylor_kd/runtime'
        with ZipFile(next(package.glob('GIT_B0_*.zip'))) as archive:
            raw = archive.read('vendor_base/reference_data/cub200/splits.json')
        check(hashlib.sha256(raw).hexdigest() == read_json(ROOT / 'inputs.json')['splits.json']['sha256'],
              'split manifest')
        splits = json.loads(raw)
    for item in listing:
        name, split = item['file'], item['split']
        logits = name.endswith('_logits.npy')
        size = sizes[split]
        check(item['sha256'] == manifest['files'][name] and item['drive_url'].startswith('https://drive.google.com/'),
              name + ' index')
        check(item['shape'] == (f'{size}x200' if logits else str(size))
              and item['dtype'] == ('float32' if logits else 'int64'), name + ' header')
        if not folder:
            continue
        path = folder / name
        check(path.stat().st_size == int(item['bytes'])
              and hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], name + ' bytes')
        arr = np.load(path, allow_pickle=False)
        check('x'.join(map(str, arr.shape)) == item['shape'] and str(arr.dtype) == item['dtype'], name)
        if not logits:
            key = 'label' if name.endswith('_labels.npy') else 'image_id'
            check(arr.tolist() == [r[key] for r in splits[split]], name + ' order')
            continue
        check(np.isfinite(arr).all(), name + ' nonfinite')
        labels = np.array([r['label'] for r in splits[split]])
        correct = arr.argmax(axis=1) == labels
        mask = np.isin(labels, list(hard))
        row, = (r for r in accuracy if r['split'] == split and r['teacher'] == name.split('_')[0])
        same(row['accuracy_pct'], 100 * correct.mean(), name + ' OA')
        same(row['hard_accuracy_pct'], 100 * correct[mask].mean(), name + ' Hard')
        if name == 'B50_test_logits.npy':
            previous = read_csv(PRIOR / 'predictions/teacher_50.csv')
            diffs = [(int(r['image_id']), int(r['label']), int(r['prediction']), int(pred))
                     for r, pred in zip(previous, arr.argmax(axis=1), strict=True)
                     if int(r['prediction']) != pred]
            check(diffs == [(3723, 63, 58, 63)], 'B50 prediction difference')
    print('21 arrays verified.' if folder else '21 manifest entries verified. No array files read.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrays', type=Path, help='Mounted read-only folder containing the 21 existing arrays')
    args = parser.parse_args()
    verify_tables()
    verify_arrays(args.arrays)
