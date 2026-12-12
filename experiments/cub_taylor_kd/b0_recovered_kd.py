"""B0-recovered Teacher로 기존 KD와 같은 Native Student 학습과 Test 평가를 수행한다.

kd_runner와 같은 Native `train.fit`, seed별 원래 Student 초기화, Native cfg와 contract 형식을
사용하고 Teacher만 B0-recovered best로 바꾼다. 작업 폴더를 마운트된 Drive에 두므로
Native fit이 epoch마다 쓰는 last.pt와 best.pt가 곧 Drive 체크포인트이며 재실행하면 이어서 학습한다.

이 모듈은 `load_runtime('kd')`로 KD 동결 ZIP을 연결한 커널에서 import한다.
"""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

from .results import STUDENT_FIELDS, upsert_metrics

SEEDS = (42, 43, 44)
CONDITION = 'KD_B0rec'
FROZEN_STUDENT = (60, 16, 64, 4., .5, .0003, .0001)


def native_setup(strict_runtime=True):
    """Native cfg를 읽고 고정 Student recipe를 확인한다. strict이면 기존 KD처럼 runtime을 검증한다."""
    from phaseb.native import ROOT, config, module
    from lightio.identity import read
    cfg = config('cub200')
    from b1kd.runtime import current_training_runtime, validate_runtime_match
    pin = read(ROOT / 'configs/readonly_inputs.json')['datasets']['cub200']
    observed = current_training_runtime()
    mismatch = {k: (pin['baseline_execution_runtime'][k], observed[k])
                for k in observed if observed[k] != pin['baseline_execution_runtime'].get(k)}
    if strict_runtime:
        validate_runtime_match(pin['baseline_execution_runtime'], observed)
    else:
        # followup_common의 데이터와 초기화 함수도 같은 검사를 호출하므로 사용자가 끈 경우에만 함께 건너뛴다.
        import b1kd.runtime
        b1kd.runtime.validate_runtime_match = lambda expected, actual: None
    keys = ('student_epochs', 'batch_size', 'effective_batch_size', 'temperature', 'kd_alpha',
            'student_lr', 'student_weight_decay')
    if tuple(cfg[k] for k in keys) != FROZEN_STUDENT:
        raise ValueError('고정 Native Student recipe가 다르다.')
    return cfg, pin, module, mismatch


def load_teacher(path, expected_sha256, models, native_io):
    """B0-recovered best.pth를 SHA, 원래 폭, tensor digest로 확인하고 복원한다."""
    import torch
    from lightio.github_source import restore_export
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('B0-recovered best.pth SHA-256이 다르다.')
    value = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    spec = value['pruning_spec']
    if spec.get('target_percent') != 0 or any(b['hidden'] != b['original_hidden'] for b in spec['blocks']):
        raise ValueError('채널 제거가 없는 B0-recovered export가 아니다.')
    model_spec = value['config']['source_B0']['model_spec']
    model = restore_export(value, lambda: models.build_from_spec(model_spec), native_io)
    return model.eval(), value


def contract_for(cfg, pin, seed, teacher_ref, initial_ref, code_id):
    """kd_runner의 Student contract와 같은 구조로 Teacher 참조만 B0-recovered로 둔다."""
    return {'schema_version': 1, 'config': cfg, 'split_id': pin['split_id'],
            'job': f'cub200/student_KD_GitB0_B0rec/seed_{seed}', 'seed': seed,
            'source': {'teacher': teacher_ref, 'student_initial': initial_ref}, 'code_id': code_id}


def validation_best(history):
    return min(history, key=lambda h: (-h['val_accuracy_pct'], h['val_loss'], h['epoch']))


def train_seed(*, seed, teacher, teacher_ref, cfg, pin, module, sets, code_id, drive_root,
               strict_runtime=True, stop_after_epoch=None, device='cuda'):
    """한 seed를 60 epoch 학습하고 완료 여부와 선택 epoch를 돌려준다."""
    from lightio.followup_common import native_saved
    from lightio.identity import read
    native_io, train = module('cub200', 'io'), module('cub200', 'train')
    model, initial, initial_ref = native_saved('cub200', 'initial', seed)
    spec = initial['model_spec']
    del initial
    contract = contract_for(cfg, pin, seed, teacher_ref, initial_ref, code_id)
    work = Path(drive_root) / f'seed_{seed}'
    digest = native_io.model_state_identity(teacher.state_dict())
    rows = train.fit(model, sets['train'], sets['val'], work, 60, seed, cfg, contract, spec,
                     teacher=teacher, stop_after_epoch=stop_after_epoch, device=device)
    if native_io.model_state_identity(teacher.state_dict()) != digest:
        raise ValueError('KD Teacher가 바뀌었다.')
    if len(rows) != 60:
        return {'seed': seed, 'state': 'paused', 'completed_epochs': len(rows)}
    if strict_runtime:
        from phaseb.pipeline import verify_training_complete
        best = verify_training_complete(work, 60, contract, spec)
    else:
        # 고정 runtime과 다른 GPU에서는 runtime 비교를 빼고 완료와 Validation 선택만 확인한다.
        best = native_io.checkpoint_read(work / 'best.pt')
        if read(work / 'status.json')['state'] != 'complete' or best['epoch'] != validation_best(rows)['epoch'] - 1:
            raise ValueError('Student 완료 또는 Validation best 선택이 다르다.')
    return {'seed': seed, 'state': 'complete', 'selected_epoch_1based': best['epoch'] + 1,
            'best_path': str(work / 'best.pt'), 'contract': contract}


def evaluate_students(results, *, module, test_set, test_records, hard, output_dir, device='cuda'):
    """Validation으로 고른 best.pt만 Test에서 평가하고 기존 Student CSV 형식으로 저장한다."""
    import torch
    from torch.nn import functional as F
    native_io, train, models, metrics = (module('cub200', n) for n in ('io', 'train', 'models', 'metrics'))
    output_dir = Path(output_dir)
    (output_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    rows = []
    for result in results:
        value = native_io.checkpoint_read(result['best_path'])
        if value['contract'] != result['contract'] or native_io.model_state_identity(value['model_state']) != value['model_digest']:
            raise ValueError('Student best.pt 계약이나 digest가 다르다.')
        model = models.build_from_spec(value['model_spec'])
        model.load_state_dict(value['model_state'], strict=True)
        logits, labels, ids = train.predict(model.to(device).eval(), test_set, 16, 0, device)
        if ids != [r['image_id'] for r in test_records] or labels.tolist() != [r['label'] for r in test_records]:
            raise ValueError('Test image_id 순서나 label이 공유 split와 다르다.')
        stats = metrics.classification_metrics(logits, labels, 200, hard)
        supported = [a for a in stats['per_class_accuracy_pct'] if a is not None]
        mask = torch.tensor([int(y) in hard for y in labels])
        losses = F.cross_entropy(logits.double(), labels, reduction='none').tolist()
        seed = result['seed']
        with (output_dir / 'predictions' / f'student_B0rec_{seed}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['image_id', 'label', 'prediction', 'correct', 'is_hard', 'CE'])
            for iid, y, pred, loss in zip(ids, labels.tolist(), logits.argmax(1).tolist(), losses):
                writer.writerow([iid, y, pred, int(y == pred), int(y in hard), loss])
        rows.append({'condition': CONDITION, 'seed': seed, 'selected_epoch_1based': value['epoch'] + 1,
                     'num_samples': stats['num_samples'], 'accuracy_pct': stats['accuracy_pct'],
                     'macro_accuracy_pct': sum(supported) / len(supported), 'loss': stats['loss'],
                     'hard_samples': stats['hard_samples'], 'hard_accuracy_pct': stats['hard_accuracy_pct'],
                     'hard_macro_accuracy_pct': stats['hard_macro_accuracy_pct'],
                     'hard_ce': float(F.cross_entropy(logits[mask].double(), labels[mask])),
                     'evaluation_batch_size': 16})
        del model
    upsert_metrics(output_dir / 'student_metrics.csv', rows, STUDENT_FIELDS)
    return rows
