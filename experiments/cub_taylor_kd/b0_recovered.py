"""B-0에서 채널 제거 없이 B30/50/70과 같은 80 epoch CE+KL 회복 학습을 수행한다.

동결 Teacher kernel, recipe, 손실, 데이터 stream과 best 선택 규칙을 그대로 사용한다.
recipe의 목표 폭만 원래 폭으로 두므로 동결 surgery가 모든 경계에서 채널을 그대로 두고,
경계마다 AdamW와 GradScaler 재생성, stage-local warmup과 cosine은 원본과 같게 진행된다.
Taylor calibration은 채널을 고르는 용도이므로 호출하지 않는다.

이 모듈은 `load_runtime('teacher')`로 동결 ZIP을 연결한 커널에서 import한다.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import itertools
import json
from pathlib import Path

from lightio import store
from lightio.backend import NAMESPACE, LocalBackend
from lightio.contracts import OPTIONS
from lightio.extension import ExtensionRecipe, metrics_factory
from lightio.github_source import export_checkpoint, export_history, restore_export
from lightio.identity import identity
from lightio.kernel import load_kernel, strict_verifier
from lightio.lease import WriterLease
from lightio.recovery_loss import RecoveryLoss
from lightio.staged_runner import put_json

from .results import TEACHER_FIELDS, upsert_metrics

# (출발 비율, 원본 target, 입력 stream offset, segment epoch) 순서는 extend_runner와 같다.
SEGMENTS = ((0, 30, 0, 40), (30, 50, 40, 20), (50, 70, 60, 20))
LABELS = {30: 'B0rec40', 50: 'B0rec60', 70: 'B0rec'}
FOLDERS = {30: 'epochs_01_40', 50: 'epochs_41_60', 70: 'epochs_61_80'}
RECOVERY_SEED = 20261013
OUTPUT_NAME = 'B0_recovered_CE_KL_from_B0'


@dataclass(frozen=True)
class NoRemovalRecipe(ExtensionRecipe):
    """원본 segment 일정을 유지하고 모든 경계의 목표 폭을 원래 폭으로 둔다."""

    channel_removal_percent: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.channel_removal_percent != 0 or self.importance_method != 'none':
            raise ValueError('B0-recovered는 채널 제거와 중요도 계산을 사용하지 않는다.')

    def width(self, original_hidden, stage):
        super().width(original_hidden, stage)
        return original_hidden


def make_recipe(start, target, offset, budget, source, protocol_id, code_id, *, fixture=False):
    return NoRemovalRecipe(
        'fixture' if fixture else 'cub200', 'IT', target, budget, RECOVERY_SEED,
        identity(source), protocol_id, code_id, fixture=fixture, start_percent=start,
        stream_offset=offset, tail_arm=f'TAYLOR_CEKL_TO{target}', importance_method='none')


class DriveFolderBackend(LocalBackend):
    """마운트된 Google Drive 폴더에 원자적으로 쓰고 다시 읽어 확인한다."""

    fixture = False

    def get(self, name, expected_id=None):
        if expected_id is not None:
            if expected_id != 'drive:' + name:
                raise ValueError('Drive 파일 참조가 다르다: ' + name)
            expected_id = 'fixture:' + name
        return super().get(name, expected_id)

    def put(self, name, data):
        ref = super().put(name, data)
        ref.update(file_id='drive:' + name, fixture=False,
                   remote_verification='mounted_drive_raw_readback')
        return ref


def every_commit_clock():
    """매 호출마다 900초 넘게 증가해 store가 모든 epoch commit을 Drive에 올리게 한다."""
    ticks = itertools.count(0, 901)
    return lambda: next(ticks)


def release_evidence(backend, operational_id, confirmed):
    """끊긴 이전 runtime이 없음을 사용자가 확인한 경우에만 소유권 인계 근거를 만든다."""
    raw = backend.get('OWNER.json')
    if not confirmed or raw is None:
        return None
    prior = json.loads(raw)
    return {'old_runtime_confirmed_absent': True, 'old_owner_identity': identity(prior),
            'operational_id': operational_id}


def _state_factory(build, state):
    def factory():
        model = build()
        model.load_state_dict(state, strict=True)
        return model
    return factory


def _metrics(hard_ids, recipe, objective):
    base = metrics_factory(hard_ids, recipe, objective)

    def metrics(logits, labels, epoch, row):
        result = base(logits, labels, epoch, row)
        result['cumulative_hidden_removal_percent'] = 0
        return result
    return metrics


def completed(backend, recipe, operational_id):
    raw = backend.get('RUN_RESULT.json')
    if raw is None:
        return None
    result = json.loads(raw)
    owner = json.loads(backend.get('OWNER.json'))
    if (result.get('state') != 'complete' or owner.get('state') != 'complete'
            or result['experiment_id'] != recipe.contract_id or result['operational_id'] != operational_id):
        raise ValueError('완료된 segment의 계약이 현재 설정과 다르다.')
    for ref in [*result['GitHub_export_refs'], result['last_model'],
                result['checkpoint_receipt']['selected_teacher']]:
        backend.verify_ref(ref)
    return result


def prepare_baseline(service, sets, cfg, cache, expected_sha, pin, data, *, allow_known_1001):
    """동결 ZIP의 B0 로더와 평가기를 쓰고 두 허용 조건을 명시적으로 판정한다."""
    import torch
    from phaseb.native import module
    from lightio.eval_policy import EVALUATION_BATCH_SIZE, evaluation_native
    from lightio.github_source import load_b0
    from followup_iterative_v2.surgery import dense_layout
    from .recovered_checks import validation_decision

    models, native_io, engine, metrics = (module('cub200', n) for n in ('models', 'io', 'data', 'metrics'))
    val = sets['val']
    root = engine.resolve_dataset_root('cub200', val.root)
    classes = [line.split(maxsplit=1)[1] for line in (root / 'classes.txt').read_text().splitlines()
               if line.strip()]
    dense, evidence = load_b0(service, cache, models, native_io, classes, expected_sha)
    state = {k: v.detach().cpu().clone() for k, v in dense.state_dict().items()}

    def factory():
        model = models.build_from_spec(evidence['model_spec'])
        model.load_state_dict(state, strict=True)
        return model

    dense = dense.to('cuda').eval()
    evaluator = evaluation_native(module('cub200', 'train'))
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        logits, labels, ids = evaluator.predict(dense, val, 8, cfg['num_workers'], 'cuda')
    pairs = list(zip(ids, labels.tolist(), strict=True))
    if (pairs != [(r['image_id'], r['label']) for r in val.records]
            or data['split_id'] != pin['split_id'] or not data['exact_native_manifest_parity']
            or logits.shape != (1200, 200) or not torch.isfinite(logits).all()):
        raise ValueError('B0 Validation의 ID, 라벨, split 또는 로짓이 다르다.')
    stats = metrics.classification_metrics(logits, labels, 200)
    hard = metrics.select_hard_classes(logits, labels, classes, 40, teacher_checkpoint=evidence['sha256'])
    validation_decision(
        correct=int((logits.argmax(1) == labels).sum()), loss=stats['loss'], pairs=pairs,
        hard=hard, source=evidence, split_id=data['split_id'], batch=EVALUATION_BATCH_SIZE,
        fp32_eval=(not dense.training and logits.dtype == torch.float32
                   and all(p.dtype == torch.float32 for p in dense.parameters())),
        allow_known_1001=allow_known_1001, audit_path=cache / 'B0_VALIDATION.json')
    legacy = json.loads(Path(pin['hard_set']['path']).read_bytes())
    if identity(legacy) != pin['hard_set']['identity']:
        raise ValueError('기존 보조 Hard 집합의 식별자가 다르다.')
    hard.update(schema='github_B0_Hard40.v1', baseline_sha256=evidence['sha256'],
                old_dense_Hard_comparison='Different primary Hard set: do not directly compare old Hard numbers',
                legacy_auxiliary_class_ids=legacy['class_ids'], legacy_Hard_identity=pin['hard_set']['identity'])
    evidence.update(validation=stats, validation_ID_identity=identity(ids), hard_identity=identity(hard),
                    evaluation_batch_size=EVALUATION_BATCH_SIZE, training_batch_size=cfg['batch_size'],
                    effective_training_batch=cfg['effective_batch_size'],
                    validation_logits_identity=native_io.model_state_identity({'logits': logits}),
                    source_recipe_is_not_recovery_recipe=True)
    payload = dict(model_state=state, model_digest=native_io.model_state_identity(state), layout=dense_layout(dense))
    source = dict(position='GitHub_B0_dense', file_id=evidence['file_id'],
                  reference={k: evidence[k] for k in ('sha256', 'bytes', 'provider_metadata')},
                  source_model_digest=payload['model_digest'], historical_exact_resume=False)
    return payload, source, factory, evidence, hard


def prepare_colab(package, *, inputs, data_root=None, expected_b0_sha, strict_runtime=True,
                  work_root='/content/cub_b0_recovered', allow_known_1001=False):
    """동결된 모델과 데이터 검사를 거친 뒤 B0의 Validation 결과를 확인한다."""
    import google.auth
    from googleapiclient.discovery import build as drive_api
    from lightio.contracts import verify_delivery
    from lightio.eval_policy import EVALUATION_BATCH_SIZE, evaluation_native
    from .recovered_checks import SPLIT_ID
    from lightio.identity import read, sha
    from lightio.readiness import ensure_data
    from lightio.runtime_bootstrap import cub_runtime_bindings
    from phaseb.native import ROOT, module

    package = Path(package)
    code = verify_delivery(package)
    cfg, current_runtime, validate_runtime = cub_runtime_bindings()
    cfg = {**cfg, 'evaluation_batch_size': EVALUATION_BATCH_SIZE}
    pin = read(ROOT / 'configs/readonly_inputs.json')['datasets']['cub200']
    observed = current_runtime()
    mismatch = {k: (pin['baseline_execution_runtime'][k], observed[k])
                for k in observed if observed[k] != pin['baseline_execution_runtime'].get(k)}
    if strict_runtime is not True or pin['split_id'] != SPLIT_ID:
        raise ValueError('B0 회복은 고정 L4 환경과 CUB split을 요구한다.')
    validate_runtime(pin['baseline_execution_runtime'], observed)
    native_io = module('cub200', 'io')
    native_train = evaluation_native(module('cub200', 'train'))
    credentials, _ = google.auth.default()
    service = drive_api('drive', 'v3', credentials=credentials, cache_discovery=False)
    sets, data = ensure_data(inputs, Path(work_root) / 'data', data_root)
    payload, source, factory, b0, hard = prepare_baseline(
        service, sets, cfg, Path(work_root) / 'source', expected_b0_sha, pin, data,
        allow_known_1001=allow_known_1001)
    models = module('cub200', 'models')
    return {'cfg': cfg, 'sets': sets, 'data': data, 'native_io': native_io, 'native_train': native_train,
            'b0_payload': payload, 'b0_source': source, 'b0_evidence': b0, 'hard': hard,
            'b0_factory': factory, 'build': lambda: models.build_from_spec(b0['model_spec']),
            'protocol_id': sha(package / 'assets/GITHUB_B0_CONDITIONS.json'), 'code_id': code['code_id'],
            'runtime_mismatch': mismatch, 'runtime': observed, 'pin': pin, 'root': ROOT, 'service': service}


def run_sequence(*, build, b0_payload, b0_source, b0_evidence, teacher, hard, cfg, sets,
                 native_io, native_train, protocol_id, code_id, local_root, drive_root,
                 device='cuda', resume=False, confirm_previous_runtime_gone=False,
                 stop_after_epoch=None, runtime_id=None, fixture=False):
    """세 segment를 순서대로 학습하고 다음 segment는 이전 segment의 LAST에서 시작한다.

    build는 원래 dense 구조를 만들고, teacher는 같은 B-0를 FP32 eval로 둔 KL Teacher다.
    stop_after_epoch는 segment 안의 epoch 번호이며 계획된 일시정지에만 사용한다.
    """
    import torch

    local_root, drive_root = Path(local_root), Path(drive_root)
    root = DriveFolderBackend(drive_root, 'sequence')
    put_json(root, 'B0_SOURCE.json', b0_evidence)
    put_json(root, 'HARD_SET.json', hard)
    teacher_digest = native_io.model_state_identity(teacher.state_dict())
    source, state, results = b0_source, b0_payload['model_state'], {}
    for start, target, offset, budget in SEGMENTS:
        recipe = make_recipe(start, target, offset, budget, source, protocol_id, code_id, fixture=fixture)
        body = {'namespace': NAMESPACE, 'role': 'Git_B0_recovered_CEKL_no_channel_removal',
                'target_schedule_segment': target, 'source': source, 'recipe': asdict(recipe),
                'code_id': code_id, 'checkpoint_options': OPTIONS,
                'remote_snapshot_trigger': 'every_epoch_commit_on_mounted_drive'}
        op = {**body, 'operational_id': identity(body)}
        folder = FOLDERS[target]
        backend = DriveFolderBackend(drive_root / folder, op['operational_id'])
        local = local_root / folder
        done = completed(backend, recipe, op['operational_id'])
        if done is not None and not resume:
            raise ValueError('이미 완료한 segment가 있다. 이어서 실행하려면 RESUME=True를 사용한다.')
        if done is None:
            factory = _state_factory(build, state)
            prior = release_evidence(backend, op['operational_id'], confirm_previous_runtime_gone)
            with WriterLease(local, backend, op['operational_id'], runtime_id=runtime_id,
                             resume=resume and backend.get('OWNER.json') is not None,
                             prior_release=prior) as lease:
                put_json(backend, 'OPERATIONAL_CONTRACT.json', op)
                objective = RecoveryLoss(teacher)
                store.register(local, backend=backend, operational_contract=op,
                               clock=every_commit_clock(),
                               verifier=strict_verifier(recipe, native_io, factory),
                               planned_stop_epoch=stop_after_epoch)
                try:
                    kernel = load_kernel(metrics=_metrics(hard['class_ids'], recipe, objective),
                                         recovery_loss=objective)
                    result = kernel.fit_teacher(factory, sets['train'], sets['val'], local, recipe, cfg,
                                                native_io, native_train, lease=lease,
                                                device=device, stop_after_epoch=stop_after_epoch)
                    current = store.get_store(local)
                    last, _ = current.load()
                    if result['completed_epochs'] != budget:
                        current.finalize(state='paused')
                        lease.finish('paused', result['completed_epochs'])
                        return {'state': 'paused', 'paused_segment': folder,
                                'completed_segment_epochs': result['completed_epochs'], 'targets': results}
                    if (native_io.model_state_identity(teacher.state_dict()) != teacher_digest
                            or any(p.grad is not None for p in teacher.parameters())):
                        raise ValueError('고정 KL Teacher가 바뀌었다.')
                    receipt = current.finalize(state='complete')
                    last_model = {'schema': 'iterative.segment_last.v1', 'position': 'last',
                                  'contract_id': recipe.contract_id, 'recipe': asdict(recipe),
                                  'epoch': budget - 1, 'stage': 3, 'model_state': last['model_state'],
                                  'model_digest': last['model_digest'], 'layout': last['layout']}
                    last_ref = backend.put('last_teacher.pt', store.encode_model(last_model))
                    rows, best = result['history'], result['best']
                    selected_raw = backend.get('selected_teacher.pt',
                                               expected_id=receipt['selected_teacher']['file_id'])
                    selected = strict_verifier(recipe, native_io, factory)(selected_raw)
                    exported = export_checkpoint(selected, b0_evidence, rows[best['epoch']], recipe)
                    exported['pruning_spec'].update(method='none_channel_removal_disabled', target_percent=0)
                    restored = restore_export(exported, build, native_io)
                    if native_io.model_state_identity(restored.state_dict()) != selected['model_digest']:
                        raise ValueError('export 복원 결과가 선택 모델과 다르다.')
                    export_refs = [backend.put('best.pth', store.encode_model(exported)),
                                   put_json(backend, 'pruning_spec.json', exported['pruning_spec']),
                                   put_json(backend, 'config.json', exported['config']),
                                   put_json(backend, 'github_history.json', export_history(rows, offset))]
                    done = {'state': 'complete', 'label': LABELS[target], 'schedule_segment': target,
                            'experiment_id': recipe.contract_id, 'operational_id': op['operational_id'],
                            'folder': folder, 'source': source, 'source_position_for_next_segment': 'last',
                            'new_Teacher_epochs': budget, 'selected_validation': rows[best['epoch']],
                            'last_validation': rows[-1], 'checkpoint_receipt': receipt,
                            'last_model': last_ref, 'recipe': asdict(recipe), 'GitHub_export_refs': export_refs,
                            'applied_steps': sum(r['applied_optimizer_steps'] for r in rows),
                            'AMP_skips': sum(r['skipped_optimizer_steps'] for r in rows),
                            'channel_removal_percent': 0, 'Teacher_forward_only': True}
                    put_json(backend, 'RUN_RESULT.json', done)
                    lease.finish('complete', budget)
                finally:
                    store.release(local)
        results[str(target)] = done
        raw = backend.get('last_teacher.pt', expected_id=done['last_model']['file_id'])
        if hashlib.sha256(raw).hexdigest() != done['last_model']['sha256']:
            raise ValueError('다음 segment의 출발 LAST가 바뀌었다.')
        state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['model_state']
        source = {'position': f'last{target}', 'reference': done['last_model'],
                  'source_contract_id': recipe.contract_id, 'source_operation_id': op['operational_id'],
                  'source_code_id': code_id, 'historical_exact_resume': False}
        put_json(root, 'SEQUENCE_PROGRESS.json', {'completed_segments': list(results)})
    report = {'state': 'complete', 'targets': results, 'B0': b0_evidence, 'hard_set': hard,
              'hard_set_id': identity(hard), 'new_Teacher_epochs': sum(r['new_Teacher_epochs'] for r in results.values()),
              'channel_removal_percent': 0}
    put_json(root, 'COMPLETE.json', report)
    return report


def load_selected(drive_root, result, build, native_io):
    """segment의 best.pth를 SHA와 tensor digest로 확인하고 복원한다."""
    import torch
    ref = next(r for r in result['GitHub_export_refs'] if r['file'] == 'best.pth')
    raw = (Path(drive_root) / result['folder'] / 'best.pth').read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref['sha256']:
        raise ValueError('best.pth SHA-256이 완료 기록과 다르다.')
    value = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    return restore_export(value, build, native_io), value


def evaluate_test(report, *, drive_root, build, native_io, native_train, metrics_lib, test_set,
                  test_records, device, output_dir):
    """선택이 끝난 세 best를 Test에서 한 번씩 평가하고 기존 CSV 형식으로 저장한다."""
    import torch
    from torch.nn import functional as F

    output_dir = Path(output_dir)
    (output_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    hard = report['hard_set']['class_ids']
    rows = []
    for target in ('30', '50', '70'):
        result = report['targets'][target]
        model, _ = load_selected(drive_root, result, build, native_io)
        model = model.to(device).eval()
        logits, labels, ids = native_train.predict(model, test_set, 8, 0, device)
        if ids != [r['image_id'] for r in test_records] or labels.tolist() != [r['label'] for r in test_records]:
            raise ValueError('Test image_id 순서나 label이 공유 split와 다르다.')
        stats = metrics_lib.classification_metrics(logits, labels, 200, hard)
        supported = [x for x in stats['per_class_accuracy_pct'] if x is not None]
        mask = torch.tensor([int(y) in hard for y in labels])
        losses = F.cross_entropy(logits.double(), labels, reduction='none').tolist()
        label = result['label']
        with (output_dir / 'predictions' / f'teacher_{label}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['image_id', 'label', 'prediction', 'correct', 'is_hard', 'ce_loss'])
            for iid, y, pred, loss in zip(ids, labels.tolist(), logits.argmax(1).tolist(), losses):
                writer.writerow([iid, y, pred, int(y == pred), int(y in hard), loss])
        rows.append({'condition': label, 'parameters': sum(p.numel() for p in model.parameters()),
                     'validation_accuracy_pct': result['selected_validation']['val_accuracy_pct'],
                     'num_samples': stats['num_samples'], 'accuracy_pct': stats['accuracy_pct'],
                     'macro_accuracy_pct': sum(supported) / len(supported), 'loss': stats['loss'],
                     'hard_samples': stats['hard_samples'], 'hard_accuracy_pct': stats['hard_accuracy_pct'],
                     'hard_macro_accuracy_pct': stats['hard_macro_accuracy_pct'],
                     'hard_ce': float(F.cross_entropy(logits[mask].double(), labels[mask])),
                     'evaluation_batch_size': 8})
        del model
    upsert_metrics(output_dir / 'teacher_metrics.csv', rows, TEACHER_FIELDS)
    return rows
