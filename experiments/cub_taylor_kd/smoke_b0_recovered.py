"""B0-recovered wrapper를 CPU fixture로 검사한다.

동결 Teacher ZIP을 임시 폴더에 풀고 그 안의 작은 ConvNeXt 형태 fixture 모델과 7장 가짜
텐서 데이터로 40+20+20 epoch 전체를 돌린다. 경계별 optimizer 재생성, 원본 Taylor recipe와
같은 학습률과 seed, 채널 폭 유지, 중간 정지 후 새 runtime 재개, export 복원을 확인한다.

`kd` 인수를 주면 KD 동결 ZIP에서 B0-recovered export 복원과 KD 학습의 중단 후 재개를 확인한다.
두 ZIP은 한 프로세스에 섞을 수 없으므로 따로 실행한다.

실행: python -m experiments.cub_taylor_kd.smoke_b0_recovered [kd]  (저장소 루트, CPU torch 필요)
"""
import contextlib
import copy
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    from experiments.cub_taylor_kd.bootstrap import load_runtime
    work = Path(tempfile.mkdtemp(prefix='b0rec_smoke_'))
    try:
        package = load_runtime('teacher', repo_root=REPO_ROOT, drive_project_root=REPO_ROOT, extract_parent=work)
        sys.path.insert(0, str(package / 'tests'))
        import torch
        from fixture_models import CFG, CalData, Model
        from phaseb.native import module
        from followup_iterative_v2.surgery import dense_layout
        from lightio.eval_policy import evaluation_native
        from lightio.extension import ExtensionRecipe
        from lightio.identity import identity
        from experiments.cub_taylor_kd import b0_recovered as b0r
        from experiments.cub_taylor_kd.results import upsert_metrics

        torch.set_num_threads(1)
        native_io = module('cub200', 'io')
        native_train = evaluation_native(module('cub200', 'train'))

        def build():
            torch.manual_seed(42)
            return Model()

        b0 = build()
        payload = {'model_state': copy.deepcopy(b0.state_dict()), 'layout': dense_layout(b0),
                   'model_digest': native_io.model_state_identity(b0.state_dict())}
        source = {'position': 'GitHub_B0_dense', 'source_model_digest': payload['model_digest']}
        evidence = {'class_names': ['a', 'b', 'c'], 'restoration_DINO_commit': 'fixture',
                    'historical_DINO_commit': None}
        hard = {'class_ids': [0, 1]}
        cfg = {**CFG, 'evaluation_batch_size': 8}
        teacher = build().eval()
        protocol_id, code_id = 'b' * 64, 'c' * 64

        def run(name, *, resume=False, stop=None, runtime_id='runtime-A', confirm=False):
            with contextlib.redirect_stdout(io.StringIO()):
                return b0r.run_sequence(
                    build=build, b0_payload=payload, b0_source=source, b0_evidence=evidence,
                    teacher=teacher, hard=hard, cfg=cfg, sets={'train': CalData(), 'val': CalData()},
                    native_io=native_io, native_train=native_train, protocol_id=protocol_id,
                    code_id=code_id, local_root=work / name / 'local', drive_root=work / name / 'drive',
                    device='cpu', resume=resume, confirm_previous_runtime_gone=confirm,
                    stop_after_epoch=stop, runtime_id=runtime_id, fixture=True)

        full = run('full')
        assert full['state'] == 'complete' and full['new_Teacher_epochs'] == 80

        for start, target, offset, budget in b0r.SEGMENTS:
            result = full['targets'][str(target)]
            seg = work / 'full' / 'drive' / b0r.FOLDERS[target]
            history = json.loads((seg / 'history.json').read_text())
            assert len(history) == budget
            recipe = b0r.NoRemovalRecipe(**result['recipe'])
            taylor = ExtensionRecipe(**{k: v for k, v in result['recipe'].items()
                                        if k != 'channel_removal_percent'})
            for e, row in enumerate(history):
                # 원본 Taylor recipe와 같은 stage, 학습률, epoch seed, 입력 stream이어야 한다.
                assert row['stage'] == taylor.stage(e)
                assert row['learning_factor'] == taylor.learning_factor(e, cfg['warmup_epochs'])
                assert row['epoch_seed'] == taylor.epoch_seed(e)
                assert row['input_stream_epoch'] == offset + e
                assert row['cumulative_hidden_removal_percent'] == 0
                assert row['parameters'] == sum(p.numel() for p in b0.parameters())
            starts = [e for e in range(budget) if recipe.stage_start(e)]
            assert starts == list(range(0, budget, budget // 4))
            assert all(history[e]['learning_factor'] == 0.5 for e in starts)
            assert result['selected_validation']['epoch'] >= budget * 3 // 4
            local_pointer = json.loads((seg / 'REMOTE_COMMITTED.json').read_text())
            last = torch.load(io.BytesIO((seg / local_pointer['active']['file']).read_bytes()), weights_only=True)
            events = last['boundary_events']
            assert [e['global_epoch'] for e in events] == starts
            assert all(e['reset_optimizer'] and e['reset_scaler'] and e['optimizer_state_entries_after_reset'] == 0
                       for e in events)
            assert all(row['hidden'] == row['original_hidden'] for row in last['layout'])
            assert len(local_pointer['anchors']) == 7
            # 경계 4번과 epoch마다 한 번씩 Drive 원격 snapshot이 갱신되어야 한다.
            assert local_pointer['sequence'] == budget + 4 - 1
            model, exported = b0r.load_selected(work / 'full' / 'drive', result, build, native_io)
            assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in b0.parameters())
            assert exported['pruning_spec']['target_percent'] == 0
            assert exported['config']['pruning_recovery_recipe']['channel_removal_percent'] == 0
        assert full['targets']['50']['source']['position'] == 'last30'
        assert full['targets']['70']['source']['position'] == 'last50'
        assert native_io.model_state_identity(teacher.state_dict()) == payload['model_digest']

        # 첫 segment 11 epoch에서 멈추고, local 폴더가 사라진 새 runtime에서 Drive만으로 이어간다.
        paused = run('resume', stop=11)
        assert paused['state'] == 'paused' and paused['completed_segment_epochs'] == 11
        shutil.rmtree(work / 'resume' / 'local')
        # 런타임이 끊기면 Drive의 소유 기록은 active로 남으므로 같은 상태를 만든다.
        owner_path = work / 'resume' / 'drive' / b0r.FOLDERS[30] / 'OWNER.json'
        owner = json.loads(owner_path.read_text())
        owner_path.write_text(json.dumps({**owner, 'state': 'active'}, sort_keys=True))
        try:
            run('resume', resume=True, runtime_id='runtime-B')
            raise AssertionError('확인 없이 다른 runtime이 소유권을 가져갔다.')
        except ValueError:
            pass
        resumed = run('resume', resume=True, runtime_id='runtime-B', confirm=True)
        assert resumed['state'] == 'complete'
        for target in ('30', '50', '70'):
            assert (resumed['targets'][target]['last_model']['sha256'] ==
                    full['targets'][target]['last_model']['sha256']), target
        try:
            run('resume')
            raise AssertionError('RESUME=False인데 완료 segment를 덮어썼다.')
        except ValueError:
            pass

        out = work / 'metrics.csv'
        out.write_text('condition,parameters\nB30,1\n')
        upsert_metrics(out, [{'condition': 'B0rec', 'parameters': 2}], ['condition', 'parameters'])
        upsert_metrics(out, [{'condition': 'B0rec', 'parameters': 3}], ['condition', 'parameters'])
        assert out.read_text().splitlines() == ['condition,parameters', 'B30,1', 'B0rec,3']
        assert identity(hard) == identity({'class_ids': [0, 1]})
        print('B0_RECOVERED_SMOKE_PASS', 'segments=40+20+20', 'pause_resume=ok', 'export=ok')
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main_kd():
    from experiments.cub_taylor_kd.bootstrap import load_runtime
    work = Path(tempfile.mkdtemp(prefix='b0rec_kd_smoke_'))
    try:
        load_runtime('kd', repo_root=REPO_ROOT, drive_project_root=REPO_ROOT, extract_parent=work)
        import hashlib
        import torch
        from torch.utils.data import TensorDataset
        from followup_iterative_v2.surgery import dense_layout
        from phaseb.native import config, module
        from experiments.cub_taylor_kd import b0_recovered_kd as kd

        torch.set_num_threads(1)
        models, native_io, train = (module('cub200', n) for n in ('models', 'io', 'train'))
        torch.manual_seed(0)
        source = models.build_test_teacher(3)
        exported = {'model_state_dict': source.state_dict(),
                    'model_digest': native_io.model_state_identity(source.state_dict()),
                    'pruning_spec': {'target_percent': 0, 'blocks': dense_layout(source)},
                    'config': {'source_B0': {'model_spec': models.model_spec(source)}}}
        path = work / 'best.pth'
        torch.save(exported, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        teacher, _ = kd.load_teacher(path, sha, models, native_io)
        assert native_io.model_state_identity(teacher.state_dict()) == exported['model_digest']
        assert sum(p.numel() for p in teacher.parameters()) == sum(p.numel() for p in source.parameters())
        exported['pruning_spec']['blocks'][0] = {**exported['pruning_spec']['blocks'][0], 'hidden': 1}
        torch.save(exported, path)
        try:
            kd.load_teacher(path, hashlib.sha256(path.read_bytes()).hexdigest(), models, native_io)
            raise AssertionError('채널이 줄어든 export를 B0-recovered로 받았다.')
        except ValueError:
            pass

        images = torch.randn(6, 3, 32, 32, generator=torch.Generator().manual_seed(1))
        data = TensorDataset(images, torch.tensor([0, 1, 2, 0, 1, 2]), torch.arange(6))
        cfg = {**config('cub200'), 'num_classes': 3, 'batch_size': 2, 'effective_batch_size': 4,
               'num_workers': 0, 'amp': False, 'warmup_epochs': 1}
        contract = kd.contract_for(cfg, {'split_id': 'fixture'}, 42, {'sha256': sha}, {'seed': 42}, 'c' * 64)

        def student():
            torch.manual_seed(42)
            return models.build_test_teacher(3)
        with contextlib.redirect_stdout(io.StringIO()):
            clean = train.fit(student(), data, data, work / 'clean', 3, 42, cfg, contract, {'kind': 'fixture'},
                              teacher=teacher, device='cpu')
            train.fit(student(), data, data, work / 'resumed', 3, 42, cfg, contract, {'kind': 'fixture'},
                      teacher=teacher, stop_after_epoch=1, device='cpu')
            resumed = train.fit(student(), data, data, work / 'resumed', 3, 42, cfg, contract, {'kind': 'fixture'},
                                teacher=teacher, device='cpu')
        last = [native_io.checkpoint_read(work / n / 'last.pt') for n in ('clean', 'resumed')]
        assert last[0]['model_digest'] == last[1]['model_digest'] and len(clean) == len(resumed) == 3
        assert [r['val_loss'] for r in clean] == [r['val_loss'] for r in resumed]
        assert native_io.checkpoint_read(work / 'clean' / 'best.pt')['epoch'] == kd.validation_best(clean)['epoch'] - 1
        print('B0_RECOVERED_KD_SMOKE_PASS', 'teacher_restore=ok', 'kd_pause_resume=ok')
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main_kd() if sys.argv[1:] == ['kd'] else main()
