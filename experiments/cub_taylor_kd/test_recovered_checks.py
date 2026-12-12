"""저장된 기준과 작은 가짜 전송만으로 회복 실험의 거부 조건을 확인한다."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from experiments.cub_taylor_kd import recovered_checks as checks
from tools.download_cub_checkpoints import download


class RecoveryChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.audit_path = self.root / 'audit.json'
        with zipfile.ZipFile(next((Path(__file__).parent / 'runtime').glob('GIT_B0_*.zip'))) as z:
            rows = json.loads(z.read('vendor_base/reference_data/cub200/splits.json'))['val']
        self.inputs = dict(correct=1001, loss=checks.KNOWN_CE, split_id=checks.SPLIT_ID,
                           source=dict(file_id=checks.B0_ID, sha256=checks.B0_SHA,
                                       bytes=351205675, model_digest=checks.B0_DIGEST),
                           pairs=[(r['image_id'], r['label']) for r in rows],
                           hard=checks.fixed_hard(), batch=8, fp32_eval=True,
                           allow_known_1001=True, audit_path=self.audit_path)

    def decide(self, **changes):
        with contextlib.redirect_stdout(io.StringIO()):
            return checks.validation_decision(**{**self.inputs, **changes})

    def test_explicit_exception(self):
        with self.assertRaises(ValueError):
            self.decide(allow_known_1001=False)
        self.assertFalse(json.loads(self.audit_path.read_bytes())['accepted'])
        self.assertTrue(self.decide()['exception_used'])
        self.assertFalse(self.decide(correct=1000, allow_known_1001=False)['exception_used'])

    def test_other_drift_rejected(self):
        hard = self.inputs['hard']
        pairs = self.inputs['pairs'].copy()
        pairs[0] = (pairs[0][0], pairs[0][1] + 1)
        for changes in [dict(correct=999), dict(correct=1002), dict(loss=checks.KNOWN_CE + 2e-7),
                        dict(correct=1000, loss=.734), dict(batch=16), dict(fp32_eval=False),
                        dict(pairs=pairs), dict(split_id='bad'), dict(loss=float('nan')),
                        dict(source={**self.inputs['source'], 'sha256': '0' * 64}),
                        dict(hard={**hard, 'class_ids': hard['class_ids'][::-1]}),
                        dict(hard={**hard, 'selection_order': hard['selection_order'][::-1]})]:
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                self.decide(**changes)

    def test_prevent_reusing_output(self):
        path = self.root / 'epochs_01_40'
        path.mkdir()
        (path / 'OWNER.json').touch()
        with self.assertRaises(FileExistsError):
            checks.check_output(self.root, kind='teacher', resume=False)
        checks.check_output(self.root, kind='teacher', resume=True)
        (self.root / 'COMPLETE.json').touch()
        with self.assertRaises(ValueError):
            checks.check_output(self.root, kind='teacher', resume=True)

    def test_kd_resume_requires_checkpoint_and_no_published_results(self):
        with self.assertRaises(ValueError):
            checks.check_output(self.root, kind='kd', resume=True)
        work = self.root / 'seed_42'
        work.mkdir()
        (work / 'last.pt').touch()
        checks.check_output(self.root, kind='kd', resume=True)
        (self.root / 'results').mkdir()
        (self.root / 'results/student_metrics.csv').touch()
        with self.assertRaises(ValueError):
            checks.check_output(self.root, kind='kd', resume=True)

    def transfer(self, *, after=None, fields=None, data=b'abc', allow=True):
        record = dict(key='test', file_id='expected', destination='check/best.pth',
                      bytes=3, sha256=hashlib.sha256(b'abc').hexdigest(),
                      provider_version_at_completion='1')
        before = dict(id='expected', size='3', version='3', trashed=False,
                      sha256Checksum=record['sha256'])
        before.update(fields or {})
        service = Mock()
        service.files().get().execute.side_effect = [before, {**before, **(after or {})}]
        class Transfer:
            def __init__(self, stream, *args, **kwargs):
                self.stream = stream

            def next_chunk(self):
                self.stream.write(data)
                return None, True
        http = SimpleNamespace(MediaIoBaseDownload=Transfer)
        with patch.dict(sys.modules, {'googleapiclient.http': http}), contextlib.redirect_stdout(io.StringIO()):
            download(service, record, self.root, allow_version_change=allow)

    def test_version_only(self):
        self.transfer()
        self.assertEqual((self.root / 'check/best.pth').read_bytes(), b'abc')
        self.transfer()
        with self.assertRaises(ValueError):
            self.transfer(fields={'id': 'other'})
        with self.assertRaises(FileExistsError):
            self.transfer(after={'version': '4'})
        (self.root / 'check/best.pth').write_bytes(b'bad')
        with self.assertRaises(FileExistsError):
            self.transfer()

    def test_reject_transfer_mismatch(self):
        for changes in [dict(allow=False), dict(after={'version': '4'}), dict(data=b'abd'),
                        dict(fields={'sha256Checksum': None}), dict(fields={'size': '4'}),
                        dict(fields={'id': 'other'}), dict(fields={'trashed': True}),
                        dict(fields={'sha256Checksum': '0' * 64})]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.transfer(**changes)
            self.assertFalse((self.root / 'check/best.pth').exists())
