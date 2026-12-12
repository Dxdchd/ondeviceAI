"""실제 계정이나 Drive 파일을 수정하지 않고 공유 검사를 검증한다."""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json
import os

from experiments import drive_access as access

ME = "owner@example.org"
OTHER = "member@example.org"
MEMBERS = (ME, OTHER)
OWNER = {"type": "user", "role": "owner", "emailAddress": ME}
READER = {"type": "user", "role": "reader", "emailAddress": OTHER.upper()}
OUTPUT = Path("/content/drive/MyDrive/CUB/run")


class DriveAccessTests(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {access.SECRET: f"{ME}, {OTHER}"})
        env.start()
        self.addCleanup(env.stop)
        self.api = Mock()
        self.api.about().get().execute.return_value = {"user": {"emailAddress": ME}}
        self.files = self.api.files()
        self.files.list().execute.side_effect = [
            {"files": [{"id": name, "mimeType": access.FOLDER}]} for name in ("project", "run")
        ]
        self.meta = {"mimeType": access.FOLDER, "capabilities": {
            "canAddChildren": True, "canListChildren": True}}
        self.files.get().execute.return_value = self.meta
        self.permissions = self.api.permissions().list().execute
        self.permissions.return_value = {"permissions": [OWNER, READER]}

    def test_success_reads_all_pages_without_writes(self):
        self.permissions.side_effect = [{"permissions": [OWNER], "nextPageToken": "more"},
                                        {"permissions": [READER]}]
        access.preflight(OUTPUT, service=self.api)
        self.assertEqual(self.api.permissions().list.call_args.kwargs["pageToken"], "more")
        self.assertEqual(self.api.permissions().list.call_args.kwargs["fileId"], "run")
        self.api.permissions().create.assert_not_called()
        self.api.permissions().update.assert_not_called()
        self.files.create.assert_not_called()

    def test_invalid_roster(self):
        for raw in (ME, f"{ME},{ME.upper()}", f"{ME},invalid", f"{ME},"):
            with self.subTest(raw=raw), patch.dict(os.environ, {access.SECRET: raw}):
                with self.assertRaises(ValueError):
                    access.team_emails()

    def test_wrong_signed_in_user(self):
        self.api.about().get().execute.return_value = {"user": {"emailAddress": "outside@example.org"}}
        with self.assertRaisesRegex(ValueError, "명단"):
            access.preflight(OUTPUT, service=self.api)

    def test_private_and_unsupported_grants_fail_without_printing_emails(self):
        for extra in ([], [{"type": "anyone", "role": "reader"}], [dict(READER, type="group")],
                      [dict(READER, view="metadata")], [dict(READER, deleted=True)],
                      [dict(READER, expirationTime="2020-01-01T00:00:00Z")]):
            with self.subTest(extra=extra):
                self.permissions.return_value = {"permissions": [OWNER, *extra]}
                with self.assertRaisesRegex(ValueError, "2번째") as error:
                    access.preflight("run", service=self.api)
                self.assertNotIn(OTHER, str(error.exception))

    def test_no_write_or_trash(self):
        self.meta["capabilities"]["canAddChildren"] = False
        with self.assertRaisesRegex(ValueError, "추가"):
            access.preflight("run", service=self.api)
        self.meta["trashed"] = True
        with self.assertRaisesRegex(ValueError, "휴지통"):
            access.preflight("run", service=self.api)

    def test_missing_or_ambiguous_path(self):
        for matches in ([], [{"id": "1"}, {"id": "2"}], [{"mimeType": access.SHORTCUT}]):
            self.files.list().execute.side_effect = [{"files": matches}]
            with self.assertRaises(ValueError):
                access.preflight(OUTPUT, service=self.api)

    def test_failure_does_not_reveal_api_message(self):
        error = Exception(OTHER)
        error.resp = SimpleNamespace(status=404)
        self.files.get().execute.side_effect = error
        with self.assertRaisesRegex(RuntimeError, "404") as exc:
            access.check_inputs(self.api, {"B70_LAST": "missing"})
        self.assertNotIn(OTHER, str(exc.exception))
        self.assertIn("B70_LAST", str(exc.exception))

    def test_file_download_restrictions(self):
        self.meta.update(mimeType="application/octet-stream", copyRequiresWriterPermission=True)
        with self.assertRaisesRegex(RuntimeError, "다운로드"):
            access.check_inputs(self.api, {"B0": "file"})
        self.meta["capabilities"]["canDownload"] = True
        with self.assertRaisesRegex(ValueError, "2번째"):
            access.check_team(self.api, "file", MEMBERS)
        self.meta["copyRequiresWriterPermission"] = False
        access.check_team(self.api, "file", MEMBERS)

    def test_followup_selects_sources(self):
        path = Path(__file__).parent / "cub_followup/reference/validation.json"
        experiment = SimpleNamespace(output=OUTPUT, ref=json.loads(path.read_text()))
        with patch.object(access, "preflight") as callback:
            access.check_followup(experiment, "prune")
            self.assertEqual(set(callback.call_args.args[1]), {"B0", "B70_LAST"})
            access.check_followup(experiment, "tiny")
            self.assertFalse(callback.call_args.args[1])
            access.check_followup(experiment, "auto")
            self.assertEqual(len(callback.call_args.args[1]), 17)

    def test_drive_links(self):
        for path in ("drive/folders/file_1", "file/d/file_1/view", "open?id=file_1"):
            self.assertEqual(access.drive_id("https://drive.google.com/" + path), "file_1")
        with self.assertRaises(ValueError):
            access.drive_id("https://example.org/drive/folders/file_1")
