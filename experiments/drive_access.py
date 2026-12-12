"""Drive 권한을 읽기 전용으로 검사한다. 명단과 인증 정보는 파일에 기록하지 않는다."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit

SECRET = "ONDEVICE_TEAM_EMAILS"
FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"
WRITERS = {"owner", "organizer", "fileOrganizer", "writer"}
READERS = WRITERS | {"commenter", "reader"}


def team_emails():
    raw = os.environ.get(SECRET)
    if not raw:
        try:
            from google.colab import userdata
            raw = userdata.get(SECRET)
        except Exception:
            raise ValueError(f"Colab 보안 비밀 또는 환경 변수 {SECRET}에 팀원 전원 이메일을 등록하세요.") from None
    members = tuple(x.strip().casefold() for x in raw.split(","))
    if (len(members) < 2 or len(set(members)) != len(members)
            or any(not re.fullmatch(r"[^@\s,]+@[^@\s,]+\.[^@\s,]+", email) for email in members)):
        raise ValueError(f"{SECRET}에 본인을 포함한 팀원 전원의 이메일을 중복 없이 쉼표로 구분하세요.")
    return members


def drive_service():
    import google.auth
    from googleapiclient.discovery import build
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.metadata.readonly"])
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


def _read(request):
    try:
        return request.execute(num_retries=2)
    except Exception as exc:
        status = getattr(getattr(exc, "resp", None), "status", None)
        hint = ("파일 ID, 삭제 여부와 계정의 접근 권한을 확인하세요." if status == 404
                else "인증 계정과 Drive 조회 권한을 확인하세요.")
        raise RuntimeError(f"Drive 조회 실패 ({status or type(exc).__name__}). {hint}") from None


def _pages(method, key, **params):
    while True:
        page = _read(method(**params))
        yield from page.get(key, [])
        if not page.get("nextPageToken"):
            break
        params["pageToken"] = page["nextPageToken"]


def _quoted(name):
    return name.replace("\\", "\\\\").replace("'", "\\'")


def _child(service, parent, name):
    matches = list(_pages(service.files().list, "files",
        q=f"'{parent}' in parents and trashed = false and name = '{_quoted(name)}'",
        fields="nextPageToken,files(id,mimeType)"))
    if not matches:
        return None
    if len(matches) != 1 or matches[0]["mimeType"] != FOLDER:
        raise ValueError(f"'{name}'의 동명 폴더 또는 바로가기를 확인하세요.")
    return matches[0]["id"]


def folder_id(service, path):
    """Colab 내 드라이브의 실제 결과 경로를 확인한다. 동명 폴더는 임의 선택하지 않는다."""
    relative = Path(path).relative_to("/content/drive/MyDrive")
    if not relative.parts or ".." in relative.parts:
        raise ValueError("실험 결과 폴더 경로를 확인하세요.")
    parent = "root"
    for part in relative.parts:
        parent = _child(service, parent, part)
        if not parent:
            raise ValueError(f"'{part}' 폴더가 보이지 않습니다. Drive 계정과 결과 경로를 확인하세요.")
    return parent


def _metadata(service, file_id):
    data = _read(service.files().get(fileId=file_id, supportsAllDrives=True,
        fields="mimeType,trashed,copyRequiresWriterPermission,capabilities(canAddChildren,canListChildren,canDownload)"))
    if data.get("trashed") or data["mimeType"] == SHORTCUT:
        raise ValueError("휴지통 또는 바로가기 대신 원본을 확인하세요.")
    return data


def check_inputs(service, inputs):
    """이미 발표된 입력은 실행 계정으로 읽을 수 있는지 확인한다."""
    failures = []
    for label, file_id in inputs.items():
        try:
            item = _metadata(service, file_id)
            if item["mimeType"] == FOLDER or not item.get("capabilities", {}).get("canDownload"):
                raise ValueError("파일 다운로드 권한이 없습니다.")
        except (ValueError, RuntimeError) as exc:
            failures.append(f"{label} — {exc}")
    if failures:
        raise RuntimeError("필수 입력 확인 실패\n" + "\n".join(failures))


def check_team(service, file_id, members, *, output=False):
    item = _metadata(service, file_id)
    caps = item.get("capabilities", {})
    folder = item["mimeType"] == FOLDER
    if output and (not folder or not caps.get("canAddChildren")):
        raise ValueError("현재 계정으로 결과 폴더에 파일을 추가할 수 없습니다.")
    if not caps.get("canListChildren" if folder else "canDownload"):
        raise ValueError("현재 계정으로 폴더를 열거나 파일을 다운로드할 수 없습니다.")

    allowed = WRITERS if item.get("copyRequiresWriterPermission") else READERS
    verified = set()
    now = datetime.now(timezone.utc)
    for grant in _pages(service.permissions().list, "permissions", fileId=file_id,
                         supportsAllDrives=True, fields="nextPageToken,permissions("
                         "type,role,emailAddress,deleted,expirationTime,view)"):
        if (grant.get("type") != "user" or grant.get("deleted") or grant.get("view")
                or grant.get("role") not in allowed):
            continue
        expiry = grant.get("expirationTime")
        if expiry and datetime.fromisoformat(expiry.replace("Z", "+00:00")) <= now:
            continue
        verified.add(grant.get("emailAddress", "").casefold())
    missing = [str(i) for i, email in enumerate(members, 1) if email not in verified]
    if missing:
        raise ValueError(f"팀 명단 {', '.join(missing)}번째 계정의 공유 권한을 확인할 수 없습니다. "
                         "해당 결과를 각 계정에 공유하고 다시 검사하세요.")
    print(f"Drive 팀 권한 확인 완료 ({len(members)}명)")


def preflight(output, inputs=None, *, service=None):
    members = team_emails()
    if service is None:
        service = drive_service()
    current = _read(service.about().get(fields="user(emailAddress)"))["user"]["emailAddress"]
    if current.casefold() not in members:
        raise ValueError("인증한 Google 계정이 팀 명단에 없습니다. Drive와 인증 계정을 확인하세요.")
    target = folder_id(service, output) if isinstance(output, Path) else output
    check_team(service, target, members, output=True)
    check_inputs(service, inputs or {})


def check_followup(experiment, mode):
    inputs = {}
    if mode in {"auto", "prune"}:
        inputs.update({key: experiment.ref["teachers"][key]["file_id"] for key in ("B0", "B70_LAST")})
    if mode in {"auto", "evaluate"}:
        for key, row in experiment.ref["teachers"].items():
            if key != "B70_LAST":
                inputs[key] = row["file_id"]
        for key, seeds in experiment.ref["students"].items():
            for seed, row in seeds.items():
                inputs[f"KD {key} seed {seed}"] = row["best"]["file_id"]
    preflight(experiment.output, inputs)


def check_frozen_run(package, name):
    """동결된 학습 코드가 사용할 기존 실행 폴더 또는 새 실행의 상위 폴더를 검사한다."""
    dest = json.loads((package / "assets/DRIVE_DESTINATION.json").read_text())
    service = drive_service()
    parent = dest["runs_folder_id"]
    target = _child(service, parent, name) or parent
    inputs = {"B0": dest["source_B0_readonly_id"]} if "source_B0_readonly_id" in dest else {}
    preflight(target, inputs, service=service)


def drive_id(link):
    url = urlsplit(link)
    if url.hostname == "drive.google.com":
        match = re.search(r"/(?:folders|file/d)/([\w-]+)", url.path)
        link = match.group(1) if match else parse_qs(url.query).get("id", [""])[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", link):
        raise ValueError("Drive 파일이나 폴더 링크 또는 ID를 입력하세요.")
    return link


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("links", nargs="+", type=drive_id)
    args = parser.parse_args()
    members = team_emails()
    service = drive_service()
    for index, file_id in enumerate(args.links, 1):
        print(f"공유 항목 {index}")
        check_team(service, file_id, members)


if __name__ == "__main__":
    main()
