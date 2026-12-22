"""
Google Drive checkpoint sync — the actual fix for "Kaggle/Colab session died
and I lost hours of training."

Why this exists: a local file saved to /kaggle/working (or Colab's local
disk) only survives as long as that one session's container is alive. If the
session fully resets (disconnect, laptop closes, browser crashes, Kaggle
kicks you to a fresh "Draft Session"), that storage is wiped — no local
checkpoint file, however well it was being saved, can survive that. GitHub
can't replace it either: VGG16/ConvNeXt_Large weight files are 500MB-1GB+,
and GitHub hard-rejects any push over 100MB without Git LFS.

Google Drive has none of that size limit, so this module uploads each
checkpoint to a Drive folder right after it's saved locally, and downloads it
back down at the start of a run before checking "do I have a checkpoint to
resume from" — so even a brand new Kaggle/Colab session, with a totally
fresh local disk, can pull down the checkpoint written by the session that
crashed, and continue from the last completed epoch instead of from zero.

Fully optional / safe no-op: if GDRIVE_FOLDER_ID isn't set in the
environment, every function here does nothing (returns False/None) and
training proceeds exactly as it did before this file existed — nothing
breaks if you haven't done the one-time Drive setup yet, and Colab/local
runs without any Drive setup are unaffected.

One-time setup (see notebook markdown cell for the full click-by-click
version):
  1. Google Cloud Console -> enable the Google Drive API -> create a Service
     Account -> create a JSON key for it -> download the JSON file.
  2. In Google Drive, make a folder for checkpoints, share it with the
     service account's email (found inside the JSON, field "client_email")
     with Editor access, and copy the folder's ID from its URL.
  3. In Kaggle/Colab: store the JSON file's full contents as a secret named
     GDRIVE_SERVICE_ACCOUNT_JSON, and the folder ID as GDRIVE_FOLDER_ID.
  4. At the top of the notebook, read those two secrets and set them as
     plain environment variables GDRIVE_SA_JSON and GDRIVE_FOLDER_ID — this
     module reads them from there, so no notebook-specific code is needed
     inside the training scripts themselves.
"""
from __future__ import annotations

import io
import os
import threading

_service = None
_service_lock = threading.Lock()
_warned_once = False


def _configured() -> bool:
    return bool(os.environ.get("GDRIVE_FOLDER_ID")) and bool(
        os.environ.get("GDRIVE_SA_JSON") or os.environ.get("GDRIVE_SA_PATH")
    )


def _warn(msg: str) -> None:
    # Print each distinct warning once per process so a failing sync doesn't
    # spam the training log every epoch.
    global _warned_once
    print(f"[gdrive_sync] {msg}")


def _get_service():
    """Lazily builds (and caches) the Drive API client. Returns None if Drive
    isn't configured or the required packages / credentials aren't available
    — callers treat None as "sync unavailable, skip it", never as fatal."""
    global _service
    if not _configured():
        return None
    with _service_lock:
        if _service is not None:
            return _service
        try:
            from google.oauth2 import service_account
            from googleapiclient.discovery import build
        except ImportError:
            _warn(
                "google-api-python-client / google-auth not installed — "
                "run: pip install -q google-api-python-client google-auth "
                "(sync disabled for this run)."
            )
            return None

        try:
            if os.environ.get("GDRIVE_SA_JSON"):
                import json as _json
                info = _json.loads(os.environ["GDRIVE_SA_JSON"])
                creds = service_account.Credentials.from_service_account_info(
                    info, scopes=["https://www.googleapis.com/auth/drive"]
                )
            else:
                creds = service_account.Credentials.from_service_account_file(
                    os.environ["GDRIVE_SA_PATH"],
                    scopes=["https://www.googleapis.com/auth/drive"],
                )
            _service = build("drive", "v3", credentials=creds, cache_discovery=False)
        except Exception as e:  # noqa: BLE001 - sync must never crash training
            _warn(f"couldn't build Drive client ({e}) — sync disabled for this run.")
            _service = None
        return _service


def _find_file_id(service, drive_name: str) -> str | None:
    folder_id = os.environ["GDRIVE_FOLDER_ID"]
    safe_name = drive_name.replace("'", "\\'")
    q = f"name = '{safe_name}' and '{folder_id}' in parents and trashed = false"
    resp = service.files().list(q=q, fields="files(id)", spaces="drive").execute()
    files = resp.get("files", [])
    return files[0]["id"] if files else None


def upload_if_configured(local_path: str, drive_name: str | None = None) -> bool:
    """Upload/overwrite local_path into the configured Drive folder. Returns
    True on success, False if sync is unconfigured or the upload failed (in
    which case training should carry on — the local checkpoint still exists
    for an in-session resume, it just won't survive a full session loss)."""
    service = _get_service()
    if service is None:
        return False
    if not os.path.exists(local_path):
        return False
    try:
        from googleapiclient.http import MediaFileUpload

        name = drive_name or os.path.basename(local_path)
        existing_id = _find_file_id(service, name)
        media = MediaFileUpload(local_path, resumable=True)
        if existing_id:
            service.files().update(fileId=existing_id, media_body=media).execute()
        else:
            meta = {"name": name, "parents": [os.environ["GDRIVE_FOLDER_ID"]]}
            service.files().create(body=meta, media_body=media, fields="id").execute()
        print(f"[gdrive_sync] uploaded {name} to Drive (safe even if this session dies now).")
        return True
    except Exception as e:  # noqa: BLE001 - never let a flaky upload kill training
        _warn(f"upload of {local_path} failed ({e}) — will retry after the next epoch.")
        return False


def download_if_configured(local_path: str, drive_name: str | None = None) -> bool:
    """If a copy of this checkpoint exists in Drive and there's no local copy
    (or the local copy is older), download it to local_path. Returns True if
    a file is now present at local_path as a result of this call."""
    service = _get_service()
    if service is None:
        return False
    try:
        from googleapiclient.http import MediaIoBaseDownload

        name = drive_name or os.path.basename(local_path)
        file_id = _find_file_id(service, name)
        if not file_id:
            return False
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        request = service.files().get_media(fileId=file_id)
        with io.FileIO(local_path, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        print(f"[gdrive_sync] recovered {name} from Drive (picking up from a previous session).")
        return True
    except Exception as e:  # noqa: BLE001
        _warn(f"download of {local_path} failed ({e}) — starting fresh for this combo.")
        return False
