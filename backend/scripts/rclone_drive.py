"""Google Drive REST API v3 client authenticated with OAuth credentials from rclone.conf.

Avoids both the `rclone` binary and Colab's shared OAuth project (`522309567947`),
supporting paced retries, cached folder resolution, multi-threaded HTTP Range downloads,
and resumable uploads with atomic `.partial` staging.
"""

from __future__ import annotations

import configparser
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import requests
from tqdm.auto import tqdm

DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
FOLDER_MIME = "application/vnd.google-apps.folder"
PREFERRED_REMOTES = ("iamtro", "tan", "gdrive")
RETRYABLE_403_REASONS = (
    "rateLimitExceeded",
    "userRateLimitExceeded",
    "quotaExceeded",
    "sharingRateLimitExceeded",
    "backendError",
)
RETRYABLE_STATUSES = (408, 429, 500, 502, 503, 504)


def q_escape(value: str) -> str:
    """Escape a value for Google Drive API query string literals."""
    return str(value).replace("\\", "\\\\").replace("'", "\\'")


def load_rclone_drive_oauth(
    config_path: str | Path | None = None,
    *,
    secret_getter: Callable[[str], str] | None = None,
    remote_name: str | None = None,
) -> dict[str, Any]:
    """Load Drive OAuth credentials from an `rclone.conf` file or `RCLONE_CONFIG` secret."""
    text = ""
    source_label = ""
    if config_path is not None and Path(config_path).is_file():
        path = Path(config_path)
        text = path.read_text(encoding="utf-8-sig")
        source_label = str(path)
    elif secret_getter is not None:
        secret_text = (secret_getter("RCLONE_CONFIG") or "").lstrip("\ufeff").strip()
        if secret_text:
            text = secret_text
            source_label = "secret:RCLONE_CONFIG"
    if not text.strip():
        expected = str(config_path) if config_path is not None else "rclone.conf"
        raise FileNotFoundError(
            f"Missing rclone config: upload {expected} or add RCLONE_CONFIG to Secrets."
        )

    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(text)
    drive_remotes = [
        section for section in cfg.sections() if cfg[section].get("type", "").strip() == "drive"
    ]
    if remote_name:
        if remote_name not in drive_remotes:
            raise ValueError(f"Drive remote '{remote_name}' not found in {source_label}")
        chosen = remote_name
    else:
        chosen = next((name for name in PREFERRED_REMOTES if name in drive_remotes), None)
        if chosen is None:
            if len(drive_remotes) != 1:
                raise ValueError(
                    f"Expected one unambiguous Google Drive remote in {source_label} "
                    f"(found {drive_remotes})"
                )
            chosen = drive_remotes[0]

    remote = cfg[chosen]
    token_raw = remote.get("token", "{}")
    try:
        token_data = json.loads(token_raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON token in Drive remote '{chosen}' ({source_label})") from exc

    client_id = (remote.get("client_id") or "").strip()
    client_secret = (remote.get("client_secret") or "").strip()
    refresh_token = (token_data.get("refresh_token") or "").strip()
    if not (client_id and client_secret and refresh_token):
        raise ValueError(
            f"Drive remote '{chosen}' ({source_label}) must include "
            "client_id, client_secret, and token.refresh_token."
        )

    return {
        "remote": chosen,
        "source": source_label,
        "root_folder_id": (remote.get("root_folder_id") or "").strip() or "root",
        "oauth": {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
    }


def _parse_drive_error(response: requests.Response) -> tuple[str, str]:
    reason = response.reason or ""
    message = ""
    try:
        err = response.json().get("error", {})
        errors = err.get("errors") or []
        if errors and isinstance(errors[0], dict):
            reason = errors[0].get("reason") or reason
        message = err.get("message") or ""
    except (ValueError, AttributeError, TypeError):
        pass
    return reason, message


class RcloneDriveAPI:
    """Thread-safe Google Drive v3 REST client using OAuth credentials from `rclone.conf`."""

    def __init__(
        self,
        oauth: dict[str, str],
        *,
        remote: str = "drive",
        root_folder_id: str = "root",
        tps_limit: float = 8.0,
        max_attempts: int = 8,
    ) -> None:
        self.oauth = dict(oauth)
        self.remote = remote
        self.root_folder_id = root_folder_id or "root"
        self.tps_limit = max(0.5, float(tps_limit))
        self.max_attempts = max(1, int(max_attempts))
        self._token_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._folder_lock = threading.Lock()
        self._folder_cache: dict[tuple[str, ...], str] = {}
        self._next_slot = 0.0
        self._cooldown_until = 0.0
        self._local = threading.local()
        self._token: str | None = None
        self._expires = 0.0

    @classmethod
    def from_rclone(
        cls,
        config_path: str | Path | None = None,
        *,
        secret_getter: Callable[[str], str] | None = None,
        remote_name: str | None = None,
        tps_limit: float = 8.0,
        max_attempts: int = 8,
        verify: bool = True,
    ) -> "RcloneDriveAPI":
        spec = load_rclone_drive_oauth(
            config_path,
            secret_getter=secret_getter,
            remote_name=remote_name,
        )
        client = cls(
            spec["oauth"],
            remote=spec["remote"],
            root_folder_id=spec["root_folder_id"],
            tps_limit=tps_limit,
            max_attempts=max_attempts,
        )
        if verify:
            client.access_token()
        print(
            f"Drive REST API ready | remote={spec['remote']} | source={spec['source']} | "
            f"{client.tps_limit:.1f} req/s",
            flush=True,
        )
        return client

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def _pace(self) -> None:
        interval = 1.0 / self.tps_limit
        while True:
            with self._rate_lock:
                now = time.monotonic()
                wait_until = max(self._next_slot, self._cooldown_until)
                if now >= wait_until:
                    self._next_slot = now + interval
                    return
                sleep_for = wait_until - now
            time.sleep(min(sleep_for, 1.0))

    def _backoff(self, delay: float) -> None:
        with self._rate_lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)

    def access_token(self, *, invalid: str | None = None) -> str:
        with self._token_lock:
            if self._token is None or time.monotonic() >= self._expires or invalid == self._token:
                resp = self._session().post(OAUTH_TOKEN_URL, data=self.oauth, timeout=30)
                if not resp.ok:
                    raise RuntimeError(
                        f"Drive OAuth token refresh failed (HTTP {resp.status_code}). "
                        "Check rclone.conf credentials."
                    )
                data = resp.json()
                self._token = data["access_token"]
                self._expires = time.monotonic() + max(60, int(data.get("expires_in", 3600)) - 90)
            return self._token

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        data: Any = None,
        stream: bool = False,
        timeout: tuple[int, int] = (15, 120),
        ok_statuses: tuple[int, ...] = (200,),
        label: str = "Drive",
        consume: Callable[[requests.Response], Any] | None = None,
    ) -> Any:
        last_error = "unknown error"
        for attempt in range(self.max_attempts):
            delay = min(60.0, 2**attempt) + random.uniform(0.5, 1.5)
            self._pace()
            token = self.access_token()
            req_headers = {"Authorization": f"Bearer {token}"}
            if headers:
                req_headers.update(headers)
            try:
                resp = self._session().request(
                    method,
                    url,
                    params=params,
                    headers=req_headers,
                    json=json_body,
                    data=data,
                    stream=stream,
                    timeout=timeout,
                )
            except (requests.RequestException, OSError) as exc:
                last_error = type(exc).__name__
                if attempt < self.max_attempts - 1:
                    tqdm.write(
                        f"{label} | {last_error} | retry {attempt + 1}/{self.max_attempts - 1} "
                        f"in {delay:.1f}s"
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"{label} | {last_error} after {self.max_attempts} attempts") from exc

            try:
                status = resp.status_code
                if status in ok_statuses:
                    return consume(resp) if consume is not None else resp.json() if resp.content else {}
                if status == 401 and attempt < 2:
                    self.access_token(invalid=token)
                    continue
                reason, message = _parse_drive_error(resp)
                last_error = f"HTTP {status} {reason}" + (f" ({message})" if message else "")
                is_quota_403 = status == 403 and (
                    reason in RETRYABLE_403_REASONS
                    or (
                        reason != "downloadQuotaExceeded"
                        and ("quota" in message.lower() or "rate limit" in message.lower())
                    )
                )
                if status not in RETRYABLE_STATUSES and not is_quota_403:
                    raise RuntimeError(f"{label} | {last_error}")
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, float(retry_after))
                if status == 429 or is_quota_403:
                    self._backoff(delay)
            except (requests.RequestException, EOFError, ConnectionError, TimeoutError) as exc:
                last_error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            finally:
                resp.close()

            if attempt < self.max_attempts - 1:
                tqdm.write(
                    f"{label} | {last_error} | retry {attempt + 1}/{self.max_attempts - 1} "
                    f"in {delay:.1f}s"
                )
                time.sleep(delay)
        raise RuntimeError(f"{label} | {last_error} after {self.max_attempts} attempts")

    def find_folder(self, parts: list[str] | tuple[str, ...], *, create: bool = False) -> str | None:
        """Resolve (and optionally create) a nested folder path under `root_folder_id`."""
        clean_parts = tuple(p for p in parts if p and p not in (".", "/"))
        parent = self.root_folder_id
        traversed: list[str] = [parent]
        for part in clean_parts:
            traversed.append(part)
            cache_key = tuple(traversed)
            with self._folder_lock:
                cached = self._folder_cache.get(cache_key)
            if cached:
                parent = cached
                continue
            q = (
                f"name = '{q_escape(part)}' and mimeType = '{FOLDER_MIME}' "
                f"and '{parent}' in parents and trashed = false"
            )
            page = self._request(
                "GET",
                DRIVE_FILES_URL,
                params={
                    "q": q,
                    "fields": "files(id,name)",
                    "pageSize": 10,
                    "supportsAllDrives": True,
                    "includeItemsFromAllDrives": True,
                },
                label=f"Find folder {part}",
            )
            matches = page.get("files", [])
            if len(matches) > 1:
                raise ValueError(
                    f"Duplicate Drive folders named '{part}' under {'/'.join(traversed[1:-1]) or 'root'}"
                )
            if matches:
                folder_id = matches[0]["id"]
            elif create:
                created = self._request(
                    "POST",
                    DRIVE_FILES_URL,
                    params={"fields": "id", "supportsAllDrives": True},
                    json_body={"name": part, "mimeType": FOLDER_MIME, "parents": [parent]},
                    label=f"Create folder {part}",
                )
                folder_id = created["id"]
            else:
                return None
            with self._folder_lock:
                self._folder_cache[cache_key] = folder_id
            parent = folder_id
        return parent

    def list_zip_files(self, folder_id: str) -> dict[str, dict[str, Any]]:
        """List all non-trashed `.zip` files directly inside `folder_id`."""
        result: dict[str, dict[str, Any]] = {}
        params: dict[str, Any] = {
            "q": f"'{folder_id}' in parents and trashed = false and mimeType != '{FOLDER_MIME}'",
            "fields": "nextPageToken,files(id,name,size,md5Checksum,modifiedTime)",
            "pageSize": 200,
            "supportsAllDrives": True,
            "includeItemsFromAllDrives": True,
        }
        while True:
            page = self._request("GET", DRIVE_FILES_URL, params=params, label="List Drive checkpoints")
            for item in page.get("files", []):
                name = item.get("name", "")
                if name.endswith(".zip"):
                    result[name] = {
                        "id": item["id"],
                        "name": name,
                        "size": int(item.get("size") or 0),
                        "md5Checksum": item.get("md5Checksum") or "",
                        "modifiedTime": item.get("modifiedTime") or "",
                    }
            next_token = page.get("nextPageToken")
            if not next_token:
                break
            params["pageToken"] = next_token
        return result

    def find_file(self, folder_id: str, filename: str) -> dict[str, Any]:
        """Return metadata for exactly one file named `filename` in `folder_id`."""
        q = f"name = '{q_escape(filename)}' and '{folder_id}' in parents and trashed = false"
        page = self._request(
            "GET",
            DRIVE_FILES_URL,
            params={
                "q": q,
                "fields": "files(id,name,size,md5Checksum,modifiedTime)",
                "pageSize": 10,
                "supportsAllDrives": True,
                "includeItemsFromAllDrives": True,
            },
            label=f"Find {filename}",
        )
        files = page.get("files", [])
        if len(files) != 1:
            raise FileNotFoundError(f"Expected one Drive file '{filename}' (found {len(files)})")
        item = files[0]
        return {
            "id": item["id"],
            "name": item["name"],
            "size": int(item.get("size") or 0),
            "md5Checksum": item.get("md5Checksum") or "",
            "modifiedTime": item.get("modifiedTime") or "",
        }

    def file_metadata(self, file_id: str) -> dict[str, Any]:
        item = self._request(
            "GET",
            f"{DRIVE_FILES_URL}/{file_id}",
            params={"fields": "id,name,size,md5Checksum,modifiedTime", "supportsAllDrives": True},
            label=f"Stat {file_id}",
        )
        return {
            "id": item["id"],
            "name": item["name"],
            "size": int(item.get("size") or 0),
            "md5Checksum": item.get("md5Checksum") or "",
            "modifiedTime": item.get("modifiedTime") or "",
        }

    def download_file(
        self,
        file_id: str,
        target: str | Path,
        *,
        size: int | None = None,
        workers: int = 8,
        chunk_mb: int = 64,
        desc: str | None = None,
    ) -> Path:
        """Download a Drive file atomically via `.partial`, using parallel HTTP Range requests."""
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        partial = target_path.with_suffix(target_path.suffix + ".partial")
        if size is None:
            size = self.file_metadata(file_id)["size"]
        size = int(size)
        if size < 0:
            raise ValueError(f"Invalid file size for {file_id}: {size}")

        url = f"{DRIVE_FILES_URL}/{file_id}"
        params = {"alt": "media", "supportsAllDrives": True}
        label = desc or f"Drive {target_path.name}"
        chunk_size = max(1, int(chunk_mb)) * 1024 * 1024
        workers = max(1, int(workers))

        try:
            if size == 0:
                partial.write_bytes(b"")
            elif size <= chunk_size or workers == 1:
                with tqdm(total=size, desc=label, unit="B", unit_scale=True, unit_divisor=1024) as bar:
                    def consume_single(resp: requests.Response) -> None:
                        written = 0
                        try:
                            with partial.open("wb") as out:
                                for block in resp.iter_content(4 * 1024 * 1024):
                                    if not block:
                                        continue
                                    out.write(block)
                                    written += len(block)
                                    bar.update(len(block))
                            if written != size:
                                raise EOFError(
                                    f"Truncated Drive download for {target_path.name}: "
                                    f"expected {size}, got {written}"
                                )
                        except BaseException:
                            if written:
                                bar.update(-written)
                            raise

                    self._request(
                        "GET",
                        url,
                        params=params,
                        stream=True,
                        timeout=(15, 180),
                        ok_statuses=(200,),
                        label=label,
                        consume=consume_single,
                    )
            else:
                # Pre-allocate once so worker threads can write non-overlapping byte ranges safely.
                with partial.open("wb") as prealloc:
                    prealloc.truncate(size)
                ranges = [
                    (start, min(size - 1, start + chunk_size - 1))
                    for start in range(0, size, chunk_size)
                ]
                bar_lock = threading.Lock()
                with tqdm(total=size, desc=label, unit="B", unit_scale=True, unit_divisor=1024) as bar:
                    def fetch_range(byte_range: tuple[int, int]) -> None:
                        start, end = byte_range
                        expected = end - start + 1
                        ok = (206, 200) if start == 0 and end == size - 1 else (206,)

                        def consume_range(resp: requests.Response) -> None:
                            written = 0
                            try:
                                with partial.open("r+b") as out:
                                    out.seek(start)
                                    for block in resp.iter_content(2 * 1024 * 1024):
                                        if not block:
                                            continue
                                        out.write(block)
                                        written += len(block)
                                        with bar_lock:
                                            bar.update(len(block))
                                if written != expected:
                                    raise EOFError(
                                        f"Truncated Range {start}-{end}: expected {expected}, got {written}"
                                    )
                            except BaseException:
                                if written:
                                    with bar_lock:
                                        bar.update(-written)
                                raise

                        self._request(
                            "GET",
                            url,
                            params=params,
                            headers={"Range": f"bytes={start}-{end}"},
                            stream=True,
                            timeout=(15, 180),
                            ok_statuses=ok,
                            label=f"{label} [{start // (1024 * 1024)}-{end // (1024 * 1024)}MiB]",
                            consume=consume_range,
                        )

                    with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as pool:
                        futures = [pool.submit(fetch_range, br) for br in ranges]
                        try:
                            for fut in as_completed(futures):
                                fut.result()
                        except BaseException:
                            for fut in futures:
                                fut.cancel()
                            raise

            actual_size = partial.stat().st_size
            if actual_size != size:
                raise EOFError(
                    f"Drive download size mismatch for {target_path.name}: "
                    f"expected {size}, got {actual_size}"
                )
            os.replace(partial, target_path)
            return target_path
        except BaseException:
            partial.unlink(missing_ok=True)
            raise

    def _query_upload_offset(self, session_url: str, total: int, label: str) -> tuple[int, dict[str, Any] | None]:
        """Query Google Drive resumable upload progress after a transient interruption."""
        self._pace()
        token = self.access_token()
        resp = self._session().put(
            session_url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Length": "0",
                "Content-Range": f"bytes */{total}",
            },
            timeout=(15, 60),
        )
        try:
            if resp.status_code in (200, 201):
                return total, resp.json()
            if resp.status_code == 308:
                range_header = resp.headers.get("Range", "")
                if range_header.startswith("bytes=") and "-" in range_header:
                    end = int(range_header.split("-", 1)[1])
                    return end + 1, None
                return 0, None
            reason, message = _parse_drive_error(resp)
            raise RuntimeError(f"{label} status check failed | HTTP {resp.status_code} {reason} {message}")
        finally:
            resp.close()

    def upload_file(
        self,
        archive: str | Path,
        folder_id: str,
        name: str,
        *,
        chunk_mb: int = 64,
        mime_type: str = "application/zip",
        desc: str | None = None,
    ) -> dict[str, Any]:
        """Upload a file using Google Drive v3 resumable upload with retries."""
        archive_path = Path(archive)
        total = archive_path.stat().st_size
        # Google Drive resumable chunks must be multiples of 256 KiB.
        chunk_size = max(1, int(chunk_mb)) * 1024 * 1024
        label = desc or f"Drive ↑ {name}"

        def start_session(resp: requests.Response) -> str:
            location = resp.headers.get("Location")
            if not location:
                raise RuntimeError(f"{label} | missing resumable upload Location header")
            return location

        session_url = self._request(
            "POST",
            DRIVE_UPLOAD_URL,
            params={
                "uploadType": "resumable",
                "supportsAllDrives": True,
                "fields": "id,name,size,md5Checksum",
            },
            headers={
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(total),
            },
            json_body={"name": name, "parents": [folder_id]},
            ok_statuses=(200,),
            label=f"Init upload {name}",
            consume=start_session,
        )

        offset = 0
        result: dict[str, Any] | None = None
        retries = 0
        with archive_path.open("rb") as stream, tqdm(
            total=total, desc=label, unit="B", unit_scale=True, unit_divisor=1024
        ) as bar:
            if total == 0:
                self._pace()
                token = self.access_token()
                resp = self._session().put(
                    session_url,
                    headers={"Authorization": f"Bearer {token}", "Content-Length": "0"},
                    timeout=(15, 60),
                )
                try:
                    if resp.status_code not in (200, 201):
                        reason, message = _parse_drive_error(resp)
                        raise RuntimeError(f"{label} | HTTP {resp.status_code} {reason} {message}")
                    result = resp.json()
                finally:
                    resp.close()
            else:
                while offset < total:
                    stream.seek(offset)
                    payload = stream.read(min(chunk_size, total - offset))
                    if not payload:
                        raise EOFError(f"Unexpected EOF while reading {archive_path} at offset {offset}")
                    end = offset + len(payload) - 1
                    self._pace()
                    token = self.access_token()
                    try:
                        resp = self._session().put(
                            session_url,
                            data=payload,
                            headers={
                                "Authorization": f"Bearer {token}",
                                "Content-Type": mime_type,
                                "Content-Length": str(len(payload)),
                                "Content-Range": f"bytes {offset}-{end}/{total}",
                            },
                            timeout=(15, 300),
                        )
                    except (requests.RequestException, OSError) as exc:
                        if retries >= self.max_attempts - 1:
                            raise RuntimeError(f"{label} | {type(exc).__name__} after retries") from exc
                        retries += 1
                        delay = min(60.0, 2**retries) + random.uniform(0.5, 1.5)
                        tqdm.write(f"{label} | {type(exc).__name__} | retry {retries} in {delay:.1f}s")
                        time.sleep(delay)
                        new_offset, maybe_done = self._query_upload_offset(session_url, total, label)
                        if new_offset > offset:
                            bar.update(new_offset - offset)
                        offset = new_offset
                        if maybe_done is not None:
                            result = maybe_done
                            break
                        continue

                    try:
                        status = resp.status_code
                        if status in (200, 201):
                            bar.update(total - offset)
                            offset = total
                            result = resp.json()
                            retries = 0
                            break
                        if status == 308:
                            range_header = resp.headers.get("Range", "")
                            if range_header.startswith("bytes=") and "-" in range_header:
                                new_offset = int(range_header.split("-", 1)[1]) + 1
                            else:
                                new_offset = end + 1
                            bar.update(max(0, new_offset - offset))
                            offset = new_offset
                            retries = 0
                            continue
                        if status == 401 and retries < 2:
                            self.access_token(invalid=token)
                            retries += 1
                            continue
                        reason, message = _parse_drive_error(resp)
                        is_quota_403 = status == 403 and reason in RETRYABLE_403_REASONS
                        if status in RETRYABLE_STATUSES or is_quota_403:
                            if retries >= self.max_attempts - 1:
                                raise RuntimeError(f"{label} | HTTP {status} {reason} after retries")
                            retries += 1
                            delay = min(60.0, 2**retries) + random.uniform(0.5, 1.5)
                            if status == 429 or is_quota_403:
                                self._backoff(delay)
                            tqdm.write(f"{label} | HTTP {status} {reason} | retry {retries} in {delay:.1f}s")
                            time.sleep(delay)
                            new_offset, maybe_done = self._query_upload_offset(session_url, total, label)
                            if new_offset > offset:
                                bar.update(new_offset - offset)
                            offset = new_offset
                            if maybe_done is not None:
                                result = maybe_done
                                break
                            continue
                        raise RuntimeError(f"{label} | HTTP {status} {reason} {message}")
                    finally:
                        resp.close()

        if result is None:
            raise RuntimeError(f"{label} | upload finished without metadata response")
        if int(result.get("size") or 0) != total:
            raise ValueError(f"Uploaded Drive size mismatch for {name}: {result}")
        return result

    def delete_file(self, file_id: str) -> None:
        self._request(
            "DELETE",
            f"{DRIVE_FILES_URL}/{file_id}",
            params={"supportsAllDrives": True},
            ok_statuses=(200, 204, 404),
            label=f"Delete {file_id}",
        )
