"""Shared notebook setup, isolated runtimes and checked Drive transport.

Notebooks own configuration and stage order. This module owns repeated mechanics;
it never chooses ranges, changes supplied folder IDs or deletes source artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import tempfile
import urllib.request
import zipfile
from pathlib import Path


class NotebookRuntime:
    def __init__(self, work, backend):
        self.work, self.backend = Path(work).resolve(), Path(backend).resolve()
        self.logs = self.work / "logs"
        self.models = self.work / "models"
        self.downloads = self.work / "downloads"
        self.artifacts = self.work / "artifacts"
        for folder in (
            self.work,
            self.logs,
            self.models,
            self.downloads,
            self.artifacts,
        ):
            folder.mkdir(parents=True, exist_ok=True)
        self.env = {
            **os.environ,
            "PYTHONPATH": str(self.backend),
            "PYTHONUNBUFFERED": "1",
            "ERS_NOTEBOOK_PROGRESS": "1",
            "PIP_NO_CACHE_DIR": "1",
            "UV_LINK_MODE": "copy",
            "HF_HOME": str(self.work / "cache/huggingface"),
        }
        self.stage = "setup"
        self.rclone = None
        self.config = None
        self.remote = None
        self._log_lock = threading.Lock()

    def run(self, args, *, cwd=None, env=None, check=True, text=True, **kwargs):
        """Keep full stage logs and a bounded live notebook panel; never print secrets."""
        command = [str(value) for value in args]
        child_env = {**self.env, **(env or {})}
        if threading.current_thread() is not threading.main_thread() and not kwargs:
            result = subprocess.run(
                command,
                cwd=cwd or self.backend,
                env=child_env,
                check=False,
                text=text,
                capture_output=True,
            )
            with (
                self._log_lock,
                (self.logs / f"{self.stage}.log").open("a", encoding="utf-8") as log,
            ):
                log.write((result.stdout or "") + (result.stderr or ""))
                if check and result.returncode:
                    print(
                        f"[{self.stage}] Command failed (exit {result.returncode}); output:",
                        flush=True,
                    )
                    print(
                        (
                            result.stderr
                            or result.stdout
                            or "No subprocess error output"
                        ).strip(),
                        flush=True,
                    )
            if check:
                result.check_returncode()
            return result
        if kwargs or not check or not text:
            return subprocess.run(
                command,
                cwd=cwd or self.backend,
                env=child_env,
                check=check,
                text=text,
                **kwargs,
            )
        from scripts.notebook_progress import run_logged

        run_logged(
            command,
            cwd=cwd or self.backend,
            env=child_env,
            log_path=self.logs / f"{self.stage}.log",
        )
        return subprocess.CompletedProcess(command, 0)

    def check_output(self, args, **kwargs):
        return subprocess.check_output([str(value) for value in args], **kwargs)

    def ensure_env(self, name, installs, *, python="3.12"):
        """Reuse a complete environment; retry failed installs before writing its stamp.

        installs is a list of pip argument lists, allowing separate CPU/CUDA indexes.
        The stamp includes requirements contents, not just their filenames.
        """
        folder = self.work / ".venvs" / name
        executable = folder / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        signature = {
            "python": python,
            "installs": [[str(v) for v in group] for group in installs],
        }
        signature["requirements"] = {
            str(value): hashlib.sha256(Path(value).read_bytes()).hexdigest()
            for group in installs
            for i, value in enumerate(group)
            if i and str(group[i - 1]) in ("-r", "--requirement")
        }
        stamp = folder / "notebook-runtime.json"
        if (
            executable.is_file()
            and stamp.is_file()
            and json.loads(stamp.read_text()) == signature
        ):
            print(f"Environment ready: {name} | {executable}", flush=True)
            return executable
        if not executable.is_file():
            self.run(
                [
                    sys.executable,
                    "-m",
                    "uv",
                    "venv",
                    "--python",
                    python,
                    "--seed",
                    folder,
                ]
            )
        for packages in installs:
            self.run([executable, "-m", "pip", "install", "--no-cache-dir", *packages])
        self.run([executable, "-m", "pip", "check"])
        temporary = stamp.with_suffix(".partial")
        temporary.write_text(json.dumps(signature, indent=2), encoding="utf-8")
        temporary.replace(stamp)
        print(f"Environment installed: {name} | {executable}", flush=True)
        return executable

    def prepare_drive(self, config_source=None, *, remote=None):
        from scripts.drive_sources import drive_remote

        self.config = self.work / "rclone.conf"
        secret = None
        try:
            from kaggle_secrets import UserSecretsClient

            secret = UserSecretsClient().get_secret("RCLONE_CONFIG")
        except Exception:
            # Kaggle Secrets is optional; an attached private config is equally supported.
            pass
        if secret:
            self.config.write_text(secret, encoding="utf-8")
        elif config_source and Path(config_source).is_file():
            if Path(config_source).resolve() != self.config:
                shutil.copy2(config_source, self.config)
        elif not self.config.is_file():
            raise FileNotFoundError(
                "Attach rclone.conf or enable the RCLONE_CONFIG Kaggle secret"
            )
        self.config.chmod(0o600)
        self.rclone = shutil.which("rclone")
        if not self.rclone:
            binary = self.work / "bin/rclone"
            if not binary.is_file():
                release = "v1.75.2"
                archive = self.downloads / f"rclone-{release}-linux-amd64.zip"
                request = urllib.request.Request(
                    f"https://github.com/rclone/rclone/releases/download/{release}/{archive.name}",
                    headers={"User-Agent": "event-retrieval-notebook"},
                )
                print(f"Download rclone {release}", flush=True)
                with (
                    urllib.request.urlopen(request, timeout=120) as source,
                    archive.open("wb") as output,
                ):
                    shutil.copyfileobj(source, output)
                with zipfile.ZipFile(archive) as bundle:
                    members = [
                        m
                        for m in bundle.infolist()
                        if m.filename.endswith("/rclone") and not m.is_dir()
                    ]
                    if len(members) != 1:
                        raise ValueError("Invalid rclone release archive")
                    binary.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(members[0]) as source, binary.open("wb") as output:
                        shutil.copyfileobj(source, output)
                binary.chmod(0o755)
            self.rclone = str(binary)
        self.remote = remote or drive_remote(self.rclone, self.config)
        self.remote = self.remote.rstrip(":") + ":"
        print(f"Drive ready | remote={self.remote} | binary={self.rclone}", flush=True)
        return self.rclone, self.config, self.remote

    def root(self, dataset, key, override=None, *, create=False):
        if override:
            return override
        from scripts.drive_sources import source

        return source(
            dataset, key, self.rclone, self.config, remote=self.remote, create=create
        )

    def remote_args(self, folder_id):
        if not self.rclone or not self.config:
            raise RuntimeError("Call prepare_drive before transferring artifacts")
        if not folder_id:
            raise ValueError("A Drive folder ID is required")
        return [
            self.rclone,
            "--config",
            str(self.config),
            "--drive-root-folder-id",
            str(folder_id),
        ]

    def listing(self, folder_id, *, recursive=False, directories=False):
        command = [
            *self.remote_args(folder_id),
            "lsjson",
            self.remote,
            "--dirs-only" if directories else "--files-only",
        ]
        if recursive:
            command.append("--recursive")
        return json.loads(self.check_output(command, text=True))

    def download(self, folder_id, name, target):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.run(
            [
                *self.remote_args(folder_id),
                "copyto",
                self.remote + str(name),
                target,
                "--retries",
                "3",
            ]
        )
        return target

    def copy_files(
        self,
        folder_id,
        directory,
        names,
        *,
        upload=False,
        transfers=8,
        total_bytes=0,
        label="Drive",
        tpslimit=None,
    ):
        """One parallel rclone transfer, live byte/file stats, no readback check."""
        from tqdm.auto import tqdm

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        names = list(names)
        if not names:
            return
        if transfers < 1 or len(names) != len(set(names)):
            raise ValueError("Transfers must be positive and filenames unique")
        for name in names:
            if Path(name).name != name or any(c in name for c in "\r\n\\"):
                raise ValueError(f"Expected flat artifact filename: {name!r}")
        with tempfile.TemporaryDirectory(
            prefix="transfer-", dir=self.work
        ) as temporary:
            selected = Path(temporary) / "files.txt"
            selected.write_text("\n".join(names) + "\n", encoding="utf-8")
            source, target = str(directory), self.remote
            if not upload:
                source, target = target, source
            command = [
                *self.remote_args(folder_id),
                "copy",
                source,
                target,
                "--files-from-raw",
                str(selected),
                "--transfers",
                str(transfers),
                "--no-traverse",
                "--ignore-times",
                "--ignore-checksum",
                "--drive-pacer-min-sleep",
                "100ms",
                "--drive-pacer-burst",
                "20",
                "--low-level-retries",
                "10",
                "--retries",
                "5",
                "--retries-sleep",
                "5s",
                "--use-json-log",
                "--stats",
                "1s",
                "--stats-log-level",
                "NOTICE",
            ]
            if tpslimit:
                command.extend([
                    "--tpslimit",
                    str(tpslimit),
                    "--tpslimit-burst",
                    str(max(2, int(tpslimit))),
                ])
            log_path = self.logs / ("upload.log" if upload else "download.log")
            with (
                tqdm(
                    total=total_bytes or None, desc=label, unit="B", unit_scale=True
                ) as size,
                tqdm(total=len(names), desc=f"{label} files", unit="file") as files,
                log_path.open("a", encoding="utf-8") as log,
            ):
                process = subprocess.Popen(
                    command,
                    cwd=self.backend,
                    env=self.env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                try:
                    for line in process.stdout:
                        with self._log_lock:
                            log.write(line)
                            log.flush()
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            print(line.rstrip(), flush=True)
                            continue
                        stats = event.get("stats")
                        if stats:
                            size.n = stats.get("bytes", size.n)
                            files.n = min(len(names), stats.get("transfers", files.n))
                            active = ", ".join(
                                item.get("name", "")
                                for item in stats.get("transferring", [])
                            )
                            size.set_postfix_str(active[:160], refresh=False)
                            size.refresh()
                            files.refresh()
                        elif event.get("level") in ("error", "warning"):
                            print(
                                f"[{label}] {event.get('msg', line.rstrip())}",
                                flush=True,
                            )
                    if process.wait():
                        raise RuntimeError(
                            f"{label} failed (exit {process.returncode}); see {log_path}"
                        )
                    files.n = len(names)
                    if total_bytes:
                        size.n = total_bytes
                    files.refresh()
                    size.refresh()
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                    process.stdout.close()

    def download_selected(
        self,
        folder_id,
        target,
        videos,
        suffix,
        *,
        entries=None,
        transfers=8,
        label="Download",
        tpslimit=None,
    ):
        """Reuse a single source listing across batches."""
        entries = self.listing(folder_id) if entries is None else entries
        wanted = {video + suffix for video in videos}
        chosen = [entry for entry in entries if entry["Name"] in wanted]
        missing = wanted - {entry["Name"] for entry in chosen}
        if missing:
            raise FileNotFoundError(
                f"{label}: missing artifacts {sorted(missing)[:10]}"
            )
        names = [entry["Name"] for entry in chosen]
        self.copy_files(
            folder_id,
            target,
            names,
            transfers=transfers,
            total_bytes=sum(entry.get("Size", 0) for entry in chosen),
            label=label,
            tpslimit=tpslimit,
        )
        return names

    def upload(self, folder_id, path, name=None, *, verify=True):
        path = Path(path)
        name = name or path.name
        if name != path.name:
            raise ValueError(
                "Artifact filename must match its checked Drive destination"
            )
        self.run(
            [
                *self.remote_args(folder_id),
                "copyto",
                path,
                self.remote + name,
                "--retries",
                "3",
            ]
        )
        if not verify:
            return
        self.run(
            [
                *self.remote_args(folder_id),
                "check",
                path.parent,
                self.remote,
                "--include",
                path.name,
                "--one-way",
            ]
        )

    def upload_files(self, folder_id, paths):
        from tqdm.notebook import tqdm

        self.stage = "upload"
        for path in tqdm(list(paths), desc="Upload + verify", unit="file", leave=False):
            self.upload(folder_id, path)

    def download_range(self, folder_id, target, videos, suffix, *, allow_missing=False):
        from tqdm.notebook import tqdm

        target = Path(target)
        listing = self.listing(folder_id)
        wanted = {video + suffix for video in videos}
        names = [item["Name"] for item in listing if item["Name"] in wanted]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate artifact names in Drive folder {folder_id}")
        missing = sorted(wanted - set(names))
        if missing and not allow_missing:
            raise FileNotFoundError(
                f"{target}: missing {len(missing)} artifacts: {missing[:10]}"
            )
        self.stage = "download"
        for name in tqdm(
            sorted(names), desc=f"Download {target.name}", unit="file", leave=False
        ):
            self.download(folder_id, name, target / name)
        print(f"{target}: downloaded {len(names)}/{len(wanted)} artifacts", flush=True)
        return sorted(names)


def unpack_keyframes(archive, target, *, verify=True):
    """Canonical flat six-digit JPG source layout; extraction cannot escape target."""
    import re

    target = Path(target)
    with zipfile.ZipFile(archive) as bundle:
        members = [m for m in bundle.infolist() if not m.is_dir()]
        names = [m.filename for m in members]
        if not names or len(names) != len(set(names)) or (verify and bundle.testzip()):
            raise ValueError(f"Empty, duplicate or corrupt keyframe archive: {archive}")
        if any(
            not re.fullmatch(r"\d{6}\.jpg", m.filename)
            or (m.external_attr >> 16) & 0o170000 == 0o120000
            for m in members
        ):
            raise ValueError("Keyframe ZIP must contain flat six-digit JPG filenames")
        target.mkdir(parents=True, exist_ok=True)
        for member in members:
            with (
                bundle.open(member) as source,
                (target / member.filename).open("wb") as output,
            ):
                shutil.copyfileobj(source, output)
    return {Path(name).stem for name in names}
