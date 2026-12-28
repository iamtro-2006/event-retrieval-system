"""Reusable checked ZIP transport, extracted from notebook 10's existing helpers."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import zipfile
import zlib
from tqdm.auto import tqdm


def archive_digests(path, *, algorithms=("md5", "sha256"), show_progress=False):
    path = Path(path)
    values = {name: hashlib.new(name) for name in algorithms}
    if not values:
        return {}
    size = path.stat().st_size if show_progress else None
    bar = (
        tqdm(
            total=size,
            desc=f"Hash {path.name}",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        )
        if show_progress
        else None
    )
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 2**20), b""):
                for digest in values.values():
                    digest.update(block)
                if bar is not None:
                    bar.update(len(block))
    finally:
        if bar is not None:
            bar.close()
    return {key: value.hexdigest() for key, value in values.items()}


def rclone_json(config, remote, folder_id, dirs=False, *, rclone="rclone"):
    command = [
        str(rclone),
        "--config",
        str(config),
        "--drive-root-folder-id",
        folder_id,
        "lsjson",
        remote,
        "--dirs-only" if dirs else "--files-only",
        "--hash",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def find_drive_archive(config, remote, root_id, filename="hierarchical-backend.zip", *, rclone="rclone"):
    folders = [
        item
        for item in rclone_json(config, remote, root_id, True, rclone=rclone)
        if item["Name"] == "backend"
    ]
    if len(folders) != 1:
        raise RuntimeError(
            f"Expected exactly one backend folder under the Drive root, found {len(folders)}"
        )
    files = [
        item
        for item in rclone_json(config, remote, folders[0]["ID"], rclone=rclone)
        if item["Name"] == filename
    ]
    if len(files) != 1 or files[0].get("Size", 0) <= 0:
        raise RuntimeError(
            f"Expected exactly one non-empty backend/{filename}; resolve missing/duplicate names on Drive"
        )
    return files[0]


def stream_rclone(command, size):
    process = subprocess.Popen(
        [
            *command,
            "--use-json-log",
            "--stats",
            "1s",
            "--stats-log-level",
            "NOTICE",
            "--log-level",
            "NOTICE",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        with tqdm(
            total=size,
            desc="Download one ZIP",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for line in process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    if line.strip():
                        tqdm.write(line.rstrip())
                    continue
                stats = event.get("stats")
                if isinstance(stats, dict):
                    count = int(stats.get("bytes") or 0)
                    bar.total = max(bar.total, count)
                    bar.update(max(0, count - bar.n))
                elif event.get("level") in ("error", "critical", "fatal"):
                    tqdm.write(event.get("msg", "rclone error"))
            if process.wait() != 0:
                raise RuntimeError(
                    "ZIP download failed; local data and previous archive are preserved"
                )
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()


def download_drive_archive(
    source, target, config, remote, root_id, expected_sha="", reserve_bytes=0, *, rclone="rclone"
):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    marker = target.with_suffix(".download.json")
    identity = {key: source.get(key) for key in ("ID", "Size", "ModTime")}
    md5 = {k.lower(): v for k, v in (source.get("Hashes") or {}).items()}.get("md5")

    def validate(path, known=None):
        if not path.is_file() or path.stat().st_size != source["Size"]:
            return None
        print("Verify ZIP checksums...", flush=True)
        digests = archive_digests(path)
        if md5 and digests["md5"].lower() != md5.lower():
            return None
        if expected_sha and digests["sha256"].lower() != expected_sha.lower():
            return None
        if (
            not md5
            and not expected_sha
            and (
                not known
                or known.get("identity") != identity
                or known.get("sha256") != digests["sha256"]
            )
        ):
            return None
        return digests

    known = json.loads(marker.read_text()) if marker.is_file() else None
    digests = validate(target, known)
    if digests is not None:
        print("Reuse verified local ZIP; no download.", flush=True)
        return target, digests["sha256"]
    if source["Size"] + reserve_bytes > shutil.disk_usage(target.parent).free:
        raise OSError("Not enough disk to download the ZIP alongside existing files")
    partial = target.with_suffix(".zip.partial")
    command = [
        str(rclone),
        "--config",
        str(config),
        "--drive-root-folder-id",
        root_id,
        "backend",
        "copyid",
        remote,
        source["ID"],
        str(partial),
        "--retries",
        "3",
    ]
    stream_rclone(command, source["Size"])
    # For providers lacking MD5, the first successful transfer supplies SHA256;
    # ZIP CRC is also checked while extracting. Optional expected SHA pins export.
    digests = archive_digests(partial)
    if (
        partial.stat().st_size != source["Size"]
        or (md5 and digests["md5"].lower() != md5.lower())
        or (expected_sha and digests["sha256"].lower() != expected_sha.lower())
    ):
        raise ValueError(
            "Downloaded ZIP size/checksum mismatch; previous ZIP is preserved"
        )
    os.replace(partial, target)
    marker.write_text(json.dumps({"identity": identity, **digests}, indent=2))
    return target, digests["sha256"]


def extract_data_archive(
    archive, repo, state_dir, archive_sha, required, reserve_bytes=0
):
    repo, state_dir = Path(repo).resolve(), Path(state_dir)
    data_root = repo / "data"
    state_dir.mkdir(parents=True, exist_ok=True)
    marker = state_dir / "extraction.json"
    previous = json.loads(marker.read_text()) if marker.is_file() else None
    same = previous is not None and previous.get("sha256") == archive_sha
    if (
        same
        and previous.get("complete")
        and all((repo / name).is_file() for name in required)
    ):
        print("Reuse completed extraction for this ZIP.", flush=True)
        return previous
    if (
        not same
        and data_root.exists()
        and any(p.name != ".gitkeep" for p in data_root.rglob("*") if p.is_file())
    ):
        raise RuntimeError(
            "data/ already contains another/unmanaged snapshot. Use a fresh REPO directory; existing data was not changed"
        )
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        seen = set()
        for info in members:
            path = PurePosixPath(info.filename)
            mode = stat.S_IFMT(info.external_attr >> 16)
            if (
                path.is_absolute()
                or not path.parts
                or path.parts[0] != "data"
                or ".." in path.parts
                or "\\" in info.orig_filename
                or ":" in info.orig_filename
                or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
                or info.flag_bits & 1
            ):
                raise ValueError(f"Unsafe/unsupported ZIP member: {info.filename}")
            key = path.as_posix().rstrip("/").casefold()
            if key in seen:
                raise ValueError(f"Duplicate ZIP path: {info.filename}")
            seen.add(key)
        files = [info for info in members if not info.is_dir()]
        names = {info.filename for info in files}
        missing = set(required) - names
        if missing:
            raise ValueError(f"ZIP lacks required prebuilt files: {sorted(missing)}")
        # Existing matching-size files are CRC-checked on resume; reserve room to
        # rewrite the largest file atomically as well as all missing bytes.
        missing_bytes = sum(
            info.file_size
            for info in files
            if not (repo / info.filename).is_file()
            or (repo / info.filename).stat().st_size != info.file_size
        )
        needed = max(missing_bytes, max((i.file_size for i in files), default=0))
        if needed + reserve_bytes > shutil.disk_usage(repo).free:
            raise OSError(
                f"Not enough disk to extract: need about {(needed + reserve_bytes) / 2**30:.2f} GiB free. Keep ZIP as Kaggle Input or use more disk"
            )
        state = dict(
            sha256=archive_sha,
            complete=False,
            files=len(files),
            bytes=sum(i.file_size for i in files),
        )
        marker.write_text(json.dumps(state, indent=2))
        parts = state_dir / "partials"
        parts.mkdir(exist_ok=True)
        checked_dirs = set()
        skipped = 0
        import tempfile

        with tqdm(
            total=state["bytes"],
            desc="Extract data/ (local)",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for info in files:
                target = repo.joinpath(*PurePosixPath(info.filename).parts)
                if target.parent not in checked_dirs:
                    if not target.parent.resolve().is_relative_to(data_root.resolve()):
                        raise ValueError(
                            f"Extraction path escapes data/: {info.filename}"
                        )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    checked_dirs.add(target.parent)
                if target.is_symlink():
                    raise ValueError(f"Extraction target is a symlink: {target}")
                if (
                    same
                    and target.is_file()
                    and target.stat().st_size == info.file_size
                ):
                    crc = 0
                    with target.open("rb") as stream:
                        for block in iter(lambda: stream.read(8 * 2**20), b""):
                            crc = zlib.crc32(block, crc)
                    if crc & 0xFFFFFFFF == info.CRC:
                        skipped += 1
                        bar.update(info.file_size)
                        continue
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        dir=parts, suffix=".partial", delete=False
                    ) as output:
                        temporary = Path(output.name)
                        with bundle.open(info) as source:
                            for block in iter(lambda: source.read(8 * 2**20), b""):
                                output.write(block)
                                bar.update(len(block))
                    # Reading ZipExtFile to EOF verifies its CRC before promotion.
                    os.replace(temporary, target)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        state.update(complete=True, skipped=skipped)
        marker.write_text(json.dumps(state, indent=2))
        return state
