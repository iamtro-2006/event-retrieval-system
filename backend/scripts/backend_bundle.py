"""Prepare and validate a complete, relocatable hierarchical backend data bundle."""

import copy
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path, PurePosixPath
import subprocess
import sys
import uuid
import zipfile

import faiss
import numpy as np
import yaml
from tqdm.auto import tqdm

from scripts.drive_artifacts import video_ids
from scripts.elasticsearch_runtime import ES_VERSION

BACKEND = Path(__file__).resolve().parents[1]
VECTOR_ROOT = "embeddings/embeddings_qwen3_vl_embedding_2b_vllm"
INDEX_ROOT = "database/faiss_qwen3_vl_embedding_2b_vllm"
MANIFEST = "backend_bundle.json"
KINDS = {
    "keyframes",
    "videos",
    "scenes",
    "map_data",
    "asr",
    "ocr",
    "objects",
    "masks",
    "embeddings",
    "database",
    "elasticsearch_snapshot",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def visual_folder(root, dataset):
    return Path(root) / INDEX_ROOT / "keyframe" / f"{dataset.upper()}_vllm"


def runtime_config(root, ranges):
    root = Path(root).resolve()
    cfg = yaml.safe_load((BACKEND / "configs/app.yaml").read_text(encoding="utf-8"))
    cfg["datasets"]["available"] = {
        d: copy.deepcopy(cfg["datasets"]["available"][d]) for d in ranges
    }
    cfg["datasets"]["default"] = next(iter(ranges))
    cfg["segment_data"] = {"data_root": str(root)}
    cfg["asr"] = None
    cfg["translate"]["enabled_default"] = False
    cfg["reranking"] = {
        "enabled": True,
        "url": "http://127.0.0.1:8003",
        "batch_size": 4,
        "timeout": 120,
    }
    for dataset, spec in cfg["datasets"]["available"].items():
        spec.update(
            root=str(root),
            keyframes_root=str(root / "keyframes"),
            videos_root=str(root / "videos"),
            map_keyframes_root=str(root / "map_data/map_keyframe"),
            database_root=str(root / "database"),
            color_index_path=str(root / "database" / f"color_5x5_{dataset}.npz"),
        )
        spec["semantic_models"]["qwen3-vl-embedding-2b"]["index_dir"] = str(
            visual_folder(root, dataset)
        )
    for model in cfg["semantic"]["models"]:
        model["model_extra"]["engine"] = "vllm"
        model.update(vector_cache_mode="memmap", allow_npy_fallback=False)
    return cfg


def validate_sources(root, ranges, sources, *, include_media=True):
    from scripts.keyframe_artifacts import (
        validate_keyframe_artifacts,
        validate_frame_reference,
    )
    from src.object_extraction.schema import validate, SUPPORTED_OBJECT_ENGINES
    from src.retrieval.segment_data import SUPPORTED_SHOT_PROFILES

    root = Path(root)
    if (
        not ranges
        or set(ranges) - {"v3c", "lhe", "mvk"}
        or "shot" not in sources
        or set(sources) - {"asr", "shot"}
    ):
        raise ValueError(
            "Full hierarchical preparation requires valid datasets and the original-shot source"
        )
    for dataset, (start, end) in ranges.items():
        upper = dataset.upper()
        selected = set(video_ids(upper, start, end))
        for kind in (["keyframes"] if include_media else []) + [
            "objects",
            VECTOR_ROOT + "/keyframe",
            VECTOR_ROOT + "/shot",
        ]:
            if {
                p.name for p in (root / kind / upper).iterdir() if p.is_dir()
            } != selected:
                raise ValueError(
                    f"{kind}/{upper}: video directories differ from selected range"
                )
        if (
            include_media
            and {
                p.stem
                for p in (root / "videos" / upper).glob("*")
                if p.is_file() and p.name != ".gitkeep"
            }
            != selected
        ):
            raise ValueError("Playback video directory differs from selected range")
        for kind, suffix in [
            ("map_data/map_keyframe", ".csv"),
            ("map_data/map_shot", ".csv"),
            ("ocr", ".json"),
        ] + ([("asr", ".json")] if "asr" in sources else []):
            actual = {p.stem for p in (root / kind / upper).glob("*" + suffix)}
            if actual != selected:
                raise ValueError(
                    f"{kind}/{upper}: files differ from selected range; use a clean data root"
                )
        for video in sorted(selected):
            if include_media:
                validate_keyframe_artifacts(root, upper, video, require_vectors=True)
            if (
                include_media
                and len(list((root / "videos" / upper).glob(video + ".*"))) != 1
            ):
                raise ValueError(f"Missing/ambiguous playback video: {upper}/{video}")
            if not (root / "scenes" / upper / f"{video}.scenes.txt").is_file():
                raise FileNotFoundError(f"Missing source scenes for {video}")
            shot_meta = json.loads(
                (
                    root / VECTOR_ROOT / "shot" / upper / video / "extraction.meta"
                ).read_text()
            )
            if (
                shot_meta["profile"] not in SUPPORTED_SHOT_PROFILES
                or shot_meta["scene_sha256"]
                != digest(root / "scenes" / upper / f"{video}.scenes.txt")
                or (
                    include_media
                    and shot_meta["video_size"]
                    != next((root / "videos" / upper).glob(video + ".*")).stat().st_size
                )
            ):
                raise ValueError(
                    f"{video}: shot embeddings belong to another video/scenes profile"
                )
            ocr = json.loads(
                (root / "ocr" / upper / f"{video}.json").read_text(encoding="utf-8")
            )
            provenance = root / "objects" / upper / video / "extraction.meta"
            if (
                not provenance.is_file()
                or json.loads(provenance.read_text())["engine"]
                not in SUPPORTED_OBJECT_ENGINES
            ):
                raise ValueError(
                    f"{video}: regenerate object ZIP with notebook 04 Detic"
                )
            with (root / "map_data/map_keyframe" / upper / f"{video}.csv").open(
                encoding="utf-8-sig"
            ) as stream:
                frame_rows = list(csv.DictReader(stream))
                if {int(k) for k in ocr} != {
                    int(row["keyframe_id"]) for row in frame_rows
                }:
                    raise ValueError(
                        f"{video}: OCR JSON does not cover the keyframe map"
                    )
                for row in frame_rows:
                    key = int(row["keyframe_id"])
                    doc = validate(
                        json.loads(
                            (
                                root / "objects" / upper / video / f"{key:06d}.json"
                            ).read_text(encoding="utf-8")
                        )
                    )
                    if (doc["video_id"], doc["keyframe_id"]) != (video, key):
                        raise ValueError("Object identity differs from keyframe")
                    validate_frame_reference(doc, row)
                    for obj in doc["objects"]:
                        mask = (root / obj["mask"]).resolve()
                        if (
                            not mask.is_relative_to((root / "masks").resolve())
                            or not mask.is_file()
                        ):
                            raise FileNotFoundError(f"Missing object mask: {mask}")


def prepare_embeddings(root, ranges, sources):
    """Migrate downloaded Qwen vectors using the query encoder's prefix policy."""
    from src.embedding_extraction.utils.similarity import convert_embedding_file

    root = Path(root).resolve()
    summary = {}
    for dataset, (start, end) in ranges.items():
        videos = video_ids(dataset, start, end)
        for source in dict.fromkeys(["keyframe", *sources]):
            counts = {"converted": 0, "unchanged": 0}
            with tqdm(
                total=len(videos),
                desc=f"{dataset}/{source}: prepare 1024d",
                unit="video",
            ) as progress:
                for video in videos:
                    folder = root / VECTOR_ROOT / source / dataset.upper() / video
                    for path in sorted(folder.glob("*.npy")):
                        try:
                            status = convert_embedding_file(path)
                        except (ValueError, OSError) as exc:
                            raise ValueError(
                                f"Cannot prepare Qwen embedding {path}: {exc}"
                            ) from exc
                        counts[status] += 1
                    progress.set_postfix(counts, refresh=False)
                    progress.update()
            summary[f"{dataset}/{source}"] = counts
            print(
                f"{dataset}/{source}: {counts['converted']} converted 2048→1024; "
                f"{counts['unchanged']} already 1024 (not rewritten)",
                flush=True,
            )
    return summary


def checkpoint_ids(dataset, start, end, excluded=None):
    ids = video_ids(dataset, start, end)
    skipped = set((excluded or {}).get(dataset, []))
    if not skipped.issubset(ids) or len(skipped) == len(ids):
        raise ValueError(f"Invalid exclusions for {dataset} {start}-{end}")
    return [video for video in ids if video not in skipped]


def build_indexes(root, ranges, sources, *, build_color=True, verify=True, excluded=None, visual_ids=None):
    """CPU only: all embeddings are existing NPY inputs; no model server."""
    from src.retrieval.indexer.faiss.index_builder import build_faiss_artifacts
    from src.color_retrieval.extraction import extract_metadata

    root = Path(root).resolve()
    prepare_embeddings(root, ranges, sources)
    if verify:
        validate_sources(root, ranges, sources, include_media=build_color)
    indexing = yaml.safe_load(
        (BACKEND / "configs/indexing.yaml").read_text(encoding="utf-8")
    )
    for dataset, (start, end) in ranges.items():
        index_cfg = {
            **indexing["index"],
            **indexing["datasets"]["available"][dataset]["index"],
        }
        if not build_color and not verify:
            index_cfg["keyframe_format"] = "webp"
        if visual_ids is None or visual_ids:
            build_faiss_artifacts(
                root / VECTOR_ROOT / "keyframe",
                root / "keyframes",
                root / "map_data/map_keyframe",
                visual_folder(root, dataset),
                index_cfg,
                collection=dataset,
                source_groups=[dataset.upper()],
                video_ids=visual_ids or checkpoint_ids(dataset, start, end, excluded),
                backend_root=root.parent / "backend",
            )
        if build_color:
            color = extract_metadata(
                visual_folder(root, dataset) / "metadata.csv",
                root / "database" / f"color_5x5_{dataset}.npz",
                root / "keyframes",
            )
            if color["failures"]:
                raise RuntimeError(f"Color index incomplete: {color['failures'][:3]}")
        if not sources:
            continue
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.build_segment_data",
                "--dataset",
                dataset,
                "--data-root",
                str(root),
                "--embeddings-root",
                str(root / VECTOR_ROOT),
                "--sources",
                *sources,
            ],
            cwd=BACKEND,
            check=True,
        )
    if verify and build_color:
        validate_indexes(root, ranges, sources)


def validate_indexes(root, ranges, sources, *, color=True, coverage=None):
    from src.retrieval.hierarchical import SegmentIndex
    from src.retrieval.segment_data import load_indexable_segments

    root = Path(root)
    for dataset in ranges:
        folder = visual_folder(root, dataset)
        index = faiss.read_index(str(folder / "keyframe.faiss"))
        cache = np.load(folder / "vectors_fp32.npy", mmap_mode="r", allow_pickle=False)
        try:
            if (
                index.d != 1024
                or cache.shape != (index.ntotal, 1024)
                or not index.ntotal
            ):
                raise ValueError("Visual FAISS/cache dimensions or counts differ")
            with (folder / "metadata.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != index.ntotal:
                raise ValueError("Visual metadata/index count differs")
            samples = np.linspace(0, index.ntotal - 1, min(10, index.ntotal), dtype=int)
            for number in samples:
                if not np.allclose(
                    index.reconstruct(int(number)), cache[number], atol=1e-5
                ):
                    raise ValueError("Visual FAISS/cache vector mismatch")
            for row in rows:
                for key in ("keyframe_path", "embedding_path", "map_path"):
                    raw = row.get(key, "").replace("\\", "/")
                    if raw and (Path(raw).is_absolute() or ":" in raw):
                        raise ValueError(
                            "Bundle metadata must use portable relative paths"
                        )
                    if raw and not (
                        root.parent / "backend" / raw
                    ).resolve().is_relative_to(root.resolve()):
                        raise ValueError("Bundle metadata path escapes data root")
            if color:
                with np.load(root / "database" / f"color_5x5_{dataset}.npz", allow_pickle=False) as grid:
                    if grid["colors"].shape != (index.ntotal, 25):
                        raise ValueError("Color index does not align with visual metadata")
        finally:
            cache._mmap.close()
        del index
        for source in sources:
            if coverage is not None and not coverage[source]:
                continue
            if not color and source == "asr" and not load_indexable_segments(root, dataset, source):
                continue
            segment = SegmentIndex(root, dataset, source)
            try:
                if source == "shot":
                    expected_frames = {
                        (str(row["video_id"]), int(row["keyframe_id"])) for row in rows
                        if coverage is None or row["video_id"] in coverage["shot"]
                    }
                    missing = expected_frames - set(segment.maps.reverse)
                    if missing:
                        raise ValueError(
                            f"Shot mapping misses {len(missing)} keyframes: {sorted(missing)[:5]}"
                        )
                if len(segment.records) != len(
                    load_indexable_segments(root, dataset, source)
                ):
                    if source != "asr" or coverage is not None:
                        raise ValueError(
                            f"{source}: incomplete index; all source segments must be embedded"
                        )
                    expected = len(load_indexable_segments(root, dataset, source))
                    print(
                        f"[WARN] {dataset}/asr: partial index accepted: "
                        f"{len(segment.records)}/{expected} segments indexed; "
                        f"{expected - len(segment.records)} without indexed embeddings",
                        flush=True,
                    )
            finally:
                segment.vectors._mmap.close()
                del segment


SOURCE_FILES = {
    "keyframe": ("map_data/map_keyframe", "*.csv"),
    "shot": ("map_data/map_shot", "*.csv"),
    "asr": ("asr", "*.json"),
    "object": ("objects", "*.json"),
    "ocr": ("ocr", "*.json"),
}


SOURCE_INPUTS = {
    "keyframe": ("map_keyframes", "keyframe_embeddings"),
    "shot": ("map_shot", "shot_embeddings"),
    "asr": ("asr", "asr_embeddings"),
    "object": ("object",),
    "ocr": ("ocr",),
}


def plan_additions(found, previous):
    """Pair artifacts by exact ID. Silence can have a transcript without vectors."""
    jobs = {}
    visual = set(previous["keyframe"])
    for kind, keys in SOURCE_INPUTS.items():
        ready = found.get(keys[0], set()) - previous[kind]
        if kind != "keyframe":
            ready &= visual
        if kind == "asr":
            jobs["asr"] = ready
            jobs["asr_embeddings"] = ready & found.get("asr_embeddings", set())
            continue
        for key in keys[1:]:
            ready &= found.get(key, set())
        jobs.update({key: ready for key in keys})
        if kind == "keyframe":
            visual.update(ready)
    return jobs


def checkpoint_coverage(root, dataset):
    return {source: {p.stem for p in (root / directory / dataset.upper()).glob(pattern)}
            for source, (directory, pattern) in SOURCE_FILES.items()}


def coverage_ranges(dataset, bounds, coverage):
    """Compact inclusive positions in the dataset catalog, preserving gaps."""
    catalog = video_ids(dataset, *bounds)
    result = {}
    for kind, present in coverage.items():
        runs = result[kind] = []
        for pos, video in enumerate(catalog, bounds[0]):
            if video in present:
                if runs and runs[-1][1] == pos - 1:
                    runs[-1][1] = pos
                else:
                    runs.append([pos, pos])
        if sum(b - a + 1 for a, b in runs) != len(present):
            raise ValueError(f"{kind}: unexpected videos outside checkpoint")
    return result


def expected_es(dataset, coverage):
    return {f"{name}_{dataset}" for kind, name in (("object", "objects"), ("ocr", "ocr"))
            if coverage[kind]}


def package_bundle(
    root, output, ranges, sources, elasticsearch, *, include_media=True, verify=True, checkpoint=False, excluded=None, partial_sources=False
):
    root, output = Path(root).resolve(), Path(output).resolve()
    coverage = {}
    if checkpoint:
        include_media = False
        if partial_sources:
            for d, bounds in ranges.items():
                coverage[d] = coverage_ranges(d, bounds, checkpoint_coverage(root, d))
        validate_checkpoint(root, ranges, sources, excluded, coverage)
    elif verify:
        validate_sources(root, ranges, sources, include_media=include_media)
        validate_indexes(root, ranges, sources)
    required = {name for d in coverage for name in expected_es(d, coverage[d])} if coverage else {
        f"{kind}_{d}" for d in ranges if sources for kind in ("ocr", "objects")
    }
    if elasticsearch["version"] != ES_VERSION or set(elasticsearch["indices"]) != required:
        raise ValueError(
            "Elasticsearch indexes differ from checkpoint coverage"
        )
    for dataset in ranges:
        counts = {}
        for path in (root / "map_data/map_keyframe" / dataset.upper()).glob("*.csv"):
            with path.open(encoding="utf-8-sig") as stream:
                counts[path.stem] = sum(1 for _ in csv.DictReader(stream))
        present = checkpoint_coverage(root, dataset) if coverage else {}
        for kind in ("ocr", "objects"):
            name = f"{kind}_{dataset}"
            if name in required:
                frames = sum(counts[v] for v in present.get(kind.rstrip("s"), counts))
                if elasticsearch["indices"][name] != frames:
                    raise ValueError(f"{name}: expected {frames} documents")
    files = {}
    paths = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.relative_to(root).parts[0] in KINDS
        and (
            include_media or p.relative_to(root).parts[0] not in {"keyframes", "videos"}
        )
    ]
    if checkpoint:
        paths = [p for p in paths if _checkpoint_file(p.relative_to(root))]
    if required and not any(p.relative_to(root).parts[0] == "elasticsearch_snapshot" for p in paths):
        raise FileNotFoundError("Missing prebuilt Elasticsearch snapshot repository")
    from src.retrieval.context_scoring import (
        SCORING_PROFILE,
        MISSING_CONTEXT_SCORE,
        DEFAULT_CONTEXT_TEMPERATURE,
    )

    manifest = {
        "runtime_scoring": {
            "profile": SCORING_PROFILE,
            "scale": [0, 1],
            "missing_context": MISSING_CONTEXT_SCORE,
            "context_temperature": DEFAULT_CONTEXT_TEMPERATURE,
        },
        "format": 2 if checkpoint else 1,
        "media_included": include_media,
        "faiss_version": faiss.__version__,
        "bundle_id": uuid.uuid4().hex,
        "ranges": ranges,
        "sources": sources,
        "visual_only": [] if sources or required else list(ranges),
        "coverage": coverage,
        "excluded": excluded or {},
        "elasticsearch": elasticsearch,
        "files": files,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".zip.partial")
    with zipfile.ZipFile(
        partial, "w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as bundle:
        for path in tqdm(sorted(paths), desc="Package prebuilt backend", unit="file"):
            if (
                path.is_symlink()
                or not path.resolve().is_relative_to(root)
                or path.name.endswith((".partial", ".tmp"))
            ):
                raise ValueError(f"Incomplete/unsafe bundle file: {path}")
            relative = path.relative_to(root).as_posix()
            checksum = hashlib.sha256()
            size = 0
            # Hash the bytes being written, without a separate full-file pass.
            with path.open("rb") as source, bundle.open(
                "data/" + relative, "w", force_zip64=True
            ) as target:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(block)
                    checksum.update(block)
                    size += len(block)
            files[relative] = {"size": size, "sha256": checksum.hexdigest()}
        payload = json.dumps(manifest, ensure_ascii=False, indent=2)
        bundle.writestr("data/" + MANIFEST, payload)
    (root / MANIFEST).write_text(payload, encoding="utf-8")
    partial.replace(output)
    return manifest


def verify_bundle(root):
    root = Path(root).resolve()
    manifest = load_manifest(root)
    for relative, spec in tqdm(
        manifest["files"].items(), desc="Verify prebuilt data", unit="file"
    ):
        parts = PurePosixPath(relative)
        target = (root / relative).resolve()
        if (
            parts.is_absolute()
            or ".." in parts.parts
            or "\\" in relative
            or not target.is_relative_to(root)
        ):
            raise ValueError("Unsafe bundle manifest path")
        if (
            not target.is_file()
            or target.stat().st_size != spec["size"]
            or digest(target) != spec["sha256"]
        ):
            raise ValueError(
                f"Bundle file missing/corrupt: {relative}; download the complete bundle again"
            )
    if manifest["format"] == 2:
        for dataset, bounds in manifest["ranges"].items():
            sources = [] if dataset in manifest.get("visual_only", []) else manifest["sources"]
            if dataset in manifest.get("coverage", {}):
                sources = [k for k in ("asr", "shot") if manifest["coverage"][dataset][k]]
            validate_checkpoint(root, {dataset: bounds}, sources, manifest.get("excluded"), manifest.get("coverage"))
        return manifest
    validate_sources(
        root,
        manifest["ranges"],
        manifest["sources"],
        include_media=manifest.get("media_included", True),
    )
    validate_indexes(root, manifest["ranges"], manifest["sources"])
    return manifest


def load_manifest(root):
    manifest = json.loads((Path(root) / MANIFEST).read_text(encoding="utf-8"))
    if (
        manifest.get("format") not in (1, 2)
        or not re.fullmatch("[0-9a-f]{32}", manifest.get("bundle_id", ""))
        or manifest["elasticsearch"]["version"] != ES_VERSION
        or manifest["elasticsearch"]["name"] != "retrieval"
        or not manifest["ranges"]
        or set(manifest["ranges"]) - {"v3c", "lhe", "mvk"}
        or not set(manifest.get("visual_only", [])) <= set(manifest["ranges"])
        or (not manifest.get("coverage") and "shot" not in manifest["sources"] and not (manifest["format"] == 2 and manifest["sources"] == [] and set(manifest.get("visual_only", [])) == set(manifest["ranges"])))
        or set(manifest["sources"]) - {"shot", "asr"}
    ):
        raise ValueError("Unsupported/incomplete hierarchical backend bundle")
    for dataset, (start, end) in manifest["ranges"].items():
        video_ids(dataset, start, end)
    expected = {
        f"{kind}_{d}" for d in manifest["ranges"] if d not in manifest.get("visual_only", [])
        and d not in manifest.get("coverage", {}) for kind in ("ocr", "objects")
    }
    for d, coverage in manifest.get("coverage", {}).items():
        if d not in manifest["ranges"] or set(coverage) != set(SOURCE_FILES):
            raise ValueError("Invalid checkpoint coverage")
        expected.update(expected_es(d, coverage))
    if set(manifest["elasticsearch"]["indices"]) != expected or not manifest["files"]:
        raise ValueError("Bundle lacks required Elasticsearch indexes/files")
    return manifest


def _checkpoint_file(path):
    if path.parts[0] == "embeddings":
        return path.name == "extraction.meta" and path.parts[:3] == (*Path(VECTOR_ROOT).parts, "shot")
    return path.parts[0] in {"database", "asr", "ocr", "objects", "map_data", "elasticsearch_snapshot"}


def validate_checkpoint(root, ranges, sources, excluded=None, coverage=None):
    """Check the portable runtime layout without requiring original vectors or pixels."""
    for dataset, bounds in ranges.items():
        expected = set(checkpoint_ids(dataset, *bounds, excluded))
        with (visual_folder(root, dataset) / "metadata.csv").open(encoding="utf-8-sig") as stream:
            actual = {r["video_id"] for r in csv.DictReader(stream)}
        if actual != expected:
            raise ValueError(f"Visual coverage differs: {sorted(actual ^ expected)[:10]}")
        if dataset in (coverage or {}):
            present = checkpoint_coverage(root, dataset)
            if present["keyframe"] != actual or any(ids - actual for ids in present.values()):
                raise ValueError("Source videos do not align with visual index")
            if coverage_ranges(dataset, bounds, present) != coverage[dataset]:
                raise ValueError("Source files differ from recorded coverage")
            if set(sources) != {k for k in ("shot", "asr") if present[k]}:
                raise ValueError("Segment sources differ from coverage")
            validate_indexes(root, {dataset: bounds}, sources, color=False, coverage=present)
            continue
        kinds = ["map_data/map_keyframe"]
        if sources:
            kinds.extend(["asr", "ocr", "objects", "map_data/map_shot"])
        for kind in kinds:
            ext = "*.csv" if kind.startswith("map_data") else "*.json"
            present = {p.stem for p in (root / kind / dataset.upper()).glob(ext)}
            if present != expected:
                raise ValueError(f"{kind} coverage differs: {sorted(expected ^ present)[:10]}")
    if not coverage:
        validate_indexes(root, ranges, sources, color=False)


def checkpoint_name(dataset, start, end):
    video_ids(dataset, start, end)
    if dataset.lower() in ("v3c", "mvk"):
        return f"{start:06d}-{end:06d}.zip"
    if dataset.lower() == "lhe":
        return f"LHE{start:02d}-LHE{end:02d}.zip"
    raise ValueError(dataset)


def checkpoint_groups(dataset, names):
    """Only adjacent, disjoint intervals can be published as a single range."""
    pattern = r"(\d{6})-(\d{6})\.zip" if dataset.lower() in ("v3c", "mvk") else r"LHE(\d{2})-LHE(\d{2})\.zip"
    groups = []
    for name in sorted(names):
        match = re.fullmatch(pattern, name)
        if not match:
            continue
        start, end = map(int, match.groups())
        checkpoint_name(dataset, start, end)
        if groups and start <= groups[-1][-1][1]:
            raise ValueError(f"Overlapping checkpoints: {groups[-1][-1][2]}, {name}")
        if not groups or start != groups[-1][-1][1] + 1:
            groups.append([])
        groups[-1].append((start, end, name))
    return groups


def merge_checkpoint_indexes(parts, root, dataset, *, visual_only=False, update=False):
    """Rebuild maps from CSV and concatenate caches in the exact metadata order."""
    from src.retrieval.segment_data import build_maps, fingerprint, load_indexable_segments
    upper = dataset.upper()
    if len(parts) < 2:
        raise ValueError("Expected at least two checkpoints")
    for part in parts:
        for prefix in ("asr", "ocr", "objects", "map_data", VECTOR_ROOT):
            for src in (part / prefix).rglob("*"):
                if not src.is_file() or src.name == "manifest.json":
                    continue
                if prefix == VECTOR_ROOT and src.name != "extraction.meta":
                    continue
                target = root / src.relative_to(part)
                if target.exists():
                    if update and prefix == "map_data" and digest(src) == digest(target):
                        continue
                    raise ValueError(f"Duplicate input {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
    if not visual_only:
        build_maps(root, dataset)
    for kind in (["keyframe"] if visual_only else ["keyframe", "shot", "asr"]):
        visual = kind == "keyframe"
        def folder(base):
            return visual_folder(base, dataset) if visual else base / INDEX_ROOT / kind / upper
        inputs = [folder(part) for part in parts if (folder(part) / "vectors_fp32.npy").is_file()]
        if not inputs:
            if not visual and not load_indexable_segments(root, dataset, kind):
                continue
            raise ValueError(f"No {kind} cache")
        output = folder(root)
        output.mkdir(parents=True, exist_ok=True)
        if len(inputs) == 1 and (visual or update):
            shutil.copytree(inputs[0], output, dirs_exist_ok=True)
            if not visual:
                path = output / "metadata.json"
                meta = json.loads(path.read_text(encoding="utf-8"))
                meta["source_hash"] = fingerprint(load_indexable_segments(root, dataset, kind))
                path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            continue
        filename = f"{kind}.faiss"
        if visual:
            config = yaml.safe_load((BACKEND / "configs/indexing.yaml").read_text(encoding="utf-8"))
            settings = {**config["index"], **config["datasets"]["available"][dataset]["index"]}
            index = faiss.IndexHNSWFlat(1024, settings["hnsw_m"], faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = settings["ef_construction"]
            index.hnsw.efSearch = settings["ef_search"]
        else:
            index = faiss.IndexFlatIP(1024)
        sizes = [len(np.load(f / "vectors_fp32.npy", mmap_mode="r")) for f in inputs]
        cache = np.lib.format.open_memmap(output / "vectors_fp32.npy", mode="w+",
                                          dtype="float32", shape=(sum(sizes), 1024))
        offset = 0
        meta = None
        header = None
        for folder_in, size in zip(inputs, sizes):
            vectors = np.load(folder_in / "vectors_fp32.npy", mmap_mode="r")
            for start in tqdm(range(0, size, 4096), desc=f"Merge {kind}"):
                batch = vectors[start:start + 4096]
                index.add(batch)
                cache[offset:offset + len(batch)] = batch
                offset += len(batch)
            if visual:
                with (folder_in / "metadata.csv").open(encoding="utf-8-sig", newline="") as src, \
                     (output / "metadata.csv").open("a", encoding="utf-8", newline="") as dst:
                    first = src.readline()
                    if header is None:
                        header = first
                        dst.write(header)
                    if first != header:
                        raise ValueError("Incompatible visual metadata")
                    shutil.copyfileobj(src, dst)
            else:
                incoming = json.loads((folder_in / "metadata.json").read_text(encoding="utf-8"))
                if meta is None:
                    meta = incoming
                else:
                    if any(meta[k] != incoming[k] for k in ("model", "engine")):
                        raise ValueError("Incompatible embedding models")
                    meta["records"].extend(incoming["records"])
                    if kind == "shot":
                        meta["shot_profiles"].update(incoming["shot_profiles"])
        if meta:
            meta["source_hash"] = fingerprint(load_indexable_segments(root, dataset, kind))
            (output / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        cache.flush()
        faiss.write_index(index, str(output / filename))
        del index, cache, vectors, batch


def join_host_checkpoints(roots, destination):
    """Link separate dataset checkpoints for one API, keeping ES repositories separate."""
    import os
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=False)
    combined = None
    for root in roots:
        manifest = load_manifest(root)
        if manifest["format"] != 2 or len(manifest["ranges"]) != 1:
            raise ValueError("Expected one dataset per checkpoint")
        dataset = next(iter(manifest["ranges"]))
        if combined is None:
            combined = copy.deepcopy(manifest)
            combined.update(bundle_id=uuid.uuid4().hex, ranges={}, files={}, repositories={}, visual_only=[], excluded={})
            combined["elasticsearch"]["indices"] = {}
            combined["coverage"] = {}
        if dataset in combined["ranges"] or any(
            manifest[k] != combined[k] for k in ("runtime_scoring", "faiss_version")
        ):
            raise ValueError("Overlapping or incompatible dataset checkpoints")
        combined["coverage"].update(manifest.get("coverage", {}))
        combined["ranges"].update(manifest["ranges"])
        combined["excluded"].update(manifest.get("excluded", {}))
        combined["elasticsearch"]["indices"].update(manifest["elasticsearch"]["indices"])
        if dataset in manifest.get("visual_only", []):
            combined["visual_only"].append(dataset)
        else:
            combined["sources"] = sorted(set(combined["sources"]) | set(manifest["sources"]))
            if manifest["elasticsearch"]["indices"]:
                combined["repositories"][dataset] = manifest["elasticsearch"]
        for relative, info in manifest["files"].items():
            src = (root / relative).resolve()
            if not src.is_relative_to(root.resolve()) or ".." in Path(relative).parts or Path(relative).is_absolute():
                raise ValueError("Unsafe checkpoint member")
            name = relative.replace("elasticsearch_snapshot/", f"elasticsearch_snapshot/{dataset}/", 1)
            dst = target / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            combined["files"][name] = info
    (target / MANIFEST).write_text(json.dumps(combined), encoding="utf-8")
    return combined
