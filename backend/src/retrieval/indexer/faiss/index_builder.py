from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
import shutil
import tempfile

import faiss
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from src.utils.config import BACKEND_ROOT, METADATA_PATH_COLUMNS, portable_data_path


IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
	norms = np.linalg.norm(matrix, axis=1, keepdims=True)
	return matrix / np.clip(norms, 1e-12, None)


def collect_embedding_files(embeddings_root: str | Path) -> list[Path]:
	embeddings_root = Path(embeddings_root)

	if not embeddings_root.exists():
		raise FileNotFoundError(f"Embeddings root not found: {embeddings_root}")

	# Shared Qwen storage also contains source-specific ASR/caption trees.
	# The visual index builder must only ingest dataset/video/frame vectors.
	return sorted(path for path in embeddings_root.rglob("*.npy")
				  if path.relative_to(embeddings_root).parts[0].casefold() not in {"asr", "caption", "shot"})


def parse_keyframe_stem(stem: str) -> dict:
	if stem.isdigit():
		return {
			"source_name": stem,
			"keyframe_id_int": int(stem),
			"keyframe_id_str": stem.zfill(6),
			"frame_idx_from_name": None,
		}

	match = re.search(r"debug_(\d+)_frame_(\d+)", stem)

	if match:
		keyframe_id = int(match.group(1))
		frame_idx = int(match.group(2))

		return {
			"source_name": stem,
			"keyframe_id_int": keyframe_id,
			"keyframe_id_str": f"{keyframe_id:06d}",
			"frame_idx_from_name": frame_idx,
		}

	numbers = re.findall(r"\d+", stem)

	if numbers:
		keyframe_id = int(numbers[0])
		frame_idx = int(numbers[-1]) if len(numbers) > 1 else None

		return {
			"source_name": stem,
			"keyframe_id_int": keyframe_id,
			"keyframe_id_str": f"{keyframe_id:06d}",
			"frame_idx_from_name": frame_idx,
		}

	raise ValueError(f"Cannot parse keyframe stem: {stem}")


def parse_embedding_path(embedding_path: Path, embeddings_root: Path):
	rel = embedding_path.relative_to(embeddings_root)

	if len(rel.parts) < 3:
		raise ValueError(f"Invalid embedding path: {embedding_path}")

	dataset = rel.parts[0]
	video_id = rel.parts[1]
	parsed = parse_keyframe_stem(embedding_path.stem)

	return dataset, video_id, parsed


def find_map_path(map_root: Path, dataset: str, video_id: str) -> Path:
	return map_root / dataset / f"{video_id}.csv"


def find_keyframe_path(
	keyframes_root: Path,
	dataset: str,
	video_id: str,
	parsed: dict,
	image_names: set[str] | None = None,
) -> Path:
	video_dir = keyframes_root / dataset / video_id

	candidate_names = [
		parsed["source_name"],
		parsed["keyframe_id_str"],
		str(parsed["keyframe_id_int"]),
	]

	for name in candidate_names:
		for ext in IMAGE_EXTENSIONS:
			path = video_dir / f"{name}{ext}"
			found = os.path.normcase(path.name) in image_names if image_names is not None else path.exists()
			if found:
				return path

	return video_dir / f"{parsed['keyframe_id_str']}.jpg"


def normalize_map_df(df: pd.DataFrame, video_id: str) -> pd.DataFrame:
	df = df.copy()

	if "keyframe_id" not in df.columns and "idx" in df.columns:
		df["keyframe_id"] = df["idx"]

	if "timestamp_sec" not in df.columns and "timestamp" in df.columns:
		df["timestamp_sec"] = df["timestamp"]

	if "video_id" not in df.columns:
		df["video_id"] = video_id

	return df


def load_map_row(
	map_path: Path,
	video_id: str,
	parsed: dict,
	map_cache: dict | None = None,
) -> dict:
	key = (map_path, video_id)
	if map_cache is not None and key in map_cache:
		by_id, by_frame = map_cache[key]
		return by_id.get(parsed["keyframe_id_int"], by_frame.get(parsed.get("frame_idx_from_name"), {}))
	if not map_path.exists():
		return {}

	df = pd.read_csv(map_path, dtype={"video_id": str})

	if df.empty:
		return {}

	df = normalize_map_df(df, video_id)

	df = df[df["video_id"].astype(str) == str(video_id)]

	if df.empty:
		return {}

	keyframe_id = parsed["keyframe_id_int"]
	frame_idx = parsed.get("frame_idx_from_name")

	if map_cache is not None:
		by_id, by_frame = {}, {}
		for row in df.to_dict(orient="records"):
			if "keyframe_id" in row:
				by_id.setdefault(int(row["keyframe_id"]), row)
			if "frame_idx" in row and pd.notna(row["frame_idx"]):
				by_frame.setdefault(int(row["frame_idx"]), row)
		map_cache.clear()  # Paths are sorted by video; bound memory to one map.
		map_cache[key] = (by_id, by_frame)
		return by_id.get(keyframe_id, by_frame.get(frame_idx, {}))

	if "keyframe_id" in df.columns:
		rows = df[df["keyframe_id"].astype(int) == int(keyframe_id)]

		if not rows.empty:
			return rows.iloc[0].to_dict()

	if frame_idx is not None and "frame_idx" in df.columns:
		rows = df[df["frame_idx"].astype(int) == int(frame_idx)]

		if not rows.empty:
			return rows.iloc[0].to_dict()

	return {}


def build_matrix_and_metadata(
	embeddings_root: str | Path,
	keyframes_root: str | Path,
	map_keyframes_root: str | Path,
	collection: str | None = None,
	source_groups: list[str] | None = None,
	video_ids: list[str] | None = None,
	_paths: list[Path] | None = None,
	_show_progress: bool = True,
):
	embeddings_root = Path(embeddings_root)
	keyframes_root = Path(keyframes_root)
	map_root = Path(map_keyframes_root)
	embeddings_root = embeddings_root if embeddings_root.is_absolute() else BACKEND_ROOT / embeddings_root
	keyframes_root = keyframes_root if keyframes_root.is_absolute() else BACKEND_ROOT / keyframes_root
	map_root = map_root if map_root.is_absolute() else BACKEND_ROOT / map_root

	embedding_paths = _paths if _paths is not None else collect_embedding_files(embeddings_root)
	if source_groups:
		allowed = {group.casefold() for group in source_groups}
		embedding_paths = [path for path in embedding_paths
			if path.relative_to(embeddings_root).parts[0].casefold() in allowed]
	if video_ids is not None:
		selected = set(video_ids)
		embedding_paths = [path for path in embedding_paths
						   if path.relative_to(embeddings_root).parts[1] in selected]

	if not embedding_paths:
		raise RuntimeError(f"No embedding files found in: {embeddings_root} for source groups {source_groups}")

	vectors = []
	records = []
	map_cache = {}
	current_video = None
	image_names = set()

	for embedding_path in tqdm(embedding_paths, desc="Load embeddings", unit="file", disable=not _show_progress):
		dataset, video_id, parsed = parse_embedding_path(
			embedding_path=embedding_path,
			embeddings_root=embeddings_root,
		)
		if (dataset, video_id) != current_video:
			current_video = (dataset, video_id)
			video_dir = keyframes_root / dataset / video_id
			image_names = {os.path.normcase(p.name) for p in video_dir.iterdir()} if video_dir.is_dir() else set()

		embedding = np.load(embedding_path).astype(np.float32).reshape(-1)
		vectors.append(embedding)

		map_path = find_map_path(
			map_root=map_root,
			dataset=dataset,
			video_id=video_id,
		)

		keyframe_path = find_keyframe_path(
			keyframes_root=keyframes_root,
			dataset=dataset,
			video_id=video_id,
			parsed=parsed,
			image_names=image_names,
		)

		map_row = load_map_row(
			map_path=map_path,
			video_id=video_id,
			parsed=parsed,
			map_cache=map_cache,
		)

		records.append({
			"collection": str(collection).lower() if collection else None,
			"dataset": dataset,
			"video_id": video_id,
			"keyframe_id": parsed["keyframe_id_str"],
			"keyframe_id_int": parsed["keyframe_id_int"],
			"source_name": parsed["source_name"],
			"frame_idx": map_row.get("frame_idx", parsed.get("frame_idx_from_name")),
			"timestamp_sec": map_row.get("timestamp_sec", None),
			"fps": map_row.get("fps", None),
			"keyframe_path": str(keyframe_path),
			"embedding_path": str(embedding_path),
			"map_path": str(map_path),
		})

	matrix = np.vstack(vectors).astype(np.float32)
	metadata = pd.DataFrame(records)

	return matrix, metadata


def create_faiss_index(
	matrix: np.ndarray,
	metric: str = "cosine",
	index_type: str = "hnsw",
	hnsw_m: int = 64,
	ef_construction: int = 320,
	ef_search: int = 512,
):
	"""Build Flat or HNSW index. Cosine uses normalized vectors + inner product."""
	if matrix.ndim != 2:
		raise ValueError(f"Matrix must be 2D, got shape={matrix.shape}")
	matrix = np.ascontiguousarray(matrix, dtype=np.float32)
	if not matrix.size or not np.isfinite(matrix).all():
		raise ValueError("Embedding matrix must be non-empty and contain only finite values")
	if np.any(np.linalg.norm(matrix, axis=1) <= 1e-12):
		raise ValueError("Embedding matrix contains zero vectors")
	dim = matrix.shape[1]
	metric_name = str(metric).lower()
	metric_type = faiss.METRIC_INNER_PRODUCT if metric_name == "cosine" else faiss.METRIC_L2
	if metric_name == "cosine":
		faiss.normalize_L2(matrix)
	elif metric_name != "l2":
		raise ValueError(f"Unsupported metric: {metric}")

	if str(index_type).lower() == "hnsw":
		index = faiss.IndexHNSWFlat(dim, int(hnsw_m), metric_type)
		index.hnsw.efConstruction = int(ef_construction)
		index.hnsw.efSearch = int(ef_search)
	elif str(index_type).lower() == "flat":
		index = faiss.IndexFlatIP(dim) if metric_type == faiss.METRIC_INNER_PRODUCT else faiss.IndexFlatL2(dim)
	else:
		raise ValueError(f"Unsupported index_type: {index_type}")

	batch_size = 10_000
	with tqdm(total=len(matrix), desc="Build FAISS index", unit="vector") as progress:
		for start in range(0, len(matrix), batch_size):
			batch = matrix[start:start + batch_size]
			index.add(batch)
			progress.update(len(batch))
	return index


def save_faiss_index(
	index,
	metadata: pd.DataFrame,
	output_dir: str | Path,
	index_name: str,
	metadata_name: str,
	backend_root: Path | None = None,
):
	root = Path(backend_root or BACKEND_ROOT)
	output_dir = Path(output_dir)
	if not output_dir.is_absolute():
		output_dir = root / output_dir
	output_dir.mkdir(parents=True, exist_ok=True)

	index_path = output_dir / index_name
	metadata_path = output_dir / metadata_name

	faiss.write_index(index, str(index_path))
	persisted = metadata.copy()
	for column in METADATA_PATH_COLUMNS:
		if column in persisted:
			persisted[column] = persisted[column].map(
				lambda value: portable_data_path(value, root) if pd.notna(value) and str(value).strip() else value
			)
	persisted.to_csv(metadata_path, index=False, encoding="utf-8-sig")

	return index_path, metadata_path


def available_memory_bytes() -> int | None:
	"""Best-effort Linux/Colab available RAM, including container limits."""
	limits = []
	try:
		for line in Path('/proc/meminfo').read_text().splitlines():
			if line.startswith('MemAvailable:'):
				limits.append(int(line.split()[1]) * 1024)
	except (OSError, ValueError):
		pass
	for limit_name, used_name in (
		('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
		('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes'),
	):
		try:
			limit = int(Path(limit_name).read_text().strip())
			used = int(Path(used_name).read_text().strip())
			limits.append(max(0, limit - used))
		except (OSError, ValueError):
			pass
	return min(limits) if limits else None


def build_faiss_artifacts(embeddings_root, keyframes_root, map_keyframes_root,
		output_dir, index_cfg, collection=None, source_groups=None, video_ids=None,
		batch_size=1024, backend_root=None, memory_budget_bytes=None):
	"""Build FAISS + CSV + normalized FP32 cache without a full source matrix.

	Only one bounded batch and one video's file inventory are materialized.
	The FAISS index itself still needs RAM; reject clearly oversized builds.
	"""
	root = Path(backend_root or BACKEND_ROOT)
	def absolute(value):
		path = Path(value)
		return path if path.is_absolute() else root / path
	embeddings_root = absolute(embeddings_root)
	output = absolute(output_dir)
	if batch_size < 1:
		raise ValueError('batch_size must be positive')
	if not embeddings_root.is_dir():
		raise FileNotFoundError(embeddings_root)
	allowed = {v.casefold() for v in source_groups} if source_groups else None
	selected = set(video_ids) if video_ids is not None else None
	folders = []
	for group in sorted(embeddings_root.iterdir()):
		if not group.is_dir() or group.name.casefold() in {'asr', 'caption'}:
			continue
		if allowed is not None and group.name.casefold() not in allowed:
			continue
		for video in sorted(group.iterdir()):
			if video.is_dir() and (selected is None or video.name in selected):
				folders.append(video)
	with ThreadPoolExecutor(max_workers=8) as executor:
		counts = list(tqdm(
			executor.map(lambda folder: (folder, sum(1 for _ in folder.glob('*.npy'))), folders),
			total=len(folders), desc='Count embedding files', unit='video'))
	counts = [(folder, count) for folder, count in counts if count]
	total = sum(count for _, count in counts)
	if not total:
		raise RuntimeError('No embedding files for the selected scope')
	first = next(counts[0][0].glob('*.npy'))
	dimension = int(np.load(first, allow_pickle=False).size)
	if dimension < 1:
		raise ValueError(f'Empty embedding: {first}')
	expected_dimension = index_cfg.get('expected_dimension')
	if expected_dimension is not None and dimension != int(expected_dimension):
		raise ValueError(f'Expected {expected_dimension}-dimensional source files, got {dimension}. Convert old vectors before building.')
	kind = str(index_cfg.get('type', 'hnsw')).lower()
	metric = str(index_cfg.get('metric', 'cosine')).lower()
	m = int(index_cfg.get('hnsw_m', 64))
	index_bytes = total * (dimension * 4 + (8 * m + 192 if kind == 'hnsw' else 0))
	# Allow for index capacity growth, temporary batches and Python overhead.
	estimated_ram = int(index_bytes * 1.5) + min(batch_size, total) * dimension * 4 * 5 + 256 * 2**20
	budget = memory_budget_bytes if memory_budget_bytes is not None else available_memory_bytes()
	print(f'[BUILD] {total:,} vectors x {dimension} | batch={batch_size} | estimated RAM={estimated_ram/2**30:.2f} GiB', flush=True)
	if budget is not None:
		print(f'[BUILD] available RAM={budget/2**30:.2f} GiB', flush=True)
		if estimated_ram > budget:
			raise MemoryError('FAISS index is too large for available RAM even with batch loading. '
				'Reduce the selected video range or use a runtime with more RAM; index settings were not changed.')
	output.mkdir(parents=True, exist_ok=True)
	required_disk = index_bytes + total * dimension * 4 + total * 1024 + 256 * 2**20
	if required_disk > shutil.disk_usage(output).free:
		raise OSError('Insufficient disk for staged FAISS, metadata and FP32 cache')
	names = (index_cfg.get('index_name', 'keyframe.faiss'),
		index_cfg.get('metadata_name', 'metadata.csv'), 'vectors_fp32.npy')
	if any(Path(name).name != name for name in names) or len(set(names)) != 3:
		raise ValueError('Artifact names must be distinct filenames')
	index = None
	written = 0
	abs_keyframes_root = absolute(keyframes_root)
	abs_map_keyframes_root = absolute(map_keyframes_root)

	def _iter_chunks():
		for folder, expected in counts:
			paths = sorted(folder.glob('*.npy'))
			if len(paths) != expected:
				raise RuntimeError(f'Source changed during build: {folder}')
			for start in range(0, len(paths), batch_size):
				yield folder, paths[start:start+batch_size]

	def _load_batch(item):
		folder, chunk = item
		batch, metadata = build_matrix_and_metadata(
			embeddings_root, abs_keyframes_root, abs_map_keyframes_root,
			collection=collection, _paths=chunk, _show_progress=False)
		if batch.shape[1] != dimension or not np.isfinite(batch).all() or np.any(np.linalg.norm(batch, axis=1) <= 1e-12):
			raise ValueError(f'Invalid vector batch in {folder}')
		return batch, metadata

	with tempfile.TemporaryDirectory(prefix='.faiss-build-', dir=output) as temporary:
		stage = Path(temporary)
		cache = np.lib.format.open_memmap(stage / names[2], mode='w+', dtype=np.float32,
			shape=(total, dimension))
		try:
			max_in_flight = 16
			last_flush = 0
			chunk_iter = _iter_chunks()
			pending = deque()
			with (stage / names[1]).open('w', encoding='utf-8-sig', newline='') as stream, \
				tqdm(total=total, desc='Load/add FAISS + save cache', unit='vector') as progress, \
				ThreadPoolExecutor(max_workers=8) as executor:
				def _refill():
					while len(pending) < max_in_flight:
						try:
							item = next(chunk_iter)
						except StopIteration:
							break
						pending.append(executor.submit(_load_batch, item))
				_refill()
				while pending:
					batch, metadata = pending.popleft().result()
					_refill()
					if index is None:
						index = create_faiss_index(batch, metric=metric, index_type=kind,
							hnsw_m=m, ef_construction=index_cfg.get('ef_construction', 320),
							ef_search=index_cfg.get('ef_search', 512))
					else:
						if metric == 'cosine':
							faiss.normalize_L2(batch)
						index.add(batch)
					cache[written:written+len(batch)] = batch
					if index_cfg.get("keyframe_format") == "webp":
						metadata["keyframe_path"] = metadata["keyframe_path"].map(
							lambda path: str(Path(path).with_suffix(".webp")))
					for column in METADATA_PATH_COLUMNS:
						metadata[column] = metadata[column].map(lambda value: portable_data_path(value, root))
					metadata.to_csv(stream, index=False, header=written == 0)
					written += len(batch)
					progress.update(len(batch))
					del batch, metadata
					if written - last_flush >= 50_000:
						cache.flush()
						last_flush = written
				cache.flush()
			if written != total or index.ntotal != total:
				raise RuntimeError('Source/index/cache row count changed during build')
			print('[BUILD] Writing FAISS index to disk...', flush=True)
			faiss.write_index(index, str(stage / names[0]))
		finally:
			cache.flush()
			cache._mmap.close()
			del cache, index
		for name in names:
			os.replace(stage / name, output / name)
	print('[BUILD] Saved FAISS + relative metadata + FP32 cache', flush=True)
	return dict(index_path=output/names[0], metadata_path=output/names[1],
		vector_cache_path=output/names[2], vectors=total, dimension=dimension,
		estimated_ram_bytes=estimated_ram)

