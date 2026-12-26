"""Build Qwen vLLM segment indexes: python -m scripts.build_segment_data --dataset v3c."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tqdm.auto import tqdm

from src.retrieval.segment_data import (
    SegmentMaps,
    build_maps,
    fingerprint,
    load_segment_files,
)
from src.utils.config import resolve_data_path


def build_segment_indexes(
    data_root,
    dataset,
    sources=('asr', 'shot'),
    *,
    embeddings_root=None,
    model=None,
    batch_size=8,
    maps_only=False,
    fallback_tau=5.0,
    fallback_right_weight=2.0,
):
    from src.embedding_extraction.utils.similarity import (
        QWEN_EMBEDDING_DIMENSION as EMBEDDING_DIM,
        QWEN_MODEL_ID as MODEL_ID,
    )

    if model is not None and model != MODEL_ID:
        raise ValueError(f'Caption/ASR indexes must use {MODEL_ID} through vLLM')
    if batch_size < 1:
        raise ValueError('--batch-size must be positive')

    root = resolve_data_path(data_root)
    print('Mapping:', build_maps(root, dataset, fallback_tau, fallback_right_weight), flush=True)
    if maps_only:
        return

    import faiss
    import numpy as np
    from src.retrieval.indexer.faiss.vector_cache import build_vector_cache

    resolved_embeddings = resolve_data_path(embeddings_root) if embeddings_root is not None else None
    if 'shot' in sources and resolved_embeddings is None:
        raise ValueError('Shot vectors must be precomputed; do not embed shot identifiers as text')
    encoder = None
    if resolved_embeddings is None:
        from src.embedding_extraction.models.backends.qwen_vllm import QwenVllmEncoder
        encoder = QwenVllmEncoder()
    try:
        for source in sources:
            source_files = list(load_segment_files(root, dataset, source))
            profiles = {}
            if source == 'shot':
                from src.retrieval.segment_data import read_shot_profile
                profiles = {video_id: read_shot_profile(resolved_embeddings/'shot'/dataset.upper()/video_id)
                            for video_id, _ in source_files}
            if source in ('caption', 'shot'):
                all_records = [record for _, file_records in source_files for record in file_records]
                maps = SegmentMaps(root, dataset, source, all_records)
                source_files = [(video_id, [record for record in file_records
                                            if maps.forward.get(record['segment_id'])])
                                for video_id, file_records in source_files]
            source_files = [(video_id, file_records) for video_id, file_records in source_files
                            if file_records]
            if not any(file_records for _, file_records in source_files):
                print(f'{source}: no indexable documents; skipped', flush=True)
                continue

            all_indexable_records = [record for _, file_records in source_files for record in file_records]
            records = []
            index = faiss.IndexFlatIP(EMBEDDING_DIM)
            if resolved_embeddings is not None:
                artifact_root = resolved_embeddings / source / dataset.upper()
                total_videos = len(source_files)
                add_batch_size = max(batch_size, 4096)

                def load_video_vectors(item):
                    video_id, file_records = item
                    if not file_records:
                        return video_id, [], None, []
                    video_vector_dir = artifact_root / video_id
                    loaded_records, loaded_vectors, skipped = [], [], []
                    uniform = True
                    for record in file_records:
                        segment_number = int(record['segment_id'].rsplit(':', 1)[-1])
                        vector_path = video_vector_dir / f'{segment_number:06d}.npy'
                        try:
                            vector = np.load(vector_path, allow_pickle=False)
                        except (OSError, ValueError, EOFError) as exc:
                            skipped.append(f'{source}: skip segment {record["segment_id"]}: {exc}')
                            continue
                        if vector.shape != (EMBEDDING_DIM,):
                            skipped.append(f'{source}: skip segment {record["segment_id"]}: invalid vector shape/content: {vector.shape}')
                            uniform = False
                            continue
                        loaded_records.append(record)
                        loaded_vectors.append(vector.astype(np.float32, copy=False))
                    if not loaded_vectors:
                        return video_id, [], None, skipped
                    matrix = np.asarray(loaded_vectors, dtype=np.float32)
                    if uniform:
                        finite = np.isfinite(matrix).all(axis=1)
                        norms = np.linalg.norm(matrix, axis=1)
                        valid_mask = finite & np.isclose(norms, 1.0, atol=1e-3, rtol=0)
                        if valid_mask.all():
                            return video_id, loaded_records, matrix, skipped
                        valid_records = []
                        valid_indices = []
                        for idx, (rec, ok) in enumerate(zip(loaded_records, valid_mask)):
                            if ok:
                                valid_records.append(rec)
                                valid_indices.append(idx)
                            elif not finite[idx]:
                                skipped.append(f'{source}: skip segment {rec["segment_id"]}: invalid vector shape/content: ({EMBEDDING_DIM},)')
                            else:
                                skipped.append(f'{source}: skip segment {rec["segment_id"]}: vector is not normalized')
                        return video_id, valid_records, matrix[valid_indices] if valid_indices else None, skipped
                    finite = np.isfinite(matrix).all(axis=1)
                    norms = np.linalg.norm(matrix, axis=1)
                    valid_mask = finite & np.isclose(norms, 1.0, atol=1e-3, rtol=0)
                    valid_records = [rec for rec, ok in zip(loaded_records, valid_mask) if ok]
                    for idx, (rec, ok) in enumerate(zip(loaded_records, valid_mask)):
                        if not ok:
                            skipped.append(f'{source}: skip segment {rec["segment_id"]}: invalid vector shape/content or not normalized')
                    return video_id, valid_records, matrix[valid_mask] if valid_records else None, skipped

                pending_arrays, pending_count = [], 0
                with ThreadPoolExecutor(max_workers=8) as executor, tqdm(
                    total=total_videos,
                    desc=f'{dataset}/{source}: Load/add FAISS',
                    unit='video',
                    mininterval=1.0,
                ) as progress:
                    for video_id, valid_records, matrix, skipped in executor.map(load_video_vectors, source_files):
                        for msg in skipped:
                            tqdm.write(msg)
                        if matrix is not None:
                            pending_arrays.append(matrix)
                            pending_count += len(valid_records)
                            records.extend(valid_records)
                            if pending_count >= add_batch_size:
                                batch_matrix = pending_arrays[0] if len(pending_arrays) == 1 else np.vstack(pending_arrays)
                                index.add(np.ascontiguousarray(batch_matrix, dtype=np.float32))
                                pending_arrays, pending_count = [], 0
                        progress.set_postfix(segments=len(records), refresh=False)
                        progress.update()
                if pending_arrays:
                    batch_matrix = pending_arrays[0] if len(pending_arrays) == 1 else np.vstack(pending_arrays)
                    index.add(np.ascontiguousarray(batch_matrix, dtype=np.float32))
                    pending_arrays, pending_count = [], 0
            else:
                completed = 0
                for video_id, file_records in source_files:
                    if not file_records:
                        continue
                    for offset in range(0, len(file_records), batch_size):
                        batch = file_records[offset:offset + batch_size]
                        encoded = encoder.encode_text([record['text'] for record in batch])
                        vectors = np.asarray(encoded.detach().cpu().numpy(), dtype=np.float32)
                        index.add(np.ascontiguousarray(vectors))
                        records.extend(batch)
                        completed += len(batch)
                        print(f'{source}: embedded/indexed {completed}', flush=True)
            if index.ntotal != len(records):
                raise RuntimeError(f'{source} FAISS/metadata row mismatch: {index.ntotal} != {len(records)}')
            if not records:
                raise RuntimeError(f'{source}: no valid {EMBEDDING_DIM}-dimensional vectors; convert legacy files before building')
            folder = (root / 'database' / 'faiss_qwen3_vl_embedding_2b_vllm'
                      / source / dataset.upper())
            folder.mkdir(parents=True, exist_ok=True)
            index_path = folder / f'{source}.faiss'
            temporary_index_path = folder / f'{source}.faiss.tmp'
            print(f'{source}: writing FAISS index ({index.ntotal} vectors)...', flush=True)
            faiss.write_index(index, str(temporary_index_path))
            temporary_index_path.replace(index_path)
            print(f'{source}: writing metadata.json ({len(records)} records)...', flush=True)
            (folder / 'metadata.json.tmp').write_text(json.dumps({
                'model': MODEL_ID, 'engine': 'vllm', 'source_hash': fingerprint(all_indexable_records),
                'records': records,
                **({'shot_profiles': profiles} if source == 'shot' else {}),
            }, ensure_ascii=False), encoding='utf-8')
            (folder / 'metadata.json.tmp').replace(folder / 'metadata.json')

            cache_path = folder / 'vectors_fp32.npy'
            temporary_cache_path = folder / 'vectors_fp32.npy.tmp'
            print(f'{source}: building FP32 vector cache...', flush=True)
            build_vector_cache(index_path, temporary_cache_path, np.dtype(np.float32),
                               batch_size=50_000, normalize=False)
            temporary_cache_path.replace(cache_path)
            print(f'{source}: {len(records)} Qwen vLLM documents -> {folder}', flush=True)
    finally:
        if encoder is not None:
            encoder.close()


def main():
    from src.embedding_extraction.utils.similarity import QWEN_MODEL_ID as MODEL_ID

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['v3c', 'lhe', 'mvk'], required=True)
    parser.add_argument('--data-root', type=Path, default=Path('../data'))
    parser.add_argument('--model', default=MODEL_ID)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--sources', nargs='+', choices=['asr', 'caption', 'shot'], default=['asr', 'shot'])
    parser.add_argument('--embeddings-root', type=Path,
                        help='Qwen root relative to backend/ (or absolute), containing <source>/<DATASET>/<video_id>/<segment_number>.npy vectors')
    parser.add_argument('--maps-only', action='store_true')
    parser.add_argument('--fallback-tau', type=float, default=5.)
    parser.add_argument('--fallback-right-weight', type=float, default=2.)
    args = parser.parse_args()
    try:
        build_segment_indexes(
            args.data_root,
            args.dataset,
            args.sources,
            embeddings_root=args.embeddings_root,
            model=args.model,
            batch_size=args.batch_size,
            maps_only=args.maps_only,
            fallback_tau=args.fallback_tau,
            fallback_right_weight=args.fallback_right_weight,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
