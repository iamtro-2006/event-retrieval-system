"""Build Qwen vLLM segment indexes: python -m scripts.build_segment_data --dataset v3c."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from src.retrieval.segment_data import (
    SegmentMaps,
    build_maps,
    fingerprint,
    load_segment_files,
)
from src.utils.config import resolve_data_path


def main():
    from src.embedding_extraction.utils.similarity import (
        QWEN_EMBEDDING_DIMENSION as EMBEDDING_DIM,
        QWEN_MODEL_ID as MODEL_ID,
    )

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
    if args.model != MODEL_ID:
        parser.error(f'Caption/ASR indexes must use {MODEL_ID} through vLLM')
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')

    root = resolve_data_path(args.data_root)
    print('Mapping:', build_maps(root, args.dataset, args.fallback_tau, args.fallback_right_weight), flush=True)
    if args.maps_only:
        return

    import faiss
    import numpy as np
    from src.retrieval.indexer.faiss.vector_cache import build_vector_cache

    embeddings_root = resolve_data_path(args.embeddings_root) if args.embeddings_root is not None else None
    if 'shot' in args.sources and embeddings_root is None:
        parser.error('Shot vectors must be precomputed; do not embed shot identifiers as text')
    encoder = None
    if embeddings_root is None:
        from src.embedding_extraction.models.backends.qwen_vllm import QwenVllmEncoder
        encoder = QwenVllmEncoder()
    try:
        for source in args.sources:
            source_files = list(load_segment_files(root, args.dataset, source))
            profiles = {}
            if source == 'shot':
                from src.retrieval.segment_data import read_shot_profile
                profiles = {video_id: read_shot_profile(embeddings_root/'shot'/args.dataset.upper()/video_id)
                            for video_id, _ in source_files}
            if source in ('caption', 'shot'):
                all_records = [record for _, file_records in source_files for record in file_records]
                maps = SegmentMaps(root, args.dataset, source, all_records)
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
            if embeddings_root is not None:
                artifact_root = embeddings_root / source / args.dataset.upper()
                total_videos = len(source_files)
                add_batch_size = max(args.batch_size, 4096)

                def load_video_vectors(item):
                    video_id, file_records = item
                    if not file_records:
                        return video_id, [], None, []
                    video_vector_dir = artifact_root / video_id
                    valid_records, valid_vectors, skipped = [], [], []
                    for record in file_records:
                        segment_number = int(record['segment_id'].rsplit(':', 1)[-1])
                        vector_path = video_vector_dir / f'{segment_number:06d}.npy'
                        try:
                            vector = np.load(vector_path, allow_pickle=False)
                            if vector.shape != (EMBEDDING_DIM,) or not np.isfinite(vector).all():
                                raise ValueError(f'invalid vector shape/content: {vector.shape}')
                            if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-3, rtol=0):
                                raise ValueError('vector is not normalized')
                        except (OSError, ValueError, EOFError) as exc:
                            skipped.append(f'{source}: skip segment {record["segment_id"]}: {exc}')
                            continue
                        valid_records.append(record)
                        valid_vectors.append(vector.astype(np.float32, copy=False))
                    matrix = np.asarray(valid_vectors, dtype=np.float32) if valid_vectors else None
                    return video_id, valid_records, matrix, skipped

                pending_arrays, pending_count = [], 0
                log_every = 1 if total_videos <= 50 else 1000
                print(f'{source}: loading vectors for {total_videos} videos (batch={add_batch_size}, workers=8)...', flush=True)
                with ThreadPoolExecutor(max_workers=8) as executor:
                    for done_videos, (video_id, valid_records, matrix, skipped) in enumerate(
                        executor.map(load_video_vectors, source_files), 1
                    ):
                        for msg in skipped:
                            print(msg, flush=True)
                        if matrix is not None:
                            pending_arrays.append(matrix)
                            pending_count += len(valid_records)
                            records.extend(valid_records)
                            if pending_count >= add_batch_size:
                                batch_matrix = pending_arrays[0] if len(pending_arrays) == 1 else np.vstack(pending_arrays)
                                index.add(np.ascontiguousarray(batch_matrix, dtype=np.float32))
                                pending_arrays, pending_count = [], 0
                        if done_videos % log_every == 0 or done_videos == total_videos:
                            if total_videos <= 50:
                                print(f'{source}: added {video_id} ({len(valid_records)} valid segments)', flush=True)
                            else:
                                print(f'{source}: progress {done_videos}/{total_videos} videos ({len(records)} segments)', flush=True)
                if pending_arrays:
                    batch_matrix = pending_arrays[0] if len(pending_arrays) == 1 else np.vstack(pending_arrays)
                    index.add(np.ascontiguousarray(batch_matrix, dtype=np.float32))
                    pending_arrays, pending_count = [], 0
            else:
                completed = 0
                for video_id, file_records in source_files:
                    if not file_records:
                        continue
                    for offset in range(0, len(file_records), args.batch_size):
                        batch = file_records[offset:offset + args.batch_size]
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
                      / source / args.dataset.upper())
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


if __name__ == '__main__':
    main()
