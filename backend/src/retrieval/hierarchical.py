"""Mapped text retrieval and two-direction keyframe ranking. No visual inspection."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from src.embedding_extraction.utils.similarity import QWEN_EMBEDDING_DIMENSION

from src.retrieval.segment_data import (
    SegmentMaps, fingerprint, load_indexable_segments, load_segments,
)
from src.retrieval.retriever.common.candidate_filter import video_ids_context, frame_keys_context, frame_allowed

from src.retrieval.context_scoring import (
    unit_scores, normalized_weights, pool_context,
    DEFAULT_CONTEXT_TEMPERATURE, SCORING_PROFILE,
)

log = logging.getLogger(__name__)
QWEN_MODEL_ID = 'Qwen/Qwen3-VL-Embedding-2B'


def weighted_scores(matrix, weights=None, operation='weighted'):
    values = unit_scores(matrix)
    w = normalized_weights(weights, len(values))
    if operation == 'and':
        return np.exp((np.log(np.maximum(values, 1e-8)) * w[:, None]).sum(axis=0))
    return w @ values


class SegmentIndex:
    def __init__(self, root, dataset, source):
        import faiss
        folder = (root / 'database' / 'faiss_qwen3_vl_embedding_2b_vllm'
                  / source / dataset.upper())
        meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        if source == 'shot':
            from src.retrieval.segment_data import SUPPORTED_SHOT_PROFILES, read_shot_profile
            declared = meta.get('shot_profiles')
            videos = {r['video_id'] for r in meta['records']}
            if declared is None:
                profile = meta.get('shot_profile')
                if profile not in SUPPORTED_SHOT_PROFILES:
                    raise RuntimeError('Unsupported shot index profile')
                declared = {video: profile for video in videos}
            for video in videos:
                profile = read_shot_profile(root/'embeddings/embeddings_qwen3_vl_embedding_2b_vllm/shot'/dataset.upper()/video)
                if declared.get(video) != profile:
                    raise RuntimeError(f'{video}: shot index/artifact profiles differ')
        self.records = meta['records']
        source_records = list(load_segments(root, dataset, source))
        source_hash = fingerprint(source_records)
        if source in ('caption', 'shot') and source_records:
            maps = SegmentMaps(root, dataset, source, source_records, source_hash=source_hash)
            indexable_records = [r for r in source_records if maps.forward.get(r['segment_id'])]
            indexable_hash = fingerprint(indexable_records)
        else:
            maps = SegmentMaps(root, dataset, source, source_records, source_hash=source_hash)
            indexable_records = source_records
            indexable_hash = source_hash
        if indexable_hash != meta['source_hash']:
            raise RuntimeError(f'Stale {source} index; rebuild segment data')
        self.indexable_count = len(indexable_records)
        expected_by_id = {record['segment_id']: record for record in indexable_records}
        indexed_ids = [record.get('segment_id') for record in self.records]
        if (any(segment_id not in expected_by_id for segment_id in indexed_ids)
                or self.records != [expected_by_id[segment_id] for segment_id in indexed_ids]
                or len(indexed_ids) != len(set(indexed_ids))):
            raise RuntimeError(f'{source} metadata contains invalid or duplicate segment records')
        self.model_name = meta['model']
        if meta.get('engine') != 'vllm' or self.model_name != QWEN_MODEL_ID:
            raise RuntimeError(f'{source} index must use {QWEN_MODEL_ID} via vLLM; rebuild segment data')
        self.index = faiss.read_index(str(folder / f'{source}.faiss'))
        if self.index.d != QWEN_EMBEDDING_DIMENSION:
            raise RuntimeError(f'{source} index has {self.index.d} dimensions; rebuild with {QWEN_EMBEDDING_DIMENSION}-dimensional vectors')
        self.vectors = np.load(folder / 'vectors_fp32.npy', mmap_mode='r')
        if len(self.records) != self.index.ntotal or self.vectors.shape != (len(self.records), self.index.d):
            raise RuntimeError('Segment index/metadata/vector mismatch')
        self.maps = maps
        self.by_id = {r['segment_id']: i for i, r in enumerate(self.records)}


class HierarchicalSearch:
    def __init__(self, orchestrator, root, dataset):
        self.orchestrator = orchestrator
        self.root, self.dataset = Path(root), dataset
        self.sources, self.errors = {}, {}
        self.context_source = 'asr'
        for source in ('asr',):
            try:
                self.sources[source] = SegmentIndex(self.root, dataset, source)
            except Exception as exc:
                self.errors[source] = str(exc)
                log.warning('%s/%s unavailable: %s', dataset, source, exc)

    def health(self):
        return {s: {'backend': 'embedding', 'configured': True, 'available': s in self.sources,
                    'documents': len(self.sources[s].records) if s in self.sources else 0,
                    'error': self.errors.get(s)} for s in ('asr',)}

    def encode(self, source, queries):
        if source not in self.sources:
            raise RuntimeError(self.errors.get(source, f'{source} unavailable'))
        # Segment documents and their search queries must share the same Qwen
        # vLLM encoder and embedding space as visual semantic retrieval.
        index = self.orchestrator.semantic_search._resolve()
        model = index.model
        if (index.model_name != QWEN_MODEL_ID or index.backend != 'qwen3_vl_embedding'
                or getattr(model, 'engine', None) != 'vllm'):
            raise RuntimeError('Caption/ASR search requires the Qwen3-VL vLLM visual index')
        encoded = model.encode_text(list(queries))
        vectors = np.asarray(encoded.detach().cpu().numpy(), dtype=np.float32)
        if vectors.shape != (len(queries), self.sources[source].index.d):
            raise RuntimeError(f'Qwen text embedding shape mismatch: {vectors.shape}')
        if not np.isfinite(vectors).all():
            raise RuntimeError('Qwen text embeddings contain NaN/Inf')
        return np.ascontiguousarray(vectors)

    def hits(self, source, queries, top_k, weights=None, operation='weighted'):
        vectors = self.encode(source, queries)
        store = self.sources[source]
        allowed = video_ids_context.get()
        if allowed or frame_keys_context.get() is not None:
            # Resolve eligible segments before scoring: no global top-k cutoff.
            candidates = [i for i, record in enumerate(store.records)
                if (not allowed or record['video_id'] in allowed) and
                (frame_keys_context.get() is None or any(frame_allowed(*key)
                 for key in store.maps.forward[record['segment_id']]))]
        else:
            count = min(store.index.ntotal, max(top_k * 5, 100))
            _, ids = store.index.search(vectors, count)
            candidates = sorted({int(i) for i in ids.flat if i >= 0})
        if not candidates:
            return []
        scores = weighted_scores(vectors @ store.vectors[candidates].T, weights, operation)
        ranked = np.argsort(-scores, kind='stable')[:top_k]
        log.info('Segment retrieval source=%s candidates=%s returned=%s', source, len(candidates), len(ranked))
        return [(store.records[candidates[i]], float(scores[i])) for i in ranked]

    def frame(self, key, model_key=None):
        index = self.orchestrator.semantic_search._resolve(model_key)
        return index.metadata_row_for_ocr_hit(key[0], str(key[1]))

    def segment_search(self, source, query, top_k=30):
        if source not in self.sources:
            raise RuntimeError(f'Context index unavailable: {source}')
        rows = []
        for segment, score in self.hits(source, [query], top_k):
            maps = self.sources[source].maps
            frames = []
            for key in maps.forward[segment['segment_id']]:
                if not frame_allowed(*key):
                    continue
                record = self.frame(key)
                if record is not None:
                    frames.append({**record, 'mapping': maps.relations[segment['segment_id']].get(key, {})})
            if not frames:
                continue
            row = frames[len(frames) // 2].copy()
            for frame in frames:
                frame.update(score=score, retrieval_score=score, sub_query=segment['text'])
                if source in ('asr', 'shot'):
                    frame['playback_start'] = segment['start_time']
            row.update(segment_id=segment['segment_id'], matched_sequence=frames,
                       matched_texts=[segment['text']], caption=segment['text'],
                       temporal_start_time=segment['start_time'], temporal_end_time=segment['end_time'],
                       search_mode=source, retrieval_score=score, score=score,
                       display_rank=len(rows) + 1, rank=len(rows) + 1)
            if source in ('asr', 'shot'):
                row['playback_start'] = segment['start_time']
            rows.append(row)
        return pd.DataFrame(rows)

    def visual_scores(self, rows, queries, weights=None, operation='weighted', model_key=None,
                      image_paths=None):
        from src.retrieval.retriever.semantic_search.pipeline.search import similarities_for_candidates
        if not queries and not image_paths:
            raise ValueError('A visual query or input image is required')
        if not rows:
            return [], np.array([])
        index = self.orchestrator.semantic_search._resolve(model_key)
        ids, found = [], []
        for row in rows:
            identity = (str(row['video_id']), int(row.get('keyframe_id_int', row['keyframe_id'])))
            number = index._row_by_video_frame.get(identity)
            if number is not None:
                ids.append(number)
                found.append(row)
        if image_paths:
            if weights is not None or operation != 'weighted':
                raise ValueError('Joint image/text input does not accept independent query weights or operations')
            embeddings = [index.encode_composed(' '.join(queries), image_paths)]
        else:
            embeddings = [index.encode_text(q) for q in queries]
        if not embeddings:
            raise ValueError('A visual query or input image is required')
        if not ids:
            return [], np.array([])
        matrix = similarities_for_candidates(index.index, index.search_lock, np.concatenate(embeddings),
            np.asarray(ids, dtype=np.int64), index.index_vectors)
        return found, weighted_scores(matrix, weights, operation)

    def attach_context(self, rows, sources):
        """Attach mapped evidence; never recall new frames or rewrite mapping relations."""
        unavailable = set(sources) - set(self.sources)
        if unavailable:
            raise RuntimeError(f'Context indexes unavailable: {sorted(unavailable)}')
        attached = []
        for row in rows:
            item = row.copy()
            key = (str(row['video_id']), int(row['keyframe_id']))
            links = {}
            for source in sources:
                store = self.sources[source]
                links[source] = [dict(
                    segment_id=sid,
                    **getattr(store.maps, 'relations', {}).get(sid, {}).get(key, {}),
                ) for sid in dict.fromkeys(store.maps.reverse.get(key, []))
                    if sid in store.by_id]
            item['context_links'] = links
            attached.append(item)
        return attached

    def score_context(self, rows, source_queries, source_weights=None,
                      source_query_weights=None, temperature=DEFAULT_CONTEXT_TEMPERATURE):
        """Score selected sources independently; missing links keep their fixed weight."""
        if not source_queries:
            raise ValueError('Select at least one context source')
        weights = source_weights or {source: 1.0 for source in source_queries}
        if set(weights) != set(source_queries):
            raise ValueError('Context weights must match selected sources')
        normalized = normalized_weights(list(weights.values()), len(weights))
        weights = dict(zip(weights, normalized))
        pool_context([], temperature)  # Validate even for an empty pool.
        unavailable = set(source_queries) - set(self.sources)
        if unavailable:
            raise RuntimeError(f'Context indexes unavailable: {sorted(unavailable)}')
        if not rows:
            return [], np.array([])
        if not all(set(source_queries).issubset((row.get('context_links') or {})) for row in rows):
            rows = self.attach_context(rows, source_queries)
        else:
            from copy import deepcopy
            rows = deepcopy(rows)
        combined = np.zeros(len(rows))
        for row in rows:
            row['context_scores'] = {}
        for source, queries in source_queries.items():
            embeddings = self.encode(source, queries)
            store = self.sources[source]
            for i, row in enumerate(rows):
                links = row['context_links'][source]
                ids = [store.by_id[link['segment_id']] for link in links]
                scores = weighted_scores(embeddings @ store.vectors[ids].T,
                    (source_query_weights or {}).get(source)) if ids else np.array([])
                value, attention = pool_context(scores, temperature)
                row['context_scores'][source] = value
                for link, score, weight in zip(links, scores, attention):
                    link.update(score=float(score), weight=float(weight))
                combined[i] += weights[source] * value
        for row, score in zip(rows, combined):
            row['context_score'] = float(score)
            row['scoring_profile'] = SCORING_PROFILE
        return rows, combined

    def search(self, *, query, direction='top_down', source_queries=None, source_weights=None,
               visual_queries=None, query_weights=None, operation='weighted', visual_weight=0.7,
               sequence_top_k=30, pool_k=300, top_k=30, model_key=None, speed=None,
               ocr_filter=None, ocr_match='phrase', initial_frames=None, image_paths=None,
               source_query_weights=None, context_temperature=DEFAULT_CONTEXT_TEMPERATURE):
        if direction not in ('top_down', 'bottom_up'):
            raise ValueError('Invalid hierarchical direction')
        if speed is not None:
            raise ValueError('Speed filtering has been retired')
        if not 0 <= visual_weight <= 1:
            raise ValueError('visual_weight must be between 0 and 1')
        if direction == 'top_down':
            # Retrieve a wider segment set and preserve a correspondingly broad
            # mapped-frame pool before visual reranking to reduce missed scenes.
            sequence_top_k = max(sequence_top_k, 2 * top_k)
            pool_k = max(pool_k, 2 * top_k)
        source_queries = source_queries or {s: [query] for s in self.sources}
        if not source_queries:
            raise RuntimeError('No segment embedding sources available')
        weights = source_weights or {s: 1.0 for s in source_queries}
        if set(weights) != set(source_queries) or any(not np.isfinite(w) or w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError('source_weights must match active sources and have a positive sum')
        visual_queries = visual_queries if visual_queries is not None else [query]
        if direction == 'top_down':
            segments = []
            for source, queries in source_queries.items():
                if weights[source] == 0:
                    continue
                for rank, (segment, _) in enumerate(self.hits(source, queries, sequence_top_k,
                        (source_query_weights or {}).get(source)), 1):
                    # Weighted interleaving keeps a lower-weight modality represented
                    # instead of letting an RRF offset make one source occupy every slot.
                    segments.append((weights[source] / rank, source, segment))
            rows, seen = [], set()
            for _, source, segment in sorted(segments, key=lambda x: -x[0])[:sequence_top_k]:
                for key in self.sources[source].maps.forward[segment['segment_id']]:
                    if not frame_allowed(*key):
                        continue
                    if key not in seen:
                        seen.add(key)
                        row = self.frame(key, model_key)
                        if row is not None:
                            rows.append(row.copy())
            # Bound candidate work without privileging the first long segment.
            if len(rows) > pool_k:
                rows = [rows[i] for i in np.linspace(0, len(rows)-1, pool_k, dtype=int)]
        else:
            if initial_frames is not None:
                rows = [r.copy() for r in initial_frames]
            else:
                semantic = self.orchestrator.semantic_search
                rows = []
                if image_paths:
                    index = semantic._resolve(model_key)
                    rows += semantic.multi_query_search(
                        ['Composed reference'], pool_k, pool_k,
                        query_embeddings=index.encode_composed(' '.join(visual_queries), image_paths),
                        model_key=model_key).to_dict('records')
                else:
                    for text in visual_queries:
                        rows += semantic.multi_query_search([text], pool_k, pool_k, model_key=model_key).to_dict('records')
                unique = {(str(r['video_id']), int(r['keyframe_id'])): r for r in rows}
                rows = list(unique.values())
        rows = [r for r in rows if frame_allowed(r['video_id'], r['keyframe_id'])]
        log.info('Hierarchical direction=%s mapped_frame_pool=%s', direction, len(rows))
        if ocr_filter:
            pipeline = self.orchestrator.ocr_search_pipeline
            if pipeline is None:
                raise RuntimeError('OCR is unavailable')
            es = pipeline.repository.es
            # Exact filtering is limited to candidate identities, never a global top-k cutoff.
            permitted = es.match_frame_keys(ocr_filter, [(str(r['video_id']), str(r['keyframe_id'])) for r in rows], ocr_match)
            rows = [r for r in rows if (str(r['video_id']), int(r['keyframe_id'])) in permitted]
        rows, visual = self.visual_scores(rows, visual_queries, query_weights, operation, model_key, image_paths)
        log.info('Hierarchical direction=%s frames_after_filters=%s', direction, len(rows))
        if not rows:
            return pd.DataFrame()
        final = visual.copy()
        if direction == 'bottom_up':
            rows, context = self.score_context(rows, source_queries, weights,
                source_query_weights, context_temperature)
            final = visual_weight * visual + (1 - visual_weight) * context
        result = pd.DataFrame(rows)
        result['visual_score'] = unit_scores(visual)
        result['scoring_profile'] = SCORING_PROFILE
        result['retrieval_score'] = final
        result['score'] = final
        result['search_mode'] = 'hierarchical'
        result = result.sort_values('retrieval_score', ascending=False, kind='stable').head(top_k).copy()
        result['rank'] = result['display_rank'] = range(1, len(result)+1)
        # Never leak sequence-shaped cards into hierarchical results.
        return result.drop(columns=['matched_sequence'], errors='ignore')
