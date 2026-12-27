"""Synthetic source adapters for the production plan/session and step executors.

No pixels are inspected and no corpus vectors or indexes are required. Hash-based
vectors and four-frame context groups are UI fixtures, not retrieval evidence.
Object predicates use local extraction JSON when present (missing stays unknown).
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.mock_tools import MODEL
from src.retrieval.hierarchical import HierarchicalSearch, weighted_scores
from src.retrieval.plan_search import search_plan
from src.retrieval.objects import location_score, matching_groups, matching_instances
from src.retrieval.retriever.common.candidate_filter import frame_allowed, with_video_filter
from src.retrieval.retriever.common.query_parser import parse_explicit_query
from src.retrieval.search_scope import completed_pool, resolve_scope


def vector(value):
    values = np.frombuffer(hashlib.sha256(str(value).encode()).digest(), dtype=np.uint8).astype(float) - 127.5
    return values / np.linalg.norm(values)


def key(row):
    return str(row['video_id']), int(row['keyframe_id'])


class MockObjects:
    def __init__(self, catalog, dataset):
        if getattr(catalog, "s3", False):
            self.documents = catalog.documents
            return
        self.documents = {}
        for row in catalog.frames[dataset]:
            video, frame = key(row)
            path = catalog.root / 'objects' / dataset.upper() / video / f'{frame:06d}.json'
            if path.is_file():
                self.documents[(video, frame)] = json.loads(path.read_text(encoding='utf-8'))

    def eligible(self, conditions, keys=None, *, scores=None):
        conditions = [c.model_dump() if hasattr(c, 'model_dump') else c for c in conditions]
        spatial = any(c.get('location') for c in conditions)
        found = set()
        for identity in (self.documents if keys is None else keys):
            doc = self.documents.get(identity)
            if doc is None:
                continue
            processed = set(doc.get('processed_labels', []))
            for condition in conditions:
                labels = {condition['label'], *condition.get('alternative_labels', [])}
                if processed.isdisjoint(labels):
                    break
                if condition.get('location'):
                    continue
                if next(matching_groups(doc['objects'], condition, None), None) is None:
                    break
            else:
                if spatial:
                    score = location_score(doc, conditions)
                    if score is None:
                        continue
                    if scores is not None:
                        scores[identity] = score
                found.add(identity)
        return found


class MockMappedSearch(HierarchicalSearch):
    def __init__(self, system):
        self.system, self.orchestrator = system, system.orchestrator
        self.sources, self.errors, self.context_source = {}, {}, 'asr'
        for source in ('asr',):
            records, forward, reverse, relations = [], {}, {}, {}
            for (dataset, video), frames in system.catalog.by_video.items():
                if dataset != system.dataset:
                    continue
                for offset in range(0, len(frames), 4):
                    if source == 'asr' and offset % 12 == 0:
                        continue  # Exercise missing ASR context without changing candidates.
                    group = frames[offset:offset+4]
                    sid = f'{dataset}:{video}:{source}:{offset // 4:06d}'
                    record = dict(segment_id=sid, source=source, video_id=video,
                                  start_time=group[0]['timestamp_sec'], end_time=group[-1]['timestamp_sec'],
                                  text=f'[MOCK {source}] synthetic context')
                    records.append(record)
                    forward[sid] = [key(row) for row in group]
                    relations[sid] = {identity: {'relation': 'mock', 'offset_seconds': 0} for identity in forward[sid]}
                    for identity in forward[sid]:
                        reverse.setdefault(identity, []).append(sid)
            self.sources[source] = SimpleNamespace(records=records,
                by_id={row['segment_id']: i for i, row in enumerate(records)},
                vectors=np.asarray([vector(row['segment_id']) for row in records]).reshape(-1, 32),
                maps=SimpleNamespace(forward=forward, reverse=reverse, relations=relations))

    def encode(self, source, queries):
        return np.asarray([vector(query) for query in queries])

    def frame(self, identity, model_key=None):
        row = self.system.rows.get((str(identity[0]), int(identity[1])))
        return deepcopy(row) if row is not None else None

    def hits(self, source, queries, top_k, weights=None, operation='weighted'):
        store = self.sources[source]
        candidates = [i for i, row in enumerate(store.records)
                      if any(frame_allowed(*identity) for identity in store.maps.forward[row['segment_id']])]
        if not candidates:
            return []
        scores = weighted_scores(self.encode(source, queries) @ store.vectors[candidates].T, weights, operation)
        return [(deepcopy(store.records[candidates[i]]), float(scores[i]))
                for i in np.argsort(-scores, kind='stable')[:top_k]]

    def visual_scores(self, rows, queries, weights=None, operation='weighted', model_key=None, image_paths=None):
        texts = queries
        if image_paths:
            if weights is not None or operation != 'weighted':
                raise ValueError('Joint image/text input does not accept query weights')
            texts = [' '.join(queries) + ':' + ':'.join(hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in image_paths)]
        if not rows:
            return [], np.array([])
        if not texts:
            raise ValueError('A visual query or attached image is required')
        matrix = np.asarray([vector(q) for q in texts]) @ np.asarray([vector(key(row)) for row in rows]).T
        return deepcopy(rows), weighted_scores(matrix, weights, operation)


class MockSemantic:
    def __init__(self, system):
        self.system = system

    def _resolve(self, model_key=None):
        return self

    def encode_composed(self, text, paths):
        return (text, list(paths))

    def multi_query_search(self, queries, top_k, *args, model_key=None, query_embeddings=None, **kwargs):
        rows = [deepcopy(row) for identity, row in self.system.rows.items() if frame_allowed(*identity)]
        texts, images = (queries, None) if query_embeddings is None else ([query_embeddings[0]], query_embeddings[1])
        rows, scores = self.system.orchestrator.mapped_search.visual_scores(rows, texts, image_paths=images)
        return pd.DataFrame([dict(rows[i], retrieval_score=float(scores[i]), score=float(scores[i]))
                             for i in np.argsort(-scores, kind='stable')[:top_k]])

    def metadata_row_for_ocr_hit(self, video, frame):
        return self.system.orchestrator.mapped_search.frame((video, int(frame)))

    def similarity_search_by_frame(self, video, frame, top_k, model_key=None):
        identity = (str(video), int(frame))
        if identity not in self.system.rows:
            raise ValueError("Unknown reference frame")
        return self.multi_query_search([identity], top_k)


class MockOCR:
    """Deterministic synthetic OCR predicates; no text recognition occurs here."""
    def __init__(self, system):
        self.system = system
        self.repository = SimpleNamespace(es=self)

    def existing_frame_keys(self, keys):
        return {(str(v), int(f)) for v, f in keys if (str(v), int(f)) in self.system.rows}

    def match_frame_keys(self, query, keys, match='phrase'):
        return {identity for identity in self.existing_frame_keys(keys)
                if hashlib.sha256((query + str(identity)).encode()).digest()[0] % 3 == 0}

    def search(self, query, top_k, match='phrase'):
        keys = self.match_frame_keys(query, self.system.rows, match)
        return [dict(self.system.rows[identity], ocr_score=1., score=1., retrieval_score=1.)
                for identity in sorted(keys) if frame_allowed(*identity)][:top_k]


class MockPlanSystem:
    mock = True

    def __init__(self, catalog, dataset, base_url='http://127.0.0.1:8001'):
        self.catalog, self.dataset = catalog, dataset
        self.rows = {}
        for original in catalog.frames[dataset]:
            row = deepcopy(original)
            row['id'] = f"{row['video_id']}_{row['frame_id']}"
            for field in ('image_url', 'video_url', 'map_url'):
                if row.get(field, '').startswith('/'):
                    row[field] = base_url + row[field]
            self.rows[key(row)] = row
        self.objects = MockObjects(catalog, dataset)
        self.orchestrator = SimpleNamespace()
        self.orchestrator.semantic_search = self.orchestrator.index = MockSemantic(self)
        self.orchestrator.mapped_search = MockMappedSearch(self)
        self.orchestrator.ocr_search_pipeline = MockOCR(self)
        self.orchestrator._enrich_ocr_hits = lambda hits, limit: pd.DataFrame(hits[:limit])
        self.orchestrator.run_search = self.run_search

    def available_models(self):
        return [MODEL]

    def text_search_health(self):
        sources = self.orchestrator.mapped_search.health()
        sources['ocr'] = dict(available=True, reachable=True, index_exists=True, documents=len(self.rows), mock=True)
        return {name: dict(info, mock=True) for name, info in sources.items()}

    def object_capabilities(self):
        labels = sorted({label for doc in self.objects.documents.values() for label in doc.get('processed_labels', [])})
        return dict(available=bool(self.objects.documents), labels=labels,
                    conditions=['label', 'alternative_labels', 'color', 'minimum', 'maximum', 'location'])

    def search_hierarchical(self, **kwargs):
        return self.orchestrator.mapped_search.search(**kwargs)

    def search_composed(self, text, image_paths, top_k, pool_k, model_key=None):
        return self.orchestrator.semantic_search.multi_query_search([text], top_k, query_embeddings=(text, image_paths))

    def run_search(self, query, mode, top_k, **kwargs):
        if mode != 'temporal':
            return self.orchestrator.semantic_search.multi_query_search([query], top_k), None
        events, _ = parse_explicit_query(query)
        if not events:
            raise ValueError("Missing temporal events")
        limit = kwargs.get('duration_limit', -1)
        groups = {}
        for identity, row in self.rows.items():
            if frame_allowed(*identity):
                groups.setdefault(identity[0], []).append(row)
        # Synthetic windows exercise ordering and duration, not real temporal relevance.
        matches = []
        event_vectors = [[vector(text) for text in event] for event in events]
        paths = kwargs.get('image_paths') or []
        targets = kwargs.get('image_event_indices') or [0] * len(paths)
        if len(targets) != len(paths) or any(i < 0 or i >= len(events) for i in targets):
            raise ValueError('image_event_indices must assign each image to an existing temporal event')
        for path, target in zip(paths, targets):
            event_vectors[target].append(vector(hashlib.sha256(Path(path).read_bytes()).hexdigest()))
        queries = [np.mean(parts, axis=0) for parts in event_vectors]
        for rows in groups.values():
            rows.sort(key=lambda r: (r['timestamp_sec'], r['keyframe_id']))
            features = [vector(key(row)) for row in rows]
            for start in range(len(rows) - len(events) + 1):
                window = rows[start:start + len(events)]
                times = [row['timestamp_sec'] for row in window]
                if any(a >= b for a, b in zip(times, times[1:])):
                    continue
                if limit >= 0 and times[-1] - times[0] > limit:
                    continue
                score = float(np.mean([q @ features[start+i] for i, q in enumerate(queries)]))
                sequence = [dict(row, sub_query_idx=i, sub_query=' AND '.join(events[i]))
                            for i, row in enumerate(window)]
                matches.append(dict(window[0], matched_sequence=sequence, score=score,
                                    retrieval_score=score, temporal_start_time=times[0],
                                    temporal_end_time=times[-1]))
        matches.sort(key=lambda r: -r['score'])
        return pd.DataFrame(matches[:top_k]), None

    def rerank_results(self, query, df, image_paths=None):
        if getattr(self.catalog, "s3", False):
            return pd.DataFrame(self.catalog.rerank(query, df.to_dict("records")))
        rows, scores = self.orchestrator.mapped_search.visual_scores(df.to_dict('records'), ['rerank:' + query], image_paths=image_paths)
        return pd.DataFrame([dict(rows[i], rerank_score=float(scores[i]), rerank_status='completed', rank=rank)
                             for rank, i in enumerate(np.argsort(-scores, kind='stable'), 1)])


def execute_mock_plan(plan, system, paths, video_ids=None, session=None, image_paths=None):
    delay_ms = max(0.0, float(os.getenv("MOCK_BACKEND_DELAY_MS", "0") or 0))
    if delay_ms > 0:
        time.sleep(delay_ms / 1000.0)
    scope = resolve_scope(plan, session, video_ids)
    if plan.parent_pool_id and not image_paths:
        image_paths = completed_pool(session, plan.parent_pool_id).get('image_paths', [])
    if plan.mode == 'temporal' and image_paths and not scope.empty:
        # The production image path requires the FAISS index. Keep synthetic scoring scoped.
        df, _ = with_video_filter(
            scope.videos, system.run_search, plan.query, plan.mode, plan.top_k,
            duration_limit=plan.duration_limit, image_paths=image_paths,
            image_event_indices=plan.image_event_indices,
        )
    else:
        df = search_plan(plan, system, paths, scope, session, image_paths)
    plan._execution_trace = df.attrs.get('step_trace', [])
    records = json.loads(df.to_json(orient='records'))
    results = deepcopy(records)
    for result in results:
        result.pop('keyframe_path', None)
        for frame in result.get('matched_sequence', []):
            frame.pop('keyframe_path', None)
        conditions = plan.object_conditions or result.get('matched_object_conditions') or []
        doc = system.objects.documents.get(key(result))
        if conditions and doc:
            objects = matching_instances(doc['objects'], conditions, doc.get('image_size'))
            if objects:
                result['mask_annotations'] = dict(mock=True, image_size=doc['image_size'], objects=objects)
        result['mock'] = True
    return records, results
