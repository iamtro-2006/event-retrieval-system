"""HTTP scorer; returns a permutation of the entire input or the original order."""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import httpx
import numpy as np
from .image_preparation import get_rerank_images, candidate_image_provider

log = logging.getLogger(__name__)


class QwenReranker:
    def __init__(self, url, batch_size=4, timeout=120, image_preparation=None):
        if batch_size < 1 or timeout <= 0:
            raise ValueError('Reranker batch size and timeout must be positive')
        self.url = url.rstrip('/')
        self.batch_size = batch_size
        self.media = None
        self.client = httpx.Client(timeout=timeout)
        self.images = get_rerank_images(batch_size=batch_size, **(image_preparation or {}))

    def _score(self, query, encoded):
        documents = [{'content': [{'type': 'image_url', 'image_url': {'url': data}}]}
                     for data in encoded]
        response = self.client.post(self.url + '/score', json={
            'model': 'Qwen/Qwen3-VL-Reranker-2B', 'queries': query, 'documents': documents})
        response.raise_for_status()
        values = response.json()['data']
        if sorted(v['index'] for v in values) != list(range(len(documents))):
            raise ValueError('Reranker returned missing or duplicate candidates')
        scores = [float(v['score']) for v in sorted(values, key=lambda v: v['index'])]
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite reranker score')
        return scores

    @staticmethod
    def _query(query, references):
        if not references:
            return query
        content = [{'type': 'image_url', 'image_url': {'url': data}} for data in references]
        content.append({'type': 'text', 'text': query or ''})
        return {'content': content}

    def _remote_scores(self, query, rows, references):
        # Fetch in parallel, score in completion order and scatter back to original rows.
        start = time.monotonic()
        scores = np.full(len(rows), np.nan)
        pending = deque()
        def collect():
            indices, future = pending.popleft()
            scores[indices] = future.result()

        with ThreadPoolExecutor(max_workers=2) as scorer:
            query = self._query(query, self.images.prepare(references) if references else [])
            for indices, buffers in self.media.batches(self.dataset, rows):
                if len(pending) == 2:
                    collect()
                encoded = self.images.prepare(buffers)
                pending.append((indices, scorer.submit(self._score, query, encoded)))
                if len(indices) == len(rows) or len(pending) == 1:
                    log.info("HF rerank | first batch %d/%d ready in %.2fs",
                             len(indices), len(rows), time.monotonic() - start)
            while pending:
                collect()
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete HF rerank")
        elapsed = time.monotonic() - start
        log.info("HF rerank | %d images | %.2fs | %.1f images/s", len(rows), elapsed, len(rows) / elapsed)
        return scores

    def rerank(self, query, frame, references=None):
        if frame.empty or (not query and not references):
            return frame
        original = frame.copy()
        try:
            rows = original.to_dict('records')
            if any(row.get('matched_sequence') for row in rows):
                raise ValueError('Sequence reranking is not enabled')
            references = list(references or [])
            if self.media is not None:
                scores = self._remote_scores(query, rows, references)
            else:
                provider = candidate_image_provider.get()
                if provider is None:
                    raise ValueError('Reranking requires candidate images supplied by the client')
                paths = list(provider(rows))
                if len(paths) != len(rows):
                    raise ValueError('Client images must align with every candidate')
                encoded = self.images.prepare(references + paths)
                scores = self._score(self._query(query, encoded[:len(references)]), encoded[len(references):])
            original['original_rank'] = range(1, len(original) + 1)
            original['rerank_score'] = scores
            original['rerank_status'] = 'completed'
            original = original.sort_values('rerank_score', ascending=False, kind='stable')
            original['rank'] = original['display_rank'] = range(1, len(original) + 1)
            return original
        except Exception as exc:
            log.warning('Reranking unavailable; preserving all %d candidates: %s', len(original), exc)
            original['rerank_status'] = 'fallback'
            return original
