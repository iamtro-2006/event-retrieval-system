"""HTTP scorer; returns a permutation of the entire input or the original order."""
import logging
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
        self.client = httpx.Client(timeout=timeout)
        self.images = get_rerank_images(batch_size=batch_size, **(image_preparation or {}))

    def rerank(self, query, frame, references=None):
        if frame.empty or (not query and not references):
            return frame
        original = frame.copy()
        try:
            rows = original.to_dict('records')
            if any(row.get('matched_sequence') for row in rows):
                raise ValueError('Sequence reranking is not enabled')
            references = list(references or [])
            provider = candidate_image_provider.get()
            if provider is None:
                raise ValueError('Reranking requires candidate images supplied by the client')
            paths = list(provider(rows))
            if len(paths) != len(rows):
                raise ValueError('Client images must align with every candidate')
            encoded_images = self.images.prepare(references + list(paths))
            if references:
                content = [{'type': 'image_url', 'image_url': {'url': encoded}}
                           for encoded in encoded_images[:len(references)]]
                content.append({'type': 'text', 'text': query or ''})
                query = {'content': content}
            documents = [{'content': [{'type': 'image_url', 'image_url': {'url': encoded}}]}
                         for encoded in encoded_images[len(references):]]
            # Submit all pairs together. vLLM schedules GPU microbatches server-side;
            # DALI's batch_size must not become a sequential HTTP request limit.
            response = self.client.post(self.url + '/score', json={
                'model': 'Qwen/Qwen3-VL-Reranker-2B', 'queries': query, 'documents': documents})
            response.raise_for_status()
            values = response.json()['data']
            if sorted(v['index'] for v in values) != list(range(len(documents))):
                raise ValueError('Reranker returned missing or duplicate candidates')
            scores = [float(v['score']) for v in sorted(values, key=lambda v: v['index'])]
            if not np.isfinite(scores).all():
                raise ValueError('Non-finite reranker score')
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
