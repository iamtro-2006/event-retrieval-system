"""HTTP scorer; returns a permutation of the entire input or the original order."""
import base64
import logging
import mimetypes
from pathlib import Path
import httpx
import numpy as np

log = logging.getLogger(__name__)


class QwenReranker:
    def __init__(self, url, batch_size=8, timeout=120):
        if batch_size < 1 or timeout <= 0:
            raise ValueError('Reranker batch size and timeout must be positive')
        self.url = url.rstrip('/')
        self.batch_size = batch_size
        self.client = httpx.Client(timeout=timeout)

    def rerank(self, query, frame, references=None):
        if frame.empty or (not query and not references):
            return frame
        original = frame.copy()
        try:
            if references:
                content = []
                for reference in references:
                    path = Path(reference)
                    mime = mimetypes.guess_type(path.name)[0] or 'image/jpeg'
                    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
                    content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{encoded}'}})
                content.append({'type': 'text', 'text': query or ''})
                query = {'content': content}
            scores = []
            rows = original.to_dict('records')
            for offset in range(0, len(rows), self.batch_size):
                documents = []
                for row in rows[offset:offset + self.batch_size]:
                    if row.get('matched_sequence'):
                        raise ValueError('Sequence reranking is not enabled')
                    path = Path(row['keyframe_path'])
                    mime = mimetypes.guess_type(path.name)[0] or 'image/jpeg'
                    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
                    documents.append({'content': [{'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{encoded}'}}]})
                response = self.client.post(self.url + '/score', json={
                    'model': 'Qwen/Qwen3-VL-Reranker-2B', 'queries': query, 'documents': documents})
                response.raise_for_status()
                values = response.json()['data']
                if sorted(v['index'] for v in values) != list(range(len(documents))):
                    raise ValueError('Reranker returned missing or duplicate candidates')
                batch = [float(v['score']) for v in sorted(values, key=lambda v: v['index'])]
                if not np.isfinite(batch).all():
                    raise ValueError('Non-finite reranker score')
                scores.extend(batch)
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
