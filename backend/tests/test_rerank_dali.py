"""CPU contracts for mandatory DALI routing; GPU execution is a Kaggle check."""
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
import pandas as pd
from PIL import Image
from src.retrieval.retriever.reranker.models.image_preparation import RerankImages, get_rerank_images
from src.retrieval.retriever.reranker.models.qwen_vllm import QwenReranker


class RerankDaliTests(unittest.TestCase):
    def test_small_large_and_repeated_images_all_use_dali_with_stable_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / name for name in ('small.jpg', 'large.jpg')]
            for path, size in zip(paths, [(16, 16), (2000, 1200)]):
                Image.new('RGB', size).save(path)
            images = RerankImages(batch_size=8, device_id=1)
            with patch.object(images, '_resize', return_value=[b'dali-small', b'dali-large']) as resize:
                output = images.prepare([paths[0], paths[1], paths[0]])
            self.assertEqual(len(resize.call_args.args[0]), 2)
            self.assertEqual([base64.b64decode(value.split(',')[1]) for value in output],
                             [b'dali-small', b'dali-large', b'dali-small'])
            self.assertEqual(images.device_id, 1)

    def test_dali_failure_is_not_silently_replaced_by_cpu_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'small.jpg'
            path.write_bytes(b'input')
            images = RerankImages()
            with patch.object(images, '_resize', side_effect=ImportError('DALI missing')):
                with self.assertRaisesRegex(ImportError, 'DALI missing'):
                    images.prepare([path])
            with patch.object(images, '_resize', return_value=[]):
                with self.assertRaisesRegex(ValueError, 'different image count'):
                    images.prepare([path])

    def test_reference_and_every_candidate_batch_use_preparation_and_keep_k(self):
        model = QwenReranker('http://test', batch_size=2)
        self.addCleanup(model.client.close)
        model.client.close()
        requests = []
        def score(request):
            payload = json.loads(request.content)
            requests.append(payload)
            return httpx.Response(200, json={'data': [dict(index=i, score=len(requests) + i / 10)
                                                      for i in range(len(payload['documents']))]})
        model.client = httpx.Client(transport=httpx.MockTransport(score))
        self.addCleanup(model.client.close)
        frame = pd.DataFrame([dict(video_id='v', keyframe_id=i, keyframe_path=f'{i}.jpg', retrieval_score=.8)
                              for i in range(5)])
        def prepare(paths):
            return ['data:image/jpeg;base64,' + base64.b64encode(str(path).encode()).decode() for path in paths]
        with patch.object(model.images, 'prepare', side_effect=prepare) as prepared:
            output = model.rerank('car', frame, ['reference.jpg'])
        self.assertEqual([call.args[0] for call in prepared.call_args_list],
                         [['reference.jpg'], ['0.jpg', '1.jpg'], ['2.jpg', '3.jpg'], ['4.jpg']])
        self.assertEqual(len(output), 5)
        self.assertEqual(set(output.keyframe_id), set(frame.keyframe_id))
        self.assertEqual(output.retrieval_score.tolist(), [.8] * 5)
        self.assertEqual(requests[0]['queries']['content'][0]['type'], 'image_url')
        with patch.object(model.images, 'prepare', side_effect=RuntimeError('DALI failed')):
            failed = model.rerank('car', frame)
        self.assertEqual(failed.keyframe_id.tolist(), frame.keyframe_id.tolist())
        self.assertEqual(failed.rerank_status.tolist(), ['fallback'] * 5)
        self.assertEqual(len(requests), 3)

    def test_pipeline_is_reused_and_notebook_requires_gpu1_preflight(self):
        self.assertIs(get_rerank_images(), get_rerank_images())
        self.assertEqual(get_rerank_images().batch_size, 4)
        backend = Path(__file__).resolve().parents[1]
        nb = json.loads((backend / 'notebooks/11_host_hierarchical_backend_kaggle.ipynb').read_text(encoding='utf-8'))
        source = '\n'.join(''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code')
        self.assertIn('requirements-rerank-dali.txt', source)
        self.assertIn('"device_id": 1', source)
        self.assertIn('rerank_images.prepare([probe_image])', source)
        self.assertNotIn('image_backend', source)
        self.assertNotIn('RERANK_IMAGE_BACKEND', source)
        self.assertIn('RERANK_BATCH_SIZE = 4', source)
        self.assertNotIn('max(host_config["reranking"]["batch_size"], 6)', source)

    def test_default_four_also_chunks_six_references_without_losing_candidates(self):
        model = QwenReranker('http://test')
        model.client.close()
        self.assertEqual(model.batch_size, 4)
        self.assertEqual(model.images.batch_size, 4)
        def score(request):
            count = len(json.loads(request.content)['documents'])
            self.assertLessEqual(count, 4)
            return httpx.Response(200, json={'data': [dict(index=i, score=.5) for i in range(count)]})
        model.client = httpx.Client(transport=httpx.MockTransport(score))
        self.addCleanup(model.client.close)
        frame = pd.DataFrame([dict(keyframe_id=i, keyframe_path=f'{i}.jpg') for i in range(9)])
        with patch.object(model.images, 'prepare', side_effect=lambda paths: ['data:image/jpeg;base64,eA=='] * len(paths)) as prepare:
            output = model.rerank('car', frame, [f'ref{i}.jpg' for i in range(6)])
        self.assertEqual([len(call.args[0]) for call in prepare.call_args_list], [4, 2, 4, 4, 1])
        self.assertEqual(output.keyframe_id.tolist(), list(range(9)))


if __name__ == '__main__':
    unittest.main()
