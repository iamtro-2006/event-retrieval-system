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
    def setUp(self):
        from src.retrieval.retriever.reranker.models.image_preparation import candidate_image_provider
        # Existing image fixtures stand in for files uploaded by the client.
        token = candidate_image_provider.set(lambda rows: [row['keyframe_path'] for row in rows])
        self.addCleanup(candidate_image_provider.reset, token)

    def test_no_provider_never_reads_metadata_paths(self):
        from src.retrieval.retriever.reranker.models.image_preparation import candidate_image_provider
        model = QwenReranker('http://test')
        self.addCleanup(model.client.close)
        token = candidate_image_provider.set(None)
        try:
            frame = pd.DataFrame([dict(keyframe_id=1, keyframe_path='/must-not-read.jpg')])
            with patch.object(model.images, 'prepare') as prepare:
                result = model.rerank('car', frame)
            prepare.assert_not_called()
            self.assertEqual(result.rerank_status.tolist(), ['fallback'])
        finally:
            candidate_image_provider.reset(token)

    def test_uploaded_bytes_use_gpu_microbatches_without_file_reads(self):
        images = RerankImages(batch_size=2)
        batches = []
        def resize(buffers):
            batches.append(buffers)
            return buffers
        with patch.object(images, '_resize', side_effect=resize), \
             patch.object(Path, 'read_bytes', side_effect=AssertionError('Must use RAM bytes')):
            result = images.prepare([b'first', b'second', b'third', b'first'])
        self.assertEqual(batches, [[b'first', b'second'], [b'third']])
        self.assertEqual([base64.b64decode(value.split(',')[1]) for value in result],
                         [b'first', b'second', b'third', b'first'])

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

    def test_all_candidates_and_references_use_one_request_and_keep_k(self):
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
                         [['reference.jpg', '0.jpg', '1.jpg', '2.jpg', '3.jpg', '4.jpg']])
        self.assertEqual(len(output), 5)
        self.assertEqual(set(output.keyframe_id), set(frame.keyframe_id))
        self.assertEqual(output.retrieval_score.tolist(), [.8] * 5)
        self.assertEqual(requests[0]['queries']['content'][0]['type'], 'image_url')
        with patch.object(model.images, 'prepare', side_effect=RuntimeError('DALI failed')):
            failed = model.rerank('car', frame)
        self.assertEqual(failed.keyframe_id.tolist(), frame.keyframe_id.tolist())
        self.assertEqual(failed.rerank_status.tolist(), ['fallback'] * 5)
        self.assertEqual(len(requests), 1)
        self.assertEqual(len(requests[0]['documents']), 5)

    def test_pipeline_is_reused_and_host_does_not_require_corpus_images(self):
        self.assertIs(get_rerank_images(), get_rerank_images())
        self.assertEqual(get_rerank_images().batch_size, 4)
        backend = Path(__file__).resolve().parents[1]
        nb = json.loads((backend / 'notebooks/11_host_hierarchical.ipynb').read_text(encoding='utf-8'))
        source = '\n'.join(''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code')
        self.assertIn('requirements-rerank-dali.txt', source)
        self.assertIn('"device_id": 1', source)
        self.assertNotIn('probe_image', source)
        self.assertIn('get_rerank_images(', source)
        self.assertNotIn('image_backend', source)
        self.assertNotIn('RERANK_IMAGE_BACKEND', source)
        self.assertIn('RERANK_BATCH_SIZE = 4', source)
        self.assertNotIn('max(host_config["reranking"]["batch_size"], 6)', source)

    def test_client_candidate_images_replace_missing_server_files(self):
        from src.retrieval.retriever.reranker.models.image_preparation import candidate_image_provider
        model = QwenReranker('http://test')
        model.client.close()
        model.client = httpx.Client(transport=httpx.MockTransport(lambda request:
            httpx.Response(200, json={'data': [{'index': 0, 'score': .9}]})))
        self.addCleanup(model.client.close)
        frame = pd.DataFrame([dict(video_id='00001', keyframe_id=1,
                                   keyframe_path='/absent/server/image.jpg')])
        token = candidate_image_provider.set(lambda rows: [b'client-image'])
        try:
            with patch.object(model.images, '_resize', side_effect=lambda buffers: buffers), \
                 patch.object(Path, 'read_bytes', side_effect=AssertionError('Must use RAM bytes')):
                output = model.rerank('car', frame)
        finally:
            candidate_image_provider.reset(token)
        self.assertEqual(output.rerank_status.tolist(), ['completed'])
        self.assertEqual(output.keyframe_path.tolist(), frame.keyframe_path.tolist())

    def test_six_references_and_nine_candidates_are_submitted_together(self):
        model = QwenReranker('http://test')
        model.client.close()
        self.assertEqual(model.batch_size, 4)
        self.assertEqual(model.images.batch_size, 4)
        def score(request):
            count = len(json.loads(request.content)['documents'])
            self.assertEqual(count, 9)
            return httpx.Response(200, json={'data': [dict(index=i, score=.5) for i in range(count)]})
        model.client = httpx.Client(transport=httpx.MockTransport(score))
        self.addCleanup(model.client.close)
        frame = pd.DataFrame([dict(keyframe_id=i, keyframe_path=f'{i}.jpg') for i in range(9)])
        with patch.object(model.images, 'prepare', side_effect=lambda paths: ['data:image/jpeg;base64,eA=='] * len(paths)) as prepare:
            output = model.rerank('car', frame, [f'ref{i}.jpg' for i in range(6)])
        self.assertEqual([len(call.args[0]) for call in prepare.call_args_list], [15])
        self.assertEqual(output.keyframe_id.tolist(), list(range(9)))

    def test_whole_pool_is_microbatched_inside_dali_with_global_deduplication(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / f'{i}.jpg' for i in range(9)]
            for index, path in enumerate(paths):
                path.write_bytes(str(index).encode())
            images = RerankImages(batch_size=4)
            with patch.object(images, '_resize', side_effect=lambda buffers: buffers) as resize:
                output = images.prepare([*paths, paths[0]])
            self.assertEqual([len(call.args[0]) for call in resize.call_args_list], [4, 4, 1])
            self.assertEqual([base64.b64decode(value.split(',')[1]) for value in output],
                             [str(i).encode() for i in range(9)] + [b'0'])

    def test_missing_or_duplicate_response_indices_preserve_original_pool(self):
        model = QwenReranker('http://test')
        model.client.close()
        frame = pd.DataFrame([dict(keyframe_id=i, keyframe_path=f'{i}.jpg') for i in range(5)])
        for indices in ([0, 1, 2, 3], [0, 1, 2, 3, 3]):
            with self.subTest(indices=indices):
                model.client = httpx.Client(transport=httpx.MockTransport(lambda request:
                    httpx.Response(200, json={'data': [dict(index=i, score=.5) for i in indices]})))
                try:
                    with patch.object(model.images, 'prepare', return_value=['data:image/jpeg;base64,eA=='] * 5):
                        output = model.rerank('car', frame)
                    self.assertEqual(output.keyframe_id.tolist(), list(range(5)))
                    self.assertEqual(output.rerank_status.tolist(), ['fallback'] * 5)
                finally:
                    model.client.close()


if __name__ == '__main__':
    unittest.main()
