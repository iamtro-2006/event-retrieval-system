"""CPU contracts for OpenCV image preparation; GPU execution is a Kaggle check."""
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

    def test_uploaded_bytes_preserve_order_and_duplicates(self):
        images = RerankImages(batch_size=2)
        with patch.object(images, "_encode", side_effect=lambda b:b) as encode, patch.object(Path, "read_bytes", side_effect=AssertionError):
            buffers = [b"first", b"second", b"first"]
            self.assertEqual(images.prepare(buffers), buffers)
            self.assertEqual(encode.call_count, 2)

    def test_opencv_no_upscale_and_preserves_aspect(self):
        import io
        images = RerankImages()
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder)/f"{i}.png" for i in range(2)]
            for path, size in zip(paths, [(16, 12), (1280, 720)]):
                Image.new("RGB", size).save(path)
            values = images.prepare(paths)
            self.assertEqual([Image.open(io.BytesIO(base64.b64decode(v.split(",")[1]))).size
                              for v in values], [(16, 12), (448, 252)])

    def test_invalid_image_raises(self):
        with self.assertRaises(ValueError):
            RerankImages().prepare([b"invalid"])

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
        with patch.object(model.images, 'prepare', side_effect=RuntimeError('OpenCV failed')):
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
        self.assertNotIn('requirements-rerank-dali.txt', source)
        self.assertIn('"num_threads": CPU_WORKERS', source)
        self.assertNotIn('probe_image', source)
        self.assertIn('get_rerank_images(', source)
        self.assertNotIn('image_backend', source)
        self.assertNotIn('RERANK_IMAGE_BACKEND', source)
        self.assertIn('RERANK_BATCH_SIZE = 16 if COLAB else 8', source)
        self.assertNotIn('max(host_config["reranking"]["batch_size"], 6)', source)

        self.assertIn("RERANK_GPU = 0 if COLAB else 1", source)

    def test_hf_cdn_reuses_async_session_and_keeps_frame_ids(self):
        import asyncio
        from types import SimpleNamespace
        from src.api.hf_media import Media
        media = Media("test/test", "unused", 128, 32)
        self.addCleanup(media.close)
        rows = [{"video_id": "00001", "keyframe_id": i} for i in range(200)]
        loops = set()

        async def fetch(url, headers, allow_redirects):
            self.assertTrue(url.startswith("https://huggingface.co/buckets/test/test/resolve/keyframes/"))
            self.assertEqual(headers, {"Authorization": "Bearer unused"})
            self.assertTrue(allow_redirects)
            loops.add(asyncio.get_running_loop())
            await asyncio.sleep(0)
            return SimpleNamespace(status_code=200, content=b"RIFF1234WEBP" + url.encode())

        with patch.object(media, "sign", side_effect=AssertionError("Unexpected separate URL resolution")), \
             patch.object(media.cdn, "get", side_effect=fetch) as get:
            for _ in range(2):
                batches = list(media.batches("v3c", rows))
                self.assertEqual([len(ids) for ids, _ in batches], [32] * 6 + [8])
                for ids, images in batches:
                    for i, image in zip(ids, images, strict=True):
                        self.assertTrue(image.endswith(f"/{i:06d}.webp".encode()))
            self.assertEqual(get.call_count, 200)
            self.assertEqual(loops, {media.loop})

    def test_webp_to_jpeg(self):
        import io, base64
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(buf, "WEBP")
        data = buf.getvalue()
        self.assertTrue(get_rerank_images().prepare([data])[0].startswith("data:image/jpeg;base64,"))

    def test_hf_chunks_keep_identity_and_fail_atomically(self):
        from types import SimpleNamespace
        model = QwenReranker("http://test")
        self.addCleanup(model.client.close)
        model.dataset = "v3c"
        model.media = SimpleNamespace(batches=lambda *_: [([2, 0], [.9, .6]), ([1], [.2])])
        model.images = SimpleNamespace(prepare=lambda values: values)
        model._score = lambda query, values: values
        frame = pd.DataFrame({"keyframe_id": [0, 1, 2]})
        self.assertEqual(model.rerank("dog", frame).keyframe_id.tolist(), [2, 0, 1])
        model._score = lambda query, values: values if len(values) > 1 else [float("nan")]
        self.assertEqual(model.rerank("dog", frame).keyframe_id.tolist(), [0, 1, 2])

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
            with patch.object(model.images, '_encode', return_value='data:image/jpeg;base64,eA=='), \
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

    def test_whole_pool_is_encoded_once_per_unique_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / f'{i}.jpg' for i in range(9)]
            for index, path in enumerate(paths):
                path.write_bytes(str(index).encode())
            images = RerankImages(batch_size=4)
            def encode(path):
                return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()
            with patch.object(images, "_encode", side_effect=encode) as resize:
                output = images.prepare([*paths, paths[0]])
            self.assertEqual(resize.call_count, 9)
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
