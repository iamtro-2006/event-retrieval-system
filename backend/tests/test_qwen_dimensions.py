"""Qwen native 2048 -> normalized 1024, shared by files, text and images."""
import base64
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import faiss
import httpx
import numpy as np
import pandas as pd
import torch

from src.embedding_extraction.utils.similarity import truncate_normalize, convert_embedding_file
from src.embedding_extraction.models.backends.qwen_vllm import QwenVllmEncoder, EMBEDDING_DIM
from src.embedding_extraction.models.backends.qwen3_vl_embedding import Qwen3VLEncoder
from src.retrieval.indexer.faiss.index_builder import build_faiss_artifacts


class QwenDimensionTests(unittest.TestCase):
    def setUp(self):
        self.native = np.random.default_rng(123).normal(size=(10,2048)).astype(np.float32)
        self.expected = self.native[:,:1024].copy()
        self.expected /= np.linalg.norm(self.expected, axis=1, keepdims=True)

    def encoder(self):
        def respond(request):
            content = json.loads(request.content)['messages'][1]['content']
            if content[0]['type'] == 'image_url':
                label = base64.b64decode(content[0]['image_url']['url'].split(',',1)[1]).decode()
            else:
                label = content[0]['text']
            return httpx.Response(200,json={'data':[{'embedding':self.native[int(label)].tolist()}]})
        encoder = QwenVllmEncoder()
        encoder.client.close()
        encoder.client = httpx.Client(transport=httpx.MockTransport(respond))
        self.addCleanup(encoder.close)
        return encoder

    def test_vllm_text_image_and_empty_batches_return_1024(self):
        encoder = self.encoder()
        self.assertEqual(EMBEDDING_DIM,1024)
        np.testing.assert_allclose(encoder.encode_text(['0','1']).numpy(),self.expected[:2],atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory)/'frame.jpg'; image.write_bytes(b'0')
            np.testing.assert_allclose(encoder.encode_image_paths([image]),self.expected[:1],atol=1e-6)
        self.assertEqual(tuple(encoder.encode_text([]).shape),(0,1024))
        self.assertEqual(encoder.encode_image_paths([]).shape,(0,1024))

    def test_sentence_transformer_text_images_and_loader_report_same_dimension(self):
        native = self.native
        class FakeModel:
            def encode(self, documents, **kwargs):
                return native[:len(documents)]
            def eval(self): return self
            def get_sentence_embedding_dimension(self): return 2048
        model = FakeModel()
        encoder = Qwen3VLEncoder(model,method='encode',normalize_embeddings=True,embedding_dim=1024)
        np.testing.assert_allclose(encoder.encode_text(['a','b']).numpy(),self.expected[:2],atol=1e-6)
        np.testing.assert_allclose(encoder.encode_image_paths([Path('a'),Path('b')]),self.expected[:2],atol=1e-6)
        from src.embedding_extraction.models.backends.qwen3_vl_embedding import load, MODEL_ID
        with patch('src.embedding_extraction.models.backends.qwen3_vl_embedding.resolve_engine',return_value='sentence_transformer'), \
             patch.dict('sys.modules',{'sentence_transformers':SimpleNamespace(SentenceTransformer=lambda *a,**kw:model)}):
            loaded = load(MODEL_ID,device_name='cpu',precision='fp32')
        self.assertEqual(loaded.embedding_dim,1024)
        self.assertEqual(loaded.model.embedding_dim,1024)

    def test_composed_images_and_text_are_one_model_input(self):
        encoder = QwenVllmEncoder()
        encoder.client.close()
        requests = []
        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'data':[{'embedding':self.native[0].tolist()}]})
        encoder.client = httpx.Client(transport=httpx.MockTransport(respond))
        self.addCleanup(encoder.close)
        with tempfile.TemporaryDirectory() as directory:
            images = [Path(directory)/f'{i}.jpg' for i in range(2)]
            for i, path in enumerate(images): path.write_bytes(str(i).encode())
            vector = encoder.encode_composed('same car, in red', images)
        self.assertEqual(len(requests), 1)
        content = requests[0]['messages'][1]['content']
        self.assertEqual([part['type'] for part in content], ['image_url','image_url','text'])
        self.assertEqual(content[-1]['text'], 'same car, in red')
        np.testing.assert_allclose(vector, self.expected[:1], atol=1e-6)

    def test_conversion_is_idempotent_atomic_and_rejects_invalid_files(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/'vector.npy'
            for shape in ((2048,),(1,2048)):
                np.save(file,self.native[0].reshape(shape))
                self.assertEqual(convert_embedding_file(file),'converted')
                actual=np.load(file)
                self.assertEqual(actual.shape,shape[:-1]+(1024,))
                np.testing.assert_allclose(actual.reshape(-1),self.expected[0],atol=1e-6)
                before=file.read_bytes(); timestamp=file.stat().st_mtime_ns
                self.assertEqual(convert_embedding_file(file),'unchanged')
                self.assertEqual(file.read_bytes(),before)
                self.assertEqual(file.stat().st_mtime_ns,timestamp)
            for bad in (np.zeros(2048),np.ones(1536),np.ones((2,2048)),np.ones(1024),
                        np.full(2048,np.nan),np.ones(2048,dtype=int),np.r_[np.zeros(1024),np.ones(1024)]):
                np.save(file,bad);before=file.read_bytes()
                with self.assertRaises(ValueError): convert_embedding_file(file)
                self.assertEqual(file.read_bytes(),before)
            np.save(file,self.native[0]);before=file.read_bytes()
            with patch('src.embedding_extraction.utils.similarity.os.replace',side_effect=OSError('disk error')):
                with self.assertRaises(OSError):convert_embedding_file(file)
            self.assertEqual(file.read_bytes(),before)
            self.assertEqual(list(Path(directory).glob('*.partial')),[])

    def test_real_batch_build_query_cache_and_temporal_use_converted_files(self):
        from src.retrieval.index.faiss_index import FaissIndex
        from src.retrieval.retriever.temporal_search.pipeline.search import temporal_search_from_candidates
        for kind in ('flat','hnsw'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                repo=Path(directory);backend=repo/'backend';backend.mkdir()
                vectors=repo/'data/embeddings/model/keyframe/V3C/00001';vectors.mkdir(parents=True)
                maps=repo/'data/map_keyframes/V3C';maps.mkdir(parents=True)
                pd.DataFrame(dict(keyframe_id=range(10),timestamp_sec=range(10))).to_csv(maps/'00001.csv',index=False)
                for i,vector in enumerate(self.native):
                    path=vectors/f'{i:06d}.npy';np.save(path,vector);convert_embedding_file(path)
                cfg=dict(type=kind,metric='cosine',expected_dimension=1024)
                output=repo/'data/database/V3C_vllm'
                with patch('src.retrieval.indexer.faiss.index_builder.build_matrix_and_metadata', wraps=__import__(
                    'src.retrieval.indexer.faiss.index_builder',fromlist=['build_matrix_and_metadata']).build_matrix_and_metadata) as batch_loader:
                    result=build_faiss_artifacts(vectors.parents[1],repo/'data/keyframes',maps.parent,
                        output,cfg,source_groups=['V3C'],batch_size=3,backend_root=backend)
                    self.assertTrue(all(len(call.kwargs['_paths'])<=3 for call in batch_loader.call_args_list))
                model=self.encoder()
                loaded_model=SimpleNamespace(model=model,preprocess=None,embedding_dim=1024,supports_text=True)
                loaded=None
                try:
                    with patch('src.utils.config.BACKEND_ROOT',backend), \
                         patch('src.retrieval.index.faiss_index._shared_loaded_model',return_value=loaded_model):
                        loaded=FaissIndex(result['index_path'],result['metadata_path'],
                            'Qwen/Qwen3-VL-Embedding-2B',backend='qwen3_vl_embedding',device='cpu',
                            vector_cache_mode='memmap',vector_cache_path=result['vector_cache_path'])
                    queries=loaded.encode_texts([str(i) for i in range(10)])
                    self.assertEqual(queries.shape,(10,1024))
                    scores,ids=loaded.index.search(queries,1)
                    np.testing.assert_array_equal(ids[:,0],np.arange(10))
                    np.testing.assert_allclose(scores[:,0],1.,atol=1e-5)
                    np.testing.assert_allclose(loaded.index_vectors,self.expected,atol=1e-6)
                    cache=temporal_search_from_candidates(queries[:2],['0','1'],loaded.metadata,embedding_matrix=loaded.index_vectors)
                    files=temporal_search_from_candidates(queries[:2],['0','1'],loaded.metadata,allow_npy_fallback=True)
                    pd.testing.assert_frame_equal(cache,files)
                finally:
                    if loaded is not None: loaded._vector_cache._mmap.close()
                # Out-of-memory preflight fails before allocating or replacing artifacts.
                before=result['index_path'].read_bytes()
                with self.assertRaises(MemoryError):
                    build_faiss_artifacts(vectors.parents[1],repo/'data/keyframes',maps.parent,
                        output,cfg,batch_size=3,backend_root=backend,memory_budget_bytes=1)
                self.assertEqual(result['index_path'].read_bytes(),before)
                originals={key:result[key].read_bytes() for key in ('index_path','metadata_path','vector_cache_path')}
                np.save(vectors/'000009.npy',np.full(1024,np.nan,dtype=np.float32))
                with self.assertRaises(ValueError):
                    build_faiss_artifacts(vectors.parents[1],repo/'data/keyframes',maps.parent,
                        output,cfg,batch_size=3,backend_root=backend)
                for key,content in originals.items(): self.assertEqual(result[key].read_bytes(),content)
                self.assertEqual(list(output.glob('.faiss-build-*')),[])


if __name__=='__main__': unittest.main()
