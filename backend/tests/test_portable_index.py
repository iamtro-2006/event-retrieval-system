"""Real FAISS round trips across repo roots, without downloading an encoder."""
import ast
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
from pathlib import PurePosixPath
import re
import shutil
import tempfile
import time
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import faiss
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from src.utils.config import (METADATA_PATH_COLUMNS, portable_data_path,
                              resolve_data_path, resolve_metadata_paths, relativize_metadata)
from src.retrieval.indexer.faiss.index_builder import (
    build_matrix_and_metadata, create_faiss_index, save_faiss_index)
from src.retrieval.indexer.faiss.vector_cache import build_vector_cache


class PortableIndexTests(unittest.TestCase):
    def fixture(self, repo):
        backend = repo / 'backend'
        backend.mkdir(parents=True)
        embeddings = repo / 'data/embeddings/model/keyframe'
        maps = repo / 'data/map_keyframes'
        images = repo / 'data/keyframes'
        for dataset, video in [('V3C', '00001'), ('LHE', 'LHE01')]:
            (embeddings / dataset / video).mkdir(parents=True)
            (images / dataset / video).mkdir(parents=True)
            (maps / dataset).mkdir(parents=True)
            pd.DataFrame(dict(keyframe_id=range(12), frame_idx=range(12),
                              timestamp_sec=range(12), fps=[1]*12)).to_csv(
                                  maps / dataset / f'{video}.csv', index=False)
            for i, vector in enumerate(np.eye(12, dtype=np.float32)):
                np.save(embeddings / dataset / video / f'{i:06d}.npy', vector)
                Image.new('RGB', (2, 2), 'red').save(images / dataset / video / f'{i:06d}.png')
        return backend, embeddings, images, maps

    def test_builder_filters_cache_and_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, embeddings, images, maps = self.fixture(Path(directory)/'repo')
            with patch('src.retrieval.indexer.faiss.index_builder.BACKEND_ROOT', backend), \
                 patch('src.retrieval.indexer.faiss.index_builder.pd.read_csv', wraps=pd.read_csv) as read:
                matrix, metadata = build_matrix_and_metadata(
                    '../data/embeddings/model/keyframe', '../data/keyframes',
                    '../data/map_keyframes', source_groups=['V3C'], video_ids=['00001'])
            self.assertEqual(read.call_count, 1)
            self.assertEqual(matrix.shape, (12, 12))
            self.assertEqual(set(metadata.video_id), {'00001'})
            self.assertTrue(metadata.keyframe_path.str.endswith('.png').all())
            with self.assertRaises(RuntimeError):
                build_matrix_and_metadata(embeddings, images, maps, video_ids=[])

    def test_moved_bundle_real_loader_semantic_temporal_and_media(self):
        from src.retrieval.index.faiss_index import FaissIndex
        from src.retrieval.retriever.temporal_search.pipeline.search import temporal_search_from_candidates
        from src.retrieval.retriever.semantic_search.pipeline.search import multi_query_search, image_similarity_search
        from src.api.legacy.serializers import resolve_keyframe_path_from_dict
        from src.color_retrieval.extraction import resolve_frame_path
        for index_type in ('flat', 'hnsw'):
            with self.subTest(index_type=index_type), tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                source, destination = base/'source repo', base/'moved repo'
                backend, embeddings, images, maps = self.fixture(source)
                matrix, metadata = build_matrix_and_metadata(embeddings, images, maps,
                    collection='v3c', source_groups=['V3C'])
                index = create_faiss_index(matrix, index_type=index_type)
                output = source/'data/database/keyframe/V3C'
                index_path, meta_path = save_faiss_index(index, metadata, output,
                    'keyframe.faiss', 'metadata.csv', backend_root=backend)
                build_vector_cache(index_path, output/'vectors_fp32.npy', np.dtype('float32'), 5, True)
                persisted = pd.read_csv(meta_path, dtype={'video_id': str})
                for column in METADATA_PATH_COLUMNS:
                    self.assertTrue(all(value.startswith('../data/') for value in persisted[column]))
                    self.assertFalse(any(PureWindowsPath(value).is_absolute() for value in persisted[column]))
                # Package exactly the requested layout, then remove the original tree.
                archive = base/'event-retrieval-system.zip'
                with zipfile.ZipFile(archive, 'w') as bundle:
                    for path in (source/'data').rglob('*'):
                        if path.is_file():
                            bundle.write(path, path.relative_to(source).as_posix())
                (destination/'backend').mkdir(parents=True)
                with zipfile.ZipFile(archive) as bundle:
                    self.assertTrue(all(name.startswith('data/') for name in bundle.namelist()))
                    bundle.extractall(destination)
                shutil.rmtree(source)
                new_backend = destination/'backend'
                new_output = destination/'data/database/keyframe/V3C'
                loaded_model = SimpleNamespace(model=SimpleNamespace(), preprocess=None,
                                                embedding_dim=12, supports_text=True)
                previous = Path.cwd()
                try:
                    os.chdir(base)  # Neither repo root nor backend/.
                    with patch('src.utils.config.BACKEND_ROOT', new_backend), \
                         patch('src.retrieval.index.faiss_index._shared_loaded_model', return_value=loaded_model):
                        loaded = FaissIndex(new_output/'keyframe.faiss', new_output/'metadata.csv',
                            'test', device='cpu', vector_cache_mode='memmap',
                            vector_cache_path=new_output/'vectors_fp32.npy')
                    q = np.eye(12, dtype=np.float32)[:10]
                    scores, ids = loaded.index.search(q, 1)
                    np.testing.assert_array_equal(ids[:, 0], np.arange(10))
                    np.testing.assert_allclose(scores[:, 0], 1., atol=1e-6)
                    np.testing.assert_array_equal(loaded.index_vectors, np.eye(12, dtype=np.float32))
                    before_records = metadata.to_dict(orient='records')
                    for records, engine in ((before_records, index), (loaded.metadata_records, loaded.index)):
                        semantic = multi_query_search(engine, loaded.search_lock, records,
                            ['first'], q[:1], top_k=3)
                        similar = image_similarity_search(engine, loaded.search_lock, records,
                            q[:1], 'existing image', top_k=3)
                        if records is before_records:
                            before_semantic, before_similar = semantic, similar
                        else:
                            columns = ['video_id', 'keyframe_id', 'retrieval_score', 'avg_score']
                            pd.testing.assert_frame_equal(before_semantic[columns], semantic[columns])
                            columns = ['video_id', 'keyframe_id', 'score']
                            pd.testing.assert_frame_equal(before_similar[columns], similar[columns])
                    for row in loaded.metadata_records:
                        for column in METADATA_PATH_COLUMNS:
                            self.assertTrue(Path(row[column]).is_file())
                        image = resolve_keyframe_path_from_dict(row, destination/'data/keyframes', new_backend)
                        self.assertTrue(Path(image).is_file())
                        self.assertTrue(resolve_frame_path(row, new_output/'metadata.csv').is_file())
                    cached = temporal_search_from_candidates(q[:2], ['a', 'b'], loaded.metadata,
                        embedding_matrix=loaded.index_vectors)
                    fallback = temporal_search_from_candidates(q[:2], ['a', 'b'], loaded.metadata,
                        allow_npy_fallback=True)
                    self.assertFalse(cached.empty)
                    pd.testing.assert_frame_equal(cached, fallback)
                    # Legacy absolute metadata, including Windows -> POSIX moves.
                    for old_root in ('/content/event-retrieval-system', '/kaggle/working/event-retrieval-system',
                                     'C:/old/event-retrieval-system'):
                        old = persisted.copy()
                        for column in METADATA_PATH_COLUMNS:
                            old[column] = old[column].str.replace('../data/', old_root+'/data/', regex=False)
                        with self.assertRaisesRegex(ValueError, 'must be relative'):
                            resolve_metadata_paths(old, new_backend)
                        converted = relativize_metadata(old, old_root+'/backend')
                        repaired = resolve_metadata_paths(converted, new_backend)
                        for column in METADATA_PATH_COLUMNS:
                            self.assertTrue(all(Path(p).is_file() for p in repaired[column]))
                    # Close Windows mmap handles before temporary directory cleanup.
                finally:
                    if 'loaded' in locals() and loaded._vector_cache is not None:
                        loaded._vector_cache._mmap.close()
                    os.chdir(previous)

    def test_missing_empty_external_and_backslash_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'repo/backend'
            root.mkdir(parents=True)
            expected = root.parent/'data/keyframes/V3C/00001/000001.jpg'
            for value in ('../data/keyframes/V3C/00001/000001.jpg',
                          '..\\data\\keyframes\\V3C\\00001\\000001.jpg'):
                self.assertEqual(resolve_data_path(value, root), expected)
            frame = pd.DataFrame(dict(keyframe_path=[None, '', np.nan]))
            pd.testing.assert_frame_equal(frame, resolve_metadata_paths(frame, root))
            external = Path(directory)/'external.npy'
            external.touch()
            self.assertEqual(resolve_data_path(external, root), external)
            self.assertFalse(Path(portable_data_path(expected, root)).is_absolute())
            if os.name == 'nt':
                self.assertEqual(resolve_data_path('Z:/external/vector.npy', root), Path('Z:/external/vector.npy'))
                with self.assertRaises(ValueError):
                    resolve_data_path('/foreign/external/vector.npy', root)
            else:
                with self.assertRaises(ValueError):
                    resolve_data_path('Z:/external/vector.npy', root)

    def test_colab_notebook_code_and_five_steps(self):
        notebook = json.loads((Path(__file__).resolve().parents[1]/'notebooks/09_package_v3c1_visual_index_colab.ipynb').read_text(encoding='utf-8'))
        headings = []
        for cell in notebook['cells']:
            source = ''.join(cell['source'])
            if cell['cell_type'] == 'code':
                ast.parse(source)
            elif source.startswith('## Bước'):
                headings.append(source.splitlines()[0])
        self.assertEqual(len(headings), 5)

    def test_colab_rejects_corrupt_vectors_and_unsafe_members(self):
        notebook = json.loads((Path(__file__).resolve().parents[1]/'notebooks/09_package_v3c1_visual_index_colab.ipynb').read_text(encoding='utf-8'))
        source = next(''.join(c['source']) for c in notebook['cells']
                      if c['cell_type'] == 'code' and 'def embedding_members(' in ''.join(c['source']))
        ns = dict(np=np, PurePosixPath=PurePosixPath, re=re, io=io)
        exec(source, ns)
        cases = [('../000001.npy', np.ones(3)), ('/000001.npy', np.ones(3)),
                 ('00002/000001.npy', np.ones(3)), ('000001.txt', np.ones(3)),
                 ('000001.npy', np.zeros(3)), ('000001.npy', np.array([np.nan, 1.])),
                 ('000001.npy', np.ones((2, 3))), ('000001.npy', np.ones(3, dtype=int))]
        for name, vector in cases:
            with self.subTest(name=name, shape=vector.shape, dtype=str(vector.dtype)):
                content = io.BytesIO()
                payload = io.BytesIO()
                np.save(payload, vector)
                with zipfile.ZipFile(content, 'w') as bundle:
                    bundle.writestr(name, payload.getvalue())
                content.seek(0)
                with zipfile.ZipFile(content) as bundle, self.assertRaises(ValueError):
                    ns['embedding_members'](bundle, '00001')


    @patch("tqdm.notebook.tqdm", tqdm)
    def test_colab_local_check_build_query_zip_and_failure_gate(self):
        """Execute notebook cells themselves with offline Drive archives."""
        backend_source = Path(__file__).resolve().parents[1]
        notebook = json.loads((backend_source/'notebooks/09_package_v3c1_visual_index_colab.ipynb').read_text(encoding='utf-8'))
        cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        validation = next(c for c in cells if 'def embedding_members(' in c)
        check = next(c for c in cells if '# Clear previous readiness' in c)
        conversion = next(c for c in cells if '# Convert/recover local data' in c)
        build = next(c for c in cells if 'built = build_faiss_artifacts(' in c)
        query = next(c for c in cells if 'chosen = np.random.default_rng(42)' in c)
        package = next(c for c in cells if "archive = REPO.parent / 'event-retrieval-system.zip'" in c)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            repo = base/'event-retrieval-system'
            backend = repo/'backend'
            (backend/'configs').mkdir(parents=True)
            import yaml
            cfg = yaml.safe_load((backend_source/'configs/indexing.yaml').read_text())
            cfg['index']['type'] = 'flat'
            (backend/'configs/indexing.yaml').write_text(yaml.safe_dump(cfg))
            data = repo/'data'
            embeddings = data/'embeddings/embeddings_qwen3_vl_embedding_2b_vllm/keyframe/V3C'
            maps, reports = data/'map_data/map_keyframe/V3C', data/'_reports/v3c1'
            for folder in (embeddings, maps, reports):
                folder.mkdir(parents=True)
            source_map = base/'00001.csv'
            pd.DataFrame(dict(keyframe_id=range(12), timestamp_sec=range(12))).to_csv(source_map, index=False)
            source_zip = base/'00001.zip'
            with zipfile.ZipFile(source_zip, 'w') as bundle:
                for i, vector in enumerate(np.eye(12, 2048, dtype=np.float32)):
                    stream = io.BytesIO()
                    np.save(stream, vector)
                    bundle.writestr(f'00001/{i:06d}.npy', stream.getvalue())
            ns = dict(Path=Path, PurePosixPath=PurePosixPath, np=np, pd=pd, shutil=shutil,
                      zipfile=zipfile, io=io, csv=csv, re=re, sys=sys, os=os, time=time,
                      json=json, hashlib=hashlib, tqdm=tqdm, REPO=repo, BACKEND=backend,
                      DATA=data, EMBEDDINGS=embeddings, MAPS=maps, REPORTS=reports,
                      START_ID=1, END_ID=1, SKIP_MISSING_VIDEOS=False,
                      MODEL_DIR='embeddings_qwen3_vl_embedding_2b_vllm')
            ns['local_source'] = lambda kind, video: (
                source_map if kind == 'map_keyframes' else source_zip, 'downloaded', {})
            ns['file_digest'] = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            exec(validation, ns)
            with patch('src.utils.config.BACKEND_ROOT', backend), \
                 patch('src.retrieval.indexer.faiss.index_builder.BACKEND_ROOT', backend):
                for cell in (check, conversion, build, query, package):
                    exec(cell, ns)
            self.assertTrue(ns['QUERY_OK'])
            result = pd.read_csv(reports/'queries.csv')
            self.assertEqual(len(result), 10)
            self.assertTrue(result.passed.all())
            self.assertTrue((result.search_ms >= 0).all())
            archive = base/'event-retrieval-system.zip'
            with zipfile.ZipFile(archive) as bundle:
                self.assertIn('data/database/faiss_qwen3_vl_embedding_2b_vllm/keyframe/V3C_vllm/metadata.csv', bundle.namelist())
                self.assertTrue(all(p.startswith('data/') for p in bundle.namelist()))
            ns['local_source'] = lambda *args: (None, 'missing_source', None)
            with self.assertRaises(RuntimeError):
                exec(check, ns)
            with self.assertRaises(RuntimeError):
                exec(package, ns)


if __name__ == '__main__':
    unittest.main()
