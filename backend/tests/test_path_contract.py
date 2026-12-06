"""Path contract across offline producers, media transport and index consumers."""
import ast
from contextlib import asynccontextmanager, redirect_stdout
from copy import deepcopy
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Callable
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import yaml

from src.utils.config import resolve_data_path, resolve_metadata_paths, relativize_metadata

BACKEND = Path(__file__).resolve().parents[1]


def definition(path, name, namespace):
    tree = ast.parse((BACKEND/path).read_text(encoding='utf-8'))
    node = next(n for n in tree.body if getattr(n, 'name', None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


class PathContractTests(unittest.TestCase):
    def test_preprocessing_uses_the_same_config_base_and_ocr_chain(self):
        # Instantiate actual constructors; only expensive model loaders are replaced.
        ns = dict(Path=Path, logging=logging, np=np, Callable=Callable,
                  resolve_data_path=resolve_data_path,
                  load_embedding_model=lambda **kw: (SimpleNamespace(engine='vllm'), None, None, None),
                  load_ocr_model=lambda **kw: object())
        embedding = definition(Path('src/embedding_extraction/pipeline/extract_embeddings.py'), 'ExtractEmbeddingPipeline', ns)
        ocr = definition(Path('src/ocr_extraction/pipeline/extract_ocr.py'), 'ExtractOCRPipeline', ns)
        post = definition(Path('src/ocr_extraction/pipeline/post_process.py'), 'PostOCRPipeline', ns)
        embedding_cfg = yaml.safe_load((BACKEND/'configs/embeddings.yaml').read_text())
        embedding_cfg['model'] = embedding_cfg['models'][0]
        ocr_cfg = yaml.safe_load((BACKEND/'configs/ocr_extraction.yaml').read_text())
        for flag in ('dedupe', 'split_glued_phrases', 'normalize_math_notation', 'repetition_guard', 'post_correction'):
            ocr_cfg['post_process'][flag] = False
        original = Path.cwd()
        try:
            os.chdir(BACKEND)
            emb, raw, corrected = embedding(embedding_cfg), ocr(ocr_cfg), post(ocr_cfg)
            self.assertEqual(emb.input_root, raw.input_root)
            self.assertEqual(raw.output_root, corrected.input_root)
            self.assertEqual(corrected.output_root, resolve_data_path(ocr_cfg['dataset']['root']))
            self.assertEqual(raw.input_root, resolve_data_path('../data/keyframes'))
        finally:
            os.chdir(original)

    def test_color_producer_consumer_keeps_video_ids_and_moves(self):
        from src.color_retrieval.extraction import extract_metadata
        from src.color_retrieval.search import ColorIndex
        with tempfile.TemporaryDirectory() as directory:
            old, new = Path(directory)/'old', Path(directory)/'new'
            (old/'backend').mkdir(parents=True)
            frames = old/'data/keyframes/V3C/00001'
            frames.mkdir(parents=True)
            Image.new('RGB', (10, 10), 'red').save(frames/'000001.png')
            metadata_path = old/'data/metadata.csv'
            pd.DataFrame([dict(dataset='V3C', video_id='00001', keyframe_id='000001',
                keyframe_id_int=1, keyframe_path='../data/keyframes/V3C/00001/000001.png')]).to_csv(metadata_path,index=False)
            output = old/'data/color.npz'
            with patch('src.utils.config.BACKEND_ROOT', old/'backend'):
                result = extract_metadata(metadata_path, output, workers=1)
            self.assertEqual(result['failures'], [])
            shutil.copytree(old, new)
            shutil.rmtree(old)
            index = ColorIndex(new/'data/color.npz', [dict(video_id='00001', keyframe_id_int=1)])
            rows = [dict(video_id='00001', keyframe_id_int=1)]
            from src.color_retrieval.palette import COLOR_NAMES
            matches = index.search(rows, [dict(row=0,col=0,color=COLOR_NAMES[int(index.colors[0,0])])], 1)
            self.assertEqual(matches.iloc[0].video_id, '00001')
            self.assertEqual(matches.iloc[0].score, 1.)

    def test_metadata_conversion_is_explicit_even_if_old_files_still_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            original, current = Path(directory)/'old/backend', Path(directory)/'new/backend'
            original.mkdir(parents=True); current.mkdir(parents=True)
            old_file = original.parent/'data/embeddings/vector.npy'
            old_file.parent.mkdir(parents=True); old_file.touch()
            frame = pd.DataFrame(dict(video_id=['00001'], embedding_path=[str(old_file)]))
            with self.assertRaisesRegex(ValueError, 'must be relative'):
                resolve_metadata_paths(frame, current)
            converted = relativize_metadata(frame, original)
            self.assertEqual(converted.iloc[0].embedding_path, '../data/embeddings/vector.npy')
            loaded = resolve_metadata_paths(converted, current)
            self.assertEqual(Path(loaded.iloc[0].embedding_path), current.parent/'data/embeddings/vector.npy')
            self.assertEqual(loaded.iloc[0].video_id, '00001')
            with self.assertRaises(ValueError):
                relativize_metadata(frame, 'relative/backend')
            with self.assertRaises(ValueError):
                relativize_metadata(pd.DataFrame(dict(embedding_path=['C:/old/vector.npy'])), '/content/repo/backend')

    def test_conversion_cli_preserves_source_ids_order_and_requires_separate_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root/'old.csv', root/'relative.csv'
            original = pd.DataFrame(dict(video_id=['00002','00001'],keyframe_id=['000007','000003'],
                embedding_path=['/content/repo/data/embeddings/000002.npy','/content/repo/data/embeddings/000001.npy']))
            original.to_csv(source,index=False)
            before = source.read_bytes()
            command = [sys.executable,'-m','scripts.retrieval.run','--task','relativize-metadata',
                '--metadata-path',str(source),'--source-backend','/content/repo/backend','--output',str(output)]
            result = subprocess.run(command,cwd=BACKEND,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(source.read_bytes(),before)
            converted = pd.read_csv(output,dtype=str)
            self.assertEqual(converted.video_id.tolist(),['00002','00001'])
            self.assertEqual(converted.keyframe_id.tolist(),['000007','000003'])
            self.assertEqual(converted.embedding_path.iloc[0],'../data/embeddings/000002.npy')
            command[-1] = str(source)
            result = subprocess.run(command,cwd=BACKEND,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(source.read_bytes(),before)

    def test_media_aliases_and_configured_video_root(self):
        from fastapi import FastAPI
        from fastapi.staticfiles import StaticFiles
        from fastapi.testclient import TestClient
        from src.api.legacy.paths import LegacyPaths
        from src.api.legacy.serializers import dict_to_result_FAST
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); backend = root/'backend'; backend.mkdir()
            cfg = yaml.safe_load((BACKEND/'configs/app.yaml').read_text())
            cfg['semantic']['models'] = []; cfg['ocr'] = None
            cfg['datasets']['available'] = {'v3c': cfg['datasets']['available']['v3c']}
            video_root = root/'separate-video-storage'
            cfg['datasets']['available']['v3c']['videos_root'] = str(video_root)
            for path in (root/'data/keyframes/V3C/00001/000001.png',
                         video_root/'V3C/00001.webm', root/'data/map_data/map_keyframe/V3C/00001.csv'):
                path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(b'media fixture')
            tree = ast.parse((BACKEND/'src/api/main.py').read_text(encoding='utf-8'))
            functions = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))
                         and n.name in ('load_config','_dataset_runtime_config','lifespan')]
            def no_models(*args):
                raise RuntimeError('No live model required for HTTP media tests')
            ns = dict(Path=Path, Any=Any, FastAPI=FastAPI, deepcopy=deepcopy, REPO_ROOT=backend,
                load_yaml=lambda _: cfg, asynccontextmanager=asynccontextmanager, os=os,
                LegacyPaths=LegacyPaths, StaticFiles=StaticFiles, build_system=no_models,
                traceback=SimpleNamespace(print_exc=lambda:None), RetrievalSystem=object)
            exec(compile(ast.Module(body=functions,type_ignores=[]),'api_lifespan','exec'),ns)
            app = FastAPI(lifespan=ns['lifespan'])
            with redirect_stdout(io.StringIO()), TestClient(app) as client:
                paths = app.state.dataset_paths['v3c']
                item = dict_to_result_FAST(dict(dataset='V3C',video_id='00001',keyframe_id='000001',
                    keyframe_path='../data/keyframes/V3C/00001/000001.png',video_path='V3C/00001.webm'),
                    paths.keyframes_root,paths.backend_dir,'v3c',videos_root=paths.videos_root)
                self.assertEqual(item['video_rel_path'],'V3C/00001.webm')
                urls = [item['image_url'],item['video_url'],item['map_url'],
                    '/keyframes/V3C/00001/000001.png','/videos/V3C/00001.webm','/mapkeyframes/V3C/00001.csv']
                for url in urls:
                    with self.subTest(url=url):
                        self.assertEqual(client.get(url).status_code,200)

    def test_segment_cli_build_load_and_relocation(self):
        from scripts.build_segment_data import main
        from src.retrieval.hierarchical import SegmentIndex
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'repo'; backend=root/'backend'; backend.mkdir(parents=True)
            data=root/'data'
            maps=data/'map_keyframes/V3C';maps.mkdir(parents=True)
            (maps/'00001.csv').write_text('keyframe_id,timestamp_sec\n000001,1\n')
            for source, folder, field in [('asr','asr','transcript'),('caption','captions','caption')]:
                target=data/folder/'V3C';target.mkdir(parents=True)
                (target/'00001.json').write_text(json.dumps([{field:'test', 'start':0,'end':2}]))
                vectors=data/'embeddings/model'/source/'V3C/00001';vectors.mkdir(parents=True)
                np.save(vectors/'000000.npy',np.eye(1,1024,dtype=np.float32)[0])
            with patch('src.utils.config.BACKEND_ROOT',backend), patch.object(sys,'argv',[
                'build-segment','--dataset','v3c','--data-root','../data','--embeddings-root','../data/embeddings/model','--sources','asr','caption']):
                main()
            moved=Path(directory)/'moved';shutil.copytree(data,moved);shutil.rmtree(root)
            for source in ('asr','caption'):
                loaded=SegmentIndex(moved,'v3c',source)
                try:
                    scores, ids = loaded.index.search(np.eye(1,1024,dtype=np.float32),1)
                    self.assertEqual(int(ids[0,0]),0)
                    self.assertAlmostEqual(float(scores[0,0]),1.)
                finally:
                    loaded.vectors._mmap.close()


if __name__ == '__main__':
    unittest.main()
