"""Offline contracts across extraction, Kaggle notebooks and visual indexing."""
import ast
import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from src.retrieval.indexer.faiss.index_builder import create_faiss_index
from src.utils.config import resolve_data_path

BACKEND = Path(__file__).resolve().parents[1]


def notebook_source(name):
    notebook = json.loads((BACKEND / 'notebooks' / name).read_text(encoding='utf-8'))
    return '\n'.join(''.join(cell['source']) for cell in notebook['cells']
                     if cell['cell_type'] == 'code')


def definition(source, name, namespace):
    node = next(node for node in ast.parse(source).body if getattr(node, 'name', None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), name, 'exec'), namespace)
    return namespace[name]


class EmbeddingContracts(unittest.TestCase):
    def test_extractor_paths_match_notebook_indexing_and_dataset_isolation(self):
        source = (BACKEND / 'src/embedding_extraction/pipeline/extract_embeddings.py').read_text()
        cfg = yaml.safe_load((BACKEND / 'configs/embeddings.yaml').read_text())
        indexing = yaml.safe_load((BACKEND / 'configs/indexing.yaml').read_text())
        app = yaml.safe_load((BACKEND / 'configs/app.yaml').read_text())
        model = cfg['models'][0]
        # Exercise the real constructor/path methods without loading GPU models.
        ns = dict(Path=Path, logging=logging, np=np, resolve_data_path=resolve_data_path)
        cls = definition(source, 'ExtractEmbeddingPipeline', ns)
        for configured in ('vllm', 'auto', 'sentence_transformer'):
            for resolved in ('vllm', 'sentence_transformer'):
                ns['load_embedding_model'] = lambda **kw: (SimpleNamespace(engine=resolved), None, None, None)
                pipeline = cls({**cfg, 'model': {**model, 'engine': configured}})
                for dataset, video in [('V3C', '00001'), ('LHE', 'LHE01')]:
                    image = resolve_data_path(cfg['input_keyframes_root']) / dataset / video / '000000.jpg'
                    expected = (resolve_data_path(cfg['output_embeddings_root']) /
                                f"embeddings_{model['key']}_{resolved}" / 'keyframe' /
                                dataset / video / '000000.npy')
                    self.assertEqual(pipeline.output_path_for_image(image), expected)
                    if resolved == 'vllm':
                        spec = indexing['datasets']['available'][dataset.lower()]
                        self.assertEqual(expected, resolve_data_path(spec['embeddings_root']) / dataset / video / '000000.npy')
                        runtime = app['datasets']['available'][dataset.lower()]['semantic_models']['qwen3-vl-embedding-2b']
                        self.assertEqual(spec['index']['output_dir'], runtime['index_dir'])
                        self.assertEqual(spec['source_groups'], [dataset])
        nb = notebook_source('02_embed_keyframes_qwen_vllm_kaggle.ipynb')
        self.assertIn('f"embeddings_{MODEL_KEY}_vllm" / "keyframe"', nb)
        self.assertEqual(model['key'], 'qwen3_vl_embedding_2b')

    def test_optional_asr_missing_json_downloads_only_available_files(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            ns = dict(Path=Path, subprocess=SimpleNamespace(run=lambda *a, **k: calls.append(a)),
                      list_drive_files=lambda _: ['00001.json'], START_VIDEO_ID=1, END_VIDEO_ID=2,
                      rclone='rclone', rclone_config='config', REMOTE='iamtro:')
            download = definition(notebook_source('07_embed_asr_qwen_vllm_kaggle.ipynb'), 'download_folder', ns)
            self.assertEqual(download('drive', Path(directory), '.json', ['00001', '00002'], True), ['00001.json'])
            self.assertEqual(len(calls), 1)
            with self.assertRaises(RuntimeError):
                download('drive', Path(directory), '.json', ['00002'], False)

    def test_preparation_rebuild_is_not_guarded_by_existing_index_or_cache(self):
        tree = ast.parse(notebook_source('08_download_build_backend_bundle_kaggle.ipynb'))
        # Existing files must never suppress rebuilding from newly downloaded ranges.
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                condition = ast.unparse(node.test)
                self.assertNotIn("(directory / 'keyframe.faiss').is_file()", condition)
                self.assertNotIn('cache_path.is_file()', condition)

    def test_invalid_vectors_are_rejected_before_faiss(self):
        for matrix in (np.empty((0, 2)), np.zeros((1, 2)),
                       np.array([[np.nan, 1]]), np.array([[np.inf, 1]])):
            with self.assertRaises(ValueError):
                create_faiss_index(matrix, index_type='flat')
        index = create_faiss_index(np.array([[3., 4.]], dtype='float32'), index_type='flat')
        scores, ids = index.search(np.array([[.6, .8]], dtype='float32'), 1)
        self.assertEqual(ids[0, 0], 0)
        self.assertAlmostEqual(float(scores[0, 0]), 1., places=6)

    def test_default_qwen_run_propagates_extraction_failure(self):
        source = (BACKEND / 'src/embedding_extraction/pipeline/extract_embeddings.py').read_text()
        model = dict(key='qwen3_vl_embedding_2b', backend='qwen3_vl_embedding')
        def fail(**kwargs):
            raise RuntimeError('embedding endpoint failed')
        ns = dict(logging=logging, iter_model_configs=lambda *a, **kw: [model],
                  ExtractEmbeddingPipeline=fail)
        run = definition(source, 'run_multi_model', ns)
        with self.assertLogs(level='ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'embedding endpoint failed'):
                run({})

    def test_related_notebooks_compile(self):
        for name in ('02_embed_keyframes_qwen_vllm_kaggle.ipynb', '07_embed_asr_qwen_vllm_kaggle.ipynb',
                     '08_download_build_backend_bundle_kaggle.ipynb'):
            compile(notebook_source(name), name, 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


if __name__ == '__main__':
    unittest.main()
