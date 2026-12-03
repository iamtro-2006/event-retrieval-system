"""Exercise the notebook's real ZIP/download helpers without Drive or a GPU."""
import ast
import gc
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile
import zlib
from types import SimpleNamespace

import faiss
import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm


NOTEBOOK = Path(__file__).resolve().parents[1]/'notebooks/visual_search_kaggle.ipynb'


def notebook_helpers():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    namespace = dict(globals())
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), 'exec'), namespace)
    return notebook, namespace


class VisualArchiveNotebookTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = self.root/'repo'; self.repo.mkdir()
        self.state = self.root/'state'
        self.notebook, self.ns = notebook_helpers()

    def archive(self, entries):
        archive = self.root/'event-retrieval-system.zip'
        with zipfile.ZipFile(archive, 'w') as output:
            for name, value in entries:
                # ZipInfo on Windows otherwise normalizes backslashes itself.
                if isinstance(name, str) and chr(92) in name:
                    raw = zipfile.ZipInfo()
                    raw.filename = name
                    name = raw
                output.writestr(name, value)
        return archive

    def extract(self, archive, required=('data/index',), sha=None):
        sha = sha or self.ns['archive_digests'](archive)['sha256']
        return self.ns['extract_data_archive'](archive, self.repo, self.state, sha, required)

    def fixture_index(self, dimension=1024):
        index_dir = self.repo/'data/database/index'; index_dir.mkdir(parents=True)
        matrix = np.random.default_rng(42).normal(size=(12, dimension)).astype('float32')
        faiss.normalize_L2(matrix)
        index = faiss.IndexHNSWFlat(dimension, 8, faiss.METRIC_INNER_PRODUCT)
        index.add(matrix)
        faiss.write_index(index, str(index_dir/'keyframe.faiss'))
        np.save(index_dir/'vectors_fp32.npy', matrix)
        rows = []
        for i in range(len(matrix)):
            rows.append(dict(dataset='v3c', video_id='00001', keyframe_id=f'{i:06d}',
                embedding_path=f'../data/embeddings/V3C/00001/{i:06d}.npy',
                keyframe_path=f'../data/keyframes/V3C/00001/{i:06d}.jpg',
                map_path='../data/map_keyframes/V3C/00001.csv'))
        pd.DataFrame(rows).to_csv(index_dir/'metadata.csv', index=False)
        maps = self.repo/'data/map_keyframes/V3C'; maps.mkdir(parents=True)
        (maps/'00001.csv').write_text('keyframe_id,timestamp_sec\n000000,0\n')
        return index_dir

    def test_all_cells_compile_and_no_rebuild_or_monkeypatch(self):
        source = ''
        for cell in self.notebook['cells']:
            if cell['cell_type'] == 'code':
                code = ''.join(cell['source'])
                compile(code, str(NOTEBOOK), 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
                source += code
        for forbidden in ('build_faiss_artifacts(', 'build_matrix_and_metadata(',
                          'create_faiss_index(', 'build_vector_cache(', 'unittest.mock'):
            self.assertNotIn(forbidden, source)
        self.assertIn("DATA = REPO / 'data'", source)
        self.assertIn("ARCHIVE = SCRATCH / 'ers-downloads/event-retrieval-system.zip'", source)
        self.assertIn("VLLM_VENV = SCRATCH / 'ers-vllm-venv'", source)
        self.assertNotIn('extract_consuming_archive', source)

    def test_drive_lookup_only_lists_root_and_backend(self):
        calls = []
        def listing(config, remote, folder, dirs=False):
            calls.append((folder, dirs))
            return ([dict(Name='backend', ID='folder')] if dirs else
                    [dict(Name='event-retrieval-system.zip', ID='zip-id', Size=123)])
        self.ns['rclone_json'] = listing
        source = self.ns['find_drive_archive']('config', 'remote:', 'root')
        self.assertEqual(source['ID'], 'zip-id')
        self.assertEqual(calls, [('root', True), ('folder', False)])
        self.ns['rclone_json'] = lambda *args: []
        with self.assertRaisesRegex(RuntimeError, 'backend folder'):
            self.ns['find_drive_archive']('config', 'remote:', 'root')

    def test_download_by_id_reuse_corruption_and_failed_checksum(self):
        content = b'a ZIP fixture'
        source = dict(ID='zip-id', Size=len(content), ModTime='timestamp',
                      Hashes={'MD5': hashlib.md5(content).hexdigest()})
        target = self.root/'downloads/file.zip'
        calls = []
        def download(command, size):
            calls.append(command)
            Path(command[command.index('zip-id')+1]).write_bytes(content)
        self.ns['stream_rclone'] = download
        run = self.ns['download_drive_archive']
        run(source, target, 'config', 'remote:', 'root')
        self.assertIn('copyid', calls[0])
        run(source, target, 'config', 'remote:', 'root')
        self.assertEqual(len(calls), 1)
        target.write_bytes(b'x'*len(content))
        run(source, target, 'config', 'remote:', 'root')
        self.assertEqual(len(calls), 2)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            run(source, target, 'config', 'remote:', 'root', expected_sha='bad')
        self.assertEqual(target.read_bytes(), content)

    def test_extract_full_prebuilt_bundle_preserves_bytes_and_queries(self):
        index_dir = self.fixture_index()
        originals = {p.relative_to(self.repo).as_posix(): p.read_bytes()
                     for p in (self.repo/'data').rglob('*') if p.is_file()}
        archive = self.archive(originals.items())
        shutil.rmtree(self.repo/'data')
        required = [name for name in originals if '/index/' in name]
        state = self.extract(archive, required)
        self.assertTrue(state['complete'])
        self.assertEqual(originals, {name: (self.repo/name).read_bytes() for name in originals})
        report = self.ns['verify_prebuilt_visual'](index_dir, 'v3c', self.repo/'data/map_keyframes')
        self.assertEqual(report['dimension'], 1024)
        self.assertEqual(report['sampled_queries'], 10)
        mtime = (index_dir/'keyframe.faiss').stat().st_mtime_ns
        self.extract(archive, required)
        self.assertEqual((index_dir/'keyframe.faiss').stat().st_mtime_ns, mtime)

    def test_interrupted_extraction_resumes_and_repairs_same_size_corruption(self):
        archive = self.archive([('data/index', b'index'), ('data/other', b'other')])
        real_replace = os.replace
        def interrupt(source, destination):
            if Path(destination).name == 'other': raise OSError('interrupted')
            return real_replace(source, destination)
        with patch.object(os, 'replace', side_effect=interrupt):
            with self.assertRaisesRegex(OSError, 'interrupted'): self.extract(archive)
        self.assertFalse(json.loads((self.state/'extraction.json').read_text())['complete'])
        (self.repo/'data/index').write_bytes(b'wrong')
        self.extract(archive)
        self.assertEqual((self.repo/'data/index').read_bytes(), b'index')
        self.assertEqual((self.repo/'data/other').read_bytes(), b'other')

    def test_reject_unsafe_duplicate_missing_and_mixed_snapshots(self):
        for name in ('../escape', '/data/escape', 'data/../../escape',
                     'data\\escape', 'data/C:/escape', 'backend/config.yaml'):
            with self.subTest(name=name):
                archive = self.archive([('data/index', b'index'), (name, b'bad')])
                with self.assertRaisesRegex(ValueError, 'Unsafe'): self.extract(archive)
                self.assertFalse((self.repo/'data').exists())
        link = zipfile.ZipInfo('data/link'); link.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            self.extract(self.archive([('data/index', b'index'), (link, b'/outside')]))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.extract(self.archive([('data/index', b'index'), ('data/INDEX', b'duplicate')]))
        with self.assertRaisesRegex(ValueError, 'lacks required'):
            self.extract(self.archive([('data/unrelated', b'other')]))
        self.extract(self.archive([('data/index', b'original')]))
        with self.assertRaisesRegex(RuntimeError, 'another/unmanaged snapshot'):
            self.extract(self.archive([('data/index', b'changed')]))
        self.assertEqual((self.repo/'data/index').read_bytes(), b'original')

    def test_preflight_rejects_old_dimension_cache_and_paths(self):
        index_dir = self.fixture_index(2048)
        verify = self.ns['verify_prebuilt_visual']
        maps = self.repo/'data/map_keyframes'
        with self.assertRaisesRegex(ValueError, '1024-d'): verify(index_dir, 'v3c', maps)
        shutil.rmtree(self.repo/'data')
        index_dir = self.fixture_index()
        matrix = np.load(index_dir/'vectors_fp32.npy')
        np.save(index_dir/'vectors_fp32.npy', matrix.astype('float16'))
        with self.assertRaisesRegex(ValueError, 'FAISS/cache mismatch'): verify(index_dir, 'v3c', maps)
        np.save(index_dir/'vectors_fp32.npy', matrix)
        metadata = pd.read_csv(index_dir/'metadata.csv', dtype=str)
        metadata.loc[0, 'embedding_path'] = '/content/old.npy'
        metadata.to_csv(index_dir/'metadata.csv', index=False)
        with self.assertRaisesRegex(ValueError, 'portable'): verify(index_dir, 'v3c', maps)

    def test_crc_and_disk_failures_do_not_publish_incomplete_files(self):
        archive = self.archive([('data/index', b'payload')])
        with patch.object(shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(OSError, 'Not enough disk'): self.extract(archive)
        self.assertFalse((self.repo/'data/index').exists())
        with zipfile.ZipFile(archive) as bundle:
            info = bundle.infolist()[0]
            offset = info.header_offset+30+len(info.filename.encode())+len(info.extra)
        content = bytearray(archive.read_bytes()); content[offset] ^= 1
        archive.write_bytes(content)
        with self.assertRaises(zipfile.BadZipFile): self.extract(archive)
        self.assertFalse((self.repo/'data/index').exists())
        self.assertFalse(json.loads((self.state/'extraction.json').read_text())['complete'])

    def test_real_runtime_config_uses_relative_paths_without_rewriting_data(self):
        from src.utils.config import resolve_data_path
        import src.utils.config as config_module
        index_dir = self.fixture_index()
        backend = self.repo/'backend'; backend.mkdir()
        cfg = yaml.safe_load((NOTEBOOK.parents[1]/'configs/app.yaml').read_text())
        spec = cfg['datasets']['available']['v3c']
        spec['semantic_models']['qwen3-vl-embedding-2b']['index_dir'] = '../data/database/index'
        self.state.mkdir()
        self.ns.update(base_cfg=cfg, spec=spec, DATASET='v3c', INDEX_DIR=index_dir,
                       resolve_data_path=resolve_data_path, VISUAL_ENGINE='vllm',
                       WORK=self.root, STATE_DIR=self.state)
        before = (index_dir/'metadata.csv').read_bytes()
        cell = next(''.join(c['source']) for c in self.notebook['cells']
                    if ''.join(c['source']).startswith('def verify_prebuilt_visual'))
        with patch.object(config_module, 'BACKEND_ROOT', backend), patch.dict(os.environ):
            exec(compile(cell, str(NOTEBOOK), 'exec'), self.ns)
            runtime_path = Path(os.environ['CONFIG_PATH'])
            self.assertFalse(runtime_path.is_relative_to(self.repo/'data'))
            runtime = yaml.safe_load(runtime_path.read_text())
        self.assertEqual(list(runtime['datasets']['available']), ['v3c'])
        self.assertEqual(runtime['datasets']['available']['v3c']['root'], '../data')
        model = runtime['semantic']['models'][0]
        self.assertFalse(model['allow_npy_fallback'])
        self.assertEqual(model['model_extra']['engine'], 'vllm')
        self.assertEqual((index_dir/'metadata.csv').read_bytes(), before)

    def test_move_cached_zip_to_scratch_preserves_archive_and_marker(self):
        import errno
        for cross_device in (False, True):
            with self.subTest(cross_device=cross_device):
                source = self.root/f'working-{cross_device}/event-retrieval-system.zip'
                source.parent.mkdir()
                source.write_bytes(b'verified ZIP contents')
                source.with_suffix('.download.json').write_text('{"sha256":"original"}')
                target = self.root/f'scratch-{cross_device}/event-retrieval-system.zip'
                real_replace = os.replace
                def replace(old, new):
                    if cross_device and Path(old) == source: raise OSError(errno.EXDEV, 'cross-device')
                    return real_replace(old, new)
                with patch.object(os, 'replace', side_effect=replace):
                    self.ns['move_archive_to_scratch'](source, target)
                self.assertFalse(source.exists())
                self.assertEqual(target.read_bytes(), b'verified ZIP contents')
                self.assertEqual(json.loads(target.with_suffix('.download.json').read_text())['sha256'], 'original')

    def test_cross_device_move_keeps_source_if_copy_is_damaged(self):
        import errno
        source = self.root/'original.zip'; source.write_bytes(b'original ZIP')
        target = self.root/'scratch/archive.zip'
        with patch.object(os, 'replace', side_effect=OSError(errno.EXDEV, 'cross-device')), \
                patch.object(shutil, 'copyfile', side_effect=lambda old,new: Path(new).write_bytes(b'bad copy')):
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                self.ns['move_archive_to_scratch'](source, target)
        self.assertEqual(source.read_bytes(), b'original ZIP')
        self.assertFalse(target.exists())



if __name__ == '__main__':
    unittest.main()
