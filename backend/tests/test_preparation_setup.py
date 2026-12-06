import io
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

NOTEBOOKS = Path(__file__).resolve().parents[1]/'notebooks'


def installer(name):
    nb = json.loads((NOTEBOOKS/name).read_text(encoding='utf-8'))
    source = next(''.join(c['source']) for c in nb['cells'] if 'Kaggle rclone installer reused' in ''.join(c['source']))
    start = source.index('"""Kaggle rclone installer reused')
    end = source.index('run([rclone, "version"])') + len('run([rclone, "version"])')
    return source[start:end]


class PreparationSetupTests(unittest.TestCase):
    def test_video_inputs_match_keyframe_drive_source(self):
        keyframe = json.loads((NOTEBOOKS/'01_extract_keyframes_scenes_kaggle.ipynb').read_text(encoding='utf-8'))
        tree = ast.parse(''.join(keyframe['cells'][1]['source']))
        root = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'V3C_DOWNLOAD_ROOT_FOLDER_ID' for t in n.targets))
        catalog = json.loads((NOTEBOOKS.parent/'configs/drive_sources.json').read_text(encoding='utf-8'))
        self.assertEqual(catalog['v3c']['videos'], root)
        self.assertNotEqual(catalog['v3c']['videos'], catalog['v3c']['videos_output'])
        for name in ['03_embed_shots_qwen_vllm_kaggle.ipynb','06_extract_asr_whisper_kaggle.ipynb']:
            source = (NOTEBOOKS/name).read_text(encoding='utf-8')
            self.assertIn('select_gdrive_jobs', source)
            self.assertIn("drive_source(DATASET, 'videos'", source)
            self.assertNotIn('select_sftp_jobs', source)

    def test_preparation_notebooks_reuse_keyframe_installer_and_python312(self):
        expected = installer('01_extract_keyframes_scenes_kaggle.ipynb')
        for name in ['03_embed_shots_qwen_vllm_kaggle.ipynb','04_extract_objects_sam3_kaggle.ipynb']:
            self.assertEqual(installer(name), expected)
            nb = json.loads((NOTEBOOKS/name).read_text(encoding='utf-8'))
            source = ''.join(nb['cells'][2]['source'])
            self.assertIn("'--python','3.12'", source)
            self.assertNotIn("'-m','venv'", source)

    def test_existing_binary_avoids_download_and_install(self):
        calls = []
        with patch('shutil.which', return_value='/usr/bin/rclone'), patch('urllib.request.urlopen') as download:
            exec(installer('03_embed_shots_qwen_vllm_kaggle.ipynb'), {'run':calls.append})
        self.assertEqual(calls, [['/usr/bin/rclone','version']])
        download.assert_not_called()

    def test_missing_binary_uses_pinned_github_release_when_apt_unavailable(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, 'w') as bundle:
            bundle.writestr('rclone-release/rclone', b'test binary')
        calls = []
        with tempfile.TemporaryDirectory() as tmp, patch('shutil.which', return_value=None), \
             patch('urllib.request.urlopen', return_value=io.BytesIO(content.getvalue())) as download:
            exec(installer('03_embed_shots_qwen_vllm_kaggle.ipynb'), {'WORK':Path(tmp), 'run':calls.append})
            self.assertEqual((Path(tmp)/'rclone').read_bytes(), b'test binary')
        self.assertTrue(download.call_args.args[0].full_url.startswith('https://github.com/rclone/rclone/releases/download/v1.75.2/'))
        self.assertEqual(calls[-1][1], 'version')


if __name__ == '__main__': unittest.main()
