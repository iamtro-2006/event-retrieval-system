import io
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def installer(name):
    nb = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    source = next(
        "".join(c["source"])
        for c in nb["cells"]
        if "Kaggle rclone installer reused" in "".join(c["source"])
    )
    start = source.index('"""Kaggle rclone installer reused')
    end = source.index('run([rclone, "version"])') + len('run([rclone, "version"])')
    return source[start:end]


class PreparationSetupTests(unittest.TestCase):
    def test_video_inputs_match_keyframe_drive_source(self):
        keyframe = json.loads(
            (NOTEBOOKS / "01_extract_keyframes_scenes_kaggle.ipynb").read_text(
                encoding="utf-8"
            )
        )
        tree = ast.parse("".join(keyframe["cells"][1]["source"]))
        root = next(
            n.value.value
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "V3C_DOWNLOAD_ROOT_FOLDER_ID"
                for t in n.targets
            )
        )
        catalog = json.loads(
            (NOTEBOOKS.parent / "configs/drive_sources.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(catalog["v3c"]["videos"], root)
        self.assertNotEqual(catalog["v3c"]["videos"], catalog["v3c"]["videos_output"])
        for name in [
            "03_embed_shots_qwen_vllm_kaggle.ipynb",
            "06_extract_asr_whisper_kaggle.ipynb",
        ]:
            nb = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
            source = "\n".join(
                "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
            )
            self.assertIn("select_gdrive_jobs", source)
            calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
            self.assertTrue(
                any(
                    isinstance(n.func, ast.Name)
                    and n.func.id == "drive_source"
                    and len(n.args) >= 2
                    and isinstance(n.args[1], ast.Constant)
                    and n.args[1].value == "videos"
                    for n in calls
                )
            )
            self.assertNotIn("select_sftp_jobs", source)

    def test_preparation_notebooks_reuse_keyframe_installer_and_python312(self):
        expected = installer("01_extract_keyframes_scenes_kaggle.ipynb")
        for name in [
            "03_embed_shots_qwen_vllm_kaggle.ipynb",
            "04_extract_objects_yoloe26x_kaggle.ipynb",
        ]:
            self.assertEqual(
                ast.dump(ast.parse(installer(name))), ast.dump(ast.parse(expected))
            )
            nb = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
            source = "".join(nb["cells"][2]["source"])
            lists = [
                [n.value if isinstance(n, ast.Constant) else None for n in node.elts]
                for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.List)
            ]
            self.assertTrue(
                any(
                    values[i : i + 2] == ["--python", "3.12"]
                    for values in lists
                    for i in range(len(values) - 1)
                )
            )
            self.assertFalse(
                any(
                    values[i : i + 2] == ["-m", "venv"]
                    for values in lists
                    for i in range(len(values) - 1)
                )
            )

    def test_existing_binary_avoids_download_and_install(self):
        calls = []
        with (
            patch("shutil.which", return_value="/usr/bin/rclone"),
            patch("urllib.request.urlopen") as download,
        ):
            exec(
                installer("03_embed_shots_qwen_vllm_kaggle.ipynb"),
                {"run": calls.append},
            )
        self.assertEqual(calls, [["/usr/bin/rclone", "version"]])
        download.assert_not_called()

    def test_missing_binary_uses_pinned_github_release_when_apt_unavailable(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as bundle:
            bundle.writestr("rclone-release/rclone", b"test binary")
        calls = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("shutil.which", return_value=None),
            patch(
                "urllib.request.urlopen", return_value=io.BytesIO(content.getvalue())
            ) as download,
        ):
            exec(
                installer("03_embed_shots_qwen_vllm_kaggle.ipynb"),
                {"WORK": Path(tmp), "run": calls.append},
            )
            self.assertEqual((Path(tmp) / "rclone").read_bytes(), b"test binary")
        self.assertTrue(
            download.call_args.args[0].full_url.startswith(
                "https://github.com/rclone/rclone/releases/download/v1.75.2/"
            )
        )
        self.assertEqual(calls[-1][1], "version")


if __name__ == "__main__":
    unittest.main()
