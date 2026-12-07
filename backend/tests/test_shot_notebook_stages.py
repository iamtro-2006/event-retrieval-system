"""Execute notebook stages with fake Drive/model services to check phase barriers."""

import json
import ast
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import zipfile

import numpy as np

from src.retrieval.segment_data import SHOT_PROFILE

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


class ShotNotebookStageTests(unittest.TestCase):
    def setUp(self):
        widget = patch('tqdm.notebook.tqdm', Mock(side_effect=lambda items, **kwargs: items,
                                                 write=lambda *args, **kwargs: None))
        widget.start()
        self.addCleanup(widget.stop)
        notebook = json.loads(
            (NOTEBOOKS / "03_embed_shots_qwen_vllm_kaggle.ipynb").read_text(
                encoding="utf-8"
            )
        )
        self.stages = [
            "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
        ][3:]

    def test_download_embed_all_zips_then_separate_maps(self):
        events = []
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            videos = ["00001", "00002"]

            def download(folder, remote, target):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"downloaded")
                events.append(("download", remote))

            class Server:
                def __init__(self, *args, **kwargs):
                    events.append(("model", "start"))

                def poll(self):
                    return None

                def terminate(self):
                    events.append(("model", "stop"))

                def wait(self, **kwargs):
                    return 0

            def run(command, **kwargs):
                self.assertIn("scripts.embed_shots", command)
                self.assertEqual(command[command.index("--start") + 1], 1)
                self.assertEqual(command[command.index("--end") + 1], 2)
                events.append(("embedding", "range"))
                for video in videos:
                    folder = (
                        data
                        / "embeddings/embeddings_qwen3_vl_embedding_2b_vllm/shot/V3C"
                        / video
                    )
                    folder.mkdir(parents=True)
                    np.save(folder / "000000.npy", np.eye(1, 1024, dtype=np.float32)[0])
                    (folder / "extraction.meta").write_text(
                        json.dumps({"profile": SHOT_PROFILE})
                    )
                    mapping = data / "map_data/map_shot/V3C" / f"{video}.csv"
                    mapping.parent.mkdir(parents=True, exist_ok=True)
                    mapping.write_text(f"segment_id\nv3c:{video}:shot:000000\n")

            def upload(folder, source, remote):
                self.assertTrue(source.is_file())
                if source.suffix == ".zip":
                    self.assertEqual(folder, "shot-root")
                    with zipfile.ZipFile(source) as bundle:
                        self.assertEqual(
                            set(bundle.namelist()),
                            {
                                f"{source.stem}/000000.npy",
                                f"{source.stem}/extraction.meta",
                            },
                        )
                    events.append(("zip", remote))
                else:
                    self.assertEqual(folder, "map-root")
                    self.assertEqual(source.parent, data / "map_data/map_shot/V3C")
                    events.append(("map", remote))

            state = dict(
                DATA=data,
                DATASET="V3C",
                WORK=root,
                runtime=SimpleNamespace(stage="download"),
                Path=Path,
                VIDEOS=videos,
                jobs=[{"video_id": v, "remote_path": v + ".mp4"} for v in videos],
                VIDEO_ROOT="videos",
                MAP_KEYFRAME_ROOT="keyframes",
                SCENES_ROOT="scenes",
                SHOT_ROOT="shot-root",
                MAP_SHOT_ROOT="map-root",
                DOWNLOAD_WORKERS=3,
                EMBED_WORKERS=2,
                START_VIDEO_ID=1,
                END_VIDEO_ID=2,
                VENV=root / "venv",
                PYTHON="python",
                BACKEND=root,
                ENV={"QWEN_VLLM_URL": "http://fake/v1"},
                json=json,
                shutil=shutil,
                zipfile=zipfile,
                download=download,
                upload=upload,
                run=run,
                subprocess=SimpleNamespace(Popen=Server, STDOUT=-2),
            )
            response = SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"data": [{"id": "Qwen/Qwen3-VL-Embedding-2B"}]},
            )
            with (
                patch("httpx.get", return_value=response),
                patch("tqdm.notebook.tqdm", Mock(side_effect=lambda items, **kwargs: items, write=lambda *args, **kwargs: None)),
                patch("scripts.notebook_progress.run_logged", side_effect=run),
            ):
                for source in self.stages:
                    exec(compile(source, "<shot-notebook-stage>", "exec"), state)
            kinds = [e[0] for e in events]
            self.assertEqual(
                kinds,
                ["download"] * 6
                + ["model", "embedding", "model", "zip", "zip", "map", "map"],
            )
            self.assertTrue(
                all((data / "videos/V3C" / f"{v}.mp4").exists() for v in videos)
            )

            def failed_upload(*args):
                raise RuntimeError("Drive upload failed")

            state["upload"] = failed_upload
            with self.assertRaisesRegex(RuntimeError, "Drive upload failed"):
                exec(self.stages[-2], state)
            with self.assertRaisesRegex(RuntimeError, "ZIP upload"):
                exec(self.stages[-1], state)

    def test_map_upload_is_blocked_before_zip_completion(self):
        with self.assertRaisesRegex(RuntimeError, "ZIP upload"):
            exec(self.stages[-1], {})

    def test_incomplete_embedding_cannot_start_upload(self):
        with tempfile.TemporaryDirectory() as temp:
            state = dict(DATA=Path(temp), VIDEOS=["00001"], DATASET="V3C")
            with self.assertRaisesRegex(RuntimeError, "finish original-shot embedding"):
                exec(self.stages[-2], state)
            self.assertFalse(state["ZIP_UPLOAD_COMPLETE"])

    def test_host_reads_separate_map_shot_source(self):
        nb = json.loads(
            (NOTEBOOKS / "08_download_build_backend_bundle_kaggle.ipynb").read_text(
                encoding="utf-8"
            )
        )
        source = "\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
        )
        calls = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "download_drive_folder"
            and len(node.args) > 1
            and "map_data/map_shot" in ast.unparse(node.args[1])
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(ast.literal_eval(calls[0].args[0].slice), "map_shot")


if __name__ == "__main__":
    unittest.main()
