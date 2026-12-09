"""Exercise batch boundaries, verified uploads and live download progress on CPU."""

import ast
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

from scripts import shot_notebook as shot
from src.retrieval.segment_data import SHOT_PROFILE

BACKEND = Path(__file__).resolve().parents[1]


class Progress:
    def __init__(self, iterable=None, total=None, **kwargs):
        self.iterable = iterable
        self.total = total
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __iter__(self):
        return iter(self.iterable)

    def update(self, count):
        self.n += count

    def reset(self, total=None):
        self.total = total
        self.n = 0

    def set_description(self, text):
        self.description = text

    def refresh(self):
        pass

    def close(self):
        pass


class ShotNotebookStageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "batch_data"
        self.events = []
        self.runtime = SimpleNamespace(
            work=self.root,
            backend=BACKEND,
            logs=self.root / "logs",
            artifacts=self.root / "artifacts",
            env={"QWEN_VLLM_URL": "http://fake/v1"},
            remote="drive:",
            remote_args=lambda folder: ["rclone", "--drive-root-folder-id", folder],
            upload=self.upload,
        )
        self.runtime.logs.mkdir()
        self.roots = dict(
            videos="videos",
            scenes="scenes",
            map_keyframes="frames",
            shot="shot",
            map_shot="maps",
        )
        self.jobs = [
            dict(video_id=f"{n:05d}", remote_path=f"nested/{n:05d}.mp4")
            for n in range(1, 4)
        ]
        self.failure_mode = None
        widget = patch("tqdm.notebook.tqdm", Progress)
        widget.start()
        self.addCleanup(widget.stop)

    def download(self, runtime, data, dataset, jobs, roots, workers):
        self.events.append(("download", [job["video_id"] for job in jobs]))
        for job in jobs:
            for _, _, path in shot.input_files(data, dataset, job, roots):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"source")

    def embed(self, command, **kwargs):
        first = command[command.index("--start") + 1]
        last = command[command.index("--end") + 1]
        self.events.append(("embed", (first, last)))
        if self.failure_mode == "embed":
            raise RuntimeError("embed failed")
        for number in range(first, last + 1):
            video = f"{number:05d}"
            folder = self.data / shot.VECTOR_ROOT / "V3C" / video
            folder.mkdir(parents=True, exist_ok=True)
            vector = np.zeros(1024, dtype=np.float32)
            vector[0] = 1 if self.failure_mode != "vector" else np.nan
            np.save(folder / "000000.npy", vector)
            (folder / "extraction.meta").write_text(
                json.dumps({"profile": SHOT_PROFILE})
            )
            mapping = self.data / "map_data/map_shot/V3C" / f"{video}.csv"
            mapping.parent.mkdir(parents=True, exist_ok=True)
            mapping.write_text(f"segment_id\nv3c:{video}:shot:000000\n")

    def upload(self, folder, source):
        kind = "zip" if source.suffix == ".zip" else "map"
        self.events.append((kind, source.stem))
        self.assertTrue(source.is_file())
        if kind == "zip":
            self.assertEqual(folder, "shot")
            with zipfile.ZipFile(source) as bundle:
                self.assertEqual(
                    set(bundle.namelist()),
                    {
                        f"{source.stem}/000000.npy",
                        f"{source.stem}/extraction.meta",
                    },
                )
        else:
            self.assertEqual(folder, "maps")
        if self.failure_mode == kind:
            raise RuntimeError(f"{kind} verify failed")

    def run_batches(self, **kwargs):
        with (
            patch.object(shot, "download_batch", side_effect=self.download),
            patch.object(shot, "run_logged", side_effect=self.embed),
        ):
            shot.run_batches(
                self.runtime,
                "python",
                self.data,
                "V3C",
                self.jobs,
                self.roots,
                batch_size=2,
                **kwargs,
            )

    def test_batches_upload_both_artifacts_before_cleanup_and_next_download(self):
        clean = shot.cleanup_batch

        def cleanup(*args):
            self.assertEqual(self.events[-1][0], "map")
            self.events.append(("cleanup", None))
            clean(*args)

        with patch.object(shot, "cleanup_batch", side_effect=cleanup):
            self.run_batches()
        self.assertEqual(
            [event[0] for event in self.events],
            [
                "download",
                "embed",
                "zip",
                "zip",
                "map",
                "map",
                "cleanup",
                "download",
                "embed",
                "zip",
                "map",
                "cleanup",
            ],
        )
        self.assertEqual(self.events[0][1], ["00001", "00002"])
        self.assertEqual(self.events[8][1], (3, 3))
        self.assertFalse(any(self.data.rglob("*.mp4")))
        self.assertFalse(any(self.data.rglob("*.npy")))
        self.assertFalse(any(self.runtime.artifacts.rglob("*.zip")))

    def test_failed_embedding_upload_or_verification_preserves_batch(self):
        for failure in ("embed", "zip", "map", "vector"):
            with self.subTest(failure=failure):
                self.failure_mode = failure
                self.events.clear()
                with self.assertRaises((RuntimeError, ValueError)):
                    self.run_batches()
                self.assertEqual(sum(kind == "download" for kind, _ in self.events), 1)
                self.assertTrue((self.data / "videos/V3C/00001.mp4").exists())
                if failure == "vector":
                    self.assertFalse(
                        any(kind in ("zip", "map") for kind, _ in self.events)
                    )

    def test_cleanup_can_be_disabled(self):
        self.run_batches(cleanup=False)
        self.assertEqual(len(list(self.data.rglob("*.mp4"))), 3)
        self.assertEqual(len(list(self.runtime.artifacts.rglob("*.zip"))), 3)

    def test_cleanup_rejects_paths_outside_cache_before_any_deletion(self):
        self.download(self.runtime, self.data, "V3C", self.jobs[:1], self.roots, 1)
        outside = self.root / "keep.zip"
        outside.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "escapes batch cache"):
            shot.cleanup_batch(
                self.runtime,
                self.data,
                "V3C",
                self.jobs[:1],
                self.roots,
                [(outside, self.data / "map.csv")],
            )
        self.assertTrue(outside.exists())
        self.assertTrue((self.data / "videos/V3C/00001.mp4").exists())

    def test_download_byte_statistics_update_visible_bar(self):
        target = self.data / "video.mp4"
        bar = Progress()
        stream = io.StringIO(
            json.dumps({"stats": {"bytes": 4, "totalBytes": 8}}) + "\n"
        )
        process = Mock(stdout=stream)
        process.wait.return_value = 0
        process.poll.return_value = 0

        def start(*args, **kwargs):
            target.write_bytes(b"12345678")
            return process

        with patch.object(shot.subprocess, "Popen", side_effect=start) as spawn:
            shot.download_file(self.runtime, "videos", "nested/video.mp4", target, bar)
        self.assertEqual((bar.n, bar.total), (8, 8))
        self.assertIn("--use-json-log", spawn.call_args.args[0])
        self.assertIn("Download video.mp4", bar.description)

    def test_download_batch_fetches_only_its_inputs_with_reused_byte_bars(self):
        calls = []

        def download(runtime, folder, remote, target, bar):
            calls.append((remote, id(bar)))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"input")

        with patch.object(shot, "download_file", side_effect=download):
            shot.download_batch(
                self.runtime, self.data, "V3C", self.jobs[:2], self.roots, 2
            )
        self.assertEqual(len(calls), 6)
        self.assertLessEqual(len({bar for _, bar in calls}), 2)
        self.assertFalse(any("00003" in name for name, _ in calls))

    def test_download_failure_prevents_embedding_and_upload(self):
        def fail(*args):
            self.download(*args)
            raise RuntimeError("download failed")

        with (
            patch.object(shot, "download_batch", side_effect=fail),
            patch.object(shot, "run_logged") as embed,
        ):
            with self.assertRaisesRegex(RuntimeError, "download failed"):
                shot.run_batches(
                    self.runtime,
                    "python",
                    self.data,
                    "V3C",
                    self.jobs,
                    self.roots,
                    batch_size=2,
                )
        embed.assert_not_called()
        self.assertTrue((self.data / "videos/V3C/00001.mp4").exists())
        self.assertFalse(any(kind in ("zip", "map") for kind, _ in self.events))

    def test_model_server_is_started_once_and_stopped_after_batch_error(self):
        process = Mock()
        process.poll.return_value = None
        response = Mock()
        response.json.return_value = {"data": [{"id": shot.MODEL_ID}]}
        import httpx

        with (
            patch("httpx.get", side_effect=[httpx.ConnectError("offline"), response]),
            patch.object(shot, "output_for", return_value=Mock()),
            patch.object(shot.subprocess, "Popen", return_value=process) as spawn,
        ):
            with self.assertRaisesRegex(RuntimeError, "batch failed"):
                with shot.model_server(self.runtime, "vllm", 2):
                    raise RuntimeError("batch failed")
        spawn.assert_called_once()
        process.terminate.assert_called_once()

    def test_notebook_installs_into_current_python_and_compiles(self):
        notebook = json.loads(
            (BACKEND / "notebooks/03_embed_shot.ipynb").read_text(encoding="utf-8")
        )
        sources = [
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        ]
        for source in sources:
            compile(source, "<shot-notebook>", "exec")
        source = "\n".join(sources)
        self.assertNotIn("ensure_env", source)
        self.assertNotIn(".venvs", source)
        self.assertIn(
            "sys.executable, '-m', 'pip', 'install'",
            ast.unparse(ast.parse(source)),
        )
        self.assertIn("batch_size=BATCH_SIZE", source)

    def test_host_reads_separate_map_shot_source(self):
        notebook = json.loads(
            (BACKEND / "notebooks/08_build_backend.ipynb").read_text(encoding="utf-8")
        )
        source = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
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
