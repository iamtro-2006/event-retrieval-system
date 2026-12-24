"""Exercise batch boundaries, verified uploads and live download progress on CPU."""

import ast
import io
import json
from pathlib import Path
import tempfile
import threading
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

    def test_parallel_upload_finishes_all_zips_before_maps_and_cleanup(self):
        barrier = threading.Barrier(2)
        lock = threading.Lock()
        finished = {"zip": set(), "map": set()}

        def upload(folder, path):
            kind = "zip" if path.suffix == ".zip" else "map"
            if kind == "map":
                with lock:
                    self.assertEqual(len(finished["zip"]), 2)
            barrier.wait(timeout=5)
            self.upload(folder, path)
            with lock:
                finished[kind].add(path.stem)

        self.jobs = self.jobs[:2]
        self.runtime.upload = upload
        with patch.object(shot, "cleanup_batch", wraps=shot.cleanup_batch) as cleanup:
            self.run_batches(upload_workers=2)
        self.assertEqual(
            finished, {"zip": {"00001", "00002"}, "map": {"00001", "00002"}}
        )
        cleanup.assert_called_once()
        self.assertFalse(any(self.data.rglob("*.mp4")))

    def test_parallel_upload_failure_keeps_cache_and_stops_before_next_phase(self):
        for failure in ("zip", "map"):
            with self.subTest(failure=failure):
                self.events.clear()
                self.failure_mode = failure
                with patch.object(shot, "cleanup_batch") as cleanup:
                    with self.assertRaises(RuntimeError):
                        self.run_batches(upload_workers=4)
                cleanup.assert_not_called()
                if failure == "zip":
                    self.assertFalse(any(kind == "map" for kind, _ in self.events))
                self.assertEqual(sum(kind == "download" for kind, _ in self.events), 1)
                self.assertTrue((self.data / "videos/V3C/00001.mp4").is_file())

    def test_twenty_video_batch_keeps_a_partial_last_batch(self):
        self.jobs = [
            dict(video_id=f"{n:05d}", remote_path=f"{n:05d}.mp4") for n in range(1, 22)
        ]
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
                batch_size=20,
                upload_workers=4,
            )
        downloads = [videos for kind, videos in self.events if kind == "download"]
        self.assertEqual([len(videos) for videos in downloads], [20, 1])
        self.assertEqual(downloads[-1], ["00021"])

    def test_pending_job_transport_config_overrides_copied_batch_argument(self):
        path = self.root / "run-config.json"
        path.write_text(json.dumps({"batch_size": 20, "upload_workers": 4}))
        self.assertEqual(
            shot.transfer_settings(self.root, 10, 1),
            {"batch_size": 20, "upload_workers": 4},
        )
        for invalid in ({"end": 7475}, {"upload_workers": 0}, {"batch_size": True}):
            path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                shot.transfer_settings(self.root, 10, 1)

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

    def test_keyframe_zip_groups_and_resume_after_failed_upload(self):
        from scripts import embed_keyframes as kf

        args = SimpleNamespace(start=8001, end=8002, transfers=1, batch_size=50, requests=16)
        self.runtime.root = lambda dataset, key: key
        self.runtime.downloads = self.root / "downloads"
        for folder in (self.runtime.downloads, self.runtime.artifacts):
            folder.mkdir()
        calls = []

        def encode(paths):
            calls.append(len(paths))
            vectors = np.zeros((len(paths), 1024), dtype=np.float32)
            for path, vector in zip(paths, vectors):
                vector[int(path.read_bytes())] = 1
            return vectors

        def transfer(runtime, folder, path, upload):
            self.assertEqual(folder, "keyframe_embeddings" if upload else "keyframes")
            if not upload:
                with zipfile.ZipFile(path, "w") as archive:
                    for n in range(19):
                        archive.writestr(f"{n:06d}.jpg", str(n))
                return
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(len(archive.namelist()), 19)
                for n in range(19):
                    raw = archive.read(f"{path.stem}/{n:06d}.npy")
                    self.assertEqual(np.load(io.BytesIO(raw)).argmax(), n)
            if path.stem == "08002" and self.failure_mode == "upload":
                raise RuntimeError("upload failed")

        encoder = SimpleNamespace(encode_image_paths=encode)
        with patch.object(kf, "transfer", side_effect=transfer):
            self.failure_mode = "upload"
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                kf.batches(self.runtime, encoder, args)
            self.assertTrue((self.runtime.artifacts / "08002.zip").exists())
            self.failure_mode = None
            kf.batches(self.runtime, encoder, args)
        self.assertEqual(calls, [16, 3, 16, 3])
        self.assertEqual((self.root / "uploaded.txt").read_text().splitlines(), ["08001", "08002"])
        self.assertFalse(list(self.root.rglob("*.zip")))

    def test_terminal_skips_mismatch_even_with_cached_outputs(self):
        self.runtime.terminal = True

        def embed(command):
            self.embed(command)
            if command[command.index("--start") + 1] == 1:
                report = command[command.index("--timeline-log") + 1]
                with report.open("a") as stream:
                    stream.write("00002,timeline_mismatch,60,10.916,161.75\n")

        self.runtime.run = embed
        with (
            patch.object(shot, "progress_for", return_value=Progress),
            patch.object(shot, "download_batch", side_effect=self.download),
        ):
            shot.run_batches(
                self.runtime, "python", self.data, "V3C", self.jobs, self.roots,
                batch_size=2, upload_workers=4,
            )
        for kind in ("zip", "map"):
            self.assertEqual(
                [v for event, v in self.events if event == kind], ["00001", "00003"]
            )
        self.assertEqual([p.stem for p in self.data.rglob("*.mp4")], ["00002"])

    def test_terminal_batches_send_four_shots_and_keep_notebook_widgets_out(self):
        self.runtime.terminal = True
        self.runtime.run = Mock(side_effect=self.embed)
        with (
            patch.object(shot, "progress_for", return_value=Progress),
            patch.object(shot, "download_batch", side_effect=self.download),
            patch.object(shot, "run_logged") as notebook_log,
        ):
            shot.run_batches(
                self.runtime,
                "python",
                self.data,
                "V3C",
                self.jobs,
                self.roots,
                batch_size=2,
                embed_workers=4,
            )
        notebook_log.assert_not_called()
        for call in self.runtime.run.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index("--workers") + 1], 4)
            self.assertNotIn("--progress-json", command)
        self.assertFalse(any(self.data.rglob("*.mp4")))

    def test_terminal_model_preserves_slurm_gpu_and_allows_four_eight_frame_requests(
        self,
    ):
        import httpx

        self.runtime.terminal = True
        self.runtime.env["CUDA_VISIBLE_DEVICES"] = "MIG-allocated-by-slurm"
        process = Mock()
        process.poll.return_value = None
        response = Mock()
        response.json.return_value = {"data": [{"id": shot.MODEL_ID}]}
        with (
            patch("httpx.get", side_effect=[httpx.ConnectError("offline"), response]),
            patch.object(shot, "progress_for", return_value=Progress),
            patch.object(shot, "output_for") as widgets,
            patch.object(shot.subprocess, "Popen", return_value=process) as spawn,
        ):
            with shot.model_server(self.runtime, "vllm", 4):
                pass
        command = spawn.call_args.args[0]
        self.assertEqual(
            json.loads(command[command.index("--limit-mm-per-prompt") + 1]),
            {"image": 8},
        )
        self.assertEqual(command[command.index("--max-num-seqs") + 1], "4")
        self.assertEqual(
            spawn.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"],
            "MIG-allocated-by-slurm",
        )
        widgets.assert_not_called()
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
        tree = ast.parse(source)
        mappings = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "raw_sources"
                for target in node.targets
            )
        ]
        self.assertEqual(len(mappings), 1)
        self.assertEqual(
            ast.literal_eval(mappings[0].value)["map_shot"],
            ("map_data/map_shot", ".csv"),
        )
        downloads = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "download_selected"
            and len(node.args) >= 4
            and ast.unparse(node.args[0]) == "ids[source]"
            and ast.unparse(node.args[1]) == "DATA / directory / upper"
        ]
        self.assertEqual(len(downloads), 1)


if __name__ == "__main__":
    unittest.main()
