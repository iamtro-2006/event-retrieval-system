"""CPU checks for bounded batches, GPU worker routing and parallel uploads."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import object_notebook as notebook


class Bar:
    def __init__(self, items=None, **kwargs):
        self.items = items

    def __iter__(self):
        return iter(self.items)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def update(self, amount):
        pass


class ObjectNotebookTests(unittest.TestCase):
    def test_dead_or_failed_worker_stops_the_batch(self):
        runtime = SimpleNamespace()
        for line in (
            None,
            notebook.CONTROL + json.dumps({"event": "error", "video": "00001"}),
        ):
            workers = notebook.ObjectWorkers(runtime, sys.executable, [], gpu_ids=[0])
            workers.events.put((0, line))
            with self.assertRaises(RuntimeError):
                workers._next(timeout=1)

    def test_persistent_workers_isolate_gpus_and_dispatch_every_video_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake = root / "worker.py"
            fake.write_text(
                "import json, os, sys\n"
                "print('GPU=' + os.environ['CUDA_VISIBLE_DEVICES'], flush=True)\n"
                "print('ERS_OBJECT_WORKER ' + json.dumps({'event':'ready'}), flush=True)\n"
                "for line in sys.stdin:\n"
                "    request = json.loads(line)\n"
                "    if request is None: break\n"
                "    print('VIDEO=' + request['video'], flush=True)\n"
                "    print('ERS_OBJECT_WORKER ' + json.dumps(dict(event='done', **request)), flush=True)\n",
                encoding="utf-8",
            )
            runtime = SimpleNamespace(
                backend=root, logs=root, env={"CUDA_VISIBLE_DEVICES": "3,5"}
            )
            real_popen = subprocess.Popen
            children = []
            lines = {0: [], 1: []}

            def launch(command, **kwargs):
                children.append(kwargs["env"])
                return real_popen([sys.executable, "-u", str(fake)], **kwargs)

            def output(path, **kwargs):
                gpu = int(path.stem.rsplit("-", 1)[1])
                return SimpleNamespace(feed=lines[gpu].append)

            with (
                patch.object(notebook.subprocess, "Popen", side_effect=launch),
                patch.object(notebook, "output_for", side_effect=output),
                patch("tqdm.notebook.tqdm", Bar),
                redirect_stdout(io.StringIO()),
            ):
                with notebook.ObjectWorkers(
                    runtime, sys.executable, [], gpu_ids=[0, 1]
                ) as workers:
                    workers.run(["00001", "00002", "00003"])
                    workers.run(["00004", "00005", "00006"])
            self.assertEqual(len(children), 2)
            self.assertEqual([e["CUDA_VISIBLE_DEVICES"] for e in children], ["3", "5"])
            self.assertTrue(all(e["OMP_NUM_THREADS"] == "1" for e in children))
            completed = [
                line.split("VIDEO=", 1)[1].strip()
                for output_lines in lines.values()
                for line in output_lines
                if "VIDEO=" in line
            ]
            self.assertEqual(sorted(completed), [f"{i:05d}" for i in range(1, 7)])
            self.assertTrue(any("GPU=3" in line for line in lines[0]))
            self.assertTrue(any("GPU=5" in line for line in lines[1]))

    def run_batches(self, root, *, upload_fails=False, cleanup=True):
        data = root / "batch_data"
        events = []
        lock = threading.Lock()
        runtime = SimpleNamespace(
            downloads=root / "downloads", artifacts=root / "artifacts"
        )
        runtime.artifacts.mkdir()

        def download(source, name, target):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("input")
            with lock:
                events.append((source, Path(name).stem))

        def unpack(archive, target):
            target.mkdir(parents=True)
            (target / "000000.jpg").touch()

        def validate(data, dataset, video):
            self.assertTrue((data / "keyframes" / dataset / video).is_dir())

        def extract(videos):
            events.append(("extract", tuple(videos)))
            for video in videos:
                for kind in ("objects", "masks"):
                    (data / kind / "V3C" / video).mkdir(parents=True)

        def package(data, dataset, video, output):
            events.append(("package", video))
            output.touch()

        overlap = threading.Barrier(2, timeout=5)

        def upload(source, output, *, verify):
            self.assertFalse(verify)
            if output.stem in {"00001", "00002"}:
                overlap.wait()
            events.append(("upload", output.stem))
            if upload_fails:
                raise RuntimeError("upload failed")

        runtime.download, runtime.upload = download, upload
        workers = SimpleNamespace(run=extract)
        with (
            patch("scripts.notebook_runtime.unpack_keyframes", side_effect=unpack),
            patch(
                "scripts.keyframe_artifacts.validate_keyframe_artifacts",
                side_effect=validate,
            ),
            patch("scripts.drive_artifacts.package_objects", side_effect=package),
            patch("tqdm.notebook.tqdm", Bar),
            redirect_stdout(io.StringIO()),
        ):
            notebook.run_batches(
                runtime,
                workers,
                ["00001", "00002", "00003"],
                data=data,
                dataset="V3C",
                keyframe_root="keyframes",
                map_root="maps",
                object_root="remote",
                batch_size=2,
                download_workers=2,
                cleanup=cleanup,
            )
        return events

    def test_batch_barriers_and_cleanup_bound_the_local_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            events = self.run_batches(root)
            self.assertLess(
                events.index(("keyframes", "00001")), events.index(("maps", "00001"))
            )
            self.assertLess(
                events.index(("keyframes", "00002")), events.index(("maps", "00001"))
            )
            self.assertLess(
                events.index(("maps", "00002")),
                events.index(("extract", ("00001", "00002"))),
            )
            self.assertLess(
                events.index(("upload", "00002")), events.index(("keyframes", "00003"))
            )
            for video in ("00001", "00002", "00003"):
                self.assertFalse((root / "batch_data/keyframes/V3C" / video).exists())
                self.assertFalse((root / "batch_data/objects/V3C" / video).exists())
                self.assertFalse((root / "batch_data/masks/V3C" / video).exists())
                self.assertFalse(
                    (
                        root / "batch_data/map_data/map_keyframe/V3C" / f"{video}.csv"
                    ).exists()
                )
                self.assertFalse((root / "artifacts" / f"{video}.zip").exists())

    def test_failed_upload_keeps_inputs_outputs_and_zip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                self.run_batches(root, upload_fails=True)
            self.assertTrue((root / "batch_data/keyframes/V3C/00001").is_dir())
            self.assertTrue((root / "batch_data/objects/V3C/00001").is_dir())
            self.assertTrue((root / "artifacts/00001.zip").is_file())
            self.assertFalse((root / "batch_data/keyframes/V3C/00003").exists())

    def test_cleanup_can_be_disabled_and_rejects_unsafe_identities(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.run_batches(root, cleanup=False)
            self.assertTrue((root / "batch_data/keyframes/V3C/00001").is_dir())
            with self.assertRaises(ValueError):
                notebook.clean_video(root, "V3C", "../../outside")

    def test_worker_reuses_the_loaded_extractor_for_every_request(self):
        model = object()
        calls = []

        def extract(arguments, **kwargs):
            calls.append((arguments, kwargs))
            return model

        with (
            patch("scripts.extract_objects.main", side_effect=extract),
            patch.dict(
                "sys.modules",
                {"torch": SimpleNamespace(set_num_threads=lambda n: None)},
            ),
            patch(
                "sys.stdin", io.StringIO('{"video":"00001"}\n{"video":"00002"}\nnull\n')
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            notebook.worker_main(["--dataset", "V3C"])
        self.assertIn("--prepare-only", calls[0][0])
        self.assertEqual([call[1]["extractor"] for call in calls[1:]], [model, model])
        controls = [
            json.loads(line[len(notebook.CONTROL) :])
            for line in output.getvalue().splitlines()
            if line.startswith(notebook.CONTROL)
        ]
        self.assertEqual(
            [item["event"] for item in controls], ["ready", "done", "done"]
        )


if __name__ == "__main__":
    unittest.main()
