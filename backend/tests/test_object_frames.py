"""CPU integration checks for microbatch tails, bounded overlap and atomic outputs."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import object_frames as frames
from src.object_extraction.schema import validate


class Bar:
    def __init__(self, **kwargs):
        self.n = 0

    def update(self, n):
        self.n += n

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class ObjectFrameTests(unittest.TestCase):
    def fixture(self, root, count):
        folder = root / "keyframes/V3C/00001"
        folder.mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (8, 8), "red").save(folder / f"{i:06d}.jpg")
        return [
            dict(keyframe_id=str(i), frame_idx=str(i * 10), timestamp_sec=str(i))
            for i in range(count)
        ]

    def run_frames(self, root, records, extractor, create=lambda: None):
        with (
            patch.object(frames, "bar", Bar),
            patch.object(frames, "progress", side_effect=lambda items, **kwargs: items),
            patch.object(
                frames,
                "extract_colors",
                return_value=("red", [{"name": "red", "ratio": 1.0}]),
            ),
        ):
            return frames.process_video_frames(
                root,
                "V3C",
                "00001",
                records,
                {"color_clusters": 3, "maximum_color_pixels": 4096},
                ["person"],
                extractor,
                create,
                4,
            )

    def test_gpu_overlaps_cpu_but_does_not_build_an_unbounded_queue(self):
        first_cpu = threading.Event()
        release_cpu = threading.Event()
        second_gpu = threading.Event()
        third_gpu = threading.Event()
        batch_sizes = []
        failures, result = [], []
        test = self

        class Extractor:
            def predict_batch(self, images):
                batch_sizes.append(len(images))
                if len(batch_sizes) == 2:
                    test.assertTrue(first_cpu.wait(5))
                    second_gpu.set()
                elif len(batch_sizes) == 3:
                    third_gpu.set()
                return [len(batch_sizes)] * len(images)

            def filter_instances(self, prediction, size):
                if prediction == 1:
                    first_cpu.set()
                    if not release_cpu.wait(5):
                        raise TimeoutError("Test CPU writer was not released")
                yield dict(
                    label="person",
                    score=0.9,
                    bbox=[0.0, 0.0, 8.0, 8.0],
                    mask=np.ones((size[1], size[0]), dtype=bool),
                )

        extractor = Extractor()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = self.fixture(root, 10)

            def run():
                try:
                    result.append(self.run_frames(root, records, extractor))
                except BaseException as exc:
                    failures.append(exc)

            worker = threading.Thread(target=run)
            worker.start()
            try:
                self.assertTrue(
                    second_gpu.wait(5), "GPU did not overlap the blocked CPU writer"
                )
                self.assertFalse(
                    third_gpu.wait(0.1),
                    "GPU ran ahead while the previous CPU batch was blocked",
                )
                self.assertEqual(batch_sizes, [4, 4])
            finally:
                release_cpu.set()
                worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
            if failures:
                raise failures[0]
            self.assertEqual(batch_sizes, [4, 4, 2])
            self.assertEqual(result[0][1:], (10, 0, 10))
            for i in range(10):
                document = validate(
                    json.loads(
                        (root / "objects/V3C/00001" / f"{i:06d}.json").read_text()
                    )
                )
                self.assertEqual(document["keyframe_id"], i)
                self.assertEqual(document["objects"][0]["primary_color"], "red")
                with Image.open(root / document["objects"][0]["mask"]) as mask:
                    self.assertEqual(mask.size, (8, 8))
            self.assertFalse(list(root.rglob("*.partial")))

            # Resuming skips cached frames without creating a model or predicting again.
            def unexpected():
                raise AssertionError("Cached frames should not reload the model")

            self.assertEqual(
                self.run_frames(root, records, None, unexpected)[1:], (0, 10, 0)
            )
            self.assertEqual(batch_sizes, [4, 4, 2])

    def test_writer_failure_keeps_source_and_propagates(self):
        class Extractor:
            def predict_batch(self, images):
                return [None] * len(images)

            def filter_instances(self, prediction, size):
                raise OSError("mask write failed")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = self.fixture(root, 5)
            with self.assertRaisesRegex(OSError, "mask write failed"):
                self.run_frames(root, records, Extractor())
            self.assertEqual(len(list((root / "keyframes/V3C/00001").glob("*.jpg"))), 5)
            self.assertFalse(list((root / "objects").rglob("*.json")))


if __name__ == "__main__":
    unittest.main()
