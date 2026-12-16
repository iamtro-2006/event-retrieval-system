"""CPU checks for full-video detection barriers, lossless mask spooling and atomic outputs."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import object_frames as frames
from src.object_extraction.schema import validate
from src.object_extraction.detic import DeticExtractor


def raw_instances(size, count=1):
    width, height = size

    def tensor(array):
        return SimpleNamespace(numpy=lambda: array)

    masks = np.zeros((count, height, width), dtype=bool)
    masks[:, :4, :4] = True
    return SimpleNamespace(
        pred_boxes=SimpleNamespace(
            tensor=tensor(np.tile([0.0, 0.0, 4.0, 4.0], (count, 1)))
        ),
        scores=tensor(np.full(count, 0.9, dtype=np.float32)),
        pred_classes=tensor(np.zeros(count, dtype=np.int64)),
        pred_masks=tensor(masks),
    )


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
    def test_duplicate_iou_boundary_and_class_isolation(self):
        extractor = SimpleNamespace(
            labels=["person", "shirt"], threshold=0.355, minimum_mask_pixels=16,
            duplicate_mask_iou=0.9, max_detections=300,
        )
        masks = np.ones((4, 10, 10), dtype=bool)
        masks[1, 0] = False
        masks[2, 0] = False
        masks[2, 1, 0] = False
        results = list(DeticExtractor.filter_arrays(
            extractor, np.tile([0, 0, 10, 10], (4, 1)),
            [0.99, 0.95, 0.91, 0.87], [0, 0, 0, 1], masks, (10, 10),
        ))
        self.assertEqual([d["score"] for d in results], [0.99, 0.91, 0.87])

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
                {"maximum_colors": 3, "maximum_color_pixels": 4096},
                ["person"],
                extractor,
                create,
                4,
            )

    def test_complete_video_detection_precedes_all_cpu_postprocessing(self):
        batch_sizes, events = [], []
        test = self

        class Extractor:
            threshold, minimum_mask_pixels, duplicate_mask_iou, max_detections = (
                0.355,
                16,
                0.9,
                300,
            )
            labels = ["person"]

            def predict_batch(self, images):
                batch_sizes.append(len(images))
                events.append("GPU")
                return [raw_instances(image.size) for image in images]

            def filter_arrays(self, **kwargs):
                test.assertEqual(batch_sizes, [4, 4, 2])
                events.append("CPU")
                yield from DeticExtractor.filter_arrays(self, **kwargs)

        extractor = Extractor()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = self.fixture(root, 10)
            result = self.run_frames(root, records, extractor)
            self.assertEqual(batch_sizes, [4, 4, 2])
            self.assertEqual(events, ["GPU"] * 3 + ["CPU"] * 10)
            self.assertEqual(result[1:], (10, 0, 10))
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
            self.assertFalse((root / "object_spool/V3C/00001").exists())

            def unexpected():
                raise AssertionError("Cached frames should not reload the model")

            self.assertEqual(
                self.run_frames(root, records, None, unexpected)[1:], (0, 10, 0)
            )
            self.assertEqual(batch_sizes, [4, 4, 2])

    def test_mask_spool_is_lossless_for_odd_width_and_empty_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "raw.npz"
            for count in (0, 1, 3):
                original = raw_instances((13, 7), count)
                frames.spool_prediction(path, original)
                restored = frames.load_prediction(path)
                np.testing.assert_array_equal(
                    restored["masks"], original.pred_masks.numpy()
                )
                np.testing.assert_array_equal(
                    restored["boxes"], original.pred_boxes.tensor.numpy()
                )
                self.assertEqual(restored["masks"].dtype, np.bool_)
                with np.load(path, allow_pickle=False) as stored:
                    self.assertEqual(stored["packed_masks"].shape, (count, 7, 2))

    def test_gpu_failure_preserves_spool_without_starting_cpu(self):
        class Extractor:
            calls = 0

            def predict_batch(self, images):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("CUDA OOM fixture")
                return [raw_instances(image.size) for image in images]

            def filter_arrays(self, **kwargs):
                raise AssertionError(
                    "CPU must not start before GPU completes the video"
                )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = self.fixture(root, 5)
            with self.assertRaisesRegex(RuntimeError, "CUDA OOM"):
                self.run_frames(root, records, Extractor())
            self.assertEqual(
                len(list((root / "object_spool/V3C/00001").glob("*.npz"))), 4
            )
            self.assertFalse(list((root / "objects").rglob("*.json")))

    def test_writer_failure_keeps_source_and_propagates(self):
        class Extractor:
            def predict_batch(self, images):
                return [raw_instances(image.size) for image in images]

            def filter_arrays(self, **kwargs):
                raise OSError("mask write failed")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = self.fixture(root, 5)
            with self.assertRaisesRegex(OSError, "mask write failed"):
                self.run_frames(root, records, Extractor())
            self.assertEqual(len(list((root / "keyframes/V3C/00001").glob("*.jpg"))), 5)
            self.assertFalse(list((root / "objects").rglob("*.json")))
            self.assertEqual(
                len(list((root / "object_spool/V3C/00001").glob("*.npz"))), 5
            )


if __name__ == "__main__":
    unittest.main()
