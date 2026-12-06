"""Exercise multiclass inference, cache binding and the real offline JSON/mask pipeline."""

import json
import ast
import codecs
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from src.object_extraction.yoloe import YoloeExtractor, ULTRALYTICS_VERSION
from scripts.drive_artifacts import package_objects, unpack_objects


class Boxes:
    def __init__(self):
        self.xyxy = torch.tensor(
            [[0, 0, 4, 4], [0, 0, 4, 4], [0, 4, 4, 8]], dtype=torch.float32
        )
        self.conf = torch.tensor([0.9, 0.8, 0.7])
        self.cls = torch.tensor([0, 0, 1])

    def __len__(self):
        return 3


class FakeModel:
    encoded = 0
    predictions = []

    def __init__(self, path):
        self.task = "segment"
        self.ckpt_path = path

    def to(self, device):
        return self

    def get_text_pe(self, labels):
        type(self).encoded += 1
        return torch.ones(1, len(labels), 8)

    def set_classes(self, labels, embeddings):
        self.names = dict(enumerate(labels))
        self.embeddings = embeddings

    def predict(self, **kwargs):
        type(self).predictions.append(kwargs)
        masks = torch.zeros(3, 8, 8)
        masks[:2, :4, :4] = 1
        masks[2, 4:, :4] = 1
        return [
            SimpleNamespace(
                boxes=Boxes(),
                masks=SimpleNamespace(data=masks),
                names=self.names,
                speed={"inference": 1.0},
            )
        ]


class YoloeTests(unittest.TestCase):
    def setUp(self):
        FakeModel.encoded = 0
        FakeModel.predictions = []
        self.fake = SimpleNamespace(YOLOE=FakeModel, __version__=ULTRALYTICS_VERSION)

    def test_all_classes_use_one_prediction_and_original_mask_coordinates(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"ultralytics": self.fake}),
        ):
            weights = Path(tmp) / "yoloe-26x-seg.pt"
            weights.write_bytes(b"weights")
            extractor = YoloeExtractor(["car", "person", "lamp"], weights, device="cpu")
            detections = list(extractor.extract(Image.new("RGB", (8, 8))))
            self.assertEqual([d["label"] for d in detections], ["car", "person"])
            self.assertEqual(detections[0]["mask"].shape, (8, 8))
            self.assertEqual(len(FakeModel.predictions), 1)
            self.assertEqual(FakeModel.encoded, 1)
            self.assertEqual(FakeModel.predictions[0]["quantize"], 32)
            self.assertTrue(FakeModel.predictions[0]["retina_masks"])

    def test_notebook_streams_utf8_logs_and_reports_failure(self):
        notebook = (
            Path(__file__).resolve().parents[1]
            / "notebooks/04_extract_objects_yoloe26x_kaggle.ipynb"
        )
        nb = json.loads(notebook.read_text(encoding="utf-8"))
        source = next(
            "".join(c["source"])
            for c in nb["cells"]
            if "def run_logged" in "".join(c["source"])
        )
        fn = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name == "run_logged"
        )
        with tempfile.TemporaryDirectory() as tmp:
            ns = dict(
                sys=sys,
                subprocess=subprocess,
                codecs=codecs,
                BACKEND=Path(tmp),
                CHECKPOINT=Path(tmp) / "yoloe-26x-seg.pt",
                ENV={**__import__("os").environ},
            )
            exec(
                compile(ast.Module(body=[fn], type_ignores=[]), "<notebook>", "exec"),
                ns,
            )
            path = Path(tmp) / "logs/extraction.log"
            output = io.StringIO()
            with redirect_stdout(output):
                ns["run_logged"](
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-u",
                        "-c",
                        'print("đang xử lý ảnh")',
                    ],
                    path,
                )
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    ns["run_logged"](
                        [sys.executable, "-c", "raise SystemExit(4)"], path
                    )
            self.assertIn("đang xử lý ảnh", output.getvalue())
            self.assertIn("đang xử lý ảnh", path.read_text(encoding="utf-8"))

    def test_prompt_cache_is_bound_to_model_and_class_order(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"ultralytics": self.fake}),
        ):
            weights, cache = Path(tmp) / "yoloe-26x-seg.pt", Path(tmp) / "prompts.npz"
            weights.write_bytes(b"weights")
            YoloeExtractor(["car", "person"], weights, device="cpu", prompt_cache=cache)
            YoloeExtractor(["car", "person"], weights, device="cpu", prompt_cache=cache)
            self.assertEqual(FakeModel.encoded, 1)
            YoloeExtractor(["person", "car"], weights, device="cpu", prompt_cache=cache)
            self.assertEqual(FakeModel.encoded, 2)
            weights.write_bytes(b"different weights")
            YoloeExtractor(["person", "car"], weights, device="cpu", prompt_cache=cache)
            self.assertEqual(FakeModel.encoded, 3)

    def test_extraction_resume_and_backend_archive_roundtrip(self):
        from scripts.extract_objects import main
        from src.object_extraction.schema import validate

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"ultralytics": self.fake}),
        ):
            root = Path(tmp)
            images = root / "keyframes/V3C/00001"
            images.mkdir(parents=True)
            mapping = root / "map_data/map_keyframe/V3C/00001.csv"
            mapping.parent.mkdir(parents=True)
            mapping.write_text(
                "keyframe_id,frame_idx,timestamp_sec\n0,10,1.0\n1,20,2.0\n"
            )
            for key in range(2):
                Image.new("RGB", (8, 8), "red").save(images / f"{key:06d}.jpg")
            vocabulary = root / "objects.txt"
            vocabulary.write_text("car\nperson\nlamp\n")
            weights = root / "yoloe-26x-seg.pt"
            weights.write_bytes(b"weights")
            argv = [
                "extract",
                "--data-root",
                str(root),
                "--dataset",
                "V3C",
                "--start",
                "1",
                "--end",
                "1",
                "--vocabulary",
                str(vocabulary),
                "--checkpoint",
                str(weights),
                "--device",
                "cpu",
                "--prompt-cache",
                str(root / "prompts.npz"),
            ]
            with patch("sys.argv", argv):
                main()
                main()
            self.assertEqual(len(FakeModel.predictions), 2)
            document = validate(
                json.loads((root / "objects/V3C/00001/000000.json").read_text())
            )
            totals = {c["label"]: c["total"] for c in document["counts"]}
            self.assertEqual(totals, {"car": 1, "person": 1, "lamp": 0})
            archive = root / "00001.zip"
            package_objects(root, "V3C", "00001", archive)
            restored = root / "restored"
            unpack_objects(archive, restored, "V3C", "00001")
            self.assertTrue((restored / "masks/V3C/00001/000000/0.png").is_file())
            self.assertEqual(
                validate(
                    json.loads((restored / "objects/V3C/00001/000000.json").read_text())
                ),
                document,
            )
            (root / "objects/V3C/00001/000001.json").unlink()
            with self.assertRaisesRegex(ValueError, "finish extraction"):
                package_objects(root, "V3C", "00001", archive)


if __name__ == "__main__":
    unittest.main()
