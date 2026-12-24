"""CPU tests for Detic filtering, CLIP cache binding and the unchanged object artifacts."""

import io
import json
import os
from contextlib import redirect_stdout
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.object_extraction.detic import DeticExtractor, ENGINE
from scripts.drive_artifacts import package_objects, unpack_objects

REAL_MODEL_LOADER = DeticExtractor._load_model


class Tensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def numpy(self):
        return self.array

    def cpu(self):
        return self


class FakeBackend:
    encoded = 0
    predictions = []

    @classmethod
    def load(cls, extractor, cache):
        def encode(prompts):
            cls.encoded += 1
            return np.ones((512, len(prompts)), dtype=np.float32)

        extractor._class_embeddings(encode, cache)

        def predict(bgr):
            cls.predictions.append(bgr.copy())
            masks = np.zeros((5, 8, 8), dtype=bool)
            masks[:2, :4, :4] = True
            masks[2:4, 4:, :4] = True
            masks[4, 0, 0] = True
            return SimpleNamespace(
                pred_boxes=SimpleNamespace(tensor=Tensor([[0, 0, 4, 4]] * 5)),
                scores=Tensor([0.9, 0.8, 0.7, 0.354, 0.99]),
                pred_classes=Tensor([0, 0, 1, 2, 2]),
                pred_masks=Tensor(masks),
            )

        extractor._predict = predict
        extractor.predict_batch = lambda images: [
            predict(np.asarray(image)[:, :, ::-1].copy()) for image in images
        ]


class DeticTests(unittest.TestCase):
    def test_native_batch_uses_one_forward_preserves_sizes_and_does_not_retry_oom(self):
        class OutOfMemory(RuntimeError):
            pass

        forwarded, transfers = [], []

        def forward(inputs):
            forwarded.append(inputs)
            return [
                dict(
                    instances=SimpleNamespace(
                        to=lambda device, i=i: transfers.append((i, device)) or i
                    )
                )
                for i in range(len(inputs))
            ]

        class Transform:
            def get_transform(self, array):
                return self

            def apply_image(self, array):
                return array[::2, ::2]

        model = SimpleNamespace(input_format="RGB", aug=Transform(), model=forward)
        extractor = object.__new__(DeticExtractor)
        extractor.model, extractor.device, extractor.half = model, "cuda:0", False
        torch = SimpleNamespace(
            as_tensor=lambda array: array,
            inference_mode=nullcontext,
            autocast=lambda **kwargs: nullcontext(),
            float16="float16",
            cuda=SimpleNamespace(OutOfMemoryError=OutOfMemory),
        )
        images = [Image.new("RGB", (9, 7), "red"), Image.new("RGB", (5, 3), "blue")]
        with patch.dict(sys.modules, {"torch": torch}):
            self.assertEqual(extractor.predict_batch(images), [0, 1])
            self.assertEqual(len(forwarded), 1)
            self.assertEqual(
                [(i["width"], i["height"]) for i in forwarded[0]], [(9, 7), (5, 3)]
            )
            self.assertEqual(
                [i["image"].shape for i in forwarded[0]], [(3, 4, 5), (3, 2, 3)]
            )
            self.assertEqual(
                forwarded[0][0]["image"][:, 0, 0].tolist(), [255.0, 0.0, 0.0]
            )
            self.assertEqual(transfers, [(0, "cpu"), (1, "cpu")])
            attempts = []

            def oom(inputs):
                attempts.append(inputs)
                raise OutOfMemory("fixture")

            model.model = oom
            with self.assertRaisesRegex(RuntimeError, "Lower INFERENCE_BATCH_SIZE"):
                extractor.predict_batch(images)
            self.assertEqual(len(attempts), 1)

    def test_setup_uses_headless_backend_without_changing_parent(self):
        from scripts.setup_detic import run

        inline = "module://matplotlib_inline.backend_inline"
        with patch.dict(os.environ, {"MPLBACKEND": inline}):
            with patch("scripts.setup_detic.subprocess.run") as child:
                run(
                    ["python", "-c", "pass"],
                    env={"PYTHONPATH": "custom", "MAX_JOBS": "2"},
                )
            env = child.call_args.kwargs["env"]
            self.assertEqual(env["MPLBACKEND"], "Agg")
            self.assertEqual(env["PYTHONPATH"], "custom")
            self.assertEqual(env["MAX_JOBS"], "2")
            self.assertEqual(os.environ["MPLBACKEND"], inline)

    def test_real_model_loader_selects_combined_config_threshold_and_masks(self):
        cfg = SimpleNamespace(
            MODEL=SimpleNamespace(
                ROI_BOX_HEAD=SimpleNamespace(), ROI_HEADS=SimpleNamespace()
            ),
            INPUT=SimpleNamespace(),
            TEST=SimpleNamespace(),
            merge_from_file=lambda path: setattr(cfg, "source", path),
            freeze=lambda: None,
        )
        reset = []
        predictor = SimpleNamespace(model="predictor")
        packages = {
            "torch": SimpleNamespace(
                inference_mode=nullcontext, from_numpy=lambda array: array
            ),
            "detectron2": SimpleNamespace(__path__=[]),
            "detectron2.config": SimpleNamespace(get_cfg=lambda: cfg),
            "detectron2.engine": SimpleNamespace(DefaultPredictor=lambda _: predictor),
            "centernet": SimpleNamespace(__path__=[]),
            "centernet.config": SimpleNamespace(add_centernet_config=lambda _: None),
            "detic": SimpleNamespace(__path__=[]),
            "detic.config": SimpleNamespace(add_detic_config=lambda _: None),
            "detic.modeling": SimpleNamespace(__path__=[]),
            "detic.modeling.utils": SimpleNamespace(
                reset_cls_test=lambda *args: reset.append(args)
            ),
            "detic.predictor": SimpleNamespace(
                get_clip_embeddings=lambda labels: Tensor(np.ones((512, len(labels))))
            ),
        }
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, packages):
            extractor = object.__new__(DeticExtractor)
            extractor.root = Path(temp)
            extractor.checkpoint = Path(temp) / "combined.pth"
            extractor.labels = ["car", "person", "straw"]
            extractor.prompts = ["car", "person", "drinking straw"]
            extractor.device, extractor.threshold = "cpu", 0.355
            extractor.image_size, extractor.max_detections = 640, 300
            previous = Path.cwd()
            REAL_MODEL_LOADER(extractor, None)
            self.assertEqual(Path.cwd(), previous)
        self.assertIn("LCOCOI21k", cfg.source)
        self.assertEqual(cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST, 0.355)
        self.assertFalse(cfg.MODEL.DYNAMIC_CLASSIFIER)
        self.assertTrue(cfg.MODEL.MASK_ON)
        self.assertFalse(cfg.FP16)
        self.assertEqual((cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST), (640, 640))
        self.assertEqual(reset[0][1].shape, (512, 3))
        self.assertEqual(reset[0][2], 3)

    def setUp(self):
        FakeBackend.encoded = 0
        FakeBackend.predictions = []
        self.identity = dict(
            detic="fixture",
            centernet2="fixture",
            detectron2="fixture",
            clip="fixture",
            config_sha256="fixture",
        )
        patches = [
            patch(
                "src.object_extraction.detic.backend_identity",
                return_value=self.identity,
            ),
            patch.object(
                DeticExtractor,
                "_load_model",
                new=lambda extractor, cache: FakeBackend.load(extractor, cache),
            ),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_single_prediction_threshold_dedup_and_original_mask_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            weights = Path(temp) / "detic.pth"
            weights.write_bytes(b"weights")
            extractor = DeticExtractor(
                ["car", "person", "straw"], weights, device="cpu"
            )
            results = list(extractor.extract(Image.new("RGB", (8, 8), "red")))
            self.assertEqual([row["label"] for row in results], ["car", "person"])
            self.assertEqual(results[0]["mask"].shape, (8, 8))
            self.assertEqual(len(FakeBackend.predictions), 1)
            np.testing.assert_array_equal(FakeBackend.predictions[0][0, 0], [0, 0, 255])
            self.assertEqual(extractor.prompts[-1], "drinking straw")
            self.assertEqual(extractor.threshold, 0.355)

    def test_prompt_cache_bound_to_checkpoint_class_order_and_backend(self):
        with tempfile.TemporaryDirectory() as temp:
            weights, cache = Path(temp) / "detic.pth", Path(temp) / "prompts.npz"
            weights.write_bytes(b"weights")
            for labels in (["car", "person"], ["car", "person"], ["person", "car"]):
                DeticExtractor(labels, weights, device="cpu", prompt_cache=cache)
            self.assertEqual(FakeBackend.encoded, 2)
            weights.write_bytes(b"changed weights")
            DeticExtractor(["person", "car"], weights, device="cpu", prompt_cache=cache)
            self.assertEqual(FakeBackend.encoded, 3)
            self.identity["detic"] = "changed source"
            DeticExtractor(["person", "car"], weights, device="cpu", prompt_cache=cache)
            self.assertEqual(FakeBackend.encoded, 4)

    def test_extraction_resume_colors_counts_and_archive_roundtrip(self):
        from scripts.extract_objects import main
        from src.object_extraction.schema import validate

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "keyframes/V3C/00001"
            images.mkdir(parents=True)
            mapping = root / "map_data/map_keyframe/V3C/00001.csv"
            mapping.parent.mkdir(parents=True)
            mapping.write_text(
                "keyframe_id,frame_idx,timestamp_sec\n0,10,1.0\n1,20,2.0\n"
            )
            for key in range(2):
                Image.new("RGB", (8, 8), "red").save(images / f"{key:06d}.jpg")
            vocabulary, weights = root / "objects.txt", root / "detic.pth"
            vocabulary.write_text("car\nperson\nlamp\n")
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
                "--detic-root",
                str(root / "Detic"),
                "--prompt-cache",
                str(root / "prompts.npz"),
            ]
            with patch(
                "scripts.extract_objects.backend_identity", return_value=self.identity
            ), patch("sys.argv", argv):
                loaded = main()
                main()
            self.assertEqual(len(FakeBackend.predictions), 2)
            (root / "objects/V3C/00001/000001.json").unlink()
            with patch(
                "scripts.extract_objects.backend_identity", return_value=self.identity
            ):
                self.assertIs(main(argv[1:], extractor=loaded), loaded)
            self.assertEqual(len(FakeBackend.predictions), 3)
            self.assertEqual(FakeBackend.encoded, 1)
            document = validate(
                json.loads((root / "objects/V3C/00001/000000.json").read_text())
            )
            self.assertEqual(
                {c["label"]: c["total"] for c in document["counts"]},
                {"car": 1, "person": 1},
            )
            self.assertEqual(document["objects"][0]["primary_color"], "red")
            self.assertIn("lamp", document["processed_labels"])
            archive = root / "00001.zip"
            package_objects(root, "V3C", "00001", archive)
            restored = root / "restored"
            unpack_objects(archive, restored, "V3C", "00001")
            self.assertEqual(
                json.loads((restored / "objects/V3C/00001/000000.json").read_text()),
                document,
            )
            self.assertEqual(
                json.loads(
                    (restored / "objects/V3C/00001/extraction.meta").read_text()
                )["engine"],
                ENGINE,
            )
            self.assertTrue((restored / "masks/V3C/00001/000000/0.png").is_file())
            # Fresh Detic output and the legacy converter must agree on every bit.
            import zipfile
            from scripts.drive_artifacts import split_object_zip
            migrated = root / "migrated"
            migrated.mkdir()
            converted, masks = split_object_zip(archive, migrated, "V3C", "00001")
            with patch("scripts.extract_objects.backend_identity", return_value=self.identity):
                main([*argv[1:], "--packed-masks"], extractor=loaded)
            fresh = root / "objects/V3C/00001.json"
            with np.load(masks) as old, np.load(root / "masks/V3C/00001.npz") as new:
                for name in ("ids", "bits", "offsets", "shapes"):
                    np.testing.assert_array_equal(old[name], new[name])
            doc = json.loads(fresh.read_text(encoding="utf-8"))
            self.assertEqual(doc, json.loads(converted.read_text(encoding="utf-8")))
            self.assertTrue(doc)
            lines = fresh.read_text(encoding="utf-8").splitlines()
            items = [json.loads(line.rstrip(",")) for line in lines if line.startswith("      {")]
            self.assertEqual(items, [
                item for frame in doc.values()
                for field in ("objects", "counts") for item in frame[field]
            ])
            self.assertEqual(fresh.read_bytes(), converted.read_bytes())
            for key, frame in doc.items():
                self.assertRegex(key, r"^[0-9]{6}$")
                self.assertEqual(set(frame), {"image_size", "objects", "counts"})
                objects, counts = frame["objects"], frame["counts"]
                self.assertTrue(all(row["total"] > 0 for row in counts))
                for obj in objects:
                    self.assertNotIn("mask", obj)
                    self.assertIn("mask_index", obj)
            (root / "objects/V3C/00001/000001.json").unlink()
            with self.assertRaisesRegex(ValueError, "finish extraction"):
                package_objects(root, "V3C", "00001", archive)
            # Switching a source folder from an older engine must not silently reuse its results.
            manifest = root / "objects/V3C/manifest.json"
            metadata = json.loads(manifest.read_text())
            metadata["engine"] = "ultralytics-yoloe26x"
            manifest.write_text(json.dumps(metadata))
            with patch(
                "scripts.extract_objects.backend_identity", return_value=self.identity
            ), patch("sys.argv", argv):
                with self.assertRaisesRegex(ValueError, "another configuration"):
                    main()

    def test_notebook_streams_utf8_logs_and_reports_failure(self):
        from scripts.notebook_progress import run_logged
        import os

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "logs/extraction.log"
            with redirect_stdout(io.StringIO()):
                run_logged(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-u",
                        "-c",
                        'print("đang xử lý ảnh")',
                    ],
                    cwd=Path(temp),
                    env=dict(os.environ),
                    log_path=path,
                )
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    run_logged(
                        [sys.executable, "-c", "raise SystemExit(4)"],
                        cwd=Path(temp),
                        env=dict(os.environ),
                        log_path=path,
                    )
            self.assertIn("đang xử lý ảnh", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
