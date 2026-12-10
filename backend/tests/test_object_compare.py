"""CPU integration checks for portable dataset loading and comparison exports."""

import csv
import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from scripts.compare_objects import (
    image_paths,
    make_report,
    persist_predictions,
    read_labels,
)


class ObjectComparisonTests(unittest.TestCase):
    def test_convnext_builder_patch_consumes_pretrained_config(self):
        backend = Path(__file__).resolve().parents[1]
        notebook = json.loads(
            (backend / "notebooks/12_compare_object.ipynb").read_text(encoding="utf-8")
        )
        source = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if "def patch_detic_timm" in "".join(cell["source"])
        )
        function = next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name == "patch_detic_timm"
        )
        state = {}
        exec(
            compile(
                ast.Module(body=[function], type_ignores=[]), "<patch-timm>", "exec"
            ),
            state,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "detic/modeling/backbone/timm.py"
            path.parent.mkdir(parents=True)
            path.write_text(
                "def convnext_tiny_21k(pretrained=False, **kwargs):\n"
                "    model_args = dict(**kwargs)\n"
                '    cfg = {"url": "original-checkpoint"}\n'
                '    return build_model_with_cfg(ConvNeXt, "convnext_tiny", pretrained, default_cfg=cfg, **model_args)\n',
                encoding="utf-8",
            )
            state["patch_detic_timm"](root)
            updated = path.read_text(encoding="utf-8")
            state["patch_detic_timm"](root)
            self.assertEqual(path.read_text(encoding="utf-8"), updated)

            def builder(model, variant, pretrained, *, pretrained_cfg, **kwargs):
                return model(**kwargs), pretrained_cfg

            model = object()
            constructor_kwargs = []

            def constructor(**kwargs):
                constructor_kwargs.append(kwargs)
                return model

            namespace = {"build_model_with_cfg": builder, "ConvNeXt": constructor}
            exec(compile(updated, str(path), "exec"), namespace)
            self.assertEqual(
                namespace["convnext_tiny_21k"](
                    pretrained=False,
                    pretrained_cfg=None,
                    features_only=True,
                    out_indices=(1, 2, 3),
                ),
                (model, {"url": "original-checkpoint"}),
            )
            self.assertEqual(
                constructor_kwargs, [{"features_only": True, "out_indices": (1, 2, 3)}]
            )

    def test_notebook_updates_swin_dataset_workers_to_convnext_checkpoint(self):
        backend = Path(__file__).resolve().parents[1]
        notebook = json.loads(
            (backend / "notebooks/12_compare_object.ipynb").read_text(encoding="utf-8")
        )
        source = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
            and "def prepare_worker" in "".join(cell["source"])
        )
        function = next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_worker"
        )
        state = {}
        exec(
            compile(
                ast.Module(body=[function], type_ignores=[]), "<prepare-worker>", "exec"
            ),
            state,
        )
        current = (backend / "scripts/compare_objects.py").read_text(encoding="utf-8")
        convnext = "Detic_LCOCOI21k_CLIP_CXT21k_640b32_4x_ft4x_max-size.yaml"
        with tempfile.TemporaryDirectory() as temp:
            template, target = Path(temp) / "old.py", Path(temp) / "worker.py"
            for config in (
                "Detic_LI_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml",
                "Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml",
            ):
                old = current.replace(convnext, config)
                old = old.replace("        cfg.MODEL.DYNAMIC_CLASSIFIER = False\n", "")
                old = old.replace("        cfg.MODEL.TIMM.PRETRAINED = False\n", "")
                template.write_text(old, encoding="utf-8")
                state["prepare_worker"](template, target)
                updated = target.read_text(encoding="utf-8")
                self.assertIn(convnext, updated)
                self.assertNotIn(config, updated)
                self.assertEqual(
                    updated.count("cfg.MODEL.DYNAMIC_CLASSIFIER = False"), 1
                )
                self.assertEqual(updated.count("cfg.MODEL.TIMM.PRETRAINED = False"), 1)
                compile(updated, str(target), "exec")
            # The updated dataset worker is accepted without adding duplicate settings.
            template.write_text(current, encoding="utf-8")
            state["prepare_worker"](template, target)
            self.assertEqual(target.read_text(encoding="utf-8"), current)

    def test_report_preserves_masks_classes_and_independent_thresholds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "input"
            inputs.mkdir()
            source = inputs / "test.jpg"
            Image.new("RGB", (100, 80), "white").save(source)
            output = root / "results"
            mask = np.zeros((80, 100), dtype=bool)
            mask[5:40, 10:20] = True
            persist_predictions(
                output,
                "yoloe",
                source,
                ["straw"],
                [[10, 5, 20, 40]],
                [0.2],
                [0],
                [mask],
                0.1,
            )
            persist_predictions(
                output,
                "detic",
                source,
                ["straw"],
                [[10, 5, 20, 40]],
                [0.6],
                [0],
                [mask],
                0.2,
            )
            rows = make_report(
                inputs,
                output,
                yolo_threshold=0.25,
                detic_threshold=0.5,
                focus=["straw"],
            )
            self.assertEqual([r["instances"] for r in rows], [0, 1])
            self.assertEqual([r["seconds"] for r in rows], [0.1, 0.2])
            with Image.open(output / "comparison/test.jpg") as panel:
                self.assertEqual(panel.size, (200, 250))
            with (output / "comparison/targets.csv").open() as stream:
                targets = list(csv.DictReader(stream))
            self.assertEqual([row["predicted_count"] for row in targets], ["0", "1"])
            self.assertTrue((output / "comparison/index.html").is_file())
            # Lowering the display threshold reuses saved results; inference is unnecessary.
            rows = make_report(inputs, output, yolo_threshold=0.1, focus=["straw"])
            self.assertEqual(rows[0]["instances"], 1)

    def test_rejects_unaligned_masks_and_inconsistent_arrays(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "image.jpg"
            Image.new("RGB", (100, 80)).save(source)
            with self.assertRaisesRegex(ValueError, "not aligned"):
                persist_predictions(
                    root,
                    "yoloe",
                    source,
                    ["straw"],
                    [[0, 0, 1, 1]],
                    [0.8],
                    [0],
                    [np.ones((10, 10))],
                    0.1,
                )
            with self.assertRaisesRegex(ValueError, "inconsistent lengths"):
                persist_predictions(
                    root, "yoloe", source, ["straw"], [[0, 0, 1, 1]], [], [0], [], 0.1
                )

    def test_empty_outputs_and_duplicate_input_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "image.jpg"
            Image.new("RGB", (10, 10)).save(source)
            result = persist_predictions(
                root / "results", "detic", source, ["straw"], [], [], [], [], 0.1
            )
            self.assertEqual(result["objects"], [])
            Image.new("RGB", (10, 10)).save(root / "image.png")
            with self.assertRaisesRegex(ValueError, "unique"):
                image_paths(root)

    def test_duplicate_vocabulary_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vocabulary.txt"
            path.write_text("straw\nstraw\n")
            with self.assertRaisesRegex(ValueError, "unique"):
                read_labels(path)

    def test_notebook_has_no_dependency_on_application_checkout(self):
        backend = Path(__file__).resolve().parents[1]
        notebook = json.loads(
            (backend / "notebooks/12_compare_object.ipynb").read_text(encoding="utf-8")
        )
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(source, "<object-comparison-notebook>", "exec")
                self.assertNotIn("from scripts.", source)
                self.assertNotIn("event-retrieval-system.git", source)


if __name__ == "__main__":
    unittest.main()
