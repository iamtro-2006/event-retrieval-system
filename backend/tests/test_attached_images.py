"""Tests for the view_attached_images tool and SearchPlan.use_attached_images."""

from __future__ import annotations

import asyncio
import base64
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from src.api.routers import plans


class AttachedImagesToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.img1 = Path(self._tmp.name) / "shot1.png"
        self.img2 = Path(self._tmp.name) / "shot2.png"
        Image.new("RGB", (1600, 900), color=(40, 120, 200)).save(self.img1)
        Image.new("RGB", (320, 240), color=(200, 80, 60)).save(self.img2)
        self.session = {
            "id": "sess-attached-test",
            "dataset": "v3c",
            "video_ids": None,
            "plans": [],
            "stop_requested": False,
        }
        self.system = SimpleNamespace(
            text_search_health=lambda: {"ocr": {"available": False}, "asr": {"available": False}},
            available_models=lambda: [{"model_key": "qwen3-vl-embedding-2b"}],
            object_capabilities=lambda: {"available": False, "labels": []},
            search_plan=lambda plan, paths, scope, session=None, image_paths=None: None,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_tools(self, image_paths: list[str], deep: bool = False) -> plans.RealTools:
        tools = plans.RealTools(self.session, self.system, None, image_paths)
        tools.deep = deep
        return tools

    def test_active_specs_exposes_tool_only_when_images_attached(self) -> None:
        for deep in (False, True):
            without = {s["name"] for s in self._make_tools([], deep=deep).active_specs()}
            with_imgs = {s["name"] for s in self._make_tools([str(self.img1)], deep=deep).active_specs()}
            self.assertNotIn("view_attached_images", without)
            self.assertIn("view_attached_images", with_imgs)

    def test_dispatch_returns_jpeg_data_urls_and_validates_indices(self) -> None:
        tools = self._make_tools([str(self.img1), str(self.img2)], deep=False)
        events = []
        tools.progress_sink = events.append

        with patch.object(plans, "load", return_value=self.session):
            data = asyncio.run(tools.dispatch("view_attached_images", {}, "model"))

        self.assertEqual(data["count"], 2)
        self.assertEqual(len(data["_images"]), 2)
        self.assertEqual([item["index"] for item in data["images"]], [1, 2])
        self.assertEqual((data["images"][0]["width"], data["images"][0]["height"]), (1600, 900))
        self.assertTrue(any("ảnh" in e.get("message", "") for e in events))

        for entry in data["_images"]:
            self.assertTrue(entry["url"].startswith("data:image/jpeg;base64,"))
            raw = base64.b64decode(entry["url"].split(";base64,", 1)[1])
            with Image.open(io.BytesIO(raw)) as decoded:
                self.assertLessEqual(max(decoded.size), 1280)

        with patch.object(plans, "load", return_value=self.session):
            with self.assertRaises(ValueError):
                asyncio.run(tools.dispatch("view_attached_images", {"indices": [3]}, "model"))
            with self.assertRaises(ValueError):
                asyncio.run(tools.dispatch("view_attached_images", {"indices": [1, 1]}, "model"))

    def test_register_plans_respects_use_attached_images_flag(self) -> None:
        tools = self._make_tools([str(self.img1)], deep=True)
        with patch.object(plans, "load", return_value=self.session), patch.object(plans, "save"):
            tools.execute(
                "register_plans",
                {
                    "plans": [
                        {
                            "label": "Text only from screenshot",
                            "mode": "semantic",
                            "visual_queries": ["snowboarder house", "green jacket"],
                            "query_weights": [0.6, 0.4],
                            "operation": "and",
                            "use_attached_images": False,
                        },
                        {
                            "label": "Joint image search",
                            "mode": "semantic",
                            "query": "snowboarder",
                        },
                    ]
                },
            )
        self.assertEqual(len(self.session["plans"]), 2)
        self.assertEqual(self.session["plans"][0]["image_paths"], [])
        self.assertEqual(self.session["plans"][1]["image_paths"], [str(self.img1)])

    def test_execute_clears_image_paths_when_use_attached_images_false(self) -> None:
        import pandas as pd

        seen = {}

        def fake_search_plan(plan, paths, scope, session=None, image_paths=None):
            seen["image_paths"] = image_paths
            return pd.DataFrame()

        system = SimpleNamespace(search_plan=fake_search_plan)
        paths = SimpleNamespace(keyframes_root=Path("."), backend_dir=Path("."), dataset_key="v3c", videos_root=Path("."))
        plan = plans.SearchPlan(mode="semantic", query="snowboarder", use_attached_images=False)
        with patch("src.api.routers.search._records_from_df", return_value=[]):
            plans.execute(plan, system, paths, session=self.session, image_paths=[str(self.img1)])
        self.assertEqual(seen["image_paths"], [])


if __name__ == "__main__":
    unittest.main()
