"""Real CPU FAISS bundle roundtrip and snapshot transport without reindexing."""

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from PIL import Image

from scripts.backend_bundle import (
    build_indexes,
    package_bundle,
    verify_bundle,
    runtime_config,
    VECTOR_ROOT,
    digest,
    MANIFEST,
)
from scripts.elasticsearch_runtime import restore_snapshot, export_snapshot, ES_VERSION
from scripts.prebuilt_archive import archive_digests, extract_data_archive
from src.retrieval.segment_data import SHOT_PROFILE


class BackendBundleTests(unittest.TestCase):
    def test_hierarchical_host_notebook_contains_no_preparation_calls(self):
        from scripts.backend_bundle import BACKEND

        nb = json.loads(
            (BACKEND / "notebooks/11_host_hierarchical_backend_kaggle.ipynb").read_text(
                encoding="utf-8"
            )
        )
        source = "\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
        )
        for forbidden in [
            "scripts.build_segment_data",
            "scripts.build_object_index",
            "scripts.ocr.index.run",
            "build_maps(",
            "build_faiss_artifacts(",
            "build_indexes(",
            "extract_metadata(",
        ]:
            self.assertNotIn(forbidden, source)
        self.assertIn("await serve(", source)

    def test_build_package_relocate_verify_without_building_at_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "preparation"
            (repo / "backend").mkdir(parents=True)
            data = repo / "data"

            def write(relative, value):
                path = data / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value, encoding="utf-8")
                return path

            write(
                "map_data/map_keyframe/V3C/00001.csv",
                "keyframe_id,video_id,frame_idx,timestamp_sec,fps\n0,00001,0,0.0,25\n1,00001,25,1.0,25\n",
            )
            write(
                "map_data/map_shot/V3C/00001.csv",
                "segment_id,start_time,end_time,keyframe_id,relation\nv3c:00001:shot:000000,0,2,,unmapped\n",
            )
            write("videos/V3C/00001.mp4", "fixture-video")
            scene = write("scenes/V3C/00001.scenes.txt", "0 49\n")
            write(
                "asr/V3C/00001.json",
                json.dumps([{"start": 0.1, "end": 0.9, "text": "hello"}]),
            )
            write(
                "ocr/V3C/00001.json",
                json.dumps({"000000": [[], []], "000001": [[], []]}),
            )
            write(
                f"{VECTOR_ROOT}/shot/V3C/00001/extraction.meta",
                json.dumps(
                    {
                        "profile": SHOT_PROFILE,
                        "scene_sha256": digest(scene),
                        "video_size": len("fixture-video"),
                    }
                ),
            )
            for source, ordinals in [("keyframe", [0, 1]), ("shot", [0]), ("asr", [0])]:
                for ordinal in ordinals:
                    p = data / VECTOR_ROOT / source / "V3C/00001" / f"{ordinal:06d}.npy"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    np.save(p, np.eye(1, 1024, ordinal, dtype=np.float32)[0])
            write(
                "objects/V3C/00001/extraction.meta",
                json.dumps({"engine": "ultralytics-yoloe26x"}),
            )
            for key in [0, 1]:
                path = data / "keyframes/V3C/00001" / f"{key:06d}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), "red").save(path)
                write(
                    f"objects/V3C/00001/{key:06d}.json",
                    json.dumps(
                        {
                            "dataset": "V3C",
                            "video_id": "00001",
                            "keyframe_id": key,
                            "frame_idx": key * 25,
                            "timestamp_sec": float(key),
                            "image_size": {"width": 8, "height": 8},
                            "objects": [],
                            "counts": [{"label": "car", "total": 0, "colors": {}}],
                        }
                    ),
                )
            ranges, sources = {"v3c": [1, 1]}, ["shot", "asr"]
            build_indexes(data, ranges, sources)
            write("elasticsearch_snapshot/index-0", "fixture snapshot")
            spec = {
                "version": ES_VERSION,
                "name": "retrieval",
                "indices": {"ocr_v3c": 2, "objects_v3c": 2},
            }
            archive = repo.parent / "hierarchical-backend.zip"
            manifest = package_bundle(data, archive, ranges, sources, spec)
            destination = Path(tmp) / "host"
            destination.mkdir()
            (destination / "backend").mkdir()
            extract_data_archive(
                archive,
                destination,
                Path(tmp) / "extract-state",
                archive_digests(archive)["sha256"],
                ["data/" + MANIFEST],
            )
            with (
                patch(
                    "scripts.backend_bundle.build_indexes",
                    side_effect=AssertionError("host must not build"),
                ),
                patch(
                    "src.retrieval.segment_data.build_maps",
                    side_effect=AssertionError("host must not build maps"),
                ),
            ):
                verified = verify_bundle(destination / "data")
            self.assertEqual(verified["bundle_id"], manifest["bundle_id"])
            cfg = runtime_config(destination / "data", ranges)
            self.assertEqual(
                cfg["segment_data"]["data_root"], str((destination / "data").resolve())
            )
            (destination / "data/ocr/V3C/00001.json").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "missing/corrupt"):
                verify_bundle(destination / "data")

    def test_legacy_windows_are_packaged_with_their_actual_profile(self):
        with patch(__name__ + '.SHOT_PROFILE', 'six_ordered_frames_12_seconds'):
            self.test_build_package_relocate_verify_without_building_at_host()

    def test_elasticsearch_snapshot_export_and_load_never_seed_documents(self):
        calls = []

        def handler(request):
            calls.append((request.method, request.url.path))
            path = request.url.path
            if path == "/":
                body = {"version": {"number": ES_VERSION}}
            elif request.method == "HEAD":
                return httpx.Response(404)
            elif path.endswith("/_count"):
                body = {"count": 2}
            elif (
                path == "/_snapshot/ers_prebuilt/retrieval" and request.method == "GET"
            ):
                return httpx.Response(404)
            elif path.endswith("/_restore"):
                body = {"snapshot": {"shards": {"failed": 0}}}
            elif path.endswith("/retrieval"):
                body = {"snapshot": {"state": "SUCCESS", "shards": {"failed": 0}}}
            else:
                body = {"acknowledged": True}
            return httpx.Response(200, json=body)

        with (
            tempfile.TemporaryDirectory() as tmp,
            httpx.Client(
                base_url="http://es", transport=httpx.MockTransport(handler)
            ) as client,
        ):
            root = Path(tmp)
            spec = export_snapshot(
                root / "elasticsearch_snapshot", ["ocr_v3c", "objects_v3c"], client
            )
            calls.clear()
            restore_snapshot(
                root, root, {"bundle_id": "a" * 32, "elasticsearch": spec}, client
            )
            self.assertTrue(any(path.endswith("/_restore") for _, path in calls))
            self.assertFalse(
                any("_bulk" in path or "_doc" in path for _, path in calls)
            )
            self.assertFalse(any(method == "DELETE" for method, _ in calls))

    def test_host_rejects_build_flags_before_starting_services(self):
        from scripts.kaggle_host import serve
        import os

        previous = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with (
                    patch.dict(os.environ),
                    self.assertRaisesRegex(ValueError, "load-only"),
                ):
                    asyncio.run(
                        serve(
                            {
                                "backend": tmp,
                                "app_config": "config.yaml",
                                "build_segment_indexes": True,
                            }
                        )
                    )
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
