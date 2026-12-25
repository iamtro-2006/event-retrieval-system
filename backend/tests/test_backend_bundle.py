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
    def test_sparse_sources_and_exact_range_update(self):
        from scripts.backend_bundle import (coverage_ranges, plan_additions, SOURCE_FILES,
                                            merge_checkpoint_indexes, visual_folder)
        from scripts.drive_artifacts import video_ids
        ids = video_ids("v3c", 1, 6299)
        present = set(ids[:2400] + ids[4999:])
        self.assertEqual(coverage_ranges("v3c", [1, 6299], {"object": present}),
                         {"object": [[1, 2400], [5000, 6299]]})
        for ds in ("v3c", "mvk", "lhe"):
            a, b, c = video_ids(ds, 1, 3)
            old = {k: set() for k in SOURCE_FILES}
            old.update(keyframe={a}, object={a})
            jobs = plan_additions(dict(map_keyframes={b, c}, keyframe_embeddings={b},
                                       object={a, b, c}, ocr={a, c}, map_shot={a}, shot_embeddings={b}), old)
            self.assertEqual(jobs["object"], {b})
            self.assertEqual(jobs["ocr"], {a})
            self.assertFalse(jobs["shot_embeddings"])

        with tempfile.TemporaryDirectory() as tmp:
            base, extra, output = [Path(tmp) / name / "data" for name in ("base", "extra", "merged")]
            for root in (base, extra):
                maps = root / "map_data/map_keyframe/V3C"
                maps.mkdir(parents=True)
                (maps / "00001.csv").write_text("keyframe_id,video_id,frame_idx,timestamp_sec,fps\n0,00001,0,0,25\n")
            vectors = base / VECTOR_ROOT / "keyframe/V3C/00001"
            vectors.mkdir(parents=True)
            np.save(vectors / "000000.npy", np.ones(1024, dtype="float32") / 32)
            bounds = {"v3c": [1, 2]}
            build_indexes(base, bounds, [], build_color=False, verify=False, visual_ids=["00001"])
            ocr = extra / "ocr/V3C"
            ocr.mkdir(parents=True)
            (ocr / "00001.json").write_text('{"000000":[[],[]]}')
            merge_checkpoint_indexes([base, extra], output, "v3c", update=True)
            self.assertEqual(digest(visual_folder(base, "v3c") / "keyframe.faiss"),
                             digest(visual_folder(output, "v3c") / "keyframe.faiss"))
            (output / "elasticsearch_snapshot").mkdir()
            (output / "elasticsearch_snapshot/index-0").write_text("fixture")
            es = dict(name="retrieval", version=ES_VERSION, indices={"ocr_v3c": 1})
            package_bundle(output, Path(tmp) / "partial.zip", bounds, [], es, checkpoint=True,
                           partial_sources=True, excluded={"v3c": ["00002"]})
            coverage = verify_bundle(output)["coverage"]["v3c"]
            self.assertEqual(coverage["ocr"], [[1, 1]])
            self.assertEqual(coverage["object"], [])

    def test_adjacent_merge_with_shots_on_one_side_only(self):
        from scripts.backend_bundle import merge_checkpoint_indexes
        with tempfile.TemporaryDirectory() as tmp:
            parts = []
            for i in (1, 2):
                video = f"{i:05d}"
                root = Path(tmp) / video / "data"
                parts.append(root)
                maps = root / "map_data/map_keyframe/V3C"
                maps.mkdir(parents=True)
                (maps / f"{video}.csv").write_text(
                    f"keyframe_id,video_id,frame_idx,timestamp_sec,fps\n0,{video},0,0,25\n")
                sources = ["shot"] if i == 2 else []
                for kind in ["keyframe", *sources]:
                    folder = root / VECTOR_ROOT / kind / "V3C" / video
                    folder.mkdir(parents=True)
                    np.save(folder / "000000.npy", np.ones(1024, dtype="float32") / 32)
                if sources:
                    (folder / "extraction.meta").write_text(json.dumps({"profile": SHOT_PROFILE}))
                    shot = root / "map_data/map_shot/V3C"
                    shot.mkdir(parents=True)
                    (shot / f"{video}.csv").write_text(
                        f"segment_id,start_time,end_time,keyframe_id,relation\nv3c:{video}:shot:000000,0,2,,unmapped\n")
                build_indexes(root, {"v3c": [i, i]}, sources, build_color=False, verify=False)
            output = Path(tmp) / "merged/data"
            merge_checkpoint_indexes(parts, output, "v3c")
            es = dict(name="retrieval", version=ES_VERSION, indices={})
            package_bundle(output, Path(tmp) / "merged.zip", {"v3c": [1, 2]}, ["shot"], es,
                           checkpoint=True, partial_sources=True)
            actual = verify_bundle(output)["coverage"]["v3c"]
            self.assertEqual(actual["shot"], [[2, 2]])
            self.assertEqual(actual["keyframe"], [[1, 2]])

    def test_prepare_mixed_qwen_vectors_is_scoped_atomic_and_idempotent(self):
        from scripts.backend_bundle import prepare_embeddings
        from src.embedding_extraction.utils.similarity import truncate_normalize

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = []
            native = np.arange(1, 2049, dtype=np.float32)
            target = truncate_normalize(native, 1024)
            for source in ['keyframe', 'shot', 'asr']:
                folder = root / VECTOR_ROOT / source / 'V3C/00001'
                folder.mkdir(parents=True)
                old, current = folder / '000000.npy', folder / '000001.npy'
                np.save(old, native)
                np.save(current, target)
                paths.extend([old, current])
            outside = root / VECTOR_ROOT / 'keyframe/V3C/00002/000000.npy'
            outside.parent.mkdir(parents=True)
            np.save(outside, native)
            stamps = {path: path.stat().st_mtime_ns for path in paths[1::2]}
            summary = prepare_embeddings(root, {'v3c': [1, 1]}, ['shot', 'asr'])
            self.assertTrue(all(count == {'converted': 1, 'unchanged': 1} for count in summary.values()))
            for path in paths:
                np.testing.assert_allclose(np.load(path), target)
            for path, stamp in stamps.items():
                self.assertEqual(path.stat().st_mtime_ns, stamp)
            self.assertEqual(np.load(outside).shape, (2048,))
            stamps = {path: path.stat().st_mtime_ns for path in paths}
            summary = prepare_embeddings(root, {'v3c': [1, 1]}, ['shot', 'asr'])
            self.assertTrue(all(count == {'converted': 0, 'unchanged': 2} for count in summary.values()))
            self.assertEqual(stamps, {path: path.stat().st_mtime_ns for path in paths})
            invalid = paths[0]
            np.save(invalid, np.zeros(2048, dtype=np.float32))
            original = invalid.read_bytes()
            with self.assertRaisesRegex(ValueError, '000000.npy'):
                prepare_embeddings(root, {'v3c': [1, 1]}, ['shot', 'asr'])
            self.assertEqual(invalid.read_bytes(), original)

    def test_parallel_drive_copy_uses_one_process_without_readback(self):
        import io
        from types import SimpleNamespace
        from scripts.notebook_runtime import NotebookRuntime
        commands = []
        def start(command, **kwargs):
            commands.append(command)
            selected = Path(command[command.index('--files-from-raw') + 1])
            self.assertEqual(selected.read_text().splitlines(), ['00001.zip', '00002.zip'])
            return SimpleNamespace(stdout=io.StringIO(json.dumps({'stats': {'bytes': 30, 'transfers': 2}}) + '\n'),
                                   wait=lambda: 0, poll=lambda: 0)
        with tempfile.TemporaryDirectory() as temporary:
            runtime = NotebookRuntime(temporary, temporary)
            runtime.rclone, runtime.config, runtime.remote = 'rclone', Path(temporary) / 'rclone.conf', 'drive:'
            with patch('scripts.notebook_runtime.subprocess.Popen', side_effect=start):
                runtime.copy_files('folder', Path(temporary) / 'downloads', ['00001.zip', '00002.zip'],
                                   total_bytes=30, transfers=8)
        self.assertEqual(len(commands), 1)
        self.assertIn('--ignore-checksum', commands[0])
        self.assertNotIn('check', commands[0])
        self.assertEqual(commands[0][commands[0].index('--transfers') + 1], '8')

    def test_hierarchical_host_notebook_contains_no_preparation_calls(self):
        from scripts.backend_bundle import BACKEND

        nb = json.loads(
            (BACKEND / "notebooks/11_host_hierarchical.ipynb").read_text(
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

    def test_build_package_relocate_verify_without_building_at_host(self, include_media=True):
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
                    np.save(p, np.eye(1, 1024 if include_media else 2048, ordinal, dtype=np.float32)[0])
            write(
                "objects/V3C/00001/extraction.meta",
                json.dumps({"engine": "detic-swinb-lvis-coco-in21k"}),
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
            if include_media:
                build_indexes(data, ranges, sources)
            else:
                from src.color_retrieval.extraction import extract_metadata
                for image in (data / 'keyframes').rglob('*.jpg'):
                    image.unlink()
                (data / 'videos/V3C/00001.mp4').unlink()
                build_indexes(data, ranges, sources, build_color=False, verify=False)
                with tempfile.TemporaryDirectory() as color_root:
                    for key in [0, 1]:
                        image = Path(color_root) / 'V3C/00001' / f'{key:06d}.jpg'
                        image.parent.mkdir(parents=True, exist_ok=True)
                        Image.new('RGB', (8, 8), 'red').save(image)
                    extract_metadata(data / 'database/faiss_qwen3_vl_embedding_2b_vllm/keyframe/V3C_vllm/metadata.csv',
                                     data / 'database/color_5x5_v3c.npz', color_root)
            write("elasticsearch_snapshot/index-0", "fixture snapshot")
            spec = {
                "version": ES_VERSION,
                "name": "retrieval",
                "indices": {"ocr_v3c": 2, "objects_v3c": 2},
            }
            archive = repo.parent / "hierarchical-backend.zip"
            manifest = package_bundle(data, archive, ranges, sources, spec, include_media=include_media)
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
            if not include_media:
                self.assertFalse((destination / 'data/keyframes').exists())
                self.assertFalse((destination / 'data/videos').exists())
                self.assertTrue((destination / 'data/database/color_5x5_v3c.npz').is_file())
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

    def test_artifact_bundle_loads_without_any_source_jpg_or_video(self):
        self.test_build_package_relocate_verify_without_building_at_host(include_media=False)

    def test_color_batches_preserve_metadata_order_and_delete_temporary_images(self):
        from contextlib import contextmanager
        import pandas as pd
        from src.color_retrieval.extraction import extract_metadata, extract_grid

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{'dataset': 'V3C', 'video_id': video, 'keyframe_id': i,
                     'keyframe_path': f'keyframes/V3C/{video}/{i:06d}.jpg'}
                    for i, video in enumerate(['00001', '00002', '00001'])]
            metadata = root / 'metadata.csv'
            pd.DataFrame(rows).to_csv(metadata, index=False)
            batches, deleted = [], []
            expected = []
            for i in range(3):
                expected.append(extract_grid(Image.new('RGB', (50, 50), ['red', 'green', 'blue'][i])))

            @contextmanager
            def prepare(videos):
                batches.append(videos)
                with tempfile.TemporaryDirectory(dir=root) as batch:
                    batch = Path(batch)
                    for i, row in enumerate(rows):
                        if row['video_id'] in videos:
                            image = batch / 'V3C' / row['video_id'] / f'{i:06d}.jpg'
                            image.parent.mkdir(parents=True, exist_ok=True)
                            Image.new('RGB', (50, 50), ['red', 'green', 'blue'][i]).save(image, format='PNG')
                    yield batch
                deleted.append(not batch.exists())

            result = extract_metadata(metadata, root / 'color.npz', video_batch_size=1, prepare_batch=prepare)
            self.assertEqual(result['failures'], [])
            self.assertEqual(batches, [['00001'], ['00002']])
            self.assertEqual(deleted, [True, True])
            with np.load(root / 'color.npz') as color:
                np.testing.assert_array_equal(color['colors'], expected)
                self.assertEqual(color['identities'].tolist(), ['00001\x000', '00002\x001', '00001\x002'])

    def test_elasticsearch_snapshot_export_and_load_never_seed_documents(self):
        calls = []

        def handler(request):
            calls.append((request.method, request.url.path))
            path = request.url.path
            if path == "/":
                body = {"version": {"number": ES_VERSION}}
            elif request.method == "HEAD":
                return httpx.Response(404)
            elif path.startswith("/_cluster/health/"):
                self.assertEqual(request.url.params["wait_for_status"], "yellow")
                body = {"status": "yellow", "timed_out": False}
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
            health = ("GET", "/_cluster/health/ocr_v3c,objects_v3c")
            self.assertLess(calls.index(health), calls.index(("GET", "/ocr_v3c/_count")))
            calls.clear()
            with httpx.Client(base_url="http://es", transport=httpx.MockTransport(
                lambda req: httpx.Response(200) if req.method == "HEAD" else handler(req)
            )) as reused:
                restore_snapshot(root, root, {"bundle_id": "a" * 32, "elasticsearch": spec}, reused)
            self.assertLess(calls.index(health), calls.index(("GET", "/ocr_v3c/_count")))
            self.assertFalse(any(path.endswith("/_restore") for _, path in calls))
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
