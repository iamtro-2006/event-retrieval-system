"""Offline producer/consumer checks using notebook code and small artifacts."""

import ast
import json
from pathlib import Path, PurePosixPath
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np

from scripts.keyframe_artifacts import (
    validate_keyframe_artifacts,
    validate_frame_reference,
)

BACKEND = Path(__file__).resolve().parents[1]


def cells(name):
    n = json.loads((BACKEND / "notebooks" / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code"]


class NotebookArtifactTests(unittest.TestCase):
    def test_drive_inventory_pairs_each_source_before_download(self):
        import shutil
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from tqdm.auto import tqdm
        from scripts.backend_bundle import SOURCE_FILES
        source = next(c for c in cells("08_build_backend.ipynb") if "def download_range" in c)
        downloaded = {}
        class Drive:
            oauth = True
            def root(self, dataset, key, override):
                if key == "ocr":
                    raise FileNotFoundError("Set DRIVE_FOLDER_IDS for ocr")
                return key

            def lookup(self, folder, key, selected, bar):
                suffix = {"object": ".json", "map_keyframes": ".csv"}.get(key, ".zip")
                ids = selected[:1] if key == "keyframe_embeddings" else selected
                return [dict(Name=v + suffix, Size=1) for v in ids]

            def download(self, entries, folder, title, pool):
                downloaded[folder.parent.name] = [e["Name"] for e in entries]

        ns = dict(Path=Path, tqdm=tqdm, ThreadPoolExecutor=ThreadPoolExecutor, as_completed=as_completed,
                  GoogleDrive=Drive, runtime=Drive(), DRIVE_FOLDER_IDS={}, SOURCE_WORKERS=2,
                  TRANSFER_WORKERS=2, DATA=BACKEND, RUN=BACKEND, ARCHIVES=BACKEND, shutil=shutil)
        exec(source[source.index("raw_sources ="):source.index("import configparser")], ns)
        exec(source[source.index("def parallel("):source.index("class RangeDrive")], ns)
        exec(source[source.index("def download_range("):source.index("runtime = (GoogleDrive")], ns)
        old = {k: set() for k in SOURCE_FILES}
        requests = {k: {"00001", "00002"} for k in ("keyframe_embeddings", "map_keyframes", "object", "ocr")}
        ns["download_range"]("v3c", requests, previous=old)
        self.assertEqual(downloaded, {"objects": ["00001.json"], "map_keyframe": ["00001.csv"],
                                      "keyframe_embeddings": ["00001.zip"]})

    def test_visual_checkpoint_ranges_and_exclusions(self):
        from scripts.backend_bundle import checkpoint_ids, checkpoint_name
        self.assertEqual(checkpoint_name("mvk", 1, 3192), "000001-003192.zip")
        self.assertEqual(checkpoint_ids("mvk", 1, 1), ["Ambon_Apr2012_000001"])
        self.assertEqual(checkpoint_ids("lhe", 19, 21, {"lhe": ["LHE20"]}), ["LHE19", "LHE21"])
        with self.assertRaises(ValueError):
            checkpoint_ids("lhe", 20, 20, {"lhe": ["LHE20"]})

    def test_visual_manifest_can_share_a_host_with_full_checkpoint(self):
        from scripts.backend_bundle import ES_VERSION, MANIFEST, join_host_checkpoints, load_manifest
        with tempfile.TemporaryDirectory() as tmp:
            roots = []
            for ds in ("mvk", "v3c"):
                root = Path(tmp) / ds
                roots.append(root)
                root.mkdir()
                (root / ds).write_text("test")
                visual = ds == "mvk"
                (root / MANIFEST).write_text(json.dumps(dict(
                    format=2, bundle_id="a"*32, faiss_version="test", runtime_scoring={},
                    ranges={ds: [1, 1]}, files={ds: {}}, sources=[] if visual else ["asr", "shot"],
                    visual_only=[ds] if visual else [],
                    elasticsearch=dict(version=ES_VERSION, name="retrieval",
                                       indices={} if visual else {"ocr_v3c": 1, "objects_v3c": 1}))))
            dest = Path(tmp) / "host"
            join_host_checkpoints(roots, dest)
            manifest = load_manifest(dest)
            self.assertEqual(manifest["visual_only"], ["mvk"])
            self.assertEqual(list(manifest["repositories"]), ["v3c"])
            self.assertEqual(manifest["sources"], ["asr", "shot"])

    def test_checkpoint_groups_keep_gaps_and_reject_overlap(self):
        from scripts.backend_bundle import checkpoint_groups
        groups = checkpoint_groups("v3c", ["000009-000010.zip", "000003-000005.zip", "000001-000002.zip"])
        self.assertEqual([len(g) for g in groups], [2, 1])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            checkpoint_groups("lhe", ["LHE01-LHE10.zip", "LHE10-LHE25.zip"])

    def test_media_skips_existing_videos_and_does_not_fetch_masks(self):
        import shutil
        from tqdm.auto import tqdm
        source = next(s for s in cells("08_build_backend.ipynb") if "def unpack_webp" in s)
        jobs = []
        def download(dataset, request):
            jobs.append(request)
            (ns["DATA"] / "videos/V3C").mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            ns = dict(MODE="data", DATASET="v3c", UPPER="V3C", VIDEOS=["00001", "00002"],
                      SKIP_EXISTING=True, VIDEO_EXTENSIONS={".mp4"}, UPLOAD_VIDEOS=True, UPLOAD_KEYFRAMES=False,
                      BATCH_SIZE=50, RUN=Path(tmp), Path=Path, tempfile=tempfile, tqdm=tqdm,
                      list_objects=lambda prefix: [("videos/V3C/00001.mp4", (53, "x"))],
                      download_range=download, shutil=shutil)
            exec(source, ns)
            self.assertEqual(jobs, [{"videos": {"00002"}}])

    def test_bucket_masks_roundtrip_non_byte_aligned_frames(self):
        from PIL import Image
        from io import BytesIO
        from scripts.drive_artifacts import PackedMasks
        from src.retrieval.objects import ObjectStore, video_documents, location_score
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ObjectStore.__new__(ObjectStore)
            store.root, store.dataset = root, "v3c"
            packed = PackedMasks(root, "V3C", "00001")
            for frame in (0, 1):
                pixels = np.zeros((3, 5), dtype=bool)
                pixels[frame, 4] = True
                idx = packed.append(frame, 7, pixels)
                obj = dict(id=7, mask_index=idx, label="car", primary_color="red",
                           colors=[dict(name="red", ratio=1)], score=0.95, bbox=[4, 0, 5, 2])
                packed.add_frame(dict(dataset="V3C", video_id="00001", keyframe_id=frame,
                                      image_size=dict(width=5, height=3), objects=[obj],
                                      counts=[dict(label="car", total=1, colors={"red": 1})]))
            path, _ = packed.save()
            mapping = root / "map_data/map_keyframe/V3C/00001.csv"
            mapping.parent.mkdir(parents=True)
            mapping.write_text("keyframe_id,frame_idx,timestamp_sec\n0,17,0.68\n1,30,1.20\n")
            docs = list(video_documents(root, "v3c", path))
            self.assertEqual(docs[1]["frame_idx"], 30)
            self.assertIsNotNone(location_score(docs[0], [dict(label="car", location=dict(x1=.8,y1=0,x2=1,y2=1))]))
            for frame in (0, 1):
                data = store.mask_path("00001", frame, 7)
                with Image.open(BytesIO(data)) as image:
                    self.assertEqual(image.getpixel((4, frame)), 255)
                    self.assertEqual(image.getpixel((4, 1-frame)), 0)

    def test_every_notebook_compiles(self):
        for path in (BACKEND / "notebooks").rglob("*.ipynb"):
            for source in cells(path.relative_to(BACKEND / "notebooks")):
                compile(source, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    def test_keyframe_producer_v3c_roots_match_consumers(self):
        tree = ast.parse(cells("01_extract_keyframe.ipynb")[0])
        targets = {
            "V3C_DOWNLOAD_ROOT_FOLDER_ID",
            "LHE_DOWNLOAD_ROOT_FOLDER_ID",
            "DOWNLOAD_ROOT_FOLDER_ID",
            "UPLOAD_ROOT_FOLDER_ID",
        }
        assignments = [
            n
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in targets for t in n.targets)
        ]
        ns = {"DATASET": "V3C"}
        exec(
            compile(ast.Module(body=assignments, type_ignores=[]), "<roots>", "exec"),
            ns,
        )
        catalog = json.loads((BACKEND / "configs/drive_sources.json").read_text())[
            "v3c"
        ]
        self.assertEqual(ns["DOWNLOAD_ROOT_FOLDER_ID"], catalog["videos"])
        self.assertEqual(ns["UPLOAD_ROOT_FOLDER_ID"], catalog["root"])

    def test_keyframe_ids_must_join_images_maps_and_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "keyframes/V3C/00001"
            vectors = (
                root
                / "embeddings/embeddings_qwen3_vl_embedding_2b_vllm/keyframe/V3C/00001"
            )
            mapping = root / "map_data/map_keyframe/V3C/00001.csv"
            images.mkdir(parents=True)
            vectors.mkdir(parents=True)
            mapping.parent.mkdir(parents=True)
            mapping.write_text("keyframe_id,video_id\n0,00001\n")
            (images / "000000.jpg").write_bytes(b"jpg")
            np.save(vectors / "000000.npy", np.eye(1, 1024, dtype=np.float32)[0])
            self.assertEqual(validate_keyframe_artifacts(root, "V3C", "00001", True), 1)
            np.save(vectors / "000001.npy", np.ones(1024))
            with self.assertRaisesRegex(ValueError, "NPY"):
                validate_keyframe_artifacts(root, "V3C", "00001", True)
            (images / "000002.jpg").write_bytes(b"stale image")
            with self.assertRaisesRegex(ValueError, "JPG"):
                validate_keyframe_artifacts(root, "V3C", "00001")

    def test_object_source_frame_must_match_current_map(self):
        document = {"frame_idx": 20, "timestamp_sec": 2.0}
        validate_frame_reference(document, {"frame_idx": "20", "timestamp_sec": "2.0"})
        with self.assertRaisesRegex(ValueError, "regenerate objects"):
            validate_frame_reference(
                document, {"frame_idx": "40", "timestamp_sec": "4.0"}
            )

    def test_empty_asr_has_verified_empty_zip_for_host(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "data/asr/V3C"
            inputs.mkdir(parents=True)
            (inputs / "00001.json").write_text("[]")
            (inputs / "00002.json").write_text('[{"start":0,"end":1,"text":"speech"}]')
            vectors = root / "vectors/asr/V3C/00002"
            vectors.mkdir(parents=True)
            np.save(vectors / "000000.npy", np.eye(1, 1024, dtype=np.float32)[0])
            ns = dict(
                DATA=root / "data",
                WORK=root,
                OUTPUT_ROOT=root / "vectors",
                DATASET="V3C",
                SOURCES_TO_EMBED=["asr"],
                SELECTED_VIDEO_IDS=["00001", "00002"],
                OUTPUT_FOLDER_IDS={"asr": "asr-root"},
                rclone="rclone",
                rclone_config="config",
                REMOTE="drive:",
                zipfile=zipfile,
                subprocess=SimpleNamespace(run=lambda args, **kw: events.append(args)),
            )
            from scripts.notebook_runtime import NotebookRuntime
            runtime = NotebookRuntime(root, BACKEND)
            runtime.run = ns['subprocess'].run
            runtime.rclone, runtime.config, runtime.remote = 'rclone', 'config', 'drive:'
            ns['runtime'] = runtime
            exec(cells("07_embed_asr.ipynb")[-1], ns)
            with zipfile.ZipFile(root / "upload_zips/asr/V3C/00001.zip") as bundle:
                self.assertEqual(bundle.namelist(), [])
            with zipfile.ZipFile(root / "upload_zips/asr/V3C/00002.zip") as bundle:
                self.assertEqual(bundle.namelist(), ["00002/000000.npy"])
            self.assertEqual(sum("copyto" in e for e in events), 2)
            self.assertEqual(sum("check" in e for e in events), 2)

    def test_full_host_extracts_only_selected_video_zips(self):
        source = next(
            s
            for s in cells("08_build_backend.ipynb")
            if "def unpack_video_embedding_zips" in s
        )
        fn = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef)
            and n.name == "unpack_video_embedding_zips"
        )
        ns = dict(Path=Path, zipfile=zipfile)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "<host>", "exec"), ns)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for video in ["00001", "00099"]:
                with zipfile.ZipFile(folder / f"{video}.zip", "w") as bundle:
                    bundle.writestr(f"{video}/000000.npy", b"vector")
            ns["unpack_video_embedding_zips"](folder, ["00001"])
            self.assertTrue((folder / "00001/000000.npy").is_file())
            self.assertFalse((folder / "00099").exists())
            self.assertTrue((folder / "00099.zip").is_file())

    def test_visual_packager_uses_canonical_map_and_vector_source(self):
        source = "\n".join(cells("09_build_visual_index.ipynb"))
        self.assertIn("runtime.root(DATASET,'keyframe_embeddings'", source)
        self.assertIn("runtime.root(DATASET,'map_keyframes'", source)
        self.assertIn("MAPS = DATA / 'map_data/map_keyframe'", source)
        self.assertNotIn("DATA / 'map_keyframes", source)


if __name__ == "__main__":
    unittest.main()
