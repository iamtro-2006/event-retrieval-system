"""Offline producer/consumer checks using notebook code and small artifacts."""

import ast
import json
from pathlib import Path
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
    def test_every_notebook_compiles(self):
        for path in (BACKEND / "notebooks").rglob("*.ipynb"):
            for source in cells(path.relative_to(BACKEND / "notebooks")):
                compile(source, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    def test_keyframe_producer_v3c_roots_match_consumers(self):
        tree = ast.parse(cells("01_extract_keyframes_scenes_kaggle.ipynb")[0])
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
            exec(cells("07_embed_asr_qwen_vllm_kaggle.ipynb")[-1], ns)
            with zipfile.ZipFile(root / "upload_zips/asr/V3C/00001.zip") as bundle:
                self.assertEqual(bundle.namelist(), [])
            with zipfile.ZipFile(root / "upload_zips/asr/V3C/00002.zip") as bundle:
                self.assertEqual(bundle.namelist(), ["00002/000000.npy"])
            self.assertEqual(sum("copyto" in e for e in events), 2)
            self.assertEqual(sum("check" in e for e in events), 2)

    def test_full_host_extracts_only_selected_video_zips(self):
        source = next(
            s
            for s in cells("08_download_build_backend_bundle_kaggle.ipynb")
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
        source = "\n".join(cells("09_package_v3c1_visual_index_colab.ipynb"))
        self.assertIn("runtime.root('v3c','keyframe_embeddings'", source)
        self.assertIn("runtime.root('v3c','map_keyframes'", source)
        self.assertIn("MAPS = DATA / 'map_data/map_keyframe'", source)
        self.assertNotIn("DATA / 'map_keyframes", source)


if __name__ == "__main__":
    unittest.main()
