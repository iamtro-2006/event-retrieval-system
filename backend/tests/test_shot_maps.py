import csv
import tempfile
import unittest
import json
import os
import shutil
import subprocess
from unittest.mock import patch
import numpy as np
from pathlib import Path
from src.retrieval.segment_data import build_maps, load_segments, SegmentMaps, FIELDS


class ShotMapTests(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("SHOT_TEST_FFMPEG") or shutil.which("ffmpeg"),
        "FFmpeg integration requires an executable",
    )
    def test_real_decoder_keeps_selected_frame_identity(self):
        import cv2
        from scripts.embed_shots import decode_selected

        binary = os.getenv("SHOT_TEST_FFMPEG") or shutil.which("ffmpeg")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "sample.mkv"
            subprocess.run(
                [
                    binary,
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=448x336:rate=16",
                    "-frames:v",
                    "32",
                    "-c:v",
                    "ffv1",
                    str(video),
                ],
                check=True,
            )
            raw = subprocess.run(
                [
                    binary,
                    "-v",
                    "error",
                    "-i",
                    str(video),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-",
                ],
                check=True,
                capture_output=True,
            ).stdout
            expected = np.frombuffer(raw, dtype=np.uint8).reshape(32, 336, 448, 3)
            output = root / "selected"
            output.mkdir()
            indices = [0, 4, 9, 13, 18, 22, 27, 31, 31]
            popen = subprocess.Popen

            def launch(command, **kwargs):
                return popen([binary, *command[1:]], **kwargs)

            with patch("scripts.embed_shots.subprocess.Popen", side_effect=launch):
                paths = decode_selected(video, indices, output)
            self.assertEqual(list(paths), sorted(set(indices)))
            for index, path in paths.items():
                actual = cv2.imread(str(path)).astype(float)
                self.assertLess(np.abs(actual - expected[index]).mean(), 5.0)

    def test_one_vector_per_original_shot_and_safe_resume(self):
        from scripts.embed_shots import process_video, shot_records

        pts = list(map(float, range(62)))
        records = shot_records(pts, [(0, 59), (60, 61)])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["end"], 60.0)
        self.assertEqual(len(records[0]["indices"]), 8)
        self.assertTrue(all(60 <= i <= 61 for i in records[1]["indices"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for p in ["videos/V3C", "scenes/V3C", "map_data/map_keyframe/V3C"]:
                (root / p).mkdir(parents=True)
            (root / "videos/V3C/00001.mp4").write_bytes(b"video")
            (root / "scenes/V3C/00001.scenes.txt").write_text("0 59\n60 61\n")
            (root / "map_data/map_keyframe/V3C/00001.csv").write_text(
                "keyframe_id,frame_idx,timestamp_sec\n0,0,0\n1,60,60\n"
            )
            from types import SimpleNamespace

            calls = []

            class Encoder:
                def encode_composed(self, text, paths):
                    calls.append(paths)
                    return np.eye(1, 1024, dtype=np.float32)

            def decode(video, indices, folder):
                return {i: folder / f"{i}.jpg" for i in set(indices)}

            probe = SimpleNamespace(
                stdout=json.dumps(
                    {"frames": [{"best_effort_timestamp_time": str(t)} for t in pts]}
                )
            )
            with (
                patch("scripts.embed_shots.subprocess.run", return_value=probe),
                patch(
                    "scripts.embed_shots.decode_selected", side_effect=decode
                ) as decoder,
            ):
                process_video(root, "V3C", "00001", Encoder(), 2)
                process_video(root, "V3C", "00001", Encoder(), 2)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(len(paths) == 8 for paths in calls))
            self.assertEqual(decoder.call_count, 1)
            folder = (
                root / "embeddings/embeddings_qwen3_vl_embedding_2b_vllm/shot/V3C/00001"
            )
            self.assertEqual(len(list(folder.glob("*.npy"))), 2)
            segments = list(load_segments(root, "v3c", "shot"))
            self.assertEqual(len(segments), 2)
            self.assertEqual(segments[0]["end_time"], 60.0)
            from scripts.build_segment_data import main as build_index
            from src.retrieval.hierarchical import SegmentIndex

            with patch(
                "sys.argv",
                [
                    "build",
                    "--data-root",
                    str(root),
                    "--dataset",
                    "v3c",
                    "--sources",
                    "shot",
                    "--embeddings-root",
                    str(root / "embeddings/embeddings_qwen3_vl_embedding_2b_vllm"),
                ],
            ):
                build_index()
            store = SegmentIndex(root, "v3c", "shot")
            self.assertEqual(store.index.ntotal, 2)
            store.vectors._mmap.close()
            metadata = (
                root
                / "database/faiss_qwen3_vl_embedding_2b_vllm/shot/V3C/metadata.json"
            )
            legacy = json.loads(metadata.read_text(encoding="utf-8"))
            legacy.pop("shot_profile")
            metadata.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Rebuild shot FAISS"):
                SegmentIndex(root, "v3c", "shot")

    def test_legacy_artifacts_are_preserved(self):
        from scripts.embed_shots import migrate_legacy

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vectors = root / "vectors"
            vectors.mkdir()
            (vectors / "000000.npy").write_bytes(b"old vector")
            mapping = root / "map.csv"
            mapping.write_text("old mapping")
            migrate_legacy(root, "V3C", "00001", vectors, mapping)
            backup = root / "legacy_shot_windows/V3C/00001"
            self.assertEqual((backup / "000000.npy").read_bytes(), b"old vector")
            self.assertEqual((backup / "map_shot.csv").read_text(), "old mapping")

    def test_shot_video_must_match_keyframe_timeline(self):
        from scripts.embed_shots import validate_timeline

        with tempfile.TemporaryDirectory() as tmp:
            mapping = Path(tmp) / "00001.csv"
            mapping.write_text("frame_idx,timestamp_sec\n0,0\n25,1\n")
            validate_timeline([i / 25 for i in range(50)], mapping)
            with self.assertRaises(ValueError):
                validate_timeline([i / 10 for i in range(50)], mapping)
            with self.assertRaises(ValueError):
                validate_timeline([0, 0, 1], mapping)

    def test_timeline_allows_half_second_but_rejects_larger_drift(self):
        from scripts.embed_shots import validate_timeline

        with tempfile.TemporaryDirectory() as tmp:
            mapping = Path(tmp) / "00001.csv"
            mapping.write_text("frame_idx,timestamp_sec\n1,1.5\n")
            validate_timeline([0, 1, 2], mapping)
            mapping.write_text("frame_idx,timestamp_sec\n1,1.500001\n")
            with self.assertRaises(ValueError):
                validate_timeline([0, 1, 2], mapping)
            for invalid in ("3,2", "1,nan"):
                mapping.write_text("frame_idx,timestamp_sec\n" + invalid + "\n")
                with self.assertRaises(ValueError):
                    validate_timeline([0, 1, 2], mapping)

    def test_shots_without_caption_json_keep_boundary_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = root / "map_data/map_keyframe/V3C"
            frames.mkdir(parents=True)
            (frames / "00001.csv").write_text(
                "keyframe_id,timestamp_sec\n000001,1\n000002,2\n000003,3\n"
            )
            folder = root / "map_data/map_shot/V3C"
            folder.mkdir(parents=True)
            with (folder / "00001.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                for n, (start, end) in enumerate([(1, 2), (2, 4), (8, 9)]):
                    writer.writerow(
                        {
                            "segment_id": f"v3c:00001:shot:{n:06d}",
                            "start_time": start,
                            "end_time": end,
                        }
                    )
            self.assertEqual(build_maps(root, "v3c"), {"asr": 0, "shot": 3})
            records = list(load_segments(root, "v3c", "shot"))
            links = SegmentMaps(root, "v3c", "shot", records)
            self.assertTrue(links.forward[records[-1]["segment_id"]])
            self.assertEqual(list(load_segments(root, "v3c", "shot")), records)
            self.assertFalse((root / "shots").exists())


if __name__ == "__main__":
    unittest.main()
