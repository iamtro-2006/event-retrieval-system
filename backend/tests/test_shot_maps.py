import csv
import tempfile
import unittest
from pathlib import Path
from src.retrieval.segment_data import build_maps, load_segments, SegmentMaps, FIELDS


class ShotMapTests(unittest.TestCase):
    def test_shot_video_must_match_keyframe_timeline(self):
        from scripts.embed_shots import validate_timeline
        with tempfile.TemporaryDirectory() as tmp:
            mapping = Path(tmp)/'00001.csv'
            mapping.write_text('frame_idx,timestamp_sec\n0,0\n25,1\n')
            validate_timeline([i/25 for i in range(50)], mapping)
            with self.assertRaises(ValueError):
                validate_timeline([i/10 for i in range(50)], mapping)
            with self.assertRaises(ValueError):
                validate_timeline([0,0,1], mapping)

    def test_shots_without_caption_json_keep_boundary_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = root/'map_data/map_keyframe/V3C'
            frames.mkdir(parents=True)
            (frames/'00001.csv').write_text('keyframe_id,timestamp_sec\n000001,1\n000002,2\n000003,3\n')
            folder = root/'map_data/map_shot/V3C'
            folder.mkdir(parents=True)
            with (folder/'00001.csv').open('w',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=FIELDS)
                writer.writeheader()
                for n,(start,end) in enumerate([(1,2),(2,4),(8,9)]):
                    writer.writerow({'segment_id':f'v3c:00001:shot:{n:06d}', 'start_time':start,'end_time':end})
            self.assertEqual(build_maps(root,'v3c'), {'asr':0,'shot':3})
            records = list(load_segments(root,'v3c','shot'))
            links = SegmentMaps(root,'v3c','shot',records)
            self.assertTrue(links.forward[records[-1]['segment_id']])
            self.assertEqual(list(load_segments(root,'v3c','shot')),records)
            self.assertFalse((root/'shots').exists())

if __name__ == '__main__': unittest.main()
