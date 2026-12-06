"""Embed chronological shot windows directly, without generated captions/speed."""
import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from src.embedding_extraction.models.backends.qwen_vllm import QwenVllmEncoder


def validate_timeline(pts, map_path):
    """Reject videos whose decoded frame timeline differs from the scene/map source."""
    values = np.asarray(pts, dtype=float)
    if not len(values) or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ValueError('Video must have a finite, strictly increasing frame timeline')
    tolerance = max(.1, 2 * float(np.median(np.diff(values)))) if len(values) > 1 else .1
    with Path(map_path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('Keyframe map is empty')
    for row in rows:
        frame, timestamp = int(row['frame_idx']), float(row['timestamp_sec'])
        if not np.isfinite(timestamp) or not 0 <= frame < len(values) or abs(values[frame] - timestamp) > tolerance:
            raise ValueError('Source video timeline differs from map_keyframe; use the video matching the scene boundaries')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--dataset', choices=['V3C', 'LHE'], required=True)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--end', type=int, required=True)
    a = p.parse_args()
    if not 1 <= a.start <= a.end <= (28450 if a.dataset == 'V3C' else 75):
        p.error('Invalid inclusive video range')
    encoder = QwenVllmEncoder()
    try:
        for number in range(a.start, a.end + 1):
            video = f'{number:05d}' if a.dataset == 'V3C' else f'LHE{number:02d}'
            files = list((a.data_root / 'videos' / a.dataset).glob(video + '.*'))
            if len(files) != 1:
                raise ValueError(f'Expected exactly one source video for {video}')
            probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(files[0])], capture_output=True, text=True, check=True)
            pts = [float(f['best_effort_timestamp_time']) for f in json.loads(probe.stdout)['frames']]
            from src.retrieval.segment_data import keyframe_map_folder
            validate_timeline(pts, keyframe_map_folder(a.data_root, a.dataset) / f'{video}.csv')
            scenes = np.loadtxt(a.data_root / 'scenes' / a.dataset / f'{video}.scenes.txt', dtype=int).reshape(-1, 2)
            signature = {'scene_sha256': hashlib.sha256((a.data_root / 'scenes' / a.dataset / f'{video}.scenes.txt').read_bytes()).hexdigest(),
                'video_size': files[0].stat().st_size, 'profile': 'six_ordered_frames_12_seconds',
                'model': 'Qwen/Qwen3-VL-Embedding-2B', 'dimension': 1024}
            metadata = []
            vectors = a.data_root / 'embeddings/embeddings_qwen3_vl_embedding_2b_vllm/shot' / a.dataset / video
            vectors.mkdir(parents=True, exist_ok=True)
            manifest = vectors / 'extraction.meta'
            if manifest.exists() and json.loads(manifest.read_text()) != signature:
                raise ValueError('Existing shot embeddings have a different source/profile')
            manifest.write_text(json.dumps(signature), encoding='utf-8')
            # Six ordered images per <=12s window: a single joint multimodal input.
            # This is not mean-pooling and does not invoke caption generation.
            for shot, (first, last) in enumerate(scenes):
                if not 0 <= first <= last < len(pts):
                    raise ValueError('Shot boundary outside decoded timeline')
                start = pts[first]
                end = pts[last + 1] if last + 1 < len(pts) else pts[last] + (pts[last] - pts[last - 1] if last else 1 / 30)
                for left in np.arange(start, end, 12.):
                    right = min(float(left) + 12., end)
                    ordinal = len(metadata)
                    metadata.append({'start': float(left), 'end': right, 'text': f'Shot {shot}, window {ordinal}', 'shot_id': shot})
                    path = vectors / f'{ordinal:06d}.npy'
                    if path.exists():
                        value = np.load(path, allow_pickle=False)
                        if value.shape == (1024,) and np.isfinite(value).all() and np.isclose(np.linalg.norm(value), 1., atol=.001):
                            continue
                        raise ValueError(f'Invalid existing vector: {path}')
                    with tempfile.TemporaryDirectory() as temp:
                        images = []
                        available = np.flatnonzero((np.asarray(pts) >= left) & (np.asarray(pts) < right))
                        if not len(available):
                            raise ValueError('Shot window contains no source frames')
                        selected = available[np.unique(np.linspace(0, len(available)-1, min(6,len(available)), dtype=int))]
                        times = [pts[int(i)] for i in selected]
                        for i, timestamp in enumerate(times):
                            image = Path(temp) / f'{i}.jpg'
                            subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(timestamp), '-i', str(files[0]), '-frames:v', '1', '-vf', 'scale=448:-2', str(image)], check=True)
                            images.append(image)
                        value = encoder.encode_composed('Frames of one video clip in chronological order.', images)[0]
                        temporary = path.with_suffix('.partial')
                        with temporary.open('wb') as stream:
                            np.save(stream, value)
                        temporary.replace(path)
            target = a.data_root / 'map_data/map_shot' / a.dataset / f'{video}.csv'
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix('.partial')
            from src.retrieval.segment_data import FIELDS, build_maps
            with temporary.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                for ordinal, record in enumerate(metadata):
                    writer.writerow({'segment_id': f'{a.dataset.lower()}:{video}:shot:{ordinal:06d}',
                        'start_time': record['start'], 'end_time': record['end'], 'keyframe_id': '',
                        'relation': 'unmapped', 'offset_seconds': '', 'selection_cost': ''})
            temporary.replace(target)
            build_maps(a.data_root, a.dataset.lower())
            print(video, len(metadata), 'windows', flush=True)
    finally:
        encoder.close()

if __name__ == '__main__':
    main()
