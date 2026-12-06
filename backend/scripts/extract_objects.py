"""Run with python -m scripts.extract_objects; preserves existing valid outputs."""
import argparse
import yaml
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from src.object_extraction.sam import SamExtractor
from src.object_extraction.colors import extract_colors
from src.object_extraction.schema import summarize, validate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--dataset', choices=['V3C', 'LHE'], required=True)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--end', type=int, required=True)
    p.add_argument('--vocabulary', type=Path)
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'configs/object_extraction.yaml')
    p.add_argument('--checkpoint')
    args = p.parse_args()
    if not 1 <= args.start <= args.end <= (28450 if args.dataset == 'V3C' else 75):
        p.error('Invalid inclusive video range')
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if args.vocabulary is None:
        args.vocabulary = Path(__file__).resolve().parents[1] / cfg['vocabulary']
    labels = [s.strip() for s in args.vocabulary.read_text(encoding='utf-8').splitlines() if s.strip()]
    if not labels or not 0 <= cfg['confidence_threshold'] <= 1 or not 0 < cfg['duplicate_mask_iou'] <= 1:
        raise ValueError('Invalid extraction configuration')
    extractor = SamExtractor(labels, args.checkpoint, threshold=cfg['confidence_threshold'],
        minimum_mask_pixels=cfg['minimum_mask_pixels'], duplicate_mask_iou=cfg['duplicate_mask_iou'])
    root = args.data_root.resolve()
    folder = root / 'objects' / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {'vocabulary_sha256': hashlib.sha256(args.vocabulary.read_bytes()).hexdigest(),
        'checkpoint': args.checkpoint or 'facebook/sam3', 'config': cfg}
    target = folder / 'manifest.json'
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError('Existing extraction uses another configuration; use a separate data root')
    target.write_text(json.dumps(manifest), encoding='utf-8')
    for number in range(args.start, args.end + 1):
        video = f'{number:05d}' if args.dataset == 'V3C' else f'LHE{number:02d}'
        from src.retrieval.segment_data import keyframe_map_folder
        with (keyframe_map_folder(root, args.dataset) / f'{video}.csv').open(encoding='utf-8-sig') as stream:
            frames = list(csv.DictReader(stream))
        for frame in frames:
            key = int(frame['keyframe_id'])
            output = folder / video / f'{key:06d}.json'
            if output.exists():
                previous = validate(json.loads(output.read_text(encoding='utf-8')))
                from scripts.keyframe_artifacts import validate_frame_reference
                validate_frame_reference(previous, frame)
                if (previous['dataset'], previous['video_id'], previous['keyframe_id']) != (args.dataset, video, key):
                    raise ValueError(f'Object identity does not match output path: {output}')
                for obj in previous['objects']:
                    mask_path = (root / obj['mask']).resolve()
                    if not mask_path.is_relative_to(root / 'masks') or not mask_path.is_file():
                        raise ValueError(f'Existing object document has a missing/invalid mask: {output}')
                continue
            with Image.open(root / 'keyframes' / args.dataset / video / f'{key:06d}.jpg') as source:
                image = source.convert('RGB')
            objects = []
            for detection in extractor.extract(image):
                mask = detection['mask']
                relative = Path('masks') / args.dataset / video / f'{key:06d}' / f'{len(objects)}.png'
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype(np.uint8) * 255).save(root / relative)
                primary, colors = extract_colors(np.asarray(image), mask, cfg['color_clusters'], cfg['maximum_color_pixels'])
                objects.append(dict(detection, id=len(objects), mask=relative.as_posix(), primary_color=primary, colors=colors))
            document = validate({'dataset': args.dataset, 'video_id': video, 'keyframe_id': key,
                'frame_idx': int(frame['frame_idx']), 'timestamp_sec': float(frame['timestamp_sec']),
                'image_size': {'width': image.width, 'height': image.height},
                'objects': objects, 'counts': summarize(objects, labels)})
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix('.partial')
            temporary.write_text(json.dumps(document, ensure_ascii=False), encoding='utf-8')
            temporary.replace(output)
            print(video, key, len(objects), flush=True)

if __name__ == '__main__':
    main()
