"""Pre-embed one ASR or caption collection with the Qwen vLLM endpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from src.utils.config import resolve_data_path

import numpy as np
from scripts import progress as progress_output
from scripts.progress import progress

from src.embedding_extraction.models.backends.qwen_vllm import QwenVllmEncoder
from src.retrieval.segment_data import load_segment_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["v3c", "lhe", "mvk"], required=True)
    parser.add_argument("--source", choices=["asr", "caption"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../data"))
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Defaults to <data-root>/embeddings/embeddings_qwen3_vl_embedding_2b_vllm",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--video-ids",
        nargs="+",
        help="Optional exact video IDs to embed, e.g. 00011 00012 or LHE11 LHE12",
    )
    parser.add_argument("--progress-json", action="store_true")
    args = parser.parse_args()
    progress_output.NOTEBOOK_EVENTS = args.progress_json
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    data_root = resolve_data_path(args.data_root)
    output_root = args.output_root or (
        data_root / "embeddings" / "embeddings_qwen3_vl_embedding_2b_vllm"
    )
    if not output_root.is_absolute():
        output_root = resolve_data_path(output_root)

    source_files = list(load_segment_files(data_root, args.dataset, args.source))
    if args.video_ids:
        requested = set(args.video_ids)
        available = {video_id for video_id, _ in source_files}
        missing = sorted(requested - available)
        if missing and args.source != "asr":
            raise FileNotFoundError(
                f"Missing {args.source} JSON files for requested videos: {missing}"
            )
        if missing:
            print(
                f"asr: skip {len(missing)} videos without JSON: {missing[:10]}",
                flush=True,
            )
        source_files = [
            (video_id, records)
            for video_id, records in source_files
            if video_id in requested
        ]
    if not source_files:
        if args.source == "asr":
            print(
                f"asr: no JSON files found for {args.dataset}; skip source", flush=True
            )
            return
        raise RuntimeError(f"No {args.source} JSON files found for {args.dataset}")
    segment_count = sum(len(records) for _, records in source_files)
    if not segment_count:
        if args.source == "asr":
            print(
                f"asr: no non-empty segments found for {args.dataset}; skip source",
                flush=True,
            )
            return
        raise RuntimeError(
            f"No non-empty {args.source} segments found for {args.dataset}"
        )

    encoder = QwenVllmEncoder()
    try:
        target_root = output_root / args.source / args.dataset.upper()
        total = sum(len(records) for _, records in source_files)
        completed = 0
        for video_id, records in progress(
            source_files, desc="ASR videos", unit="video", position=0
        ):
            video_dir = target_root / video_id
            if video_dir.is_symlink() or not video_dir.resolve().is_relative_to(
                target_root.resolve()
            ):
                raise ValueError("Video output escapes embedding root")
            if video_dir.exists():
                import shutil

                shutil.rmtree(video_dir)
            video_dir.mkdir(parents=True, exist_ok=True)
            for offset in progress(
                range(0, len(records), args.batch_size),
                desc=f"{video_id} batches",
                unit="batch",
                position=1,
            ):
                batch = records[offset : offset + args.batch_size]
                encoded = encoder.encode_text([record["text"] for record in batch])
                vectors = encoded.detach().cpu().numpy().astype(np.float32, copy=False)
                if vectors.shape != (len(batch), encoder.embedding_dim):
                    raise RuntimeError(
                        f"Invalid embedding batch for {args.source}/{video_id}: {vectors.shape}"
                    )
                for record, vector in zip(batch, vectors):
                    segment_number = int(record["segment_id"].rsplit(":", 1)[-1])
                    target = video_dir / f"{segment_number:06d}.npy"
                    temporary_vectors = target.with_suffix(".npy.tmp")
                    with temporary_vectors.open("wb") as stream:
                        np.save(stream, vector, allow_pickle=False)
                    temporary_vectors.replace(target)
                completed += len(batch)
                print(
                    f"{args.source}/{video_id}: embedded {completed}/{total}",
                    flush=True,
                )
    finally:
        encoder.close()

    print(f"Saved per-segment Qwen vLLM vectors under: {target_root}", flush=True)


if __name__ == "__main__":
    main()
