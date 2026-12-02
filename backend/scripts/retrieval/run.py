from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from src.retrieval.indexer.faiss.build_pipeline import BuildFaissIndexPipeline
from src.retrieval.indexer.faiss.vector_cache import build_vector_cache, normalize_dtype
from src.utils.config import resolve_data_path, relativize_metadata


def load_yaml(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retrieval-related pipelines.")
    parser.add_argument("--config", default="configs/indexing.yaml", help="Path to retrieval config YAML.")
    parser.add_argument("--dataset", default=None, help="Physical dataset collection to build (v3c or lhe).")
    parser.add_argument("--embeddings-root", default=None, help="Override the selected dataset's embeddings input for build-index.")
    parser.add_argument("--output-dir", default=None, help="Override the selected dataset's FAISS output directory for build-index.")
    parser.add_argument("--task", choices=["build-index", "build-vector-cache", "relativize-metadata"], default="build-index")
    parser.add_argument("--metadata-path", help="Input CSV for explicit metadata conversion.")
    parser.add_argument("--source-backend", help="Original absolute backend directory used to build the old CSV.")
    parser.add_argument("--output", default=None, help="Output path for vector cache or converted metadata CSV.")
    parser.add_argument("--dtype", default=None, help="Optional override dtype for vector cache (float16 or float32).")
    parser.add_argument("--batch-size", type=int, default=50_000, help="Batch size for vector cache creation.")
    parser.add_argument("--no-normalize", action="store_true", help="Do not normalize reconstructed vectors when building cache.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.task == "relativize-metadata":
        if not args.metadata_path or not args.source_backend or not args.output:
            raise ValueError("Metadata conversion requires --metadata-path, --source-backend and --output")
        import pandas as pd
        source, destination = resolve_data_path(args.metadata_path), resolve_data_path(args.output)
        if source == destination:
            raise ValueError("Use a separate output CSV; verify it before replacing old metadata")
        metadata = pd.read_csv(source, dtype={"collection": str, "dataset": str,
            "video_id": str, "keyframe_id": str, "source_name": str})
        converted = relativize_metadata(metadata, args.source_backend)
        destination.parent.mkdir(parents=True, exist_ok=True)
        converted.to_csv(destination, index=False, encoding="utf-8-sig")
        print(f"Converted {len(converted)} rows: {destination}. FAISS and vector cache are unchanged.")
        return
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = Path(__file__).resolve().parents[2] / cfg_path

    cfg = load_yaml(cfg_path)

    dataset_registry = cfg.get("datasets") or {}
    if dataset_registry and args.task == "build-index":
        available = dataset_registry.get("available", {})
        dataset_key = str(args.dataset or dataset_registry.get("default", "aic")).lower()
        if dataset_key not in available:
            raise ValueError(f"Unknown dataset '{dataset_key}'. Available datasets: {sorted(available)}")
        selected = available[dataset_key]
        cfg = {**cfg, **selected, "collection": dataset_key, "index": {**cfg.get("index", {}), **selected.get("index", {})}}

    if args.task == "build-index":
        if args.embeddings_root:
            cfg["embeddings_root"] = args.embeddings_root
        if args.output_dir:
            cfg["index"] = {**cfg["index"], "output_dir": args.output_dir}

        pipeline = BuildFaissIndexPipeline(cfg)
        pipeline.run()
        return

    backend_dir = Path(__file__).resolve().parents[2]

    # `build-index` uses configs/indexing.yaml. `build-vector-cache` may use
    # either that legacy build config or configs/app.yaml's `semantic.models`
    # runtime registry.
    if "semantic" in cfg and isinstance(cfg["semantic"], dict):
        models = [m for m in cfg["semantic"].get("models", []) if m.get("enabled", True)]
        if not models:
            raise ValueError("No enabled semantic models found in app config.")
        selected = models[0]
        index_path = selected["index_path"]
        cache_path = selected.get("vector_cache_path")
        if args.dataset:
            available = (cfg.get("datasets") or {}).get("available", {})
            dataset_key = args.dataset.lower()
            if dataset_key not in available:
                raise ValueError(f"Unknown dataset '{dataset_key}'. Available datasets: {sorted(available)}")
            model_key = selected["model_key"]
            index_dir = available[dataset_key]["semantic_models"][model_key]["index_dir"]
            index_path = str(Path(index_dir) / "keyframe.faiss")
            cache_path = str(Path(index_dir) / "vectors_fp32.npy")
        faiss_cfg = {
            "index_path": index_path,
            "vector_cache_path": cache_path,
            "vector_cache_dtype": selected.get("vector_cache_dtype", "float32"),
        }
        model_cfg = {"normalize": selected.get("normalize", True)}
    else:
        if args.dataset:
            available = (cfg.get("datasets") or {}).get("available", {})
            dataset_key = args.dataset.lower()
            if dataset_key not in available:
                raise ValueError(f"Unknown dataset '{dataset_key}'. Available datasets: {sorted(available)}")
            index_dir = available[dataset_key]["index"]["output_dir"]
            faiss_cfg = {"index_path": f"{index_dir}/keyframe.faiss",
                         "vector_cache_path": f"{index_dir}/vectors_fp32.npy",
                         "vector_cache_dtype": "float32"}
        else:
            faiss_cfg = cfg.get("faiss", {})
        model_cfg = cfg.get("model", {})

    raw_index_path = Path(str(faiss_cfg["index_path"]).replace("\\", "/"))
    index_path = raw_index_path if raw_index_path.is_absolute() else backend_dir / raw_index_path
    output_path = (
        Path(args.output)
        if args.output
        else backend_dir / Path(faiss_cfg.get("vector_cache_path") or "data/database/faiss_hnsw_clip_vitl16_siglip_256/vectors_fp16.npy")
    )
    dtype_name = args.dtype or faiss_cfg.get("vector_cache_dtype", "float16")
    dtype = normalize_dtype(dtype_name)
    normalize = bool(model_cfg.get("normalize", True)) and not args.no_normalize

    build_vector_cache(
        index_path=index_path,
        output_path=output_path,
        dtype=dtype,
        batch_size=max(1, int(args.batch_size)),
        normalize=normalize,
    )


if __name__ == "__main__":
    main()
