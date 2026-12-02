from __future__ import annotations

import logging

from src.retrieval.indexer.faiss.index_builder import (
    build_matrix_and_metadata,
    create_faiss_index,
    save_faiss_index,
    build_faiss_artifacts,
)


class BuildFaissIndexPipeline:
    def __init__(self, cfg: dict, logger: logging.Logger | None = None):
        self.cfg = cfg
        self.logger = logger or logging.getLogger(__name__)

    def run(self):
        result = build_faiss_artifacts(
            embeddings_root=self.cfg["embeddings_root"],
            keyframes_root=self.cfg["keyframes_root"],
            map_keyframes_root=self.cfg["map_keyframes_root"],
            output_dir=self.cfg["index"]["output_dir"],
            index_cfg=self.cfg["index"],
            collection=self.cfg.get("collection"),
            source_groups=self.cfg.get("source_groups"),
            video_ids=self.cfg.get("video_ids"),
            batch_size=self.cfg["index"].get("batch_size", 1024),
        )
        self.logger.info("Saved %d vectors (%d dimensions) to %s", result['vectors'],
                         result['dimension'], result['index_path'])
        return result
