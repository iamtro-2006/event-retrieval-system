"""Qwen3-VL-Embedding-2B through the shared path-native image adapter."""

from __future__ import annotations

import logging

import numpy as np
import torch

from src.embedding_extraction.models.backends.base import LoadedModel
from src.embedding_extraction.models.backends.sentence_transformer_image import (
    SentenceTransformerImageEncoder,
    validate_image_batch,
)
from src.embedding_extraction.models.backends.qwen_vllm import (
    QwenVllmEncoder, resolve_engine, MODEL_ID, EMBEDDING_DIM, NATIVE_EMBEDDING_DIM,
)
from src.embedding_extraction.utils.similarity import truncate_normalize
from src.utils.device import resolve_device


class Qwen3VLEncoder(SentenceTransformerImageEncoder):
    engine = "sentence_transformer"

    def _project(self, values, count):
        vectors = np.asarray(values, dtype=np.float32)
        if vectors.shape != (count, NATIVE_EMBEDDING_DIM):
            raise ValueError(f'Expected native Qwen embeddings ({count}, {NATIVE_EMBEDDING_DIM}), got {vectors.shape}')
        return validate_image_batch(truncate_normalize(vectors, EMBEDDING_DIM), count, EMBEDDING_DIM)

    @torch.inference_mode()
    def encode_image_paths(self, paths):
        if not paths:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        values = self.model.encode([{'image': str(path)} for path in paths],
            batch_size=len(paths), convert_to_numpy=True,
            normalize_embeddings=False, show_progress_bar=False)
        return self._project(values, len(paths))

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        if not texts:
            return torch.empty((0, EMBEDDING_DIM), dtype=torch.float32)
        values = self.model.encode(
            texts,
            batch_size=len(texts),
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return torch.from_numpy(self._project(values, len(texts)))


def load(
    model_name: str,
    pretrained: str | None = None,
    precision: str = "fp16",
    device_name: str = "auto",
    logger: logging.Logger | None = None,
    engine: str = "auto",
    vllm_url: str | None = None,
    **_: object,
) -> LoadedModel:
    if model_name != MODEL_ID:
        raise ValueError(f"Qwen3-VL embedding backend only supports {MODEL_ID}, got {model_name}")
    if precision not in {"fp16", "fp32"}:
        raise ValueError("Qwen3-VL embedding backend supports fp16/fp32 only")

    selected = resolve_engine(engine, vllm_url, logger)
    if selected == "vllm":
        if logger:
            logger.info("Using vLLM Qwen3-VL embedding server")
        return LoadedModel(
            model=QwenVllmEncoder(vllm_url),
            preprocess=None,
            device=torch.device("cpu"),
            precision=precision,
            embedding_dim=EMBEDDING_DIM,
            supports_text=True,
        )

    from sentence_transformers import SentenceTransformer

    device = resolve_device(device_name)
    effective_precision = "fp16" if device.type == "cuda" and precision == "fp16" else "fp32"
    if logger:
        logger.info("Loading %s on %s", MODEL_ID, device)
    model = SentenceTransformer(
        MODEL_ID,
        device=str(device),
        model_kwargs={"torch_dtype": torch.float16 if effective_precision == "fp16" else torch.float32},
    ).eval()
    actual_dim = model.get_sentence_embedding_dimension()
    if actual_dim is not None and actual_dim != NATIVE_EMBEDDING_DIM:
        raise ValueError(f"{MODEL_ID} native dimension {actual_dim}, expected {NATIVE_EMBEDDING_DIM}")
    return LoadedModel(
        model=Qwen3VLEncoder(
            model,
            method="encode",
            normalize_embeddings=True,
            embedding_dim=EMBEDDING_DIM,
        ),
        preprocess=None,
        device=device,
        precision=effective_precision,
        embedding_dim=EMBEDDING_DIM,
        supports_text=True,
    )
