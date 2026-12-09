"""Cosine-similarity search over saved embeddings.

Normalize each embedding to unit length, then a plain matrix multiply
gives cosine similarity (since for unit vectors, dot product equals cosine):

    images_embedding /= images_embedding.norm(dim=-1, keepdim=True)
    texts_embedding  /= texts_embedding.norm(dim=-1, keepdim=True)
    similarity_images_texts = images_embedding @ texts_embedding.T

The image embeddings are saved to .npy by `encode_keyframe_images()`.
This module handles only the matching step. The query encoder must be the
same model that produced those image vectors.
"""

from __future__ import annotations

from pathlib import Path
import os
import tempfile

import numpy as np

QWEN_NATIVE_DIMENSION = 2048
QWEN_EMBEDDING_DIMENSION = 1024
QWEN_MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"


def truncate_normalize(embeddings: np.ndarray, dimension: int) -> np.ndarray:
    """Take a Matryoshka prefix and L2-normalize AFTER slicing, in FP32."""
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim not in (1, 2) or dimension < 1 or values.shape[-1] < dimension:
        raise ValueError(f'Cannot truncate shape {values.shape} to {dimension} dimensions')
    if not np.isfinite(values).all():
        raise ValueError('Embedding contains NaN/Inf')
    prefix = np.array(values[..., :dimension], dtype=np.float32, order='C', copy=True)
    norms = np.linalg.norm(prefix, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError('Embedding prefix has a zero or invalid norm')
    return np.ascontiguousarray(prefix / norms)


def convert_embedding_file(path: str | Path, dimension: int = QWEN_EMBEDDING_DIMENSION,
                           native_dimension: int = QWEN_NATIVE_DIMENSION) -> str:
    """Convert one old file atomically; never rewrite a valid target-dimension file."""
    path = Path(path)
    vector = np.load(path, allow_pickle=False)
    if vector.ndim not in (1, 2) or (vector.ndim == 2 and vector.shape[0] != 1):
        raise ValueError(f'Expected one vector, got {vector.shape}')
    if vector.dtype.kind != 'f' or not np.isfinite(vector).all():
        raise ValueError('Expected a finite floating-point embedding')
    size = vector.shape[-1]
    if size == dimension:
        if not np.allclose(np.linalg.norm(vector.astype(np.float32), axis=-1), 1., atol=1e-3, rtol=0):
            raise ValueError(f'{dimension}-dimensional vector is not normalized')
        return 'unchanged'
    if size != native_dimension:
        raise ValueError(f'Expected {native_dimension} or {dimension} dimensions, got {size}')
    projected = truncate_normalize(vector, dimension)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+'.', suffix='.partial', delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, projected, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return 'converted'


def normalize(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize along the last axis. This is idempotent for vectors
    that are already unit-norm.
    """
    norm = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    return embeddings / np.clip(norm, a_min=1e-12, a_max=None)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of `a` and every row of `b`.

    a: (n, dim), b: (m, dim) -> (n, m). Same operation as
    `images_embedding @ texts_embedding.T` in the tutorial, just normalizing
    both sides first so the caller doesn't have to remember to.
    """
    a_norm = normalize(a)
    b_norm = normalize(b)
    return a_norm @ b_norm.T


def load_gallery(embedding_dir: Path) -> tuple[np.ndarray, list[Path]]:
    """Load every .npy embedding under `embedding_dir` (recursively) into
    one (n, dim) array, keeping track of which file each row came from -
    the equivalent of the tutorial's `images_embedding = torch.cat(...)`
    accumulation loop, but reading back what the pipeline already saved to
    disk instead of holding everything in memory during extraction.
    """
    paths = sorted(Path(embedding_dir).rglob("*.npy"))
    if not paths:
        return np.empty((0, 0), dtype=np.float32), []

    vectors = [np.load(p).astype(np.float32) for p in paths]
    return np.vstack(vectors), paths


def search_text_query(
    text_embedding: np.ndarray,
    embedding_dir: Path,
    top_k: int = 10,
) -> list[tuple[Path, float]]:
    """Image-text retrieval: rank saved keyframe image embeddings against
    ONE text query embedding (shape (dim,) or (1, dim), already extracted
    the same way - same backend/checkpoint, same "[:, 0, :]" projected
    single-vector convention as the image side).

    Returns the top_k (image_path, cosine_similarity) pairs, best first.
    """
    gallery, paths = load_gallery(embedding_dir)
    if gallery.size == 0:
        return []

    query = np.asarray(text_embedding, dtype=np.float32).reshape(1, -1)
    sims = cosine_similarity_matrix(query, gallery)[0]  # (n,)

    top_k = min(top_k, len(paths))
    top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]

    return [(paths[i], float(sims[i])) for i in top_idx]
