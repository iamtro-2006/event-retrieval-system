"""Resize in RAM and supply JPEG data URLs to vLLM."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import numpy as np

candidate_image_provider = ContextVar("candidate_image_provider", default=None)


class RerankImages:
    def __init__(self, batch_size=4, max_side=448, num_threads=4, jpeg_quality=95):
        if min(batch_size, max_side, num_threads) < 1 or not 1 <= jpeg_quality <= 100:
            raise ValueError("Invalid rerank image configuration")
        self.batch_size = batch_size
        self.max_side = max_side
        self.jpeg_quality = jpeg_quality
        self.pool = ThreadPoolExecutor(max_workers=num_threads, thread_name_prefix="rerank-cpu")

    def _encode(self, source):
        import cv2

        data = source if isinstance(source, bytes) else source.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid rerank image")
        height, width = image.shape[:2]
        scale = self.max_side / max(height, width)
        if scale < 1:
            size = max(1, round(width * scale)), max(1, round(height * scale))
            image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise ValueError("Cannot encode rerank image")
        return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")

    def prepare(self, paths):
        sources = [item if isinstance(item, bytes) else Path(item) for item in paths]
        unique = list(dict.fromkeys(sources))
        prepared = dict(zip(unique, self.pool.map(self._encode, unique), strict=True))
        return [prepared[item] for item in sources]


@lru_cache(maxsize=4)
def get_rerank_images(batch_size=4, max_side=448, num_threads=4, jpeg_quality=95):
    return RerankImages(batch_size, max_side, num_threads, jpeg_quality)
