"""DALI batch preparation for every reranker image; HTTP needs encoded CPU bytes."""
import base64
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor
import io
from functools import lru_cache
from pathlib import Path
from threading import RLock

import numpy as np

# The active request supplies candidate bytes; metadata paths are never a fallback.
candidate_image_provider = ContextVar('candidate_image_provider', default=None)

class RerankImages:
    def __init__(self, batch_size=4, device_id=1, max_side=1024, num_threads=2):
        if min(batch_size, max_side, num_threads) < 1 or device_id < 0:
            raise ValueError('Invalid rerank image preparation configuration')
        self.batch_size, self.device_id = batch_size, device_id
        self.max_side, self.num_threads = max_side, num_threads
        self.pipeline = None
        self.lock = RLock()

    def _resize(self, buffers):
        # Lazy import: retrieval/embedding/mock execution never loads DALI.
        import nvidia.dali.fn as fn
        import nvidia.dali.types as types
        from nvidia.dali import pipeline_def

        if self.pipeline is None:
            @pipeline_def
            def graph():
                encoded = fn.external_source(name='encoded', device='cpu')
                pixels = fn.decoders.image(encoded, device='mixed', output_type=types.RGB,
                    adjust_orientation=True, device_memory_padding=8 * 1024**2,
                    host_memory_padding=4 * 1024**2)
                longer = fn.external_source(name='longer', device='cpu', dtype=types.FLOAT, ndim=0)
                return fn.resize(pixels, device='gpu', resize_longer=longer, interp_type=types.INTERP_LINEAR)
            pipeline = graph(batch_size=self.batch_size, num_threads=self.num_threads,
                device_id=self.device_id, prefetch_queue_depth=1, exec_async=False, exec_pipelined=False)
            pipeline.build()
            self.pipeline = pipeline
        self.pipeline.feed_input('encoded', [np.frombuffer(data, dtype=np.uint8) for data in buffers])
        from PIL import Image
        # Header-only sizes prevent upscaling; every pixel decode still uses DALI.
        sizes = []
        for data in buffers:
            with Image.open(io.BytesIO(data)) as image:
                sizes.append(np.array(min(self.max_side, max(image.size)), dtype=np.float32))
        self.pipeline.feed_input('longer', sizes)
        output = self.pipeline.run()[0].as_cpu()
        encoded = []
        for index in range(len(buffers)):
            stream = io.BytesIO()
            Image.fromarray(np.asarray(output.at(index))).save(stream, format='JPEG', quality=95)
            encoded.append(stream.getvalue())
        return encoded

    def prepare(self, paths):
        """Accept uploaded bytes or reference paths; bound GPU work to batch_size."""
        paths = [image if isinstance(image, bytes) else Path(image) for image in paths]
        unique = list(dict.fromkeys(paths))
        if not unique:
            return []
        prepared = {}
        with ThreadPoolExecutor(max_workers=min(4, len(unique))) as workers:
            for offset in range(0, len(unique), self.batch_size):
                batch_paths = unique[offset:offset + self.batch_size]
                buffers = list(workers.map(
                    lambda image: image if isinstance(image, bytes) else image.read_bytes(), batch_paths))
                with self.lock:
                    resized = self._resize(buffers)
                if len(resized) != len(batch_paths):
                    raise ValueError('DALI returned a different image count')
                prepared.update((path, 'data:image/jpeg;base64,' + base64.b64encode(data).decode('ascii'))
                                for path, data in zip(batch_paths, resized))
        return [prepared[path] for path in paths]


@lru_cache(maxsize=4)
def get_rerank_images(batch_size=4, device_id=1, max_side=1024, num_threads=2):
    """Share one lazily initialized pipeline across dataset facades."""
    return RerankImages(batch_size, device_id, max_side, num_threads)
