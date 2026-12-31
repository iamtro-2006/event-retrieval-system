"""Structured object retrieval. Eligibility is exhausted before visual top-k."""
import json
import io
import threading
from collections import OrderedDict
from functools import lru_cache
from math import hypot
from pathlib import Path


def scan(*args, **kwargs):
    # The CPU mock shares the geometry below without an Elasticsearch installation.
    from elasticsearch.helpers import scan as es_scan
    return es_scan(*args, **kwargs)


def instance_distance(obj, condition, size):
    if obj['label'] != condition['label'] or (
        condition.get('color') and obj['primary_color'] != condition['color']
    ):
        return None
    location = condition.get('location')
    if not location:
        return 0.
    if not size or not obj.get('bbox'):
        return None
    left, top, right, bottom = obj['bbox']
    x = (left + right) / (2 * size['width'])
    y = (top + bottom) / (2 * size['height'])
    x1, y1, x2, y2 = (location[key] for key in ('x1', 'y1', 'x2', 'y2'))
    if not (x1 <= x <= x2 and y1 <= y <= y2):
        return None
    dx = (2 * x - x1 - x2) / (x2 - x1)
    dy = (2 * y - y1 - y2) / (y2 - y1)
    return min(1., hypot(dx, dy) / 2**0.5)


def matching_groups(objects, condition, size):
    """Apply color, geometry and count to each interpretation independently."""
    minimum, maximum = condition.get('minimum', 1), condition.get('maximum')
    for label in (condition['label'], *condition.get('alternative_labels', [])):
        predicate = dict(condition, label=label)
        candidates = [
            (distance, index) for index, obj in enumerate(objects)
            if (distance := instance_distance(obj, predicate, size)) is not None
        ]
        if len(candidates) >= minimum and (maximum is None or len(candidates) <= maximum):
            yield candidates


def location_score(document, conditions):
    """Check local counts and assign a distinct detection to each required slot."""
    size = document.get('image_size')
    objects = document.get('objects')
    if objects is None or (not size and any(c.get('location') for c in conditions)):
        return None
    slots = []
    for condition in conditions:
        if not condition.get('location') and not condition.get('alternative_labels'):
            continue
        groups = list(matching_groups(objects, condition, size))
        if not groups:
            return None
        if not condition.get('location'):
            continue
        minimum = condition.get('minimum', 1)
        candidates = sorted(pair for group in groups for pair in group)
        slots.extend([candidates] * minimum)
        if len(slots) > len(objects):
            return None

    # An overlapping pair of pins must not count one instance twice.
    assigned = {}
    def assign(slot, seen):
        for distance, index in slots[slot]:
            if index in seen:
                continue
            seen.add(index)
            if index not in assigned or assign(assigned[index][0], seen):
                assigned[index] = (slot, distance)
                return True
        return False

    if not all(assign(slot, set()) for slot in range(len(slots))):
        return None
    return 1. - sum(d for _, d in assigned.values()) / max(1, len(slots))


def matching_instances(objects, conditions, size=None):
    """Union the detected instances relevant to positive object predicates."""
    predicates = [c.model_dump() if hasattr(c, 'model_dump') else c for c in conditions]
    matched = set()
    for c in predicates:
        if c.get('maximum') == 0:
            continue
        for group in matching_groups(objects, c, size):
            matched.update(index for _, index in group)
    return [obj for index, obj in enumerate(objects) if index in matched]


def video_documents(root, dataset, path):
    """Join compact detections to the exact map used for the visual index."""
    import csv
    from src.object_extraction.schema import validate
    from src.retrieval.segment_data import keyframe_map_folder

    video = path.stem
    frames = json.loads(path.read_text(encoding="utf-8"))
    with (keyframe_map_folder(root, dataset) / f"{video}.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keys = [f"{int(row['keyframe_id']):06d}" for row in rows]
    if not keys or len(set(keys)) != len(rows) or set(keys) != set(frames):
        raise ValueError(f"{video}: object JSON and keyframe map differ")
    indices = set()
    for key, row in zip(keys, rows):
        frame = frames[key]
        if not isinstance(frame, dict) or not frame.get("image_size"):
            raise ValueError(f"{video}/{key}: missing image_size. Rerun 04_split_object with SKIP_EXISTING=False")
        if row.get("video_id", video) != video:
            raise ValueError(f"{video}: wrong map video ID")
        for obj in frame["objects"]:
            index = obj["mask_index"]
            if index in indices:
                raise ValueError(f"{video}: duplicate mask_index {index}")
            indices.add(index)
        yield validate(dict(frame, dataset=dataset.upper(), video_id=video, keyframe_id=int(key),
                            frame_idx=int(row["frame_idx"]), timestamp_sec=float(row["timestamp_sec"])))
    if indices != set(range(len(indices))):
        raise ValueError(f"{video}: non-contiguous mask indices")


_mask_lock = threading.Lock()
_mask_bucket = None
_mask_token = None


def configure_mask_bucket(bucket, token):
    global _mask_bucket, _mask_token
    with _mask_lock:
        _mask_bucket, _mask_token = bucket, token
        _mask_arrays.cache_clear()


@lru_cache(maxsize=2)
def _mask_arrays(root, dataset, video):
    import numpy as np
    path = root / "masks" / dataset / f"{video}.npz"
    if path.is_file():
        source = path
    elif _mask_bucket:
        import httpx
        url = f"https://huggingface.co/buckets/{_mask_bucket}/resolve/masks/{dataset}/{video}.npz"
        response = httpx.get(url, headers={"Authorization": f"Bearer {_mask_token}"},
                             follow_redirects=True, timeout=60)
        if response.status_code == 404:
            raise FileNotFoundError(video)
        if not response.is_success:
            raise RuntimeError(f"Mask download HTTP {response.status_code}")
        source = io.BytesIO(response.content)
    else:
        raise FileNotFoundError(video)
    with np.load(source, allow_pickle=False) as data:
        return tuple(data[key] for key in ("ids", "shapes", "offsets", "bits"))


def packed_png(root, dataset, video, frame, instance, index, size):
    import numpy as np
    from PIL import Image
    with _mask_lock:
        ids, shapes, offsets, bits = _mask_arrays(root, dataset, video)
    if not 0 <= index < len(ids) or tuple(ids[index]) != (frame, instance):
        raise ValueError("Mask identity mismatch")
    h, w = map(int, shapes[index])
    start, stop = map(int, offsets[index:index + 2])
    if (h, w) != (size["height"], size["width"]) or not (
        0 <= start < stop <= len(bits) and stop - start == (h * w + 7) // 8
    ):
        raise ValueError("Mask size mismatch")
    pixels = np.unpackbits(bits[start:stop], count=h*w, bitorder="little").reshape(h, w)
    stream = io.BytesIO()
    Image.fromarray(pixels * 255).save(stream, format="PNG")
    return stream.getvalue()


_store_cache_lock = threading.Lock()
_index_epochs: dict[str, int] = {}
_packed_json_cache: OrderedDict[str, tuple[int, int, dict]] = OrderedDict()
_PACKED_JSON_CACHE_SIZE = 32
_SCAN_BATCH_SIZE = 5000


def _bump_index_epoch(index_name: str) -> None:
    with _store_cache_lock:
        _index_epochs[index_name] = _index_epochs.get(index_name, 0) + 1
        _packed_json_cache.clear()


def _load_packed_json(path: Path) -> dict:
    key = str(path)
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    with _store_cache_lock:
        cached = _packed_json_cache.get(key)
        if cached is not None and cached[:2] == stamp:
            _packed_json_cache.move_to_end(key)
            return cached[2]
    data = json.loads(path.read_text(encoding="utf-8"))
    with _store_cache_lock:
        _packed_json_cache[key] = (stamp[0], stamp[1], data)
        _packed_json_cache.move_to_end(key)
        while len(_packed_json_cache) > _PACKED_JSON_CACHE_SIZE:
            _packed_json_cache.popitem(last=False)
    return data


class ObjectStore:
    def __init__(self, dataset, root):
        from src.retrieval.indexer.elasticsearch.client import ElasticsearchService
        self.dataset, self.root = dataset, Path(root)
        self.enabled = True
        self.es = ElasticsearchService('localhost', 9200, f'objects_{dataset.lower()}')
        self._available_cache = False
        self._capabilities_cache = None
        self._cache_epoch = -1

    def _current_epoch(self) -> int:
        with _store_cache_lock:
            return _index_epochs.get(self.es.index_name, 0)

    def _sync_cache_epoch(self) -> int:
        epoch = self._current_epoch()
        if getattr(self, '_cache_epoch', -1) != epoch:
            self._available_cache = False
            self._capabilities_cache = None
            self._cache_epoch = epoch
        return epoch

    def available(self):
        if not getattr(self, 'enabled', True):
            return False
        epoch = self._sync_cache_epoch()
        if getattr(self, '_available_cache', False):
            return True
        try:
            ok = bool(self.es.index_exists() and self.es.count() > 0)
        except Exception:
            return False
        if ok:
            with _store_cache_lock:
                if _index_epochs.get(self.es.index_name, 0) == epoch:
                    self._available_cache = True
        return ok

    def capabilities(self):
        epoch = self._sync_cache_epoch()
        cached = getattr(self, '_capabilities_cache', None)
        if cached is not None:
            return {**cached, 'labels': list(cached['labels'])}
        if not self.available():
            return {'available': False, 'labels': []}
        try:
            result = self.es.client.search(index=self.es.index_name, size=0,
                aggs={'labels': {'terms': {'field': 'processed_labels', 'size': 10000}}})
        except Exception as exc:
            return {'available': False, 'labels': [], 'error': str(exc)}
        payload = {'available': True, 'labels': sorted(b['key'] for b in result['aggregations']['labels']['buckets']),
                'conditions': ['label', 'alternative_labels', 'color', 'minimum', 'maximum', 'location'],
                'count_semantics': 'detected instances per keyframe; colors use primary_color'}
        with _store_cache_lock:
            if _index_epochs.get(self.es.index_name, 0) == epoch:
                self._capabilities_cache = payload
        return {**payload, 'labels': list(payload['labels'])}

    def eligible(self, conditions, candidate_keys=None, *, scores=None):
        conditions = [c.model_dump() if hasattr(c, 'model_dump') else c for c in conditions]
        spatial = any(c.get('location') for c in conditions)
        filters = []
        for c in conditions:
            label = c['label']
            alternatives = c.get('alternative_labels', [])
            labels = [label, *alternatives]
            def label_filter(field):
                return {'terms': {field: labels}} if alternatives else {'term': {field: label}}
            filters.append(label_filter('processed_labels'))
            field = 'counts.colors.' + c['color'] if c.get('color') else 'counts.total'
            lower, upper = c.get('minimum', 1), c.get('maximum')
            # A regional upper bound cannot exclude extra detections elsewhere.
            if c.get('location'):
                upper = None
            if lower > 0:
                bounds = {'gte': lower}
                if upper is not None:
                    bounds['lte'] = upper
                filters.append({'nested': {'path': 'counts', 'query': {'bool': {'filter': [
                    label_filter('counts.label'), {'range': {field: bounds}}
                ]}}}})
            elif upper is not None:
                # Missing positive summaries mean zero only for a processed label.
                filters.append({'bool': {'must_not': [{'nested': {'path': 'counts', 'query': {'bool': {'filter': [
                    {'term': {'counts.label': label}}, {'range': {field: {'gt': upper}}}
                ]}}}}]}})
        if not self.available():
            raise RuntimeError('Object index is unavailable; build it before searching')
        chunks = [None] if candidate_keys is None else [
            candidate_keys[i:i + 200] for i in range(0, len(candidate_keys), 200)]
        matches = set()
        for chunk in chunks:
            scoped = list(filters)
            if chunk is not None:
                scoped.append({'bool': {'should': [
                    {'bool': {'filter': [{'term': {'video_id': str(video)}},
                                        {'term': {'keyframe_id': int(frame)}}]}}
                    for video, frame in chunk], 'minimum_should_match': 1}})
            fields = ['video_id', 'keyframe_id']
            if spatial:
                fields.extend(['image_size', 'objects.label', 'objects.primary_color', 'objects.bbox'])
            for hit in scan(self.es.client, index=self.es.index_name,
                            query={'query': {'bool': {'filter': scoped}}, '_source': fields},
                            size=_SCAN_BATCH_SIZE, preserve_order=False):
                doc = hit['_source']
                key = str(doc['video_id']), int(doc['keyframe_id'])
                if spatial:
                    score = location_score(doc, conditions)
                    if score is None:
                        continue
                    if scores is not None:
                        scores[key] = score
                matches.add(key)
        return matches

    def annotation(self, video, frame, conditions=None):
        if not video.replace('_', '').isalnum() or frame < 0:
            raise ValueError('Invalid frame identity')
        path = self.root / 'objects' / self.dataset.upper() / video / f'{frame:06d}.json'
        packed = path.parent.with_suffix(".json")
        if packed.is_file():
            entry = _load_packed_json(packed).get(f"{frame:06d}")
            if entry is None:
                return None
            document = dict(entry, dataset=self.dataset.upper(), video_id=video, keyframe_id=frame)
            if conditions is not None:
                document["objects"] = matching_instances(entry["objects"], conditions, entry["image_size"])
            return document
        if not path.is_file():
            return None
        document = json.loads(path.read_text(encoding='utf-8'))
        if conditions is not None:
            document['objects'] = matching_instances(document['objects'], conditions, document.get('image_size'))
        return document

    def mask_path(self, video, frame, instance):
        document = self.annotation(video, frame)
        obj = next((o for o in (document or {}).get('objects', []) if o['id'] == instance), None)
        if obj is not None and "mask_index" in obj:
            try:
                return packed_png(self.root, self.dataset.upper(), video, frame, instance,
                                  obj["mask_index"], document["image_size"])
            except FileNotFoundError:
                return None
        if obj is None or "mask" not in obj:
            return None
        base = (self.root / 'masks').resolve()
        path = (self.root / obj['mask']).resolve()
        if not path.is_relative_to(base):
            raise ValueError('Mask path escapes data/masks')
        return path if path.is_file() else None


def build_index(root, dataset, recreate=False):
    from src.object_extraction.schema import validate
    from elasticsearch.helpers import parallel_bulk
    from tqdm.auto import tqdm
    store = ObjectStore(dataset, root)
    if recreate and store.es.index_exists():
        store.es.delete_index()
    colors = ['black','white','red','green','yellow','blue','brown','orange','pink','purple','gray','unknown']
    mapping = {'properties': {'video_id': {'type': 'keyword'}, 'keyframe_id': {'type': 'integer'},
        'processed_labels': {'type': 'keyword'}, 'objects': {'type': 'object', 'enabled': False},
        'counts': {'type': 'nested', 'properties': {'label': {'type': 'keyword'}, 'total': {'type': 'integer'},
            'colors': {'properties': {name: {'type': 'integer'} for name in colors}}}}}}
    store.es.create_index(mapping)
    folder = Path(root) / "objects" / dataset.upper()
    vocab = Path(__file__).resolve().parents[2] / "configs/vocabularies/objects.txt"
    labels = [line.strip() for line in vocab.read_text(encoding="utf-8").splitlines() if line.strip()]
    packed_paths = [p for p in sorted(folder.glob("*.json")) if p.name != "manifest.json"]
    loose_paths = [p for p in sorted(folder.glob("*/*.json")) if not p.parent.with_suffix(".json").exists()]
    def actions():
        for path in tqdm(packed_paths, desc=f"{dataset}/objects: Index ES", unit="video", mininterval=1.0):
            for document in video_documents(root, dataset, path):
                document["processed_labels"] = labels
                yield {"_index": store.es.index_name, "_id": f"{path.stem}:{document['keyframe_id']}", "_source": document}
        for path in tqdm(loose_paths, desc=f"{dataset}/objects: Index ES (frames)", unit="frame", mininterval=1.0) if loose_paths else ():
            document = validate(json.loads(path.read_text(encoding='utf-8')))
            if (document['dataset'], document['video_id'], document['keyframe_id']) != (dataset.upper(), path.parent.name, int(path.stem)):
                raise ValueError(f'Object identity differs from artifact path: {path}')
            # Keep only positive summaries in Lucene: 618 zero concepts must not
            # create thousands of nested documents per keyframe.
            document['processed_labels'] = document.get('processed_labels', [c['label'] for c in document['counts']])
            document['counts'] = [c for c in document['counts'] if c['total'] > 0]
            yield {'_index': store.es.index_name, '_id': f"{document['video_id']}:{document['keyframe_id']}", '_source': document}
    indices_api = getattr(store.es.client, "indices", None)
    put_settings = getattr(indices_api, "put_settings", None)
    count = 0
    if callable(put_settings):
        put_settings(index=store.es.index_name, body={"index": {"refresh_interval": "-1"}})
    try:
        for ok, detail in parallel_bulk(
            store.es.client,
            actions(),
            thread_count=4,
            chunk_size=1000,
            raise_on_error=True,
        ):
            count += int(ok)
    finally:
        if callable(put_settings):
            put_settings(index=store.es.index_name, body={"index": {"refresh_interval": "1s"}})
    store.es.refresh()
    _bump_index_epoch(store.es.index_name)
    return count
