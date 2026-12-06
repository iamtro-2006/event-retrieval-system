"""Structured object retrieval. Eligibility is exhausted before visual top-k."""
import json
from pathlib import Path
from elasticsearch.helpers import scan
from src.retrieval.indexer.elasticsearch.client import ElasticsearchService


def matching_instances(objects, conditions):
    """Union the detected instances relevant to positive object predicates."""
    predicates = [c.model_dump() if hasattr(c, 'model_dump') else c for c in conditions]
    return [obj for obj in objects if any(
        c.get('maximum') != 0 and obj['label'] == c['label']
        and (not c.get('color') or obj['primary_color'] == c['color'])
        for c in predicates)]


class ObjectStore:
    def __init__(self, dataset, root):
        self.dataset, self.root = dataset, Path(root)
        self.es = ElasticsearchService('localhost', 9200, f'objects_{dataset.lower()}')

    def available(self):
        try:
            return self.es.index_exists() and self.es.count() > 0
        except Exception:
            return False

    def capabilities(self):
        if not self.available():
            return {'available': False, 'labels': []}
        try:
            result = self.es.client.search(index=self.es.index_name, size=0,
                aggs={'labels': {'terms': {'field': 'processed_labels', 'size': 10000}}})
        except Exception as exc:
            return {'available': False, 'labels': [], 'error': str(exc)}
        return {'available': True, 'labels': sorted(b['key'] for b in result['aggregations']['labels']['buckets']),
                'conditions': ['label', 'color', 'minimum', 'maximum'],
                'count_semantics': 'detected instances per keyframe; colors use primary_color'}

    def eligible(self, conditions, candidate_keys=None):
        filters = []
        for condition in conditions:
            c = condition.model_dump() if hasattr(condition, 'model_dump') else condition
            label = c['label']
            filters.append({'term': {'processed_labels': label}})
            field = 'counts.colors.' + c['color'] if c.get('color') else 'counts.total'
            lower, upper = c.get('minimum', 1), c.get('maximum')
            if lower > 0:
                bounds = {'gte': lower}
                if upper is not None:
                    bounds['lte'] = upper
                filters.append({'nested': {'path': 'counts', 'query': {'bool': {'filter': [
                    {'term': {'counts.label': label}}, {'range': {field: bounds}}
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
            matches.update((str(h['_source']['video_id']), int(h['_source']['keyframe_id']))
                for h in scan(self.es.client, index=self.es.index_name,
                    query={'query': {'bool': {'filter': scoped}},
                           '_source': ['video_id', 'keyframe_id']}))
        return matches

    def annotation(self, video, frame, conditions=None):
        if not video.replace('_', '').isalnum() or frame < 0:
            raise ValueError('Invalid frame identity')
        path = self.root / 'objects' / self.dataset.upper() / video / f'{frame:06d}.json'
        if not path.is_file():
            return None
        document = json.loads(path.read_text(encoding='utf-8'))
        if conditions is not None:
            base = (self.root / 'masks').resolve()
            document['objects'] = [obj for obj in matching_instances(document['objects'], conditions)
                if (self.root / obj['mask']).resolve().is_relative_to(base)
                and (self.root / obj['mask']).is_file()]
        return document

    def mask_path(self, video, frame, instance):
        document = self.annotation(video, frame)
        obj = next((o for o in (document or {}).get('objects', []) if o['id'] == instance), None)
        if obj is None:
            return None
        base = (self.root / 'masks').resolve()
        path = (self.root / obj['mask']).resolve()
        if not path.is_relative_to(base):
            raise ValueError('Mask path escapes data/masks')
        return path if path.is_file() else None


def build_index(root, dataset, recreate=False):
    from src.object_extraction.schema import validate
    from elasticsearch.helpers import streaming_bulk
    store = ObjectStore(dataset, root)
    if recreate and store.es.index_exists():
        store.es.delete_index()
    colors = ['black','white','red','green','yellow','blue','brown','orange','pink','purple','gray','unknown']
    mapping = {'properties': {'video_id': {'type': 'keyword'}, 'keyframe_id': {'type': 'integer'},
        'processed_labels': {'type': 'keyword'}, 'objects': {'type': 'object', 'enabled': False},
        'counts': {'type': 'nested', 'properties': {'label': {'type': 'keyword'}, 'total': {'type': 'integer'},
            'colors': {'properties': {name: {'type': 'integer'} for name in colors}}}}}}
    store.es.create_index(mapping)
    def actions():
        for path in sorted((Path(root) / 'objects' / dataset.upper()).glob('*/*.json')):
            document = validate(json.loads(path.read_text(encoding='utf-8')))
            if (document['dataset'], document['video_id'], document['keyframe_id']) != (dataset.upper(), path.parent.name, int(path.stem)):
                raise ValueError(f'Object identity differs from artifact path: {path}')
            # Keep only positive summaries in Lucene: 618 zero concepts must not
            # create thousands of nested documents per keyframe.
            document['processed_labels'] = document.get('processed_labels', [c['label'] for c in document['counts']])
            document['counts'] = [c for c in document['counts'] if c['total'] > 0]
            yield {'_index': store.es.index_name, '_id': f"{document['video_id']}:{document['keyframe_id']}", '_source': document}
    count = 0
    for ok, detail in streaming_bulk(store.es.client, actions(), chunk_size=100, raise_on_error=True):
        count += int(ok)
    store.es.refresh()
    return count
