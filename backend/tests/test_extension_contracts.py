import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import httpx
import pandas as pd
from src.api.routers.plans import SearchPlan
from src.retrieval.plan_search import search_plan
from src.retrieval.search_scope import resolve_scope
from src.retrieval.retriever.reranker.models.qwen_vllm import QwenReranker
from scripts.drive_artifacts import unpack_objects
from src.retrieval.objects import ObjectStore, matching_instances
import zipfile
from contextlib import ExitStack


class ExtensionTests(unittest.TestCase):
    def test_masks_match_filtered_classes_and_colors_without_truncating_instances(self):
        objects = [{'id': i, 'label': label, 'primary_color': color}
                   for i, (label,color) in enumerate([('car','red'),('car','red'),('car','blue'),('person','red')])]
        self.assertEqual([o['id'] for o in matching_instances(objects,
            [{'label':'car','color':'red','minimum':2,'maximum':2}])], [0,1])
        self.assertEqual(matching_instances(objects, [{'label':'car','minimum':0,'maximum':0}]), [])
        self.assertEqual([o['id'] for o in matching_instances(objects,
            [{'label':'car','minimum':2},{'label':'car','color':'red','minimum':1}])], [0,1,2])

    def test_search_returns_matching_boxes_without_mask_files(self):
        from src.api.routers import plans
        with tempfile.TemporaryDirectory() as tmp:
            store = ObjectStore('v3c', Path(tmp))
            folder = Path(tmp)/'objects/V3C/00001'
            folder.mkdir(parents=True)
            objects = []
            for i, label in enumerate(['car','car','person']):
                mask = f'masks/V3C/00001/000003/{i}.png'
                objects.append({'id':i,'label':label,'primary_color':'red','mask':mask,'bbox':[0,0,10,10],'score':.9})
            (folder/'000003.json').write_text(json.dumps({'image_size':{'width':20,'height':20},'objects':objects}))
            frame = pd.DataFrame([{'video_id':'00001','keyframe_id':'3'}])
            system = SimpleNamespace(search_plan=lambda *a:frame, object_annotations=store.annotation)
            plan = SearchPlan(mode='object', object_conditions=[{'label':'car','minimum':2,'maximum':2}])
            serialize = lambda *a, **k: {'video_id':'00001','frame_id':3}
            with patch('src.api.legacy.serializers.dict_to_result_FAST', serialize):
                _, results = plans.execute(plan, system, SimpleNamespace(keyframes_root=tmp,backend_dir=tmp,dataset_key='v3c',videos_root=tmp))
            annotations = results[0]['mask_annotations']
            self.assertEqual([o['id'] for o in annotations['objects']], [0,1])
            self.assertEqual(annotations['objects'][0]['bbox'], [0,0,10,10])
            self.assertNotIn('mask_url', annotations['objects'][0])
            self.assertNotIn('mask', annotations['objects'][0])
            store.es.client.close()

    def test_plan_api_returns_video_json_boxes_without_npz(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.api.routers import plans
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'objects/V3C'
            folder.mkdir(parents=True)
            car = dict(id=0, label='car', primary_color='red', bbox=[12, 4, 36, 24], score=.91, mask_index=7)
            frame = dict(image_size=dict(width=80, height=40), objects=[car, dict(car, id=1, label='person', mask_index=8)])
            (folder / '00001.json').write_text(json.dumps({'000003': frame}))
            store = object.__new__(ObjectStore)
            store.root, store.dataset = root, 'v3c'
            rows = pd.DataFrame([dict(video_id='00001', dataset='V3C', keyframe_id=3)])
            system = SimpleNamespace(search_plan=lambda *a: rows, object_annotations=store.annotation)
            paths = SimpleNamespace(keyframes_root=root/'keyframes', backend_dir=root, dataset_key='v3c', videos_root=root/'videos')
            app = FastAPI()
            app.include_router(plans.router)
            with patch.object(plans, 'get_dataset_resources', return_value=(system, {}, paths)), TestClient(app) as client:
                response = client.post('/api/search/plan', json=dict(dataset='v3c', mode='object',
                    object_conditions=[dict(label='car', minimum=1)]))
            self.assertEqual(response.status_code, 200, response.text)
            overlay = response.json()['results'][0]['mask_annotations']
            self.assertEqual(overlay['image_size'], frame['image_size'])
            self.assertEqual(overlay['objects'], [{k:v for k,v in car.items() if k != 'mask_index'}])

    def test_mask_endpoint_returns_segmentation_pixels_not_a_box(self):
        import io
        import numpy as np
        from PIL import Image
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.api.routers import objects as routes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.zeros((16,16),dtype=np.uint8)
            pixels[2:14,2:5] = 255
            pixels[11:14,2:13] = 255
            mask = root/'masks/V3C/00001/000003/0.png'
            mask.parent.mkdir(parents=True)
            Image.fromarray(pixels).save(mask)
            store = object.__new__(ObjectStore)
            store.root,store.dataset = root,'v3c'
            folder=root/'objects/V3C/00001';folder.mkdir(parents=True)
            (folder/'000003.json').write_text(json.dumps({'image_size':{'width':16,'height':16},
                'objects':[dict(id=0,label='car',primary_color='red',score=.9,bbox=[2,2,13,14],
                    mask='masks/V3C/00001/000003/0.png')]}))
            system=SimpleNamespace(object_mask=store.mask_path,object_annotations=store.annotation)
            app=FastAPI();app.include_router(routes.router)
            with patch.object(routes,'get_dataset_resources',return_value=(system,None,None)),TestClient(app) as client:
                metadata=client.get('/api/objects/v3c/00001/3').json()
                self.assertEqual(metadata['objects'][0]['mask_rel_path'],'V3C/00001/000003/0.png')
                response=client.get(metadata['objects'][0]['mask_url'])
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.headers['content-type'],'image/png')
                decoded=np.asarray(Image.open(io.BytesIO(response.content)))
                np.testing.assert_array_equal(decoded,pixels)
                self.assertEqual(decoded[5,10],0)  # inside bbox, outside the L-shaped mask
                self.assertEqual(decoded[12,10],255)

    def test_configured_reranker_is_attached_to_runtime_facade(self):
        from src.retrieval.system import build_system
        config = {'semantic': {}, 'reranking': {'enabled': True, 'url': 'http://test'}}
        with ExitStack() as stack:
            stack.enter_context(patch('src.retrieval.system._prepare_runtime_config', return_value=config))
            for name in ['build_faiss_index', 'build_semantic_search_pipeline', 'build_temporal_search_pipeline',
                         '_build_ocr_pipeline_or_none', '_build_translator_or_none', 'build_query_engine_or_none']:
                stack.enter_context(patch('src.retrieval.system.' + name, return_value=None))
            stack.enter_context(patch('src.retrieval.system.Orchestrator', return_value=SimpleNamespace()))
            stack.enter_context(patch('src.retrieval.hierarchical.HierarchicalSearch', return_value=SimpleNamespace()))
            system = build_system(config)
        self.assertIsInstance(system.reranker, QwenReranker)
        self.assertEqual(system.reranker.url, 'http://test')
        system.reranker.client.close()
        system.objects.es.client.close()

    def test_object_filter_intersects_outer_scope_before_top_k(self):
        plan = SearchPlan(mode='object', object_conditions=[{'label':'car','minimum':2}], top_k=1)
        scope = resolve_scope(plan, outer_video_ids=['v2'])
        system = SimpleNamespace(objects=SimpleNamespace(eligible=lambda _: {('v1',1),('v2',2)}),
            orchestrator=SimpleNamespace(mapped_search=None, index=SimpleNamespace(
                metadata_row_for_ocr_hit=lambda v,f: {'video_id':v,'keyframe_id':f})))
        result = search_plan(plan,system,None,scope)
        self.assertEqual(result.video_id.tolist(),['v2'])
        self.assertEqual(result.keyframe_id.tolist(),['2'])

    def test_empty_object_filter_never_becomes_unrestricted(self):
        plan = SearchPlan(query='road',object_conditions=[{'label':'car'}])
        system = SimpleNamespace(objects=SimpleNamespace(eligible=lambda _: set()))
        self.assertTrue(search_plan(plan,system,None,resolve_scope(plan)).empty)

    def test_reranker_preserves_candidates_and_falls_back_atomically(self):
        from src.retrieval.retriever.reranker.models.image_preparation import candidate_image_provider
        token = candidate_image_provider.set(lambda rows: [row['keyframe_path'] for row in rows])
        self.addCleanup(candidate_image_provider.reset, token)
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp)/'test.jpg'; image.write_bytes(b'jpeg')
            frame = pd.DataFrame([{'video_id':'v','keyframe_id':i,'keyframe_path':str(image),'retrieval_score':1-i*.1} for i in range(5)])
            model = QwenReranker('http://test',batch_size=2)
            model.client.close()
            calls = []
            def respond(request):
                documents = json.loads(request.content)['documents']
                start = len(calls)*2
                calls.append(documents)
                return httpx.Response(200,json={'data':[{'index':i,'score':start+i} for i in reversed(range(len(documents)))]})
            model.client = httpx.Client(transport=httpx.MockTransport(respond))
            with patch.object(model.images, '_resize', side_effect=lambda buffers: buffers):
                result = model.rerank('car',frame)
            self.assertEqual(result.keyframe_id.tolist(),[4,3,2,1,0])
            self.assertEqual(len(result),len(frame))
            model.client.close()
            model.client = httpx.Client(transport=httpx.MockTransport(lambda _:httpx.Response(500)))
            with patch.object(model.images, '_resize', side_effect=lambda buffers: buffers):
                result = model.rerank('car',frame)
            self.assertEqual(result.keyframe_id.tolist(),frame.keyframe_id.tolist())
            self.assertEqual(result.rerank_status.tolist(),['fallback']*5)
            model.client.close()

    def test_object_archive_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.zip'
            with zipfile.ZipFile(path,'w') as bundle:
                bundle.writestr('00001/objects/../../../escape.json','{}')
            with self.assertRaises(ValueError): unpack_objects(path,Path(tmp)/'data','V3C','00001')

    def test_regional_counts_require_distinct_instances_and_limit_masks(self):
        store = object.__new__(ObjectStore)
        store.es = SimpleNamespace(client=object(), index_name='objects_v3c')
        size = dict(width=100, height=50)
        objects = [dict(label='car', bbox=[x-2, 20, x+2, 30]) for x in (15, 85)]
        doc = dict(video_id='00001', keyframe_id=1, image_size=size, objects=objects)
        left = dict(label='car', minimum=1, maximum=1, location=dict(x1=.15, y1=.5, x2=.3, y2=.7))
        right = dict(left, location=dict(x1=.7, y1=.3, x2=.85, y2=.5))
        with patch.object(store, 'available', return_value=True), patch(
                'src.retrieval.objects.scan', return_value=[{'_source': doc}]) as scan:
            self.assertEqual(store.eligible([left, left]), set())
            self.assertEqual(store.eligible([left, right]), {('00001', 1)})
            filters = scan.call_args.kwargs['query']['query']['bool']['filter']
            bounds = filters[1]['nested']['query']['bool']['filter'][1]['range']['counts.total']
            self.assertEqual(bounds, {'gte': 1})
            self.assertEqual(matching_instances(objects, [left], size), objects[:1])
            substitute = dict(left, label='taxi', alternative_labels=['car'])
            self.assertEqual(store.eligible([substitute]), {('00001', 1)})
            filters = scan.call_args.kwargs['query']['query']['bool']['filter']
            self.assertEqual(filters[0], {'terms': {'processed_labels': ['taxi', 'car']}})
            nested = filters[1]['nested']['query']['bool']['filter']
            self.assertEqual(nested[0], {'terms': {'counts.label': ['taxi', 'car']}})
            self.assertEqual(matching_instances(objects, [substitute], size), objects[:1])

    def test_zero_count_requires_processed_label_and_excludes_positive_summary(self):
        store = object.__new__(ObjectStore)
        store.es = SimpleNamespace(client=object(), index_name='objects_v3c')
        with patch.object(store, 'available', return_value=True), patch('src.retrieval.objects.scan', return_value=[]) as scan:
            self.assertEqual(store.eligible([{'label':'car','color':'red','minimum':0,'maximum':0}]), set())
        filters = scan.call_args.kwargs['query']['query']['bool']['filter']
        self.assertEqual(filters[0], {'term': {'processed_labels':'car'}})
        nested = filters[1]['bool']['must_not'][0]['nested']['query']['bool']['filter']
        self.assertIn({'range': {'counts.colors.red': {'gt':0}}}, nested)

    def test_mask_path_cannot_escape_mask_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = object.__new__(ObjectStore)
            store.root = Path(tmp)
            with patch.object(store, 'annotation', return_value={'objects':[{'id':0,'mask':'../private.png'}]}):
                with self.assertRaises(ValueError): store.mask_path('00001', 1, 0)

if __name__ == '__main__': unittest.main()
