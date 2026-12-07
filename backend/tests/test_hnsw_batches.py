"""HNSW append semantics and real artifact alignment across batch boundaries."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import faiss
import numpy as np
import pandas as pd
import yaml

from src.retrieval.indexer.faiss.index_builder import build_faiss_artifacts


class HnswBatchTests(unittest.TestCase):
    def test_multiple_adds_preserve_rows_and_recall_against_exact_search(self):
        backend_source = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((backend_source/'configs/indexing.yaml').read_text())['index']
        self.assertEqual(cfg['type'], 'hnsw')
        self.assertEqual(cfg['metric'], 'cosine')
        dimension = cfg['expected_dimension']
        rng = np.random.default_rng(456)
        counts = [1200, 900, 17]  # full batch, partial batch, video boundaries
        total = sum(counts)
        source = rng.normal(size=(total, dimension)).astype(np.float32)
        source *= np.linspace(.25, 3., total, dtype=np.float32)[:,None]
        expected = source.copy()
        faiss.normalize_L2(expected)
        queries = rng.normal(size=(64, dimension)).astype(np.float32)
        faiss.normalize_L2(queries)
        exact = faiss.IndexFlatIP(dimension)
        exact.add(expected)
        _, ground_truth = exact.search(queries, 10)
        sample_ids = np.array([0, 1, 1023, 1024, 1199, 1200, 2099, 2100, total-1])

        previous_threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                repo = Path(directory)
                backend = repo/'backend'; backend.mkdir()
                embeddings = repo/'data/embeddings/model/keyframe'
                maps = repo/'data/map_keyframes/V3C'; maps.mkdir(parents=True)
                expected_paths = []
                offset = 0
                for number, count in enumerate(counts, 1):
                    video = f'{number:05d}'
                    folder = embeddings/'V3C'/video; folder.mkdir(parents=True)
                    pd.DataFrame(dict(keyframe_id=range(count), timestamp_sec=np.arange(count)/2)).to_csv(
                        maps/f'{video}.csv',index=False)
                    for i in range(count):
                        path = folder/f'{i:06d}.npy'
                        np.save(path,source[offset+i])
                        expected_paths.append(f'../data/embeddings/model/keyframe/V3C/{video}/{i:06d}.npy')
                    offset += count

                calls = []
                original_add = faiss.IndexHNSWFlat.add
                def audited_add(index, batch):
                    self.assertEqual(batch.dtype,np.float32)
                    self.assertTrue(batch.flags.c_contiguous)
                    np.testing.assert_allclose(np.linalg.norm(batch,axis=1),1.,atol=1e-6)
                    before = index.ntotal
                    original_add(index,batch)
                    calls.append((id(index),before,len(batch),index.ntotal))
                with patch.object(faiss.IndexHNSWFlat,'add',audited_add):
                    result = build_faiss_artifacts(embeddings,repo/'data/keyframes',maps.parent,
                        repo/'data/database/V3C_vllm',cfg,source_groups=['V3C'],
                        video_ids=['00003','00001','00002'],batch_size=1024,backend_root=backend)
                self.assertEqual(len({call[0] for call in calls}),1)
                self.assertEqual([(a,n,b) for _,a,n,b in calls],
                                 [(0,1024,1024),(1024,176,1200),(1200,900,2100),(2100,17,2117)])

                index = faiss.read_index(str(result['index_path']))
                self.assertIsInstance(index,faiss.IndexHNSWFlat)
                self.assertEqual(index.ntotal,total)
                self.assertEqual(index.metric_type,faiss.METRIC_INNER_PRODUCT)
                self.assertEqual(index.hnsw.efConstruction,cfg['ef_construction'])
                self.assertEqual(index.hnsw.efSearch,cfg['ef_search'])
                self.assertEqual(index.hnsw.nb_neighbors(1),cfg['hnsw_m'])
                metadata = pd.read_csv(result['metadata_path'],dtype={'video_id':str,'keyframe_id':str})
                self.assertEqual(metadata.embedding_path.tolist(),expected_paths)
                self.assertEqual(len(metadata),total)
                cache = np.load(result['vector_cache_path'],mmap_mode='r')
                try:
                    self.assertEqual(cache.shape,(total,dimension))
                    np.testing.assert_allclose(cache,expected,atol=1e-6)
                    # Every storage ID, not only a few self-query results.
                    np.testing.assert_array_equal(index.reconstruct_n(0,total),cache)
                finally:
                    cache._mmap.close()
                distances, ids = index.search(expected[sample_ids],1)
                np.testing.assert_array_equal(ids[:,0],sample_ids)
                np.testing.assert_allclose(distances[:,0],1.,atol=1e-5)
                _, found = index.search(queries,10)
                recall = np.mean([len(set(a)&set(b))/10 for a,b in zip(found,ground_truth)])
                self.assertGreaterEqual(recall,.95)
                print(f'FAISS {faiss.__version__}: production streaming N={total} d={dimension}, '
                      f'add sizes={[v[2] for v in calls]}, recall@10={recall:.4f}')

            # Compare different add partitions with exact search, not identical graphs.
            for batch_size in (127,total):
                index = faiss.IndexHNSWFlat(dimension,cfg['hnsw_m'],faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = cfg['ef_construction']
                index.hnsw.efSearch = cfg['ef_search']
                for start in range(0,total,batch_size):
                    batch = expected[start:start+batch_size]
                    before = index.ntotal
                    index.add(batch)
                    self.assertEqual(index.ntotal,before+len(batch))
                    # Old nodes remain searchable after appending newer batches.
                    probe_ids = np.array([0,before,index.ntotal-1])
                    _, ids = index.search(expected[probe_ids],1)
                    np.testing.assert_array_equal(ids[:,0],probe_ids)
                np.testing.assert_array_equal(index.reconstruct_n(0,total),expected)
                _, found = index.search(queries,10)
                recall = np.mean([len(set(a)&set(b))/10 for a,b in zip(found,ground_truth)])
                self.assertGreaterEqual(recall,.95)
                print(f'FAISS {faiss.__version__}: add batch={batch_size}, recall@10={recall:.4f}')
        finally:
            faiss.omp_set_num_threads(previous_threads)


if __name__ == '__main__': unittest.main()
