"""CPU contract fixtures for step plans, context pooling and exact pool filters."""

import unittest
from types import SimpleNamespace

import numpy as np
from pydantic import ValidationError

from src.api.routers.plans import SearchPlan, ExecuteRequest
from src.retrieval.context_scoring import pool_context, normalized_weights
from src.retrieval.hierarchical import HierarchicalSearch
from src.retrieval.plan_search import search_plan
from src.retrieval.search_scope import ResolvedScope


class StepPipelineTests(unittest.TestCase):
    def test_one_step_ocr_requires_no_visual_context_or_rerank(self):
        from src.retrieval.execution_progress import observer
        import pandas as pd
        calls, events = [], []
        def retrieve(query, limit, **kwargs):
            calls.append((query, limit))
            return [dict(video_id='v', keyframe_id=1, ocr_score=2.)]
        system = SimpleNamespace(orchestrator=SimpleNamespace(
            mapped_search=SimpleNamespace(),
            ocr_search_pipeline=SimpleNamespace(search=retrieve,
                repository=SimpleNamespace(es=SimpleNamespace())),
            _enrich_ocr_hits=lambda hits, limit: pd.DataFrame(hits)))
        plan = SearchPlan(mode='pipeline', direction='bottom_up', top_k=20,
            steps=[dict(id='text',action='retrieve',source='ocr',queries=['COFFEE'],limit=20)])
        token = observer.set(events.append)
        try:
            result = search_plan(plan, system, None, ResolvedScope(None, None))
        finally:
            observer.reset(token)
        self.assertEqual(calls, [('COFFEE',20)])
        self.assertEqual(result.keyframe_id.tolist(), [1])
        self.assertEqual([e['status'] for e in events], ['running','completed'])
        self.assertIsNone(observer.get())
        self.assertEqual(events[-1]['output_count'],1)
        for mode in ['semantic','ocr','asr']:
            self.assertEqual(SearchPlan(mode=mode,query='q').steps, [])

    def test_pooling_is_bounded_and_favors_best_segment(self):
        score, attention = pool_context([0.2, 0.5, 0.8], 0.1)
        self.assertGreater(attention[-1], 0.95)
        self.assertGreater(score, 0.78)
        self.assertLess(score, 0.8)
        self.assertAlmostEqual(sum(attention), 1)
        self.assertEqual(pool_context([]), (0.1, []))
        self.assertAlmostEqual(pool_context([0.6, 0.6])[0], 0.6)
        self.assertAlmostEqual(pool_context([0.2, 0.8], 1e-6)[0], 0.8)

    def engine(self):
        engine = HierarchicalSearch.__new__(HierarchicalSearch)
        engine.encode = lambda source, queries: np.asarray([[1.0, 0.0]] * len(queries))
        engine.sources = {}
        for source, vectors, reverse in [
            ("shot", [[0.7, 0.0]], {("v", 1): ["s0", "s0"]}),
            (
                "asr",
                [[0.2, 0.0], [0.5, 0.0], [0.8, 0.0]],
                {("v", 2): ["s0", "s1", "s2"]},
            ),
        ]:
            engine.sources[source] = SimpleNamespace(
                vectors=np.asarray(vectors),
                by_id={f"s{i}": i for i in range(len(vectors))},
                maps=SimpleNamespace(reverse=reverse, relations={}),
            )
        return engine

    def test_selected_missing_asr_keeps_weight_and_shot_only_omits_asr(self):
        rows = [dict(video_id="v", keyframe_id=1)]
        engine = self.engine()
        scored, context = engine.score_context(
            rows, {"shot": ["q"], "asr": ["q"]}, {"shot": 2, "asr": 1}
        )
        self.assertAlmostEqual(context[0], 0.5)
        self.assertEqual(scored[0]["context_scores"]["asr"], 0.1)
        self.assertEqual(len(scored[0]["context_links"]["shot"]), 1)
        shot, values = engine.score_context(rows, {"shot": ["q"]})
        self.assertAlmostEqual(values[0], 0.7)
        self.assertNotIn("asr", shot[0]["context_scores"])
        both, values = engine.score_context(
            [dict(video_id="v", keyframe_id=99)], {"shot": ["q"], "asr": ["q"]}
        )
        self.assertAlmostEqual(values[0], 0.1)
        self.assertEqual(both[0]["context_links"], {"shot": [], "asr": []})

    def test_direction_and_context_attachment_are_validated_before_execution(self):
        for direction, steps in [
            (
                "bottom_up",
                [
                    dict(
                        id="a",
                        action="retrieve",
                        source="shot",
                        queries=["q"],
                        limit=10,
                    )
                ],
            ),
            (
                "top_down",
                [
                    dict(
                        id="a",
                        action="retrieve",
                        source="visual",
                        queries=["q"],
                        limit=10,
                    )
                ],
            ),
            (
                "bottom_up",
                [
                    dict(id="a", action="load", pool_id="p"),
                    dict(id="b", action="map", inputs=["a"]),
                ],
            ),
            (
                "bottom_up",
                [
                    dict(id="a", action="load", pool_id="p"),
                    dict(
                        id="b",
                        action="score",
                        inputs=["a"],
                        source="context",
                        source_queries={"shot": ["q"]},
                    ),
                ],
            ),
        ]:
            with (
                self.subTest(direction=direction, steps=steps),
                self.assertRaises(ValidationError),
            ):
                SearchPlan(mode="pipeline", direction=direction, steps=steps)

    def test_filter_checks_whole_pool_preserves_parent_and_outer_scope(self):
        records = [dict(video_id="v", keyframe_id=i, score=0.5) for i in range(1, 5)]
        session = {
            "dataset": "v3c",
            "plans": [dict(id="p", status="completed", records=records)],
        }
        calls = []
        repository = SimpleNamespace(
            match_frame_keys=lambda q, keys, match: calls.append(keys) or {("v", 3)},
            existing_frame_keys=lambda keys: {("v", 1), ("v", 3)},
        )
        system = SimpleNamespace(
            orchestrator=SimpleNamespace(
                mapped_search=SimpleNamespace(),
                ocr_search_pipeline=SimpleNamespace(
                    repository=SimpleNamespace(es=repository)
                ),
            )
        )
        plan = SearchPlan(
            mode="pipeline",
            direction="bottom_up",
            top_k=10,
            steps=[
                dict(id="a", action="load", pool_id="p"),
                dict(
                    id="b",
                    action="filter",
                    source="ocr",
                    inputs=["a"],
                    queries=["COFFEE"],
                ),
            ],
        )
        result = search_plan(
            plan,
            system,
            None,
            ResolvedScope(frozenset({"v"}), frozenset({("v", 1), ("v", 2), ("v", 3)})),
            session,
        )
        self.assertEqual(calls, [[("v", 1), ("v", 2), ("v", 3)]])
        self.assertEqual(result.keyframe_id.tolist(), [3])
        self.assertEqual(len(records), 4)
        self.assertEqual(result.attrs["step_trace"][-1]["unknown"], 1)

    def test_valid_plan_survives_serialization_and_context_defaults(self):
        plan = SearchPlan(
            mode="pipeline",
            direction="bottom_up",
            steps=[
                dict(
                    id="a",
                    action="retrieve",
                    source="visual",
                    queries=["car"],
                    limit=20,
                ),
                dict(id="b", action="attach_context", sources=["shot"], inputs=["a"]),
                dict(
                    id="c",
                    action="score",
                    source="context",
                    source_queries={"shot": ["repair"]},
                    inputs=["b"],
                ),
                dict(
                    id="d",
                    action="fuse",
                    weights={"visual_score": 0.7, "context_score": 0.3},
                    score_field="final_score",
                    inputs=["c"],
                ),
                dict(id="e", action="rank", score_field="final_score", inputs=["d"]),
                dict(id="f", action="select", limit=10, inputs=["e"]),
            ],
        )
        restored = SearchPlan.model_validate(plan.model_dump())
        self.assertEqual(restored.steps[2].score_field, "context_score")
        self.assertEqual(plan.model_dump(), restored.model_dump())
        request = ExecuteRequest.model_validate(dict(plan.model_dump(), dataset="v3c"))
        self.assertEqual(request.dataset, "v3c")
        self.assertEqual(normalized_weights([2, 1], 2).tolist(), [2 / 3, 1 / 3])


if __name__ == "__main__":
    unittest.main()
