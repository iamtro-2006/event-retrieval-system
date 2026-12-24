"""Request-local pool operations. No API serialization or online artifact building."""

import logging
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from src.retrieval.context_scoring import SCORING_PROFILE, normalized_weights
from src.retrieval.execution_progress import emit_step
from src.retrieval.retriever.common.candidate_filter import frame_allowed
from src.retrieval.search_scope import completed_pool

log = logging.getLogger(__name__)


@dataclass
class Pool:
    level: str
    rows: list[dict]


def identity(row, level="frame"):
    if level == "segment":
        return row["source"], row["segment_id"]
    return str(row["video_id"]), int(row["keyframe_id"])


def metadata(engine, keys):
    rows = []
    for key in keys:
        if frame_allowed(*key):
            row = engine.frame(key)
            if row is not None:
                rows.append(dict(row))
    return rows


def ocr_repository(system):
    pipeline = system.orchestrator.ocr_search_pipeline
    if pipeline is None:
        raise RuntimeError("OCR is unavailable")
    return pipeline.repository.es


def filter_rows(rows, step, system):
    keys = [identity(row) for row in rows]
    if not keys:
        return [], {"unknown": 0}
    if step.source == "ocr":
        repository = ocr_repository(system)
        allowed = repository.match_frame_keys(step.queries[0], keys, step.ocr_match)
        known = repository.existing_frame_keys(keys)
    else:
        allowed = system.objects.eligible(step.object_conditions, keys)
        known = system.objects.eligible(
            [dict(label=c.label, alternative_labels=getattr(c, 'alternative_labels', []), minimum=0)
             for c in step.object_conditions], keys
        )
    selected = []
    for row in rows:
        if identity(row) in allowed:
            item = deepcopy(row)
            if step.source == "object":
                item["matched_object_conditions"] = (
                    item.get("matched_object_conditions") or []
                ) + [c.model_dump() for c in step.object_conditions]
            selected.append(item)
    return selected, {
        "unknown": len(set(keys) - known),
        "not_matched": len(set(keys) & known - allowed),
    }


def score_values(rows, name):
    if any(name not in row for row in rows):
        raise ValueError(
            f"Score column {name} is missing; score every branch before fusion/ranking"
        )
    values = np.asarray([row[name] for row in rows], dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"{name} is not on the fixed [0, 1] scale")
    return values


def run_steps(plan, system, scope, session=None, image_paths=None):
    engine = system.orchestrator.mapped_search
    pools, trace = {}, []
    for step in plan.steps:
        inputs = [pools[key] for key in step.inputs]
        pool = (
            Pool(inputs[0].level, deepcopy(inputs[0].rows))
            if inputs
            else Pool("frame", [])
        )
        before = sum(len(p.rows) for p in inputs)
        report = {
            "id": step.id,
            "action": step.action,
            "source": step.source,
            "input_count": before,
            "limit": step.limit,
        }
        emit_step(id=step.id, action=step.action, source=step.source, status='running', input_count=before)
        if step.action == "load":
            source = completed_pool(session, step.pool_id)
            rows = []
            for record in source.get("records", []):
                for row in (
                    record["matched_sequence"]
                    if "matched_sequence" in record
                    else [record]
                ) or []:
                    if frame_allowed(*identity(row)):
                        item = deepcopy(row)
                        if item.get("scoring_profile") != SCORING_PROFILE:
                            for field in (
                                "visual_score",
                                "context_score",
                                "context_scores",
                                "shot_score",
                                "asr_score",
                                "caption_score",
                            ):
                                item.pop(field, None)
                        rows.append(item)
            pool.rows = list({identity(r): r for r in rows}.values())
            report["input_count"] = len(rows)
        elif step.action == "retrieve":
            if step.source in ("shot", "asr", "caption"):
                pool = Pool(
                    "segment",
                    [
                        dict(record, source=step.source, context_retrieval_score=score)
                        for record, score in engine.hits(
                            step.source, step.queries, step.limit, step.query_weights
                        )
                    ],
                )
            elif step.source == "visual":
                if not step.queries and not image_paths:
                    raise ValueError(
                        "Visual retrieval requires queries or attached images"
                    )
                semantic = system.orchestrator.semantic_search
                candidates = []
                if image_paths:
                    if step.query_weights is not None:
                        raise ValueError(
                            "Joint image/text input does not accept query weights"
                        )
                    index = semantic._resolve(plan.model_key)
                    candidates = semantic.multi_query_search(
                        ["Composed reference"],
                        step.limit,
                        step.limit,
                        query_embeddings=index.encode_composed(
                            " ".join(step.queries), image_paths
                        ),
                        model_key=plan.model_key,
                    ).to_dict("records")
                else:
                    for query in step.queries:
                        candidates += semantic.multi_query_search(
                            [query], step.limit, step.limit, model_key=plan.model_key
                        ).to_dict("records")
                rows = list({identity(r): r for r in candidates}.values())
                rows, scores = engine.visual_scores(
                    rows,
                    step.queries,
                    step.query_weights,
                    model_key=plan.model_key,
                    image_paths=image_paths,
                )
                ranked = sorted(zip(rows, scores), key=lambda pair: -pair[1])[
                    : step.limit
                ]
                pool.rows = [
                    dict(
                        row,
                        visual_score=float(score),
                        retrieval_score=float(score),
                        score=float(score),
                    )
                    for row, score in ranked
                ]
            elif step.source == "object":
                keys = sorted(
                    k
                    for k in system.objects.eligible(step.object_conditions)
                    if frame_allowed(*k)
                )
                pool.rows = [
                    dict(row, score=1.0, retrieval_score=1.0)
                    for row in metadata(engine, keys[: step.limit])
                ]
                for row in pool.rows:
                    row["matched_object_conditions"] = [
                        c.model_dump() for c in step.object_conditions
                    ]
                report["eligible_count"] = len(keys)
            elif step.source == "ocr":
                # ES applies frame constraints before lexical ranking/top-k.
                pipeline = system.orchestrator.ocr_search_pipeline
                ocr_repository(system)
                hits = pipeline.search(
                    step.queries[0], step.limit, match=step.ocr_match
                )
                pool.rows = system.orchestrator._enrich_ocr_hits(
                    hits, step.limit
                ).to_dict("records")
                for row in pool.rows:
                    row["ocr_lexical_score"] = row.get("ocr_score")
            report["candidate_limit"] = step.limit
        elif step.action == "map":
            found = {}
            for segment in pool.rows:
                store = engine.sources[segment["source"]]
                sid = segment["segment_id"]
                for key in store.maps.forward[sid]:
                    if not frame_allowed(*key):
                        continue
                    if key not in found:
                        mapped = engine.frame(key, plan.model_key)
                        if mapped is None:
                            continue
                        found[key] = dict(mapped, context_links={})
                    links = found[key]["context_links"].setdefault(
                        segment["source"], []
                    )
                    if not any(link["segment_id"] == sid for link in links):
                        links.append(
                            dict(
                                segment_id=sid,
                                retrieval_score=segment["context_retrieval_score"],
                                **store.maps.relations.get(sid, {}).get(key, {}),
                            )
                        )
            pool = Pool("frame", list(found.values()))
        elif step.action == "attach_context":
            pool.rows = engine.attach_context(pool.rows, step.sources)
            report["missing_by_source"] = {
                source: sum(not row["context_links"][source] for row in pool.rows)
                for source in step.sources
            }
        elif step.action == "filter":
            pool.rows, counts = filter_rows(pool.rows, step, system)
            report.update(counts)
        elif step.action == "score":
            if step.source == "visual":
                rows, scores = engine.visual_scores(
                    pool.rows,
                    step.queries,
                    step.query_weights,
                    model_key=plan.model_key,
                    image_paths=image_paths,
                )
                if len(rows) != len(pool.rows):
                    raise RuntimeError(
                        "Candidate lacks visual vector; score cannot silently drop frames"
                    )
                pool.rows = rows
            else:
                pool.rows, scores = engine.score_context(
                    pool.rows,
                    step.source_queries,
                    step.source_weights,
                    step.source_query_weights,
                    step.temperature,
                )
                for row in pool.rows:
                    row.update(
                        {
                            f"{source}_score": value
                            for source, value in row["context_scores"].items()
                        }
                    )
                report["missing_by_source"] = {
                    source: sum(not row["context_links"][source] for row in pool.rows)
                    for source in step.source_queries
                }
            for row, score in zip(pool.rows, scores):
                row[step.score_field] = float(score)
        elif step.action == "fuse":
            weights = normalized_weights(list(step.weights.values()), len(step.weights))
            scores = sum(
                weight * score_values(pool.rows, name)
                for name, weight in zip(step.weights, weights)
            )
            for row, score in zip(pool.rows, scores):
                row[step.score_field] = float(score)
                row["score"] = row["retrieval_score"] = float(score)
        elif step.action == "combine":
            indexes = [{identity(r, p.level): r for r in p.rows} for p in inputs]
            ranks = [
                {key: rank for rank, key in enumerate(index, 1)} for index in indexes
            ]
            branch_weights = (
                dict(
                    zip(
                        step.inputs,
                        normalized_weights(
                            [step.weights[name] for name in step.inputs],
                            len(step.inputs),
                        ),
                    )
                )
                if step.weights is not None
                else None
            )
            keys = list(dict.fromkeys(k for index in indexes for k in index))
            if step.method == "intersection":
                keys = [k for k in keys if all(k in index for index in indexes)]
            elif step.method == "difference":
                keys = [
                    k
                    for k in indexes[0]
                    if not any(k in index for index in indexes[1:])
                ]
            combined = []
            for key in keys:
                matches = [
                    (name, index[key])
                    for name, index in zip(step.inputs, indexes)
                    if key in index
                ]
                row = deepcopy(matches[0][1])
                row["candidate_branches"] = [name for name, _ in matches]
                if branch_weights is not None:
                    row["context_selection_score"] = max(
                        branch_weights[name] / ranks[i][key]
                        for i, name in enumerate(step.inputs)
                        if key in indexes[i]
                    )
                # Each branch retains its own evidence; scores are not summed by frequency.
                row["branch_scores"] = {
                    name: {
                        k: v
                        for k, v in item.items()
                        if k.endswith("_score") and isinstance(v, (int, float))
                    }
                    for name, item in matches
                }
                if pool.level == "frame":
                    links = {}
                    for _, item in matches:
                        for source, evidence in (
                            item.get("context_links") or {}
                        ).items():
                            selected = links.setdefault(source, {})
                            for link in evidence:
                                selected.setdefault(link["segment_id"], deepcopy(link))
                    row["context_links"] = {
                        source: list(items.values()) for source, items in links.items()
                    }
                    row["matched_object_conditions"] = [
                        c
                        for _, item in matches
                        for c in (item.get("matched_object_conditions") or [])
                    ]
                for field in list(row):
                    if (field.endswith("_score") or field == "score") and not (
                        pool.level == "segment"
                        and field
                        in ("context_retrieval_score", "context_selection_score")
                    ):
                        row.pop(field, None)
                combined.append(row)
            pool.rows = combined
        elif step.action == "rank":
            values = score_values(pool.rows, step.score_field)
            pool.rows = [
                row
                for _, row in sorted(zip(values, pool.rows), key=lambda pair: -pair[0])
            ]
            for row in pool.rows:
                row["score"] = row["retrieval_score"] = float(row[step.score_field])
        elif step.action == "select":
            if step.threshold is not None:
                values = score_values(pool.rows, step.score_field)
                pool.rows = [
                    row
                    for row, value in zip(pool.rows, values)
                    if value >= step.threshold
                ]
            if step.limit is not None:
                pool.rows = pool.rows[: step.limit]
        elif step.action == "rerank" and pool.rows:
            expected_count = len(pool.rows)
            pool.rows = system.rerank_results(
                " ".join(step.queries), pd.DataFrame(pool.rows), image_paths
            ).to_dict("records")
            if len(pool.rows) != expected_count:
                raise RuntimeError("Rerank must preserve every input candidate")
        if step.action in ("score", "fuse") or (
            step.action == "retrieve" and step.source == "visual"
        ):
            for row in pool.rows:
                row["scoring_profile"] = SCORING_PROFILE
        report.update(output_count=len(pool.rows), level=pool.level)
        emit_step(**report, status='completed')
        trace.append(report)
        log.info(
            "Step %s action=%s level=%s input=%d output=%d",
            step.id,
            step.action,
            pool.level,
            report["input_count"],
            len(pool.rows),
        )
        pools[step.id] = pool
    output = pools[plan.steps[-1].id]
    if len(output.rows) > plan.top_k:
        raise ValueError("Final pool exceeds top_k; add an explicit select step")
    result = pd.DataFrame(output.rows)
    if len(result):
        result["rank"] = result["display_rank"] = range(1, len(result) + 1)
        result["search_mode"] = "pipeline"
    result.attrs["step_trace"] = trace
    return result
