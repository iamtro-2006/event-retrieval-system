"""Transport validation for explicit, typed retrieval plans."""

import math
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ObjectLocation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    x1: float = Field(ge=0, le=1, description="Left edge as a fraction of frame width")
    y1: float = Field(ge=0, le=1, description="Top edge as a fraction of frame height")
    x2: float = Field(ge=0, le=1, description="Right edge as a fraction of frame width")
    y2: float = Field(ge=0, le=1, description="Bottom edge as a fraction of frame height")

    @model_validator(mode="after")
    def positive_area(self):
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("Object rectangle requires x1 < x2 and y1 < y2")
        return self


ObjectLabel = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[a-z][a-z0-9 _-]*$")]


class ObjectCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: ObjectLabel
    alternative_labels: list[ObjectLabel] = Field(default_factory=list, max_length=2,
        description="OR with label. Automatically include plausible indexed names for the same target. Each label must independently meet the color and count in the same region.")
    location: ObjectLocation | None = Field(default=None,
        description="Count box centers in this normalized region only. Canvas turns bind locations automatically in pin order.")
    color: (
        Literal[
            "black",
            "white",
            "red",
            "green",
            "yellow",
            "blue",
            "brown",
            "orange",
            "pink",
            "purple",
            "gray",
            "unknown",
        ]
        | None
    ) = None
    minimum: int = Field(default=1, ge=0, strict=True, description='Minimum detected instances of this label/color per frame. Missing extraction does not satisfy zero.')
    maximum: int | None = Field(default=None, ge=0, strict=True, description='Optional inclusive maximum, at least minimum. Exact count N uses minimum=N, maximum=N.')

    @field_validator('color', mode='before')
    @classmethod
    def gray_alias(cls, value):
        return 'gray' if value == 'grey' else value

    @model_validator(mode="after")
    def bounds(self):
        if len({self.label, *self.alternative_labels}) != 1 + len(self.alternative_labels):
            raise ValueError("Object labels must be distinct within a condition")
        if self.alternative_labels and self.minimum == 0:
            raise ValueError("For exclusions or upper bounds alone use a separate condition per label")
        if self.maximum is not None and self.maximum < self.minimum:
            raise ValueError("maximum must be at least minimum")
        return self


class SpatialColorCell(BaseModel):
    model_config = ConfigDict(extra='forbid')
    row: int = Field(ge=0, le=4, strict=True, description='Zero-based row in the 5x5 image grid.')
    col: int = Field(ge=0, le=4, strict=True, description='Zero-based column in the 5x5 image grid.')
    color: Literal['black', 'blue', 'brown', 'grey', 'green', 'orange', 'pink', 'purple', 'red', 'white', 'yellow']

    @field_validator('color', mode='before')
    @classmethod
    def gray_alias(cls, value):
        return 'grey' if value == 'gray' else value


class RetrievalStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")
    action: Literal[
        "load",
        "retrieve",
        "map",
        "attach_context",
        "filter",
        "score",
        "fuse",
        "combine",
        "rank",
        "select",
        "rerank",
    ]
    inputs: list[str] = Field(default_factory=list, max_length=8, description='Earlier step IDs within this plan. Saved session pools use load.pool_id instead.')
    pool_id: str | None = Field(default=None, description='load only: completed same-session pool to read; plan scope still restricts its frames. Not a step ID.')
    source: (
        Literal["visual", "shot", "asr", "caption", "ocr", "object", "context"] | None
    ) = None
    queries: list[str] = Field(default_factory=list, max_length=8,
        description='Text for this step. OCR retrieve/filter requires exactly one text. Visual/context can use several descriptions. Object predicates use object_conditions, not text queries.')
    query_weights: list[float] | None = None
    source_queries: dict[str, list[str]] | None = None
    source_weights: dict[str, float] | None = None
    source_query_weights: dict[str, list[float]] | None = None
    sources: list[Literal["shot", "asr", "caption"]] = Field(
        default_factory=list, max_length=3
    )
    object_conditions: list[ObjectCondition] = Field(default_factory=list, max_length=12,
        description='Structured class/color/count predicates for object retrieve/filter steps. Same predicate structure as plan.object_conditions; missing extraction is unknown.')
    ocr_match: Literal["terms", "phrase"] = "phrase"
    limit: int | None = Field(default=None, ge=1, le=2000,
        description='retrieve: candidate recall cap; select: retained input count. filter/score/rank/rerank do not accept a limit and inspect every input candidate.')
    temperature: float = Field(default=0.1, gt=0, le=10, allow_inf_nan=False)
    weights: dict[str, float] | None = None
    score_field: str = Field(default="visual_score", pattern=r"^[a-z][a-z0-9_]{0,39}$")
    threshold: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    method: Literal["union", "intersection", "difference"] = "union"

    @model_validator(mode='before')
    @classmethod
    def normalize_object_conditions(cls, value):
        if not isinstance(value, dict) or 'conditions' not in value:
            return value
        value = dict(value)
        old = value.pop('conditions')
        if 'object_conditions' in value and value['object_conditions'] != old:
            raise ValueError('Conflicting object_conditions and legacy conditions')
        value.setdefault('object_conditions', old)
        return value

    @model_validator(mode="after")
    def validate_step(self):
        fields = {
            "load": {"pool_id"},
            "retrieve": {
                "source",
                "queries",
                "query_weights",
                "object_conditions",
                "ocr_match",
                "limit",
            },
            "map": set(),
            "attach_context": {"sources"},
            "filter": {"source", "queries", "object_conditions", "ocr_match"},
            "score": {
                "source",
                "queries",
                "query_weights",
                "score_field",
                "source_queries",
                "source_weights",
                "source_query_weights",
                "temperature",
            },
            "fuse": {"weights", "score_field"},
            "combine": {"method", "weights"},
            "rank": {"score_field"},
            "select": {"limit", "threshold", "score_field"},
            "rerank": {"queries"},
        }[self.action]
        # Reject semantic knobs that would otherwise silently do nothing.
        for name in self.model_fields_set - fields - {"id", "action", "inputs"}:
            if getattr(self, name) != type(self).model_fields[name].get_default(
                call_default_factory=True
            ):
                raise ValueError(f"{name} is not used by {self.action}")
        if len(self.inputs) != len(set(self.inputs)):
            raise ValueError("Duplicate step inputs")
        if self.action in ("load", "retrieve"):
            if self.inputs:
                raise ValueError("load/retrieve use plan scope, not input steps")
        elif len(self.inputs) < (2 if self.action == "combine" else 1):
            raise ValueError("Step requires prior inputs")
        elif self.action != "combine" and len(self.inputs) != 1:
            raise ValueError("Step requires exactly one input")
        if self.action == "load" and not self.pool_id:
            raise ValueError("load requires a completed session pool_id")
        if (
            self.action in ("retrieve", "filter")
            and self.source == "object"
            and (self.queries or self.query_weights is not None)
        ):
            raise ValueError("Object object_conditions do not use text queries/weights")
        if self.source == "ocr" and self.query_weights is not None:
            raise ValueError("OCR does not use embedding query weights")
        if self.action == "retrieve" and (
            not self.source or self.source == "context" or not self.limit
        ):
            raise ValueError("retrieve requires source and explicit limit")
        if self.action == "filter" and self.source not in ("ocr", "object"):
            raise ValueError("filter supports OCR/object; similarity uses score/select")
        if self.action in ("retrieve", "filter"):
            if self.source == "object" and not self.object_conditions:
                raise ValueError("Object operation requires object_conditions")
            if self.source != "object" and self.object_conditions:
                raise ValueError("object_conditions require object source")
            if self.source not in ("visual", "object") and not self.queries:
                raise ValueError("Text source requires queries")
            if self.source == "ocr" and len(self.queries) != 1:
                raise ValueError(
                    "OCR requires one query; chain filters for multiple predicates"
                )
        if self.action == "attach_context" and (
            not self.sources or len(set(self.sources)) != len(self.sources)
        ):
            raise ValueError("attach_context requires distinct selected sources")
        if self.action == "score":
            if self.source == "context" and "score_field" not in self.model_fields_set:
                self.score_field = "context_score"
            if self.source not in ("visual", "context"):
                raise ValueError("score source must be visual or context")
            if self.source == "context" and not self.source_queries:
                raise ValueError("Context scoring requires explicit source_queries")
            if self.source == "visual" and any(
                x is not None
                for x in (
                    self.source_queries,
                    self.source_weights,
                    self.source_query_weights,
                )
            ):
                raise ValueError("Visual scoring does not use context query fields")
            if self.source == 'visual' and self.temperature != 0.1:
                raise ValueError('temperature applies only to context scoring')
            if self.source == "context" and (
                self.queries or self.query_weights is not None
            ):
                raise ValueError("Context queries belong in source_queries")
        if self.source_queries:
            if set(self.source_queries) - {"shot", "asr", "caption"}:
                raise ValueError("Context sources must be shot/asr/caption")
            if any(
                not qs or len(qs) > 8 or any(not q.strip() or len(q) > 4000 for q in qs)
                for qs in self.source_queries.values()
            ):
                raise ValueError("Each context source requires 1..8 nonempty queries")
        if self.source_weights is not None and set(self.source_weights) != set(
            self.source_queries or {}
        ):
            raise ValueError("source_weights must match source_queries")
        if self.source_query_weights is not None:
            if set(self.source_query_weights) - set(self.source_queries or {}):
                raise ValueError("Unknown source_query_weights source")
            if any(
                len(v) != len(self.source_queries[k])
                for k, v in self.source_query_weights.items()
            ):
                raise ValueError("Source query weight count mismatch")
        groups = [self.weights, self.source_weights]
        lists = [self.query_weights, *(self.source_query_weights or {}).values()]
        for values in [
            *(g.values() for g in groups if g is not None),
            *(v for v in lists if v is not None),
        ]:
            values = list(values)
            if (
                not values
                or any(not math.isfinite(v) or v < 0 for v in values)
                or sum(values) <= 0
            ):
                raise ValueError(
                    "Weights must be finite, nonnegative, with positive sum"
                )
        if self.query_weights is not None and len(self.query_weights) != len(
            self.queries
        ):
            raise ValueError("query_weights must match queries")
        if any(not q.strip() or len(q) > 4000 for q in self.queries):
            raise ValueError("Queries must be nonempty and at most 4000 characters")
        if self.action == "combine" and self.weights is not None:
            if self.method != "union" or set(self.weights) != set(self.inputs):
                raise ValueError(
                    "Weighted combine requires union and one weight per input"
                )
        if (
            self.action == "fuse"
            and self.weights
            and set(self.weights)
            & {
                "score",
                "retrieval_score",
                "ocr_score",
                "ocr_lexical_score",
                "object_score",
                "rerank_score",
            }
        ):
            raise ValueError(
                "Fuse named embedding relevance fields, not lexical/detector/reranker scores"
            )
        if self.action == "fuse" and not self.weights:
            raise ValueError("fuse requires score-field weights")
        if self.action == 'fuse' and 'score_field' not in self.model_fields_set:
            self.score_field = 'final_score'
        if self.action == "select" and self.limit is None and self.threshold is None:
            raise ValueError("select requires limit and/or threshold")
        if self.action == "rerank" and not self.queries:
            raise ValueError("rerank requires explicit query")
        return self


def validate_steps(steps, direction):
    """Validate dependencies, level transitions and score provenance before execution."""
    states = {}
    for step in steps:
        if step.id in states or any(key not in states for key in step.inputs):
            raise ValueError(
                "Step IDs must be unique; inputs must reference earlier steps"
            )
        inputs = [states[key] for key in step.inputs]
        kind = inputs[0][0] if inputs else "frame"
        columns = set(inputs[0][1]) if inputs else set()
        loaded_scores = inputs[0][2] if inputs else False
        if step.action == "load":
            loaded_scores = True
        if step.action == "retrieve":
            loaded_scores = False
            kind = "segment" if step.source in ("shot", "asr", "caption") else "frame"
            if direction == "bottom_up" and kind == "segment":
                raise ValueError("bottom_up retrieves frames, then attaches context")
            if direction == "top_down" and kind == "frame":
                raise ValueError("top_down retrieves context, then maps to frames")
            columns = (
                {"context_retrieval_score"}
                if kind == "segment"
                else {"visual_score"}
                if step.source == "visual"
                else set()
            )
        elif step.action == "map":
            if direction != "top_down" or kind != "segment":
                raise ValueError("map requires top_down segment input")
            kind, columns, loaded_scores = "frame", set(), False
        elif step.action == "attach_context" or (
            step.action == "score" and step.source == "context"
        ):
            if direction != "bottom_up" or kind != "frame":
                raise ValueError(
                    "Upward context operations require bottom_up frame input"
                )
        elif step.action == "combine":
            if any(k != kind for k, _, _ in inputs):
                raise ValueError("combine requires pools at the same level")
            columns = set()  # Branch scores are evidence, not a merged ranking score.
            loaded_scores = False
            if step.weights is not None:
                if kind != "segment":
                    raise ValueError(
                        "Weighted candidate selection applies to context segment pools"
                    )
                columns.add("context_selection_score")
        elif step.action not in ("load", "rank", "select") and kind != "frame":
            raise ValueError("Operation requires frame input; map segments first")
        if step.action in ("rank", "select") and (
            step.action == "rank" or step.threshold is not None
        ):
            if step.score_field not in columns and not loaded_scores:
                raise ValueError("Score field must be produced before rank/threshold")
        if step.action == "attach_context":
            columns.update(f"context:{source}" for source in step.sources)
        if step.action == "score":
            if step.source == "context" and any(
                f"context:{source}" not in columns for source in step.source_queries
            ):
                raise ValueError("Attach selected context sources before scoring them")
            columns.add(step.score_field)
            if step.source == "context":
                columns.update(
                    {"context_score", *(f"{s}_score" for s in step.source_queries)}
                )
        if step.action == "fuse":
            if set(step.weights) - columns and not loaded_scores:
                raise ValueError("fuse references an unproduced score field")
            columns.add(step.score_field)
        if step.action == "rerank":
            columns.add("rerank_score")
        states[step.id] = kind, columns, loaded_scores
    if not steps or states[steps[-1].id][0] != "frame":
        raise ValueError("Pipeline must finish with a frame pool")
