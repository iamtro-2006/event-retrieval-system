"""retrieval/system.py — FACADE DUY NHẤT giữa `api/` và `retrieval/retriever/*`.

Xem REFACTOR_PLAN.md mục 1b / Prompt 6b.

`api/` chỉ được phép import từ module này (`from src.retrieval.system import
build_system, RetrievalSystem`) — không tự gọi rải rác các `factory.py` của
từng retriever con. Bên trong `system.py` chỉ điều phối (gọi các factory 1
lần lúc khởi động, rồi expose các hàm `search_*` phẳng); toàn bộ logic search
thật sự vẫn nằm ở `common/orchestrator.py` và các retriever con.

Reranking uses an optional HTTP pooling service on GPU 1.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
from src.utils.config import resolve_data_path

from src.retrieval.index.factory import build_faiss_index, build_index_manager_from_config
from src.retrieval.retriever.asr_search.factory import build_asr_search_pipeline
from src.retrieval.retriever.common.orchestrator import Orchestrator, QueryPlan
from src.retrieval.retriever.ocr_search.factory import build_ocr_search_pipeline
from src.retrieval.retriever.semantic_search.factory import build_semantic_search_pipeline
from src.retrieval.retriever.temporal_search.factory import build_temporal_search_pipeline
from src.translation.base_translator import BaseTranslator
from src.translation.factory import get_translator
from src.translation.google_translator import GoogleCloudTranslator
from src.query_enrichment.llm_query_engine import build_query_engine_or_none

BACKEND_DIR = Path(__file__).resolve().parents[2]
try:
    from dotenv import load_dotenv
    load_dotenv(BACKEND_DIR / ".env")
except ImportError:
    pass

_PATH_KEYS = {
    "index_path",
    "metadata_path",
    "vector_cache_path",
    "repo_path",
    "checkpoint_path",
    "spm_path",
    "config_path",
    "weights_path",
    "local_dir",
}


def _looks_like_url(value: str) -> bool:
    return value.startswith(("http://", "https://", "hf://"))


def _resolve_backend_path(value: str | Path) -> str:
    path_text = str(value).replace("\\", "/")
    if _looks_like_url(path_text):
        return path_text
    return str(resolve_data_path(path_text, BACKEND_DIR))


def _resolve_known_paths(obj: Any) -> Any:
    """Return a copy where config path fields are absolute backend paths."""
    if isinstance(obj, list):
        return [_resolve_known_paths(item) for item in obj]
    if not isinstance(obj, dict):
        return obj

    resolved: dict[str, Any] = {}
    for key, value in obj.items():
        if isinstance(value, (dict, list)):
            resolved[key] = _resolve_known_paths(value)
        elif key in _PATH_KEYS and value not in (None, ""):
            resolved[key] = _resolve_backend_path(value)
        else:
            resolved[key] = value
    return resolved


def _prepare_runtime_config(config: dict[str, Any]) -> dict[str, Any]:
    return _resolve_known_paths(deepcopy(config))


class RetrievalSystem:
    """Thin wrapper around `Orchestrator`, expose 1 hàm phẳng / endpoint.

    Router chỉ gọi đúng 1 trong các hàm `search_*` này — không tự chọn
    retriever, không biết gì về `Orchestrator`/`SemanticIndex`/factory.
    """

    def __init__(
        self,
        orchestrator: Orchestrator,
        translator: BaseTranslator | None = None,
        translate_cfg: dict[str, Any] | None = None,
    ) -> None:
        self._orchestrator = orchestrator
        self._translator = translator
        self._translate_cfg = translate_cfg or {}

    @property
    def orchestrator(self) -> Orchestrator:
        """Escape hatch cho các trường hợp cần truy cập trực tiếp (vd. test)."""
        return self._orchestrator

    def _translate_query(self, query: str, translate: bool | None, api_key: str | None = None) -> str:
        """Bước tiền xử lý dịch vi->en TRƯỚC khi vào Orchestrator (chỉ dùng
        cho semantic/temporal/auto — xem docstring class về lý do KHÔNG áp
        cho ocr/asr/advanced).

        `translate=None` (mặc định) -> dùng `translate.enabled_default`
        trong config. `translate=True/False` -> ép buộc, ghi đè config.

        Nếu `translate` hiệu lực là True nhưng subsystem dịch chưa được cấu
        hình/khởi tạo thất bại lúc `build_system()`:
        - `translate=True` (client CHỦ ĐỘNG yêu cầu) -> raise `RuntimeError`
          (router map thành 503, cùng pattern với OCR/ASR).
        - `translate=None` (chỉ đang dùng default) -> bỏ qua dịch, search
          bằng query gốc, KHÔNG raise (tránh biến toàn bộ search mặc định
          thành 503 hàng loạt chỉ vì subsystem dịch bị lỗi hạ tầng — search
          vẫn chạy được, chỉ là kém chính xác hơn với model chỉ hiểu tiếng
          Anh tốt).
        """
        cfg = self._translate_cfg
        effective = bool(cfg.get("enabled_default", False)) if translate is None else bool(translate)
        if not effective:
            return query
        if self._translator is None and not api_key:
            if translate is True:
                raise RuntimeError(
                    "Google Translation chưa được cấu hình hoặc khởi tạo thất bại."
                )
            return query
        translator = GoogleCloudTranslator(api_key) if api_key else self._translator
        source = str(cfg.get("source", "vi"))
        target = str(cfg.get("target", "en"))
        if isinstance(translator, GoogleCloudTranslator):
            return translator.translate_explicit_query(query, source=source, target=target)
        return translator.translate(query, source=source, target=target)

    def _assert_visual_model_isolation(
        self,
        result: tuple[pd.DataFrame, QueryPlan],
        model_key: str | None,
    ) -> tuple[pd.DataFrame, QueryPlan]:
        """Fail instead of returning rows stamped by a different model."""
        frame, plan = result
        if frame is None or frame.empty:
            return result
        resolved = self._orchestrator.semantic_search._resolve(model_key).model_key
        if "model_key" not in frame.columns:
            raise RuntimeError(
                f"Search isolation violation: results for '{resolved}' have no model_key provenance."
            )
        actual = {str(value) for value in frame["model_key"].dropna().unique()}
        if actual != {resolved}:
            raise RuntimeError(
                f"Search isolation violation: requested '{resolved}', got rows from {sorted(actual)}."
            )
        return frame, plan

    def search_semantic(
        self,
        query: str,
        top_k: int = 10,
        use_split: bool = True,
        candidate_multiplier: int = 5,
        model_key: str | None = None,
        translate: bool | None = None,
        translate_api_key: str | None = None,
    ) -> tuple[pd.DataFrame, QueryPlan]:
        query = self._translate_query(query, translate, translate_api_key)
        result, plan = self._assert_visual_model_isolation(
            self._orchestrator.run_search(
                query,
                mode="semantic",
                use_split=use_split,
                top_k=top_k,
                candidate_multiplier=candidate_multiplier,
                model_key=model_key,
            ),
            model_key,
        )
        return self.rerank_results(query, result), plan

    def search_temporal(
        self,
        query: str,
        top_k: int = 10,
        use_split: bool = True,
        candidate_multiplier: int = 5,
        duration_limit: float = -1,
        model_key: str | None = None,
        translate: bool | None = None,
        translate_api_key: str | None = None,
        reasoning: bool = False,
    ) -> tuple[pd.DataFrame, QueryPlan]:
        query = self._translate_query(query, translate, translate_api_key)
        return self._assert_visual_model_isolation(
            self._orchestrator.run_search(
                query,
                mode="temporal",
                use_split=use_split,
                top_k=top_k,
                candidate_multiplier=candidate_multiplier,
                duration_limit=duration_limit,
                model_key=model_key,
                reasoning=reasoning,
            ),
            model_key,
        )

    def search_ocr(self, query: str, top_k: int = 10) -> tuple[pd.DataFrame, QueryPlan]:
        # Cố ý KHÔNG dịch — OCR search trên text tiếng Việt thô trong khung
        # hình (xem orchestrator.run_search: "OCR search operates on the
        # raw query text").
        return self._orchestrator.run_search(query, mode="ocr", top_k=top_k)

    def search_asr(self, query: str, top_k: int = 10) -> tuple[pd.DataFrame, QueryPlan]:
        # Cố ý KHÔNG dịch — tương tự search_ocr (ASR transcript tiếng Việt thô).
        return self._orchestrator.run_search(query, mode="asr", top_k=top_k)

    def search_auto(
        self,
        query: str,
        top_k: int = 10,
        use_split: bool = True,
        candidate_multiplier: int = 5,
        model_key: str | None = None,
        translate: bool | None = None,
        translate_api_key: str | None = None,
        reasoning: bool = False,
    ) -> tuple[pd.DataFrame, QueryPlan]:
        # "auto" mode luôn chọn semantic hoặc temporal (run_search: effective_mode
        # in {"semantic","temporal"} khi mode="auto") — chưa bao giờ chọn ocr/asr,
        # nên dịch ở đây an toàn giống search_semantic/search_temporal.
        query = self._translate_query(query, translate, translate_api_key)
        return self._assert_visual_model_isolation(
            self._orchestrator.run_search(
                query,
                mode="auto",
                use_split=use_split,
                top_k=top_k,
                candidate_multiplier=candidate_multiplier,
                model_key=model_key,
            ),
            model_key,
        )

    def available_models(self) -> list[str]:
        """Model keys usable to build the `advanced_search` checklist UI
        (semantic/temporal sections)."""
        return self._orchestrator.available_semantic_models()

    def text_search_health(self) -> dict[str, Any]:
        """Reachability report for the Elasticsearch-backed subsystems.

        `ocr`/`asr` being non-None only proves the pipeline object was built;
        it says nothing about whether the node answers or whether the index
        has documents. The API health endpoints expose this so a teammate can
        tell "not configured" from "configured but empty" from "ES down".
        """
        report: dict[str, Any] = {}
        for name in ("ocr",):
            pipeline = getattr(self._orchestrator, f"{name}_search_pipeline", None)
            if pipeline is None:
                report[name] = {
                    "configured": False,
                    "available": False,
                    "url": None,
                    "index": None,
                    "reachable": False,
                    "index_exists": False,
                    "documents": 0,
                    "error": None,
                }
                continue
            service = getattr(pipeline.repository, "es", None)
            detail = service.health() if service is not None else {}
            report[name] = {"configured": True, "available": True, **detail}
        if hasattr(self._orchestrator, "mapped_search"):
            report.update(self._orchestrator.mapped_search.health())
        return report

    def search_hierarchical(self, **kwargs):
        return self._orchestrator.mapped_search.search(**kwargs)

    def search_plan(self, plan, paths, scope, session=None, image_paths=None):
        """Shared scoped-plan pipeline used by manual and agent API requests."""
        from src.retrieval.plan_search import search_plan
        result = search_plan(plan, self, paths, scope, session, image_paths)
        # Object/OCR/ASR/temporal scores have distinct evidence contracts.
        if getattr(self, 'reranker', None) and plan.mode in ('semantic', 'hierarchical'):
            return self.reranker.rerank(' '.join(plan.visual_queries) if plan.visual_queries is not None else plan.query, result, image_paths)
        return result

    def rerank_results(self, query, result, references=None):
        if getattr(self, 'reranker', None):
            return self.reranker.rerank(query, result, references)
        return result

    def run_search(self, **kwargs):
        result, plan = self.orchestrator.run_search(**kwargs)
        if kwargs.get('mode') in ('semantic', 'hierarchical', 'auto') and not any(result.get('matched_sequence', [])):
            result = self.rerank_results(kwargs.get('query'), result)
        return result, plan

    def object_annotations(self, video, frame, conditions=None):
        return self.objects.annotation(video, frame, conditions)

    def object_capabilities(self):
        return self.objects.capabilities()

    def object_mask(self, video, frame, instance):
        return self.objects.mask_path(video, frame, instance)

    def search_composed(self, text, image_paths, top_k=20, pool_k=300, model_key=None):
        from src.retrieval.composed import composed_search
        return composed_search(self, text, image_paths, top_k, pool_k, model_key)

    def search_caption(self, query, top_k=10):
        return self._orchestrator.run_search(query, mode="caption", top_k=top_k)

    def search_advanced(
        self,
        query: str,
        semantic_models: list[str] | None = None,
        temporal: bool = False,
        use_ocr: bool = False,
        use_asr: bool = False,
        top_k: int = 10,
        use_split: bool = True,
        candidate_multiplier: int = 5,
        duration_limit: float = -1,
        weights: dict[str, float] | None = None,
        translate: bool | None = None,
        translate_api_key: str | None = None,
        reasoning: bool = False,
        semantic_lambda: float = 0.5,
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """Advanced search: combine several ticked semantic models + an
        on/off `temporal` toggle (temporal search runs on that same ticked
        model list, combined via RRF before DP alignment — no separate
        temporal model checklist) + ocr/asr, via Reciprocal Rank Fusion. See
        `Orchestrator.advanced_search` for the full contract (this is a thin
        passthrough, matching the shape of `search_semantic`/`search_temporal`/
        etc. above).

        `Orchestrator.advanced_search` nhận cả `semantic_query` (đã dịch, dùng
        cho semantic/temporal) LẪN `raw_query` (giữ nguyên tiếng Việt, dùng
        cho ocr/asr ở CẢ nhánh temporal=True và temporal=False) — 2 đường
        ngôn ngữ được tách bên trong `advanced_search` (`plan` vs `raw_plan`),
        nên truyền cả 2 xuống đây là an toàn."""
        raw_query = query
        semantic_query = self._translate_query(query, translate, translate_api_key)
        result = self._orchestrator.advanced_search(
            semantic_query,
            semantic_models=semantic_models,
            temporal=temporal,
            use_ocr=use_ocr,
            use_asr=use_asr,
            top_k=top_k,
            use_split=use_split,
            candidate_multiplier=candidate_multiplier,
            duration_limit=duration_limit,
            weights=weights,
            raw_query=raw_query,
            reasoning=reasoning,
            semantic_lambda=semantic_lambda,
        )
        fused_df, per_source = result
        for selected_key in semantic_models or []:
            prefix = f"semantic:{selected_key}"
            for label, source_df in per_source.items():
                if label != prefix and not label.startswith(f"{prefix}:event:"):
                    continue
                if source_df is None or source_df.empty:
                    continue
                actual = {
                    str(value) for value in source_df.get("model_key", pd.Series(dtype=object)).dropna().unique()
                }
                if actual != {selected_key}:
                    raise RuntimeError(
                        f"Fusion isolation violation in '{label}': expected '{selected_key}', "
                        f"got rows from {sorted(actual)}."
                    )
        if fused_df is not None:
            fused_df.attrs["translated_query"] = semantic_query
        return fused_df, per_source


def _build_ocr_pipeline_or_none(cfg: dict[str, Any]):
    """OCR là subsystem optional — lỗi ở đây không được làm sập cả hệ thống."""
    ocr_cfg = cfg.get("ocr")
    if not ocr_cfg:
        return None
    try:
        config_path = ocr_cfg.get("config_path", "configs/ocr_extraction.yaml") if isinstance(ocr_cfg, dict) else ocr_cfg
        inline_cfg = ocr_cfg.get("cfg") if isinstance(ocr_cfg, dict) else None
        return build_ocr_search_pipeline(cfg=inline_cfg, config_path=config_path)
    except Exception as exc:  # pragma: no cover - lỗi hạ tầng (ES down, v.v.)
        print(f"[system] OCR pipeline init failed, disabling OCR search: {type(exc).__name__}: {exc}")
        return None


def _build_asr_pipeline_or_none(cfg: dict[str, Any]):
    """ASR là subsystem optional — tương tự OCR."""
    asr_cfg = cfg.get("asr")
    if not asr_cfg:
        return None
    try:
        config_path = asr_cfg.get("config_path", "configs/asr_extraction.yaml") if isinstance(asr_cfg, dict) else asr_cfg
        inline_cfg = asr_cfg.get("cfg") if isinstance(asr_cfg, dict) else None
        return build_asr_search_pipeline(cfg=inline_cfg, config_path=config_path)
    except Exception as exc:  # pragma: no cover
        print(f"[system] ASR pipeline init failed, disabling ASR search: {type(exc).__name__}: {exc}")
        return None


def _build_translator_or_none(config: dict[str, Any]) -> BaseTranslator | None:
    """Translation là subsystem optional — tương tự OCR/ASR, lỗi ở đây
    (ví dụ cấu hình Google không hợp lệ) không được làm sập cả hệ thống search; chỉ vô
    hiệu hoá bước dịch (search vẫn chạy bằng query gốc, xem
    `RetrievalSystem._translate_query`)."""
    if not config.get("translate"):
        return None
    try:
        backend_dir = Path(__file__).resolve().parents[2]
        return get_translator(config, backend_dir)
    except Exception as exc:  # pragma: no cover - lỗi hạ tầng (network, API key, model load...)
        print(f"[system] Translator init failed, disabling translation: {type(exc).__name__}: {exc}")
        return None


def build_system(config: dict[str, Any]) -> RetrievalSystem:
    """Dựng toàn bộ `RetrievalSystem` từ 1 config dict, load model 1 LẦN.

    Args:
        config: dict với các khoá con:
            - "semantic"/"indexes"/"models": danh sách (hoặc dict có key
              "models") các model để load — mỗi entry là kwargs cho
              `FaissIndex.__init__` (index_path, metadata_path, model_name,
              backend, pretrained, model_key, device, precision, normalize,
              ef_search, faiss_threads, vector_cache_mode, vector_cache_dtype,
              vector_cache_path, allow_npy_fallback, compile_model,
              model_extra). Chấp nhận CẢ 2 dạng để tương thích ngược:
                - dict đơn (1 model, dạng cũ)         -> build 1 `FaissIndex`
                - list[dict] hoặc {"models": [...]}   -> build `IndexManager`
                  nhiều model, dùng chung cho semantic VÀ temporal (chọn
                  model nào ở từng request qua `model_key`, xem
                  `RetrievalSystem.search_semantic/search_temporal/search_advanced`).
              Bắt buộc.
            - "ocr": optional. Có thể là str/Path (config_path) hoặc
              {"config_path": ...} hoặc {"cfg": {...đã parse sẵn...}}.
              Bỏ qua hoặc None -> OCR search bị vô hiệu hoá (raise khi gọi).
            - "asr": tương tự "ocr".
            - "translate": optional Google Translation config (xem
              `src/translation/factory.py::get_translator`). Bỏ qua hoặc
              khởi tạo lỗi -> dịch bị vô hiệu hoá, các hàm
              `search_semantic`/`search_temporal`/`search_auto` chạy bằng
              query gốc (KHÔNG raise, xem
              `RetrievalSystem._translate_query`) trừ khi client CHỦ ĐỘNG
              truyền `translate=True` (khi đó raise `RuntimeError` -> 503).

    Returns:
        `RetrievalSystem` singleton, dùng chung cho toàn bộ lifetime của app
        (dựng 1 lần trong `api/main.py` lifespan, lưu vào `app.state`).
    """
    config = _prepare_runtime_config(config)
    semantic_cfg = config.get("semantic", config.get("indexes"))
    is_multi_model = isinstance(semantic_cfg, list) or (
        isinstance(semantic_cfg, dict) and "models" in semantic_cfg
    )
    index = build_index_manager_from_config(semantic_cfg) if is_multi_model else build_faiss_index(semantic_cfg)

    # 4 backend deu la SearchPipeline duoc build qua cung 1 dang factory
    # `build_*_search_pipeline(...)` roi expose thong nhat qua `.search(...)`
    # (khong con class nghiep vu rieng SemanticSearch/TemporalSearch).
    # `index` o day co the la 1 FaissIndex (1 model) hoac 1 IndexManager
    # (nhieu model) - ca 2 pipeline deu chap nhan (xem `_resolve()` cua tung
    # pipeline), semantic va temporal DUNG CHUNG index_manager (khong load
    # model 2 lan).
    semantic_search = build_semantic_search_pipeline(index)
    temporal_search = build_temporal_search_pipeline(index)
    ocr_pipeline = _build_ocr_pipeline_or_none(config)
    asr_pipeline = None  # Online ASR now uses mapped embeddings.
    translator = _build_translator_or_none(config)

    # Optional query-enrichment LLM (paraphrase/temporal-split/fusion
    # rewrite — see `src/query_enrichment/llm_query_engine.py`). Disabled by
    # default (`query_enrichment.enabled: false` or key absent) so existing
    # deployments/tests keep the old pure-regex split behavior unchanged;
    # an init failure here degrades to `None`, same pattern as OCR/ASR/
    # translate above, never crashes the app.
    enrichment_cfg = config.get("query_enrichment") or {}
    llm_query_engine = build_query_engine_or_none(enrichment_cfg)

    fusion_cfg = config.get("fusion") or {}
    orchestrator = Orchestrator(
        index=index,
        semantic_search=semantic_search,
        temporal_search=temporal_search,
        ocr_search_pipeline=ocr_pipeline,
        asr_search_pipeline=asr_pipeline,
        llm_query_engine=llm_query_engine,
        min_len_for_paraphrase=int(enrichment_cfg.get("min_len_for_paraphrase", 12)),
        max_subqueries=int(enrichment_cfg.get("max_subqueries", 4)),
        default_source_weights=fusion_cfg.get("default_weights"),
        local_semantic_model=fusion_cfg.get("local_semantic_model"),
        global_semantic_model=fusion_cfg.get("global_semantic_model"),
    )
    from src.retrieval.hierarchical import HierarchicalSearch
    root = Path(config.get("segment_data", {}).get("data_root", BACKEND_DIR.parent / "data"))
    if not root.is_absolute():
        root = BACKEND_DIR / root
    orchestrator.mapped_search = HierarchicalSearch(orchestrator, root,
        config.get("dataset_key", "v3c"))
    system = RetrievalSystem(orchestrator, translator=translator, translate_cfg=config.get("translate"))
    from src.retrieval.retriever.reranker.pipeline.rerank import build_reranker_pipeline
    system.reranker = build_reranker_pipeline(config.get('reranking') or {})
    from src.retrieval.objects import ObjectStore
    system.objects = ObjectStore(config.get('dataset_key', 'v3c'), root)
    return system
