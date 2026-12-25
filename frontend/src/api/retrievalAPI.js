import { DEFAULT_TOP_K } from "../searchDefaults.js";
import { isMockHost, resolveMediaUrl, readFrameImages, preloadKeyframes, setMediaSource, usesS3Host } from "./mediaUrls.js";

const RAW_API_BASE_URL =
  import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const API_BASE_URL = RAW_API_BASE_URL.replace(/\/+$/, "");


const NGROK_HEADER = { "ngrok-skip-browser-warning": "true" };

let activeSearchController = null;
let activeSearchRequestId = 0;

export function searchWithinVideo({ videoId, ...options }) {
  if (!videoId) throw new Error('A video is required for in-video search');
  return searchRetrieval({ ...options, videoIds: [videoId], searchMode: 'semantic',
    useSplit: true, independentRequest: true });
}

export function cancelRetrievalRequest() {
  activeSearchRequestId += 1;
  activeSearchController?.abort();
  activeSearchController = null;
}

function apiUrl(path) {
  return `${API_BASE_URL}/${String(path).replace(/^\/+/, "")}`;
}

function explicitQueryPlan(query) {
  const pieces = String(query || "").split(/\b(AND|THEN)\b/);
  const clauses = [String(pieces[0] || "").trim()];
  const connectors = [];
  const events = [[]];
  if (clauses[0]) events[0].push(clauses[0]);
  for (let index = 1; index < pieces.length; index += 2) {
    const connector = pieces[index];
    const clause = String(pieces[index + 1] || "").trim();
    connectors.push(connector);
    clauses.push(clause);
    if (connector === "THEN") events.push([]);
    if (clause) events.at(-1).push(clause);
  }
  return { clauses, connectors, events: events.filter((event) => event.length) };
}

function logQueryInput(label, requestId, { query, mode, translate, multimodalClauses }) {
  if (import.meta.env?.VITE_DEBUG_API_RESPONSES === "false") return;
  const plan = explicitQueryPlan(query);
  console.groupCollapsed(`[QUERY ${label} ${requestId}] explicit plan`);
  console.log("original_query", query);
  console.log("mode_requested", mode);
  console.log("connectors", plan.connectors);
  console.log("clauses_before_translation", plan.clauses);
  console.log("events_before_translation", plan.events);
  console.log("translation", {
    enabled: Boolean(translate),
    requests: translate ? 1 : 0,
    batch_size: translate ? plan.clauses.filter(Boolean).length : 0,
  });
  console.log("reasoning", "disconnected");
  if (multimodalClauses) console.table(multimodalClauses);
  console.groupEnd();
}

// Temporary diagnostic trace for the search contract.  Keep this at the API
// boundary so every POST response can be inspected before normalization and
// compared with the shape consumed by the UI (frame vs sequence, including
// ASR).  Disable with VITE_DEBUG_API_RESPONSES=false.
function logApiResponse(label, requestId, data) {
  if (import.meta.env?.VITE_DEBUG_API_RESPONSES === "false") return;
  const results = Array.isArray(data?.results) ? data.results : [];
  console.groupCollapsed(`[API ${label} ${requestId}] response`);
  console.log("meta", {
    mode: data?.mode ?? data?.search_mode,
    count: data?.count,
    temporal: data?.temporal,
    use_asr: data?.use_asr,
    use_ocr: data?.use_ocr,
    latency_ms: data?.latency_ms,
  });
  console.table(results.map((item, index) => ({
    index,
    video_id: item?.video_id,
    frame_id: item?.frame_id,
    rank: item?.rank,
    matched_sequence: Array.isArray(item?.matched_sequence) ? item.matched_sequence.length : 0,
    temporal_start: item?.temporal?.start_time ?? item?.temporal_start_time,
    temporal_end: item?.temporal?.end_time ?? item?.temporal_end_time,
    search_mode: item?.search_mode,
    matched_texts: Array.isArray(item?.matched_texts) ? item.matched_texts.join(" | ") : "",
  })));
  console.log("raw", data);
  console.groupCollapsed("diagnostic: explicit query plan");
  console.log("original_query", data?.original_query ?? "not returned");
  console.log("translated_query", data?.translated_query ?? "not translated");
  console.log("effective_mode", data?.mode ?? data?.search_mode ?? "not returned");
  console.log("weights", data?.weights ?? data?.debug?.weights ?? "not returned");
  console.log("events", data?.events ?? data?.query_plan?.events ?? data?.debug?.events ?? "not returned");
  console.log("event_queries", data?.event_queries ?? data?.debug?.event_queries ?? "not returned");
  console.log("candidate_pool", {
    candidate_k: data?.candidate_k ?? data?.debug?.candidate_k ?? "not returned",
    universe_size: data?.candidate_universe_size ?? data?.debug?.candidate_universe_size ?? "not returned",
    per_event: data?.event_candidate_counts ?? data?.debug?.event_candidate_counts ?? "not returned",
  });
  console.log("focused_queries", data?.focused_queries ?? data?.debug?.focused_queries ?? "not returned");
  console.log("reasoning", "disconnected");
  console.groupEnd();
  console.groupEnd();
}

function assertModelIsolation(data, requestedModelKey, label) {
  if (!requestedModelKey) return;

  const responseModelKey = String(data?.model_key || "");
  if (responseModelKey !== requestedModelKey) {
    throw new Error(
      `${label}: the backend returned model '${responseModelKey || "unknown"}' ` +
      `instead of the selected model '${requestedModelKey}'. Restart both the backend and frontend.`
    );
  }

  const mismatched = (Array.isArray(data?.results) ? data.results : []).find((item) => {
    const actual = String(item?.model_key || item?.raw?.model_key || "");
    return actual !== requestedModelKey;
  });
  if (mismatched) {
    const actual = mismatched?.model_key || mismatched?.raw?.model_key || "unknown";
    throw new Error(
      `${label}: received a result from model '${actual}' in the '${requestedModelKey}' branch.`
    );
  }
}

function collectionFromResult(item) {
  const candidates = [item?.collection, item?.raw?.collection, item?.dataset, item?.raw?.dataset]
    .map((value) => String(value || "").trim().toLowerCase());
  const physicalDataset = candidates.find((value) => value === "v3c" || value === "lhe" || value === "mvk");
  if (physicalDataset) return physicalDataset;

  for (const url of [item?.image_url, item?.video_url, item?.map_url]) {
    const path = String(url || "").replaceAll("\\", "/");
    const match = path.match(/\/(?:static\/)?(v3c|lhe|mvk)\//i)
      || path.match(/\/(?:keyframes|videos|mapkeyframes|map-keyframes)\/(v3c|lhe|mvk)\//i);
    if (match) return match[1].toLowerCase();
  }
  return candidates[0] || "";
}

export async function checkBackendHealth() {
  const response = await fetch(apiUrl("/api/health"), {
    headers: NGROK_HEADER,
  });

  if (!response.ok) {
    throw new Error("Backend health check failed");
  }

  return response.json();
}

export async function getBackendConfig() {
  const response = await fetch(apiUrl("/api/config"), {
    headers: NGROK_HEADER,
  });

  if (!response.ok) {
    throw new Error("Cannot load backend config");
  }

  const config = await response.json();
  setMediaSource(config);
  return config;
}

export async function getAvailableModels(dataset = "v3c") {
  const response = await fetch(apiUrl(`/api/search/models?dataset=${encodeURIComponent(dataset)}`), {
    headers: NGROK_HEADER,
  });

  if (!response.ok) {
    throw new Error("Cannot load available models");
  }

  const data = await response.json();
  return Array.isArray(data.models) ? data.models : [];
}

export async function getVideoIds(dataset = "v3c") {
  const response = await fetch(apiUrl(`/api/video-ids?dataset=${encodeURIComponent(dataset)}`), { headers: NGROK_HEADER });
  if (!response.ok) throw new Error("Could not load video ID metadata. Try again.");
  const data = await response.json();
  return Array.isArray(data.video_ids) ? data.video_ids : [];
}

export async function searchColorRetrieval({ dataset, cells, topK = DEFAULT_TOP_K, videoIds = [] }) {
  if (activeSearchController) activeSearchController.abort();
  const controller = new AbortController();
  activeSearchController = controller;
  const requestId = ++activeSearchRequestId;
  const response = await fetch(apiUrl("/api/search/color"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...NGROK_HEADER },
    body: JSON.stringify({ dataset, cells, top_k: topK, video_ids: videoIds }),
    signal: controller.signal,
  });
  if (requestId !== activeSearchRequestId) throw createStaleSearchError(requestId);
  if (!response.ok) {
    let message = await response.text();
    try { message = JSON.parse(message)?.detail || message; } catch { /* keep body */ }
    throw new Error(message || "Color search failed");
  }
  const data = await response.json();
  return {
    query: data.query || "Dominant color search",
    searchMode: "color",
    latencyMs: data.latency_ms ?? null,
    count: data.count ?? 0,
    results: normalizeResults(data.results ?? [], dataset),
  };
}

export async function searchRetrieval({
  dataset,
  videoIds = [],
  query,
  topK = DEFAULT_TOP_K,
  candidateMultiplier,
  useSplit = true,
  useTranslate = true,
  searchMode = "semantic",
  direction = "top_down",
  modelKey,
  durationLimit = -1,
  reasoning = false,
  independentRequest = false,
  signal,
}) {
  if (!independentRequest && activeSearchController) {
    activeSearchController.abort();
  }

  const controller = new AbortController();
  const abortFromCaller = () => controller.abort();
  if (signal?.aborted) controller.abort();
  else signal?.addEventListener('abort', abortFromCaller, { once: true });
  if (!independentRequest) activeSearchController = controller;

  const requestId = independentRequest ? `local-${performance.now().toFixed(2)}` : ++activeSearchRequestId;

  const payload = {
    dataset,
    query,
    video_ids: videoIds,
    top_k: topK,
    candidate_multiplier: candidateMultiplier,
    use_split: useSplit,
    reasoning,
    use_translate: useTranslate,
    translate_api_key: import.meta.env?.VITE_GOOGLE_TRANSLATE,
    search_mode: searchMode,
    direction,
    model_key: modelKey,
    duration_limit: durationLimit,
  };

  const t0 = performance.now();

  logQueryInput("search", requestId, {
    query,
    mode: searchMode,
    translate: useTranslate,
  });
  console.log(`[SEARCH ${requestId}] payload`, { ...payload, translate_api_key: payload.translate_api_key ? "[configured]" : null });

  try {
    const response = await fetch(apiUrl("/api/search"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...NGROK_HEADER,
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    const t1 = performance.now();

    if (!independentRequest && requestId !== activeSearchRequestId) {
      throw createStaleSearchError(requestId);
    }

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(errorText || "Search request failed");
    }

    const data = await response.json();
    const t2 = performance.now();

    logApiResponse("search", requestId, data);
    if (["semantic", "temporal", "auto"].includes(searchMode)) {
      assertModelIsolation(data, modelKey, "Search");
    }

    if (!independentRequest && requestId !== activeSearchRequestId) {
      throw createStaleSearchError(requestId);
    }

    const normalizedResults = normalizeResults(data.results ?? [], dataset);
    const t3 = performance.now();

    if (!independentRequest && requestId !== activeSearchRequestId) {
      throw createStaleSearchError(requestId);
    }

    const backendMs = Number(data.latency_ms ?? 0);

    const timing = {
      requestId,
      backendMs,
      fetchMs: Number((t1 - t0).toFixed(2)),
      jsonMs: Number((t2 - t1).toFixed(2)),
      normalizeMs: Number((t3 - t2).toFixed(2)),
      apiTotalMs: Number((t3 - t0).toFixed(2)),
      overheadMs: Number(((t3 - t0) - backendMs).toFixed(2)),
      resultCount: normalizedResults.length,
    };

    console.log(`[SEARCH ${requestId}] done`);
    console.table(timing);

    return {
      query: data.query,
      originalQuery: data.original_query,
      translatedQuery: data.translated_query,
      useTranslate: data.use_translate,
      useSplit: data.use_split,
      subQueries: data.sub_queries ?? [],
      events: data.events ?? [],
      eventQueries: data.event_queries ?? [],
      latencyMs: data.latency_ms ?? null,
      timing,
      count: data.count ?? 0,
      searchMode: data.effective_search_mode ?? data.search_mode ?? searchMode,
      durationLimit: data.duration_limit ?? durationLimit,
      results: normalizedResults,
    };
  } catch (error) {
    if (error.name === "AbortError") {
      console.log(`[SEARCH ${requestId}] aborted`);
    } else if (error.name === "StaleSearchError") {
      console.log(`[SEARCH ${requestId}] stale ignored`);
    }

    throw error;
  } finally {
    signal?.removeEventListener('abort', abortFromCaller);
    if (!independentRequest && activeSearchController === controller) {
      activeSearchController = null;
    }
  }
}

export async function searchMultimodalRetrieval({
  dataset,
  videoIds = [],
  query = "",
  clauses = [],
  queryConnectors = [],
  clauseImages = [],
  topK = DEFAULT_TOP_K,
  candidateMultiplier,
  useSplit = true,
  useTranslate = true,
  searchMode = "semantic",
  durationLimit = -1,
  modelKey,
}) {
  if (activeSearchController) activeSearchController.abort();
  const controller = new AbortController();
  activeSearchController = controller;
  const requestId = ++activeSearchRequestId;
  const formData = new FormData();
  const flatImages = [];
  const clausePayload = clauses.map((text, clauseIndex) => {
    const imageIndices = [];
    for (const attachment of clauseImages[clauseIndex] ?? []) {
      imageIndices.push(flatImages.length);
      flatImages.push(attachment.file);
    }
    return {
      text: String(text || "").trim(),
      image_indices: imageIndices,
      connector_before: clauseIndex > 0 ? (queryConnectors[clauseIndex - 1] || "AND") : null,
    };
  });

  formData.append("request_json", JSON.stringify({
    dataset,
    video_ids: videoIds,
    query,
    clauses: clausePayload,
    top_k: topK,
    candidate_multiplier: candidateMultiplier,
    use_split: useSplit,
    use_translate: useTranslate,
    translate_api_key: import.meta.env.VITE_GOOGLE_TRANSLATE,
    search_mode: searchMode,
    duration_limit: durationLimit,
    model_key: modelKey,
  }));
  flatImages.forEach((file) => formData.append("images", file, file.name || "query-image"));

  const t0 = performance.now();
  let eventIndex = 0;
  const multimodalDiagnostic = clausePayload.flatMap((clause, clauseIndex) => {
    if (clauseIndex > 0 && clause.connector_before === "THEN") eventIndex += 1;
    const rows = [{
      event: eventIndex + 1,
      position: clauseIndex + 1,
      connector_before: clause.connector_before || "START",
      type: "text",
      value: clause.text || "(empty)",
    }];
    clause.image_indices.forEach((imageIndex) => rows.push({
      event: eventIndex + 1,
      position: clauseIndex + 1,
      connector_before: "same clause",
      type: "image",
      value: `image-${imageIndex + 1}`,
    }));
    return rows;
  });
  logQueryInput("multimodal", requestId, {
    query,
    mode: searchMode,
    translate: useTranslate,
    multimodalClauses: multimodalDiagnostic,
  });
  try {
    const response = await fetch(apiUrl("/api/search/multimodal"), {
      method: "POST",
      headers: NGROK_HEADER,
      body: formData,
      signal: controller.signal,
    });
    if (requestId !== activeSearchRequestId) throw createStaleSearchError(requestId);
    if (!response.ok) {
      let message = await response.text();
      try { message = JSON.parse(message)?.detail || message; } catch { /* keep response text */ }
      throw new Error(message || "Multimodal search failed");
    }
    const data = await response.json();
    if (requestId !== activeSearchRequestId) throw createStaleSearchError(requestId);
    assertModelIsolation(data, modelKey, "Multimodal search");
    logApiResponse("multimodal", requestId, data);
    const results = normalizeResults(data.results ?? [], dataset);
    return {
      query: data.query || query || "Image query",
      subQueries: data.sub_queries ?? [],
      latencyMs: data.latency_ms ?? Math.round(performance.now() - t0),
      count: data.count ?? results.length,
      searchMode: data.search_mode ?? searchMode,
      durationLimit: data.duration_limit ?? durationLimit,
      results,
    };
  } finally {
    if (activeSearchController === controller) activeSearchController = null;
  }
}

function createStaleSearchError(requestId) {
  const error = new Error(`Stale search ignored: ${requestId}`);
  error.name = "StaleSearchError";
  return error;
}

export async function searchFusion({
  dataset,
  videoIds = [],
  query,
  topK = DEFAULT_TOP_K,
  candidateMultiplier,
  useSplit = true,
  useTranslate = true,
  fusionConfig,
  reasoning = false,
  independentRequest = false,
}) {
  if (!independentRequest && activeSearchController) {
    activeSearchController.abort();
  }

  const controller = new AbortController();
  if (!independentRequest) activeSearchController = controller;

  const requestId = independentRequest ? `local-${performance.now().toFixed(2)}` : ++activeSearchRequestId;

  const semanticModels = (fusionConfig?.semanticModels ?? []).map((m) => m.key);

  const payload = {
    dataset,
    query,
    semantic_models: semanticModels,
    video_ids: videoIds,
    temporal: Boolean(fusionConfig?.temporal),
    use_ocr: Boolean(fusionConfig?.useOcr),
    use_asr: Boolean(fusionConfig?.useAsr),
    top_k: topK,
    candidate_multiplier: candidateMultiplier,
    use_split: useSplit,
    weights: fusionConfig?.weights ?? undefined,
    semantic_lambda: Number(fusionConfig?.semanticLambda ?? 0.5),
    reasoning,
    use_translate: useTranslate,
    translate_api_key: import.meta.env.VITE_GOOGLE_TRANSLATE,
    duration_limit: fusionConfig?.temporal ? Number(fusionConfig?.durationLimit ?? -1) : -1,
  };

  const t0 = performance.now();
  logQueryInput("fusion", requestId, {
    query,
    mode: fusionConfig?.temporal ? "temporal fusion" : "fusion",
    translate: useTranslate,
  });
  console.log(`[FUSION SEARCH ${requestId}] payload`, { ...payload, translate_api_key: payload.translate_api_key ? "[configured]" : null });
  console.groupCollapsed(`[FUSION SEARCH ${requestId}] source configuration`);
  console.log("reasoning", "disconnected");
  console.log("weights sent", payload.weights);
  console.log("enabled sources", { semantic: semanticModels.length > 0, ocr: payload.use_ocr, asr: payload.use_asr, temporal: payload.temporal });
  console.groupEnd();

  try {
    const response = await fetch(apiUrl("/api/search/fusion"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...NGROK_HEADER,
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    const t1 = performance.now();

    if (!independentRequest && requestId !== activeSearchRequestId) {
      throw createStaleSearchError(requestId);
    }

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(errorText || "Fusion search request failed");
    }

    const data = await response.json();
    const t2 = performance.now();

    logApiResponse("fusion", requestId, data);

    if (!independentRequest && requestId !== activeSearchRequestId) {
      throw createStaleSearchError(requestId);
    }

    const normalizedResults = normalizeResults(data.results ?? [], dataset);
    const t3 = performance.now();

    if (!independentRequest && requestId !== activeSearchRequestId) {
      throw createStaleSearchError(requestId);
    }

    const backendMs = Number(data.latency_ms ?? 0);

    console.table({
      requestId,
      mode: "fusion",
      backendMs,
      fetchMs: Number((t1 - t0).toFixed(2)),
      jsonMs: Number((t2 - t1).toFixed(2)),
      normalizeMs: Number((t3 - t2).toFixed(2)),
      apiTotalMs: Number((t3 - t0).toFixed(2)),
      resultCount: normalizedResults.length,
    });

    return {
      query: data.query,
      originalQuery: data.original_query,
      translatedQuery: data.translated_query,
      useTranslate: data.use_translate,
      useSplit: data.use_split,
      latencyMs: data.latency_ms ?? null,
      count: data.count ?? 0,
      searchMode: "fusion",
      durationLimit: data.duration_limit ?? -1,
      reasoning: Boolean(data.reasoning),
      weights: data.weights ?? {},
      events: data.events ?? [],
      eventQueries: data.event_queries ?? [],
      focusedQueries: data.focused_queries ?? {},
      results: normalizedResults,
    };
  } catch (error) {
    if (error.name === "AbortError") {
      console.log(`[FUSION SEARCH ${requestId}] aborted`);
    } else if (error.name === "StaleSearchError") {
      console.log(`[FUSION SEARCH ${requestId}] stale ignored`);
    }

    throw error;
  } finally {
    if (!independentRequest && activeSearchController === controller) {
      activeSearchController = null;
    }
  }
}

export function normalizeResults(results, fallbackDataset = "") {
  if (!Array.isArray(results)) {
    return [];
  }

  const normalized = results.map((item, index) => {
    const frameId = Number(item.frame_id ?? 0);
    const similarity = Number(item.similarity ?? 0);
    const raw = item.raw || {};
    const inferredCollection = collectionFromResult(item);
    const collection = inferredCollection === "v3c" || inferredCollection === "lhe" || inferredCollection === "mvk"
      ? inferredCollection
      : String(fallbackDataset || inferredCollection).toLowerCase();

    const imageUrl = item.mock ? item.image_url : resolveMediaUrl(
      collection, "keyframes", item.image_rel_path,
      item.image_url || makeKeyframeUrl(item.keyframe_path)
    );

    const videoUrl = item.mock ? item.video_url : resolveMediaUrl(collection, "videos", item.video_rel_path, item.video_url);

    const mapUrl = resolveMediaUrl(
      collection, "mapKeyframes", item.map_rel_path, item.map_url ?? raw.map_url
    );

      
    const matchedSequence = normalizeMatchedSequence(
      item.matched_sequence ?? raw.matched_sequence ?? [],
      collection
    );
    const sequenceTimes = matchedSequence.map(frame => frame.timestamp_sec).filter(Number.isFinite);
    const fallbackStart = sequenceTimes.length ? Math.min(...sequenceTimes) : item.timestamp;
    const fallbackEnd = sequenceTimes.length ? Math.max(...sequenceTimes) : item.timestamp;

    const baseId =
      item.id ||
      `${item.video_id || "unknown_video"}_${String(
        Number.isFinite(frameId) ? frameId : index
      ).padStart(6, "0")}`;
      return {
      id: `${baseId}-${index}`,
      collection,
      // `raw.dataset` is the source corpus/group label (for example `l22`),
      // while API `collection` is the physical dataset registered for requests
      // (`v3c` or `lhe`). Actions such as surrounding/similarity must use the
      // latter.
      dataset: String(collection || fallbackDataset || item.dataset || raw.dataset || "").toLowerCase(),
      video_id: item.video_id || "unknown_video",
      segment_id: item.segment_id ?? raw.segment_id ?? null,
      frame_id: Number.isFinite(frameId) ? frameId : 0,
      frame_idx: safeNumber(item.frame_idx ?? raw.frame_idx, Number.isFinite(frameId) ? frameId : 0),
      frame_name:
        item.frame_name ||
        `${String(Number.isFinite(frameId) ? frameId : index).padStart(
          6,
          "0"
        )}.jpg`,
      path: item.path || "",
      keyframe_path: item.keyframe_path || "",
      image_rel_path: item.image_rel_path || "",
      video_rel_path: item.video_rel_path || "",
      map_rel_path: item.map_rel_path || "",
      image_url: imageUrl,
      video_url: videoUrl,
      map_url: mapUrl,
      timestamp: safeNumber(item.timestamp, 0),
      similarity: Number.isFinite(similarity) ? similarity : 0,
      caption: item.caption || "",
      rank: safeNumber(item.rank, index + 1),
      model_key: item.model_key || raw.model_key || "",
      search_mode: item.search_mode || raw.search_mode || "",
      show_masks: Boolean(item.show_masks ?? raw.show_masks),
      mask_annotations: normalizeMaskAnnotations(item.mask_annotations ?? raw.mask_annotations),
      rerank_status: item.rerank_status ?? raw.rerank_status ?? "disabled",
      rerank_score: item.rerank_score ?? raw.rerank_score ?? null,
      retrieval_score: item.retrieval_score ?? raw.retrieval_score ?? null,
      source_models: item.source_models ?? raw.source_models ?? [],
      matched_sequence: matchedSequence,
      // OCR/ASR-only: the on-screen text or transcript snippet that matched
      // the query. Empty for semantic/temporal results.
      matched_texts: Array.isArray(item.matched_texts ?? raw.matched_texts)
        ? (item.matched_texts ?? raw.matched_texts)
        : [],
      ocr_score: item.ocr_score ?? raw.ocr_score ?? null,
      asr_score: item.asr_score ?? raw.asr_score ?? null,
      godmode_verified: Boolean(item.godmode_verified),
      evaluation_id: item.evaluation_id || "",
      verified_at: safeNumber(item.verified_at, 0),
      temporal: {
        video_score: safeNumber(item.temporal?.video_score ?? raw.video_score, 0),
        start_time: safeNumber(
          item.temporal?.start_time ?? item.temporal_start_time ?? raw.temporal_start_time ?? fallbackStart,
          0
        ),
        end_time: safeNumber(
          item.temporal?.end_time ?? item.temporal_end_time ?? raw.temporal_end_time ?? fallbackEnd,
          0
        ),
        duration_sec: safeNumber(
          item.temporal?.duration_sec ?? item.temporal_duration_sec ?? raw.temporal_duration_sec,
          0
        ),
        avg_score: safeNumber(item.temporal?.avg_score ?? raw.avg_score, similarity),
      },
      raw,
      mock: Boolean(item.mock),
      synthetic_timing: Boolean(item.synthetic_timing),
    };
  });
  // Start the signed URL stream before React commits the result grid.
  if (usesS3Host() && normalized.length > 1) preloadKeyframes(normalized, false);
  return normalized;
}

function normalizeMatchedSequence(sequence, parentCollection = "") {
  if (!Array.isArray(sequence)) {
    return [];
  }

  return sequence.map((item, index) => {
    const frameId = Number(item.keyframe_id ?? item.frame_id ?? item.frame_idx ?? 0);
    const timestamp = Number(item.timestamp_sec ?? item.timestamp ?? 0);
    const score = Number(item.score ?? item.candidate_score ?? 0);
    const collection = collectionFromResult(item) || parentCollection;

    const imageUrl = item.mock ? item.image_url : resolveMediaUrl(
      collection, "keyframes", item.image_rel_path,
      item.image_url || makeKeyframeUrl(item.keyframe_path)
    );

    const baseId = `${item.video_id || "unknown_video"}_${String(
      Number.isFinite(frameId) ? frameId : index
    ).padStart(6, "0")}`;

    return {
      ...item,
      mask_annotations: normalizeMaskAnnotations(item.mask_annotations ?? item.raw?.mask_annotations),
      collection,
      id: `${baseId}-${index}`,
      sub_query_idx: safeNumber(item.sub_query_idx, index),
      sub_query: item.sub_query || "",
      keyframe_id: Number.isFinite(frameId) ? frameId : 0,
      frame_id: Number.isFinite(frameId) ? frameId : 0,
      frame_name: `${String(Number.isFinite(frameId) ? frameId : index).padStart(
        6,
        "0"
      )}.jpg`,
      keyframe_path: item.keyframe_path || "",
      image_rel_path: item.image_rel_path || "",
      image_url: imageUrl,
      timestamp_sec: Number.isFinite(timestamp) ? timestamp : 0,
      score: Number.isFinite(score) ? score : 0,
    };
  });
}

function makeKeyframeUrl(keyframePath) {
  if (!keyframePath) {
    return "#";
  }

  const normalizedPath = String(keyframePath).replaceAll("\\", "/");
  const marker = "data/processed/keyframes/";
  const idx = normalizedPath.indexOf(marker);

  if (idx === -1) {
    return "#";
  }

  const rel = normalizedPath.slice(idx + marker.length);

  return `/static/keyframes/${rel}`;
}


function safeNumber(value, fallback = 0) {
  const numberValue = Number(value);
  return Number.isFinite(numberValue) ? numberValue : fallback;
}

export async function getSurroundingFrames(dataset, videoId, keyframeId, radius = 10, { allFrames = false, signal } = {}) {
  const params = new URLSearchParams({
    dataset,
    video_id: videoId,
    keyframe_id: String(keyframeId),
    radius: String(radius),
    all_frames: String(allFrames),
  });

  const response = await fetch(apiUrl(`/api/surrounding-frames?${params}`), {
    headers: NGROK_HEADER, signal,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Cannot load surrounding frames");
  }

  const data = await response.json();

  return normalizeResults(data.frames ?? [], dataset);
}

export async function similaritySearch({
  dataset,
  videoIds = [],
  videoId,
  frameId,
  topK = DEFAULT_TOP_K,
  modelKey,
}) {
  const payload = {
    dataset,
    video_id: videoId,
    video_ids: videoIds,
    frame_id: Number(frameId),
    top_k: topK,
    model_key: modelKey,
  };

  const t0 = performance.now();

  const response = await fetch(apiUrl("/api/similarity-search"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...NGROK_HEADER,
    },
    body: JSON.stringify(payload),
  });

  const t1 = performance.now();

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(errorText || "Similarity search failed");
  }

    const data = await response.json();
  assertModelIsolation(data, modelKey, "Similarity search");
  const normalizedResults = normalizeResults(data.results ?? [], dataset);

  console.table({
    mode: "similarity",
    backendMs: data.latency_ms,
    fetchMs: Number((t1 - t0).toFixed(2)),
    resultCount: normalizedResults.length,
  });

  return {
    query: data.query,
    source: data.source,
    latencyMs: data.latency_ms ?? null,
    count: data.count ?? 0,
    searchMode: "similarity",
    results: normalizedResults,
  };
}

export async function getFrameInfo(dataset, videoId, keyframeId) {
  const params = new URLSearchParams({
    dataset,
    video_id: videoId,
    keyframe_id: String(keyframeId),
  });

  const response = await fetch(apiUrl(`/api/frame-info?${params}`), {
    headers: NGROK_HEADER,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Cannot load frame info");
  }

  const data = await response.json();

  return normalizeResults([data], dataset)[0];
}

export async function getVideoPreview(dataset, videoId, { frameId, timestampMs } = {}) {
  const params = new URLSearchParams({ dataset, video_id: videoId });
  if (frameId !== undefined && frameId !== "") params.set("frame_id", String(frameId));
  if (timestampMs !== undefined && timestampMs !== "") params.set("timestamp_ms", String(timestampMs));
  const response = await fetch(apiUrl(`/api/video-preview?${params}`), { headers: NGROK_HEADER });
  if (!response.ok) throw new Error((await response.text()) || "Cannot load video preview");
  return normalizeResults([await response.json()], dataset)[0];
}

export async function getVideoKeyframes(dataset, videoId, { signal } = {}) {
  const params = new URLSearchParams({ dataset, video_id: videoId });
  const response = await fetch(apiUrl(`/api/video-keyframes?${params}`), { headers: NGROK_HEADER, signal });
  if (!response.ok) throw new Error(`Cannot load video keyframes (${response.status})`);
  const data = await response.json();
  return { ...data, keyframes: (data.keyframes || []).map((frame) => ({
    ...frame,
    image_url: resolveMediaUrl(dataset, "keyframes", frame.image_rel_path, frame.image_url),
  })) };
}

export async function getFrameIdxAtTimestamp(dataset, videoId, timestampMs) {
  const result = await getVideoPreview(dataset, videoId, { timestampMs });
  return Number(result.frame_idx ?? result.raw?.frame_idx ?? 0);
}

export async function transcribeSpeech(blob) {
  const formData = new FormData();
  formData.append("file", blob, "speech.webm");

  const response = await fetch(apiUrl("/api/speech/transcribe"), {
    method: "POST",
    headers: {
      ...NGROK_HEADER,
    },
    body: formData,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Speech transcription failed");
  }

  return response.json();
}
// ─────────────────────────────────────────────────────────────────────────────
// Send the current results to the backend for VLM reranking.
// ─────────────────────────────────────────────────────────────────────────────
export async function rerankResults({
  dataset = "v3c",
  results,
  query,
  searchMode = "semantic",
  topCandidate = 1.0,
  topK = DEFAULT_TOP_K,
}) {
  const payload = {
    dataset,
    results,
    query,
    search_mode: searchMode,
    top_candidate: topCandidate,
    top_k: topK,
  };

  const mock = isMockHost();
  const remote = usesS3Host();
  if (remote) {
    payload.results = results.map(({ video_id, frame_id, retrieval_score, similarity }) =>
      ({ video_id, frame_id, retrieval_score: retrieval_score ?? similarity }));
  }
  const images = remote || mock ? [] : await readFrameImages(dataset, results);
  const form = new FormData();
  form.append("payload", JSON.stringify(payload));
  images.forEach((image, index) => form.append("images", image, `candidate-${index}`));

  const t0 = performance.now();
  console.log("[RERANK] payload", { query, searchMode, topK, topCandidate, count: results.length });

  const response = await fetch(apiUrl("/api/rerank"), {
    method: "POST",
    headers: mock ? { ...NGROK_HEADER, "Content-Type": "application/json" } : NGROK_HEADER,
    body: mock ? JSON.stringify({
      ...payload,
      results: results.map(({ video_id, frame_id }) => ({ dataset, video_id, frame_id })),
    }) : form,
  });

  const t1 = performance.now();

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(errorText || "Rerank request failed");
  }

  const data = await response.json();
  const originals = new Map(results.map(row => [`${row.video_id}/${row.frame_id}`, row]));
  const normalizedResults = remote || mock ? data.results.map(row => ({
    ...originals.get(`${row.video_id}/${row.frame_id}`), ...row,
  })) : normalizeResults(data.results ?? [], dataset);

  console.table({
    mode: "rerank",
    backendMs: data.latency_ms,
    fetchMs: Number((t1 - t0).toFixed(2)),
    resultCount: normalizedResults.length,
  });

  return {
    query: data.query,
    rerankStatus: data.rerank_status,
    latencyMs: data.latency_ms ?? null,
    count: data.count ?? 0,
    results: normalizedResults,
  };
}

export function normalizeMaskAnnotations(annotation) {
  const { width, height } = annotation?.image_size ?? {};
  if (!(width > 0 && height > 0) || !Array.isArray(annotation.objects)) return null;
  const objects = annotation.objects.filter(object => {
    const box = object?.bbox;
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return false;
    const [x1, y1, x2, y2] = box;
    return x2 > x1 && y2 > y1 && x1 < width && y1 < height && x2 > 0 && y2 > 0;
  });
  return objects.length ? { ...annotation, objects } : null;
}
