import { DEFAULT_TOP_K, PRIORITY_IMAGES } from "./searchDefaults.js";
import { getImage, isMockHost, isS3Frame, referenceImage, preloadKeyframes, usesS3Host } from "./api/mediaUrls";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useTransition,
} from "react";
import Sidebar from "./components/Sidebar";
import AgentChat from "./components/AgentChat";
import { selectAgentSettings } from "./utils/agentModels";
import { getAgentStatus } from "./api/agentAPI";
import { VideoFilterProvider, VideoFilterBar, useVideoFilter } from "./components/VideoFilter";
import SearchBar from "./components/SearchBar";
import ResultToolbar from "./components/ResultToolbar";
import { DEFAULT_RESULT_VIEWS, resultViewFamily, updateResultView } from './utils/resultView';
import { ResultActionsContext } from "./components/resultActions";
import { countMaskFrames } from "./utils/objectMasks";
import ResultGrid from "./components/ResultGrid";
import DraggableQueueButton from './components/DraggableQueueButton';
import SearchDock from './components/SearchDock';
import GroupedResults from "./components/GroupedResults";
import DetailPanel from "./components/DetailPanel";
import SettingsPanel from "./components/SettingsPanel";
import ToastHost from "./components/ToastHost";
import SurroundingFramesModal from "./components/SurroundingFramesModal";
import SimilarityFramesModal from "./components/SimilarityFramesModal";
import VideoModal from "./components/VideoModal";
import PreviewVideoModal from "./components/PreviewVideoModal";
import SubmissionQueueModal from "./components/SubmissionQueueModal";
import ColorSearchModal, { ObjectLocationCanvas } from "./components/ColorSearch";
import { EMPTY_COLOR_GRID, selectedColorCells } from "./utils/colorGrid";
import { useRetrievalSearch } from "./hooks/useRetrievalSearch";
import {
  checkBackendHealth,
  getBackendConfig,
  getAvailableModels,
  getSurroundingFrames,
  similaritySearch,
  rerankResults,
  normalizeResults,
} from "./api/retrievalAPI";
import {
  blocksDresSubmission,
  fetchDresCurrentTask,
  fetchDresEvaluationsViaBackend,
  getDefaultSubmissionSettings,
  loginDresViaBackend,
  submissionVerdictKey,
  submitDresViaBackend,
} from "./api/submissionAPI";
import { adaptGodModeResult, getGodModeEndpoint, godModeSocketUrl, submitDresViaGodMode } from "./api/godmodeAPI";
import { playNotifySound } from "./utils/notifySound";
import { selectSimilarityModel } from "./utils/similarityModel";
import { SEARCH_MODE_BY_CODE } from "./config/searchModes";
import { readTimestampSeconds } from "./utils/videoKeyframes.js";

const DEFAULT_SURROUND_MODAL = Object.freeze({
  open: false,
  center: null,
  frames: [],
  loading: false,
});

const DEFAULT_SIMILAR_MODAL = Object.freeze({
  open: false,
  source: null,
  frames: [],
  loading: false,
});

function getErrorMessage(error, fallback = "Unexpected error") {
  return error?.message || String(error || fallback);
}

function focusMainComposer() {
  requestAnimationFrame(() => document.querySelector(".search-wrapper textarea")?.focus());
}

function toSubmissionItem(result, dataset) {
  const candidates = [result?.dataset, result?.collection, dataset]
    .map((value) => String(value || "").trim().toLowerCase());
  const sourceDataset = candidates.find((value) => value === "v3c" || value === "lhe" || value === "mvk") || "";
  const frameId = Number(result?.raw?.frame_idx ?? result?.frame_idx ?? result?.frame_id ?? 0);
  const timestamp = readTimestampSeconds(result);
  return {
    ...result,
    dataset: sourceDataset,
    queue_id: timestamp === null ? null : JSON.stringify([sourceDataset, String(result.video_id), Math.round(timestamp * 1000)]),
    frame_id: frameId,
    timestamp,
    image_url: result.image_url || result.raw?.image_url || "",
  };
}

function parseExplicitQuery(query) {
  const text = String(query || "");
  if (!text.trim()) return { clauses: [""], connectors: [] };
  const pieces = text.split(/\b(AND|THEN)\b/);
  const clauses = [pieces[0].trim()];
  const connectors = [];
  for (let index = 1; index < pieces.length; index += 2) {
    const clause = String(pieces[index + 1] || "").trim();
    connectors.push(pieces[index]);
    clauses.push(clause);
  }
  return { clauses: clauses.length ? clauses : [""], connectors };
}

function composeQuery(clauses, connectors = []) {
  const normalized = clauses.map((clause) => String(clause || "").trim());
  let value = normalized[0] || "";
  for (let index = 1; index < normalized.length; index += 1) {
    value += ` ${connectors[index - 1] || "AND"} ${normalized[index]}`;
  }
  return value.trim();
}

function createImageAttachment(file) {
  return {
    id: crypto.randomUUID(),
    file,
    name: file.name || "Pasted image",
    url: URL.createObjectURL(file),
  };
}

const PRELOAD_TIMEOUT_MS = 3000;
const PRELOAD_RATIO = 0.9;

// Keep the previous grid mounted while the first screen downloads.
function preloadResultImage(url) {
  if (isS3Frame(url)) return getImage(url, true);
  return new Promise(resolve => {
    const image = new Image();
    image.fetchPriority = "high";
    image.onload = () => resolve(true);
    image.onerror = () => resolve(false);
    image.src = url;
  });
}

let mockPreconnected = false;
function ensureMockS3Preconnect() {
  if (mockPreconnected || !isMockHost() || !usesS3Host() || typeof document === "undefined") return;
  mockPreconnected = true;
  for (const origin of [
    "https://video-showdown-browser.s3.ap-south-1.amazonaws.com",
    "https://s3.ap-south-1.amazonaws.com",
    "https://video-showdown-browser.s3.dualstack.ap-south-1.amazonaws.com",
    "https://s3.dualstack.ap-south-1.amazonaws.com",
  ]) {
    const link = document.createElement("link");
    link.rel = "preconnect";
    link.href = origin;
    link.crossOrigin = "anonymous";
    document.head.appendChild(link);
  }
}

async function stageResults(rows) {
  ensureMockS3Preconnect();
  const urls = new Set();
  for (const row of rows) {
    for (const frame of [row, ...(row.matched_sequence || [])]) {
      if (frame.image_url) urls.add(frame.image_url);
      if (urls.size >= PRIORITY_IMAGES) break;
    }
    if (urls.size >= PRIORITY_IMAGES) break;
  }
  if (!urls.size) return false;

  await new Promise(resolve => {
    let remaining = Math.ceil(urls.size * PRELOAD_RATIO);
    const timer = setTimeout(resolve, PRELOAD_TIMEOUT_MS);
    for (const url of urls) {
      preloadResultImage(url).then(loaded => {
        if (loaded && --remaining === 0) {
          clearTimeout(timer);
          resolve();
        }
      });
    }
  });
  return true;
}

// Image readiness is handled before commit. Animate only the first mounted viewport.
function useResultReveal(listRef, revision, mode, grouped, commit) {
  const lastCommit = useRef(commit);
  useLayoutEffect(() => {
    const list = listRef.current;
    if (lastCommit.current !== commit) {
      lastCommit.current = commit;
      list?.scrollTo({ top: 0, behavior: "instant" });
      window.scrollTo({ top: 0, behavior: "instant" });
    }
    if (!list || !revision || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const selector = grouped
      ? ".video-strip-group"
      : ".sequence-browser-entry, .result-card, .temporal-sequence-block";
    const cards = [];
    const observer = new MutationObserver(reveal);
    function reveal() {
      const bounds = list.getBoundingClientRect();
      const rows = [];
      for (const card of list.querySelectorAll(selector)) {
        if (card.parentElement.closest(selector)) continue;
        if (grouped && !card.children.length) continue;
        const rect = card.getBoundingClientRect();
        if (rect.top >= bounds.bottom) continue;
        if (!rect.height || rect.bottom <= bounds.top) continue;
        rows.push({ card, top: rect.top });
        if (rows.length >= PRIORITY_IMAGES) break;
      }
      if (!rows.length) return;
      observer.disconnect();
      let previous = -Infinity;
      let row = -1;
      for (const { card, top } of rows.sort((a, b) => a.top - b.top)) {
        if (top > previous + 2) {
          previous = top;
          row++;
        }
        card.style.setProperty("--reveal-delay", Math.min(row, 6) * 75 + "ms");
        card.classList.add("result-reveal");
        cards.push(card);
      }
    }
    observer.observe(list, { childList: true, subtree: true });
    reveal();
    const timer = setTimeout(() => observer.disconnect(), 600);
    return () => {
      clearTimeout(timer);
      observer.disconnect();
      for (const card of cards) {
        card.classList.remove("result-reveal");
        card.style.removeProperty("--reveal-delay");
      }
    };
  }, [listRef, revision, mode, grouped, commit]);
}

export default function App() {
  return <VideoFilterProvider><RetrievalApp /></VideoFilterProvider>;
}

function RetrievalApp() {
  const { activeIds, save: saveVideoFilter, setEnabled: setVideoFilterEnabled } = useVideoFilter();
  const defaultSubmission = useMemo(() => getDefaultSubmissionSettings(), []);
  const defaultGodModeEndpoint = useMemo(() => getGodModeEndpoint(), []);
  const searchIdRef = useRef(0);
  const agentControllerRef = useRef(null);
  const toastTimersRef = useRef(new Map());
  const surroundReqRef = useRef(0);
  const surroundCacheRef = useRef(new Map());
  const similarReqRef = useRef(0);
  const rerankRunRef = useRef(0);
  const resultListRef = useRef(null);
  const [resultViewport, setResultViewport] = useState(null);
  const attachResultList = useCallback((element) => {
    resultListRef.current = element;
    setResultViewport(element);
  }, []);

  const [, startNonUrgentUpdate] = useTransition();

  // ── UI state ──────────────────────────────────────────
  const [theme, setTheme] = useState("dark");
  const [previewOpen, setPreviewOpen] = useState(false);
  const [colorModalOpen, setColorModalOpen] = useState(false);
  const [objectCanvasOpen, setObjectCanvasOpen] = useState(false);
  const [objectPins, setObjectPins] = useState([]);
  const [colorGrid, setColorGrid] = useState(() => [...EMPTY_COLOR_GRID]);
  const [model, setModel] = useState("");
  const [availableModels, setAvailableModels] = useState([]);
  const [availableDatasets, setAvailableDatasets] = useState([{ key: "v3c", label: "V3C" }]);
  const [semanticModelRoles, setSemanticModelRoles] = useState({ local: null, global: null });
  const [requestedMode, setMode] = useState("text");
  const [query, setQuery] = useState("");
  const [queryClauses, setQueryClauses] = useState([""]);
  const [queryConnectors, setQueryConnectors] = useState([]);
  const [clauseImages, setClauseImages] = useState([[]]);
  const [sidebarExpanded, setSidebarExpanded] = useState(false);
  const [durationLimit, setDurationLimit] = useState(-1);
  const [fusionConfig, setFusionConfig] = useState({
    semanticModels: [],
    temporal: false,
    durationLimit: -1,
    useOcr: false,
    useAsr: false,
    weights: { semantic: 0.8, ocr: 0.1, asr: 0.1 },
    semanticLambda: 0.5,
    hasConfig: false,
  });
  const columns = 6;
  const [resultViews, setResultViews] = useState(DEFAULT_RESULT_VIEWS);
  const [selected, setSelected] = useState(null);
  const [mockServer, setMockServer] = useState(false);
  const [agentAvailable, setAgentAvailable] = useState(false);
  const [agentBusy, setAgentBusy] = useState(false);
  const [agentEpoch, setAgentEpoch] = useState(0);
  const [agentPanelOpen, setAgentPanelOpen] = useState(false);
  const [agentSettings, setAgentSettings] = useState({ provider: "antigravity", model: "", reasoningEffort: "", depth: "fast", workers: 3 });
  const [agentConnection, setAgentConnection] = useState({ models: [], checking: false });
  const [agentContextIds, setAgentContextIds] = useState([]);

  // ── Modal state ───────────────────────────────────────
  const [surroundModal, setSurroundModal] = useState(DEFAULT_SURROUND_MODAL);
  const [surroundColumns, setSurroundColumns] = useState(5);
  const [similarModal, setSimilarModal] = useState(DEFAULT_SIMILAR_MODAL);
  const [similarColumns, setSimilarColumns] = useState(5);
  const [modalOrder, setModalOrder] = useState([]);
  const [videoResult, setVideoResult] = useState(null);
  const [submissionQueue, setSubmissionQueue] = useState([]);
  const [submissionQueueOpen, setSubmissionQueueOpen] = useState(false);
  const [submissionPending, setSubmissionPending] = useState(false);
  const [submissionVerdicts, setSubmissionVerdicts] = useState({});
  const submissionLockRef = useRef(false);

  // ── Settings ─────────────────────────────────────────
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settings, setSettings] = useState({
    dataset: "v3c",
    useTranslate: true,
    topK: DEFAULT_TOP_K,
    candidateMultiplier: 5,
    submitUrl: defaultSubmission.dresUrl,
    evaluationId: defaultSubmission.evaluationId,
    username: defaultSubmission.teamId,
    password: defaultSubmission.teamPassword,
    godMode: false,
    mockGodMode: false,
    godModeEndpoint: defaultGodModeEndpoint,
  });
  const [godModeResults, setGodModeResults] = useState([]);
  const [godModeConnected, setGodModeConnected] = useState(false);

  // ── Backend ──────────────────────────────────────────
  const [backendReady, setBackendReady] = useState(false);
  const [backendStatus, setBackendStatus] = useState("Checking backend...");

  // ── DRES session ─────────────────────────────────────
  const [dres, setDres] = useState({
    loading: false,
    evaluationsLoading: false,
    sessionId: "",
    user: null,
    evaluations: [],
  });
  const currentTaskRef = useRef(null);
  const dresRequestGeneration = useRef(0);
  const taskScope = JSON.stringify([settings.submitUrl, dres.sessionId, settings.evaluationId, settings.dataset]);
  const [taskState, setTaskState] = useState({ scope: taskScope, task: null, error: "" });
  if (taskState.scope !== taskScope) {
    setTaskState({ scope: taskScope, task: null, error: "" });
    setSubmissionQueue([]);
    setSubmissionVerdicts({});
    setGodModeResults([]);
  }
  const taskError = taskState.error;
  const activeTask = taskError ? null : taskState.task;
  const activeTaskKey = taskState.task ? JSON.stringify([taskScope, taskState.task.name, taskState.task.taskType, taskState.task.dataset]) : taskScope;

  // Do not auto-select an evaluation, and never use a cached task from a
  // different selection/session. Recheck periodically and at the server on submit.
  useEffect(() => {
    let disposed = false;
    let timer;
    let lastKey = "";
    currentTaskRef.current = null;
    if (!dres.sessionId || !settings.evaluationId || !settings.submitUrl) return undefined;
    const refresh = async () => {
      try {
        const data = await fetchDresCurrentTask({ dresUrl: settings.submitUrl, sessionId: dres.sessionId, evaluationId: settings.evaluationId });
        if (disposed) return;
        const task = data.task;
        const key = JSON.stringify([settings.evaluationId, task.name, task.taskType, task.dataset]);
        if (lastKey && key !== lastKey) {
          setSubmissionQueue([]);
          setSubmissionVerdicts({});
          setGodModeResults([]);
        }
        lastKey = key;
        if (currentTaskRef.current?.key === key) currentTaskRef.current.task = task;
        else currentTaskRef.current = { scope: taskScope, key, task };
        setTaskState({ scope: taskScope, task, error: "" });
      } catch (err) {
        if (disposed) return;
        setTaskState(previous => previous.scope === taskScope ? { ...previous, error: getErrorMessage(err) } : previous);
      } finally {
        if (!disposed) timer = window.setTimeout(refresh, 5000);
      }
    };
    void refresh();
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      currentTaskRef.current = null;
    };
  }, [taskScope, dres.sessionId, settings.evaluationId, settings.submitUrl]);

  // ── Toasts ───────────────────────────────────────────
  const [toasts, setToasts] = useState([]);

  // ── Rerank state ─────────────────────────────────────
  const [reasoningEnabled, setReasoningEnabled] = useState(false);
  const [reranking, setReranking] = useState(false);
  const [rerankResultsData, setRerankResultsData] = useState(null);

  const [resultCommit, setResultCommit] = useState(0);
  const handleResultsCommit = useCallback(() => {
    rerankRunRef.current += 1;
    setReranking(false);
    setSelected(null);
    setRerankResultsData(null);
    setGodModeResults([]);
    setResultCommit(value => value + 1);
  }, []);

  // ── Search hook ──────────────────────────────────────
  const {
    results: rawResults,
    latency,
    lastQuery,
    searchMode: resultSearchMode,
    loading: retrievalLoading,
    error,
    search,
    searchMultimodal,
    searchWithFusion,
    searchByColor,
    applyExternalResults,
    cancel: cancelSearch,
    reset,
  } = useRetrievalSearch({ onCommit: handleResultsCommit, beforeCommit: stageResults });
  const loading = retrievalLoading || agentBusy;
  const normalizedAgentPoolsRef = useRef(new Map());

  const handleAgentResults = useCallback((rows, chatQuery, resultMode, poolId) => {
    let normalizedRows;
    if (poolId) {
      const cached = normalizedAgentPoolsRef.current.get(poolId);
      if (cached?.dataset === settings.dataset) {
        normalizedRows = cached.results;
        normalizedAgentPoolsRef.current.delete(poolId);
        normalizedAgentPoolsRef.current.set(poolId, cached);
      }
    }
    if (!normalizedRows) {
      normalizedRows = normalizeResults(rows, settings.dataset);
      if (poolId) {
        normalizedAgentPoolsRef.current.set(poolId, { dataset: settings.dataset, results: normalizedRows });
        while (normalizedAgentPoolsRef.current.size > 8) {
          normalizedAgentPoolsRef.current.delete(normalizedAgentPoolsRef.current.keys().next().value);
        }
      }
    }
    applyExternalResults(normalizedRows, chatQuery, resultMode === "final_picks" ? "final_picks" : "agent");
  }, [applyExternalResults, settings.dataset]);

  const handleAgentBusy = useCallback((value) => {
    setAgentBusy(value);
    if (value) {
      rerankRunRef.current += 1;
      setReranking(false);
    }
  }, []);

  const handleNewAgentChat = useCallback(() => {
    normalizedAgentPoolsRef.current.clear();
    setAgentContextIds([]);
    applyExternalResults([], "");
  }, [applyExternalResults]);

  const handleAgentConnection = useCallback((value) => {
    setAgentConnection((previous) => ({ ...previous, ...value }));
    if (value.models?.length) {
      setAgentSettings((previous) => selectAgentSettings(previous, value.models));
    }
  }, []);

  const handleStopRun = useCallback(() => {
    agentControllerRef.current?.stop();
    cancelSearch();
    searchIdRef.current += 1;
    rerankRunRef.current += 1;
    setReranking(false);
  }, [cancelSearch]);

  const baseResults = rerankResultsData ?? rawResults;
  const results = useMemo(() => {
    if (!settings.godMode) return baseResults;
    const datasetVerifiedResults = godModeResults
      .filter((item) => (item.dataset || item.collection) === settings.dataset)
      .map((item) => adaptGodModeResult(item, baseResults, resultSearchMode));
    const getKey = (item) => `${item.dataset || item.collection || settings.dataset}:${item.video_id}:${item.frame_id}`;
    const verifiedKeys = new Set(datasetVerifiedResults.map(getKey));
    return [...datasetVerifiedResults, ...baseResults.filter((item) => !verifiedKeys.has(getKey(item)))];
  }, [baseResults, godModeResults, resultSearchMode, settings.dataset, settings.godMode]);
  const filteredResults = useMemo(() => {
    if (!activeIds.length) return results;
    const allowedVideoIds = new Set(activeIds);
    return results.filter((item) => allowedVideoIds.has(item.video_id));
  }, [activeIds, results]);
  const groupOrder = useMemo(() => [...new Set(results.map((item) => item.video_id).filter(Boolean))], [results]);
  const visibleResults = filteredResults;
  const preloadRevision = useMemo(
    () => visibleResults.map(row => row.image_url || row.matched_sequence?.[0]?.image_url || row.id).join("|"),
    [visibleResults]
  );
  useEffect(() => {
    if (usesS3Host()) preloadKeyframes(visibleResults);
  }, [visibleResults]);
  const viewFamily = resultViewFamily(resultSearchMode, visibleResults);
  const grouped = resultViews[viewFamily];
  useResultReveal(resultListRef, preloadRevision, resultSearchMode, grouped, resultCommit);
  const hasResults = results.length > 0;
  const selectedId = selected?.id ?? null;

  useEffect(() => {
    if (!settings.godMode || settings.mockGodMode || !settings.godModeEndpoint || !settings.evaluationId) {
      return undefined;
    }
    let disposed = false;
    let retryTimer;
    let socket;
    const merge = (incoming) => setGodModeResults((previous) => {
      const key = (item) => JSON.stringify([item.evaluation_id, item.task_name, item.task_type, item.dataset || item.collection || settings.dataset, item.video_id, Math.round(Number(item.timestamp) * 1000)]);
      const byId = new Map(previous.map((item) => [key(item), item]));
      normalizeResults(incoming, settings.dataset).forEach((item) => byId.set(key(item), item));
      return [...byId.values()].sort((a, b) => Number(b.verified_at) - Number(a.verified_at));
    });
    const connect = () => {
      if (disposed) return;
      socket = new WebSocket(godModeSocketUrl(settings.godModeEndpoint, settings.evaluationId));
      socket.onopen = () => setGodModeConnected(true);
      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data);
          if (message.evaluation_id !== settings.evaluationId) return;
          // God Mode is scoped to the current search. Historical relay snapshots
          // belong to older queries and must not be restored after a refresh.
          const current = currentTaskRef.current;
          if (message.type === "verified_result" && message.result && current &&
              message.result.task_name === current.task.name && message.result.task_type === current.task.taskType) merge([message.result]);
        } catch { /* ignore malformed relay messages */ }
      };
      socket.onclose = () => {
        setGodModeConnected(false);
        if (!disposed) retryTimer = window.setTimeout(connect, 2000);
      };
    };
    connect();
    return () => {
      disposed = true;
      window.clearTimeout(retryTimer);
      socket?.close();
    };
  }, [settings.dataset, settings.evaluationId, settings.godMode, settings.godModeEndpoint, settings.mockGodMode]);

  useEffect(() => {
    if (!settings.godMode || !settings.mockGodMode || !baseResults.length) return undefined;
    let cursor = 0;
    const timer = window.setInterval(() => {
      const source = baseResults[cursor % baseResults.length];
      cursor += 1;
      const item = {
        ...source,
        dataset: source.dataset || source.collection || settings.dataset,
        godmode_verified: true,
        godmode_mock: true,
        evaluation_id: settings.evaluationId || "mock-evaluation",
        verified_at: Date.now() / 1000,
      };
      setGodModeResults((previous) => [item, ...previous.filter((entry) =>
        entry.video_id !== item.video_id || entry.frame_id !== item.frame_id ||
        (entry.dataset || entry.collection) !== item.dataset
      )]);
    }, 8000);
    return () => window.clearInterval(timer);
  }, [baseResults, settings.dataset, settings.evaluationId, settings.godMode, settings.mockGodMode]);

  const visualOnly = Boolean(availableDatasets.find(item => item.key === settings.dataset)?.visual_only);
  const mode = visualOnly && !["text", "temporal"].includes(requestedMode) ? "text" : requestedMode;
  const resolvedMode = useMemo(() => {
    return mode === "temporal" ||
      mode === "auto" ||
      mode === "ocr" ||
      mode === "asr" || mode === "hierarchical" ||
      mode === "fusion"
      || mode === "color"
      ? mode
      : "semantic";
  }, [mode]);

  const isHeavyDataset = visibleResults.length >= 120;

  const rootClassName = useMemo(() => {
    const themeClass = theme === "dark" ? "theme-dark" : "theme-light";
    return `${themeClass}${isHeavyDataset ? " performance-mode" : ""}`;
  }, [theme, isHeavyDataset]);

  const handleQueryChange = useCallback((nextQuery) => {
    const value = String(nextQuery ?? "");
    const { clauses: nextClauses, connectors: nextConnectors } = parseExplicitQuery(value);
    setQuery(value);
    setQueryClauses(nextClauses);
    setQueryConnectors(nextConnectors);
    setClauseImages((previous) => {
      previous.slice(nextClauses.length).flat().forEach((item) => URL.revokeObjectURL(item.url));
      return nextClauses.map((_, index) => previous[index] ?? []);
    });
  }, []);

  const handleComposeSuggestion = useCallback((text, { frameIds = [] } = {}) => {
    handleQueryChange(text);
    setAgentContextIds(frameIds);
    setReasoningEnabled(true);
    focusMainComposer();
  }, [handleQueryChange]);

  const handleAgentAccepted = useCallback(() => {
    handleQueryChange("");
    setAgentContextIds([]);
    setClauseImages((previous) => {
      previous.flat().forEach((item) => URL.revokeObjectURL(item.url));
      return [[]];
    });
  }, [handleQueryChange]);

  const handleModeChange = useCallback((nextMode) => {
    if (visualOnly && !["text", "temporal"].includes(nextMode)) return;
    setMode(nextMode);
  }, [visualOnly]);

  useEffect(() => {
    const handleSearchModeShortcut = (event) => {
      if (!event.ctrlKey || event.altKey || event.metaKey || event.shiftKey || event.repeat) return;

      const nextMode = SEARCH_MODE_BY_CODE[event.code]?.key;
      if (!nextMode) return;

      event.preventDefault();
      handleModeChange(nextMode);
    };

    window.addEventListener("keydown", handleSearchModeShortcut);
    return () => window.removeEventListener("keydown", handleSearchModeShortcut);
  }, [handleModeChange]);

  const handleInlineClauseChange = useCallback((clauseIndex, value) => {
    const pieces = String(value ?? "").split(/\b(AND|THEN)\b/);
    const typedConnectors = [];
    const typedClauses = [pieces[0]];
    for (let index = 1; index < pieces.length; index += 2) {
      typedConnectors.push(pieces[index]);
      typedClauses.push(pieces[index + 1] || "");
    }

    if (!typedConnectors.length) {
      const previousConnector = queryConnectors[clauseIndex - 1];
      const followsVisibleConnector = clauseIndex > 0 && !(
        previousConnector === "AND" && (clauseImages[clauseIndex - 1] || []).length > 0
      );
      const normalizedValue = followsVisibleConnector && !String(queryClauses[clauseIndex] || "").trim()
        ? String(value ?? "").trimStart()
        : value;
      const next = queryClauses.map((clause, index) => index === clauseIndex ? normalizedValue : clause);
      setQueryClauses(next);
      setQuery(composeQuery(next, queryConnectors));
      return;
    }

    // Spaces around a connector belong to layout, not either text fragment.
    const normalizedTypedClauses = typedClauses.map((clause, index) => {
      if (index === 0) return clause.trimEnd();
      if (index === typedClauses.length - 1) return clause.trimStart();
      return clause.trim();
    });
    const nextClauses = [
      ...queryClauses.slice(0, clauseIndex),
      ...normalizedTypedClauses,
      ...queryClauses.slice(clauseIndex + 1),
    ];
    const nextConnectors = [
      ...queryConnectors.slice(0, clauseIndex),
      ...typedConnectors,
      ...queryConnectors.slice(clauseIndex),
    ];
    const currentImages = clauseImages[clauseIndex] || [];
    const splitImages = normalizedTypedClauses.map((_, index) =>
      index === normalizedTypedClauses.length - 1 ? currentImages : []
    );
    const nextImages = [
      ...clauseImages.slice(0, clauseIndex),
      ...splitImages,
      ...clauseImages.slice(clauseIndex + 1),
    ];

    setQueryClauses(nextClauses);
    setQueryConnectors(nextConnectors);
    setClauseImages(nextImages);
    setQuery(composeQuery(nextClauses, nextConnectors));
  }, [clauseImages, queryClauses, queryConnectors]);

  // ── Toast helpers ────────────────────────────────────
  const dismissToast = useCallback((id) => {
    const timer = toastTimersRef.current.get(id);
    if (timer) clearTimeout(timer);
    toastTimersRef.current.delete(id);
    setToasts((prev) => prev.filter((toast) => toast.id !== id));
  }, []);

  const pushToast = useCallback(
    (type, title, message = "") => {
      const id = crypto.randomUUID();
      setToasts((prev) => [...prev, { id, type, title, message }]);
      playNotifySound(type);

      const timer = setTimeout(() => dismissToast(id), 3200);
      toastTimersRef.current.set(id, timer);
    },
    [dismissToast]
  );

  const handleInsertClauseImages = useCallback((clauseIndex, offset, files) => {
    const accepted = Array.from(files || []).filter((file) => file.type.startsWith("image/"));
    if (!accepted.length) return false;

    const index = Math.max(0, Math.min(Number(clauseIndex) || 0, queryClauses.length - 1));
    if (accepted.length + clauseImages.flat().length > 6) {
      pushToast('warning', 'Too many images', 'Attach at most 6 reference images');
      return false;
    }
    const attachments = accepted.map(createImageAttachment);
    setClauseImages(previous => previous.map((items, i) => i === index ? [...items, ...attachments] : items));
    return true;
  }, [clauseImages, queryClauses, pushToast]);

  const handleRemoveClauseImage = useCallback((clauseIndex, imageId) => {
    setClauseImages((previous) => previous.map((items, index) => {
      if (index !== clauseIndex) return items;
      const removed = items.find((item) => item.id === imageId);
      if (removed) URL.revokeObjectURL(removed.url);
      return items.filter((item) => item.id !== imageId);
    }));
  }, []);

  const searchBarProps = useMemo(
    () => ({
      query,
      theme,
      model,
      mode,
      loading,
      visualOnly,
      disabled: !backendReady,
      durationLimit,
      reasoningEnabled,
      agentAvailable,
      contextFrameCount: agentContextIds.length,
      colorSelectionCount: selectedColorCells(colorGrid).length,
      onClearContext: () => setAgentContextIds([]),
      onStop: handleStopRun,
      agentConfig: {
        ...agentSettings,
        ...agentConnection,
        onModelChange: (model) => setAgentSettings((previous) => selectAgentSettings({ ...previous, model }, agentConnection.models || [])),
        onDepthChange: (depth) => setAgentSettings(previous => ({ ...previous, depth })),
        onEffortChange: (reasoningEffort) => setAgentSettings((previous) => ({ ...previous, reasoningEffort })),
      },
      availableModels,
      semanticModelRoles,
      fusionConfig,
      queryClauses,
      queryConnectors,
      clauseImages,
      onModelChange: setModel,
      onModeChange: handleModeChange,
      onQueryChange: handleQueryChange,
      onInlineClauseChange: handleInlineClauseChange,
      onInsertClauseImages: handleInsertClauseImages,
      onOpenColorSearch: () => setColorModalOpen(true),
      onOpenObjectSearch: () => setObjectCanvasOpen(true),
      onRemoveClauseImage: handleRemoveClauseImage,
      onDurationLimitChange: setDurationLimit,
      onReasoningToggle: (value) => {
        setReasoningEnabled(value);
        if (value) { setSidebarExpanded(true); setAgentPanelOpen(true); agentControllerRef.current?.refresh(); }
      },
      onFusionConfigChange: setFusionConfig,
    }),
    [visualOnly, query, theme, model, mode, loading, backendReady, durationLimit, reasoningEnabled, agentAvailable, agentSettings, agentConnection, agentContextIds.length, colorGrid, handleStopRun, availableModels, semanticModelRoles, fusionConfig, queryClauses, queryConnectors, clauseImages, handleModeChange, handleQueryChange, handleInlineClauseChange, handleInsertClauseImages, handleRemoveClauseImage]
  );

  // ── Bootstrap ────────────────────────────────────────
  useEffect(() => {
    let alive = true;

    async function bootstrap() {
      try {
        await checkBackendHealth();
        const config = await getBackendConfig();

        if (!alive) return;
        setMockServer(Boolean(config.mock));
        setAgentAvailable(false);
        getAgentStatus().then((agentStatus) => {
          if (alive) {
            const status = agentStatus.antigravity ?? agentStatus.codex;
            setAgentAvailable(Boolean(status?.available));
            handleAgentConnection({ ...status, checking: false });
          }
        }).catch(() => { if (alive) setAgentAvailable(false); });
        setSemanticModelRoles(config.semantic_model_roles || { local: null, global: null });
        if (Array.isArray(config.datasets?.available)) setAvailableDatasets(config.datasets.available);

        setSettings((prev) => ({
          ...prev,
          dataset: config.datasets?.default ?? prev.dataset,
          topK: config.search?.default_top_k ?? prev.topK,
          candidateMultiplier:
            config.search?.candidate_multiplier ?? prev.candidateMultiplier,
          useTranslate: config.translate?.enabled_default ?? prev.useTranslate,
        }));

        const configuredModels = Array.isArray(config.available_models)
          ? config.available_models
          : [];
        const configuredDefaultModel = config.model?.key || config.search?.default_model_key;
        if (configuredModels.length > 0) {
          setAvailableModels(configuredModels);
          setModel(
            configuredModels.includes(configuredDefaultModel)
              ? configuredDefaultModel
              : configuredModels[0]
          );
        } else if (configuredDefaultModel) {
          setModel(configuredDefaultModel);
        }

        try {
          const models = await getAvailableModels(config.datasets?.default ?? "v3c");
          if (alive && Array.isArray(models) && models.length > 0) {
            setAvailableModels(models);
            setModel((prev) => (models.includes(prev) ? prev : (models.includes(configuredDefaultModel) ? configuredDefaultModel : models[0])));
          }
        } catch (modelsErr) {
          console.warn("[bootstrap] getAvailableModels failed:", modelsErr);
        }

        setBackendReady(true);
        setBackendStatus(config.mock ? "Mock backend connected · random dataset images" : "Backend connected");
      } catch (err) {
        if (!alive) return;
        setBackendReady(false);
        setBackendStatus(getErrorMessage(err, "Backend disconnected"));
      }
    }

    bootstrap();

    return () => {
      alive = false;
    };
  }, [handleAgentConnection]);

  useEffect(() => {
    const toastTimers = toastTimersRef.current;
    return () => {
      for (const timer of toastTimers.values()) {
        clearTimeout(timer);
      }
      toastTimers.clear();
    };
  }, []);

  const handleColorSearch = useCallback(async () => {
    const cells = selectedColorCells(colorGrid);
    if (!cells.length || loading || !backendReady) return;
    setMode("color");
    try {
      await searchByColor({ dataset: settings.dataset, cells, topK: settings.topK });
      setColorModalOpen(false);
    } catch (err) {
      pushToast("warning", "Color search failed", getErrorMessage(err));
    }
  }, [backendReady, colorGrid, loading, pushToast, searchByColor, settings.dataset, settings.topK]);

  // ── Stable UI handlers ───────────────────────────────
  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  const handleOpenSettings = useCallback(() => {
    setSettingsOpen((previous) => !previous);
  }, []);

  const handleCloseSettings = useCallback(() => {
    setSettingsOpen(false);
  }, []);

  const handleGroupedChange = useCallback((value) => {
    setResultViews(previous => updateResultView(previous, viewFamily, value));
  }, [viewFamily]);

  const handleSelectResult = useCallback((result) => {
    startNonUrgentUpdate(() => {
      setSelected(result);
    });
  }, []);

  const handleCloseDetail = useCallback(() => {
    startNonUrgentUpdate(() => {
      setSelected(null);
    });
  }, []);

  // ── Main actions ─────────────────────────────────────
  const handleReset = useCallback(() => {
    normalizedAgentPoolsRef.current.clear();
    setObjectPins([]);
    setObjectCanvasOpen(false);
    setAgentEpoch((value) => value + 1);
    setAgentBusy(false);
    setAgentContextIds([]);
    searchIdRef.current += 1;
    rerankRunRef.current += 1;
    surroundReqRef.current += 1;
    similarReqRef.current += 1;

    reset();
    setGodModeResults([]);
    setSelected(null);
    setSurroundModal(DEFAULT_SURROUND_MODAL);
    setSimilarModal(DEFAULT_SIMILAR_MODAL);
    setModalOrder([]);
    setVideoResult(null);
    setRerankResultsData(null);
    setReranking(false);
    setQuery("");
    setQueryClauses([""]);
    setQueryConnectors([]);
    setClauseImages((previous) => {
      previous.flat().forEach((item) => URL.revokeObjectURL(item.url));
      return [[]];
    });
  }, [reset]);

  const handleSettingsChange = useCallback((nextSettings) => {
    const accountChanged = nextSettings.submitUrl !== settings.submitUrl || nextSettings.username !== settings.username || nextSettings.password !== settings.password;
    if (accountChanged || nextSettings.evaluationId !== settings.evaluationId || nextSettings.dataset !== settings.dataset) {
      currentTaskRef.current = null;
    }
    if (accountChanged) {
      dresRequestGeneration.current += 1;
      setDres({ loading: false, evaluationsLoading: false, sessionId: "", user: null, evaluations: [] });
      nextSettings = { ...nextSettings, evaluationId: "" };
    }
    if (nextSettings.dataset !== settings.dataset) {
      saveVideoFilter([]);
      setVideoFilterEnabled(false);
      setAgentContextIds([]);
      setColorGrid([...EMPTY_COLOR_GRID]);
      setPreviewOpen(false);
      setColorModalOpen(false);
      setObjectCanvasOpen(false);
    }
    setSettings(nextSettings);
  }, [saveVideoFilter, setVideoFilterEnabled, settings.dataset, settings.evaluationId, settings.submitUrl, settings.username, settings.password]);

  const handleCycleDataset = useCallback(() => {
    if (availableDatasets.length <= 1) return;
    const currentIndex = availableDatasets.findIndex((item) => item.key === settings.dataset);
    const next = availableDatasets[(currentIndex + 1) % availableDatasets.length];
    if (next && next.key !== settings.dataset) {
      handleSettingsChange({ ...settings, dataset: next.key });
    }
  }, [availableDatasets, handleSettingsChange, settings]);

  const handleSearch = useCallback(
    async (payload) => {
      const query = typeof payload === "string" ? payload : payload?.query;
      const cleanQuery = String(query || "").trim();

      const hasImages = clauseImages.some((items) => items.length > 0);
      if ((payload?.searchMode || resolvedMode) === "color" && !(payload?.reasoning ?? reasoningEnabled)) {
        await handleColorSearch();
        return;
      }
      const isReasoning = payload?.reasoning ?? reasoningEnabled;
      if ((!cleanQuery && !hasImages && !(isReasoning && agentContextIds.length)) || (loading && !isReasoning) || !backendReady) return;

      if (isReasoning) {
        if (!agentAvailable) {
          pushToast("warning", "Assistant unavailable", "Antigravity CLI is not ready. Check the agent status endpoint and sign in with `agy` on the backend host.");
          return;
        }
        await agentControllerRef.current?.send(cleanQuery, {
          files: clauseImages.flat().map((item) => item.file),
          frameIds: agentContextIds,
          searchMode: "auto",
          colorCells: selectedColorCells(colorGrid),
        });
        return;
      }

      // Keep the current result pool visible until a new response arrives.
      const searchId = ++searchIdRef.current;
      rerankRunRef.current += 1;
      setReranking(false);

      const searchMode =
        typeof payload === "object" && payload?.searchMode
          ? payload.searchMode
          : resolvedMode;

      const nextDurationLimit =
        typeof payload === "object" && payload?.durationLimit !== undefined
          ? Number(payload.durationLimit)
          : searchMode === "temporal"
            ? Number(durationLimit)
            : -1;

      try {
        if (hasImages) {
          if (!["semantic", "temporal", "auto"].includes(searchMode)) {
            pushToast("warning", "Images are not supported in this mode", "Use Semantic, Temporal, or Auto for image queries. OCR, ASR, and Fusion support text queries only.");
            return;
          }
          await searchMultimodal({
            dataset: settings.dataset,
            query: cleanQuery,
            clauses: queryClauses,
            queryConnectors,
            clauseImages,
            topK: settings.topK,
            candidateMultiplier: settings.candidateMultiplier,
            useSplit: true,
            useTranslate: settings.useTranslate,
            searchMode,
            modelKey: model,
            durationLimit: nextDurationLimit,
          });
        } else if (searchMode === "fusion") {
          const cfg = (typeof payload === "object" && payload?.fusionConfig) || fusionConfig;
          if (!cfg?.hasConfig) {
            pushToast("warning", "Fusion is not configured", "Open Fusion settings and select at least one model or method before searching.");
            return;
          }
          await searchWithFusion({
            dataset: settings.dataset,
            query: cleanQuery,
            topK: settings.topK,
            candidateMultiplier: settings.candidateMultiplier,
            useSplit: true,
            useTranslate: settings.useTranslate,
             fusionConfig: cfg,
             reasoning: false,
          });
        } else {
          await search({
            dataset: settings.dataset,
            query: cleanQuery,
            topK: settings.topK,
            candidateMultiplier: settings.candidateMultiplier,
            useSplit: true,
            useTranslate: settings.useTranslate,
            searchMode,
            direction: payload?.direction || "top_down",
            modelKey: model,
            durationLimit: nextDurationLimit,
             reasoning: false,
          });
        }
      } catch (err) {
        if (err?.name === "AbortError" || err?.name === "StaleSearchError") {
          return;
        }
        if (searchId !== searchIdRef.current) return;
        console.error(err);
        pushToast("warning", "Search failed", getErrorMessage(err));
      }
    },
    [agentAvailable, agentContextIds, reasoningEnabled, colorGrid, handleColorSearch, backendReady, clauseImages, durationLimit, fusionConfig, loading, model, pushToast, queryClauses, queryConnectors, resolvedMode, search, searchMultimodal, searchWithFusion, settings]
  );

  const handleRerank = useCallback(async () => {
    if (loading || reranking || !lastQuery || !visibleResults.length) return;
    const runId = ++rerankRunRef.current;
    setReranking(true);
    try {
      const data = await rerankResults({
        dataset: settings.dataset, results: visibleResults, query: lastQuery,
        searchMode: resultSearchMode, topK: visibleResults.length,
      });
      if (runId !== rerankRunRef.current) return;
      if (data.rerankStatus === "fallback") {
        pushToast("warning", "Rerank unavailable", "The original order has been preserved.");
        return;
      }
      setRerankResultsData(data.results);
    } catch (err) {
      if (runId === rerankRunRef.current) pushToast("warning", "Rerank failed", getErrorMessage(err));
    } finally {
      if (runId === rerankRunRef.current) setReranking(false);
    }
  }, [loading, reranking, lastQuery, visibleResults, settings.dataset, resultSearchMode, pushToast]);

  const handleOpenSurroundingImages = useCallback(
    async (result) => {
      if (!result) return;

      const reqId = ++surroundReqRef.current;
      const dataset = result.dataset || result.collection || settings.dataset;
      const cacheKey = `${dataset}:${result.video_id}`;
      const cached = surroundCacheRef.current.get(cacheKey);

      setModalOrder((prev) => [...prev.filter((x) => x !== "surround"), "surround"]);
      setSurroundModal({
        open: true,
        center: { ...result },
        frames: cached || [result],
        loading: !cached,
      });

      if (cached) return;

      try {
        const frames = await getSurroundingFrames(dataset, result.video_id, result.frame_id, 10, { allFrames: true });

        if (reqId !== surroundReqRef.current) return;
        surroundCacheRef.current.set(cacheKey, frames);
        if (surroundCacheRef.current.size > 6) {
          surroundCacheRef.current.delete(surroundCacheRef.current.keys().next().value);
        }

        setSurroundModal({
          open: true,
          center: result,
          frames,
          loading: false,
        });
      } catch (err) {
        if (reqId !== surroundReqRef.current) return;

        console.error(err);
        setSurroundModal({
          open: true,
          center: result,
          frames: [result],
          loading: false,
        });
        pushToast("warning", "Surrounding frames failed", getErrorMessage(err));
      }
    },
    [pushToast, settings.dataset]
  );

  const handleSimilaritySearch = useCallback(
    async (result) => {
      if (!result) return;

      const reqId = ++similarReqRef.current;

      setModalOrder((prev) => [...prev.filter((x) => x !== "similar"), "similar"]);
      setSimilarModal({
        open: true,
        source: result,
        frames: [],
        loading: true,
      });

      try {
        const selectedFusionModels = (fusionConfig?.semanticModels ?? []).map(({ key }) => key);
        const similarityModelKey = selectSimilarityModel(result, selectedFusionModels, availableModels, model);
        const data = await similaritySearch({
          dataset: result.dataset || result.collection || settings.dataset,
          videoIds: result.godmode_verified ? [] : activeIds,
          videoId: result.video_id,
          frameId: result.frame_id,
          topK: settings.topK,
          modelKey: similarityModelKey,
        });

        if (reqId !== similarReqRef.current) return;

        setSimilarModal({
          open: true,
          source: result,
          frames: data.results ?? [],
          loading: false,
        });
      } catch (err) {
        if (reqId !== similarReqRef.current) return;

        console.error(err);
        setSimilarModal({
          open: true,
          source: result,
          frames: [],
          loading: false,
        });
        pushToast("warning", "Similarity search failed", getErrorMessage(err));
      }
    },
    [activeIds, availableModels, fusionConfig, model, pushToast, settings.dataset, settings.topK]
  );

  const handleDresLogin = useCallback(async () => {
    const generation = ++dresRequestGeneration.current;
    currentTaskRef.current = null;
    setDres((prev) => ({ ...prev, loading: true, sessionId: "", evaluations: [], user: null }));

    try {
      const data = await loginDresViaBackend({
        dresUrl: settings.submitUrl,
        username: settings.username,
        password: settings.password,
      });

      if (generation !== dresRequestGeneration.current) return;
      const evaluations = Array.isArray(data.evaluations) ? data.evaluations : [];
      setDres({
        loading: false,
        evaluationsLoading: false,
        sessionId: data.session_id,
        user: data.user ?? null,
        evaluations,
      });

      setSettings((prev) => ({
        ...prev,
        evaluationId: evaluations.some(ev => ev.id === prev.evaluationId && ev.status === "ACTIVE") ? prev.evaluationId : "",
      }));
      pushToast(
        "correct",
        "DRES logged in",
        "Select an active evaluation in Settings."
      );
    } catch (err) {
      if (generation !== dresRequestGeneration.current) return;
      setDres((prev) => ({ ...prev, loading: false }));
      pushToast("warning", "DRES login failed", getErrorMessage(err));
    }
  }, [pushToast, settings.password, settings.submitUrl, settings.username]);

  const handleDresRefreshEvaluations = useCallback(async () => {
    if (!dres.sessionId || !settings.submitUrl) return;
    const generation = dresRequestGeneration.current;
    setDres((prev) => ({ ...prev, evaluationsLoading: true }));
    try {
      const data = await fetchDresEvaluationsViaBackend({
        dresUrl: settings.submitUrl,
        sessionId: dres.sessionId,
      });
      if (generation !== dresRequestGeneration.current) return;
      const evaluations = Array.isArray(data.evaluations) ? data.evaluations : [];
      setDres((prev) => ({ ...prev, evaluationsLoading: false, evaluations }));
      setSettings((prev) => {
        if (prev.evaluationId && evaluations.some((ev) => ev.id === prev.evaluationId && ev.status === "ACTIVE")) {
          return prev;
        }
        return { ...prev, evaluationId: "" };
      });
      pushToast("correct", "Evaluations updated", `${evaluations.length} evaluation(s) loaded.`);
    } catch (err) {
      if (generation !== dresRequestGeneration.current) return;
      setDres((prev) => ({ ...prev, evaluationsLoading: false }));
      pushToast("warning", "Refresh failed", getErrorMessage(err));
    }
  }, [dres.sessionId, pushToast, settings.submitUrl]);

  const handleDresLogout = useCallback(() => {
    dresRequestGeneration.current += 1;
    setDres({
      loading: false,
      evaluationsLoading: false,
      sessionId: "",
      user: null,
      evaluations: [],
    });
    setSettings(prev => ({ ...prev, evaluationId: "" }));
    currentTaskRef.current = null;
    pushToast("pending", "DRES session cleared");
  }, [pushToast]);

  const handleQueueResult = useCallback((result) => {
    if (!result?.video_id) return;
    if (!activeTask?.mode) {
      pushToast("warning", "No active supported DRES task", "Log in and select an evaluation first.");
      return;
    }
    const item = toSubmissionItem(result, result.dataset || result.collection || settings.dataset);
    if (item.timestamp === null) {
      pushToast("warning", "Cannot queue candidate", "Choose a valid timestamp in the video player.");
      return;
    }
    if (item.dataset !== settings.dataset || (activeTask.dataset && item.dataset !== activeTask.dataset)) {
      pushToast("warning", "Cannot queue candidate", "Choose a candidate from the active dataset.");
      return;
    }
    if (blocksDresSubmission(submissionVerdicts[item.queue_id])) {
      pushToast("warning", "Already submitted", "Review the previous verdict before submitting again.");
      return;
    }
    if (submissionQueue.some((queued) => queued.queue_id === item.queue_id)) {
      pushToast("pending", "Already in queue", `${item.video_id} is already queued.`);
      return;
    }
    setSubmissionQueue((previous) => previous.some(queued => queued.queue_id === item.queue_id) ? previous : [...previous, item]);
    pushToast("correct", "Added to queue successfully", `${item.video_id} · ${item.timestamp.toFixed(2)}s`);
  }, [activeTask, pushToast, settings.dataset, submissionQueue, submissionVerdicts]);

  // Model indexes are isolated per physical dataset. Refresh the selector on
  // every dataset switch and discard selections that do not exist there.
  useEffect(() => {
    if (!backendReady) return undefined;
    let alive = true;

    getAvailableModels(settings.dataset)
      .then((models) => {
        if (!alive) return;
        const nextModels = Array.isArray(models) ? models : [];
        setAvailableModels(nextModels);
        setModel((previous) => nextModels.includes(previous) ? previous : (nextModels[0] || ""));
        setFusionConfig((previous) => {
          const semanticModels = previous.semanticModels.filter(({ key }) => nextModels.includes(key));
          if (semanticModels.length === previous.semanticModels.length) return previous;
          return {
            ...previous,
            semanticModels,
            hasConfig: semanticModels.length > 0 || previous.useOcr || previous.useAsr,
          };
        });
      })
      .catch((modelsError) => {
        if (!alive) return;
        console.warn(`[models] ${settings.dataset}:`, modelsError);
        setAvailableModels([]);
        setModel("");
      });

    return () => { alive = false; };
  }, [backendReady, settings.dataset]);

  const handleSubmitResult = useCallback(
    async ({ task, item, answer }) => {
      if (submissionLockRef.current) return null;
      const context = currentTaskRef.current;
      if (!context || context.scope !== taskScope || !activeTask?.mode || task !== activeTask.mode) {
        pushToast("warning", "Cannot submit", "Choose an evaluation and wait for its current task.");
        return null;
      }
      if (task !== "qa" && readTimestampSeconds(item) === null) {
        pushToast("warning", "Cannot submit", "Choose a valid timestamp in the video player.");
        return null;
      }
      if (item && (item.dataset !== settings.dataset || (activeTask.dataset && item.dataset !== activeTask.dataset))) {
        pushToast("warning", "Cannot submit", "Select a valid candidate from the active dataset.");
        return null;
      }
      if (task === "qa" && !String(answer || "").trim()) return null;
      const verdictKey = submissionVerdictKey(item, answer);
      if (blocksDresSubmission(submissionVerdicts[verdictKey])) {
        pushToast("warning", "Already submitted", "Review the previous verdict before submitting again.");
        return null;
      }
      if (settings.godMode && !settings.godModeEndpoint) {
        pushToast("warning", "Cannot submit", "The God Mode endpoint is not configured.");
        return null;
      }
      const request = {
        dresUrl: settings.submitUrl,
        sessionId: dres.sessionId,
        evaluationId: settings.evaluationId,
        expectedTaskName: activeTask.name,
        expectedTaskType: activeTask.taskType,
        task,
        items: task === "qa" ? [] : [item],
        answer: task === "qa" ? answer : null,
      };
      submissionLockRef.current = true;
      setSubmissionPending(true);
      let verdict;
      try {
        verdict = settings.godMode
          ? await submitDresViaGodMode({ ...request, endpoint: settings.godModeEndpoint })
          : await submitDresViaBackend(request);
      } catch (err) {
        verdict = { status: "error", message: getErrorMessage(err), submissionState: err.submissionState, refreshTask: err.refreshTask };
      } finally {
        submissionLockRef.current = false;
        setSubmissionPending(false);
      }
      if (currentTaskRef.current !== context) return null;
      const tone = ["correct", "wrong", "pending"].includes(verdict.status) ? verdict.status : "warning";
      pushToast(tone, `${task.toUpperCase()} · ${verdict.status}`, item ? `${item.video_id}: ${verdict.message || verdict.status}` : verdict.message);
      if (verdict.relay_error) pushToast("warning", "God Mode relay", verdict.relay_error);
      if (verdict.refreshTask) {
        currentTaskRef.current = null;
        setTaskState({ scope: taskScope, task: null, error: verdict.message });
        setSubmissionQueue([]);
        void handleDresRefreshEvaluations();
        return null;
      }
      setSubmissionVerdicts(previous => ({ ...previous, [verdictKey]: verdict }));
      if (item && verdict.verified_result && verdict.status === "correct") {
        const verified = normalizeResults([verdict.verified_result], settings.dataset)[0];
        setGodModeResults(previous => [verified, ...previous.filter(result => result.id !== verified.id)]);
      }
      return verdict;
    },
    [activeTask, taskScope, dres.sessionId, handleDresRefreshEvaluations, pushToast, settings, submissionVerdicts]
  );

  const handleResultAction = useCallback((result, action = "submit") => {
    if (!result?.video_id) return;
    if (action === "queue") {
      handleQueueResult(result);
      return;
    }
    if (activeTask?.mode === "qa") {
      setSubmissionQueueOpen(true);
      return;
    }
    if (!activeTask?.mode) {
      pushToast("warning", "No active supported DRES task", "Log in and select an evaluation first.");
      return;
    }
    const item = toSubmissionItem(result, result.dataset || result.collection || settings.dataset);
    void handleSubmitResult({ task: activeTask.mode, item });
  }, [activeTask, handleQueueResult, handleSubmitResult, pushToast, settings.dataset]);

  const closeAllModals = useCallback(() => {
    surroundReqRef.current += 1;
    similarReqRef.current += 1;

    setSurroundModal(DEFAULT_SURROUND_MODAL);
    setSimilarModal(DEFAULT_SIMILAR_MODAL);
    setVideoResult(null);
    setModalOrder([]);
  }, []);

  const handlePlayResult = useCallback((result) => {
    if (!result) return;
    setVideoResult(result);
    setModalOrder((prev) => [...prev.filter((x) => x !== "video"), "video"]);
  }, []);

  const handleRefine = useCallback(async result => {
    try {
      const blob = await referenceImage(result.image_url);
      const original = result.frame_name || `${result.video_id}-${result.frame_id}.jpg`;
      const name = blob.type === "image/webp" ? original.replace(/\.[^.]+$/, "") + ".webp" : original;
      if (!handleInsertClauseImages(0, 0, [new File([blob], name, { type: blob.type || 'image/jpeg' })])) return;
      if (!reasoningEnabled) setMode('text');
      closeAllModals();
      setPreviewOpen(false);
      setSelected(null);
      focusMainComposer();
    } catch (error) { pushToast('warning', 'Cannot attach keyframe', error.message); }
  }, [closeAllModals, handleInsertClauseImages, pushToast, reasoningEnabled]);
  const [showBoxes, setShowBoxes] = useState(false);
  const hasBoxes = useMemo(() => countMaskFrames(visibleResults) > 0, [visibleResults]);
  const resultActions = useMemo(() => ({ onRefine: handleRefine, showBoxes,
    onSimilaritySearch: handleSimilaritySearch, onSurroundingImages: handleOpenSurroundingImages }),
    [handleRefine, handleSimilaritySearch, handleOpenSurroundingImages, showBoxes]);
  const videoSearchOptions = { modelKey: model, searchTopK: Number(settings.topK),
    candidateMultiplier: settings.candidateMultiplier, useTranslate: settings.useTranslate };

  function modalLayer(name) {
    const index = modalOrder.indexOf(name);
    return index < 0 ? 0 : index + 1;
  }

  useEffect(() => {
    // Covered players must not keep decoding and updating their React tree.
    const pauseCovered = () => {
      const overlays = [...document.querySelectorAll('.surround-modal-backdrop, .video-modal-backdrop, .submission-queue-backdrop')];
      const top = overlays.sort((a, b) => Number(getComputedStyle(b).zIndex) - Number(getComputedStyle(a).zIndex))[0];
      if (top) document.querySelectorAll('video').forEach(video => {
        if (!top.contains(video) && !video.paused) video.pause();
      });
    };
    pauseCovered();
    document.addEventListener('play', pauseCovered, true);
    return () => document.removeEventListener('play', pauseCovered, true);
  }, [modalOrder, submissionQueueOpen]);

  return (
    <ResultActionsContext.Provider value={resultActions}>
    <div className={rootClassName}>
      <div className="ambient-bg" />

      <div className={`app-root ${sidebarExpanded || agentPanelOpen ? "sidebar-is-expanded" : ""}`}>
        {mockServer && <div className="mock-server-banner"><strong>MOCK SERVER</strong><span>Random {settings.dataset.toUpperCase()} images · simulated ranking</span></div>}
        <Sidebar
          onOpenChat={() => { setSidebarExpanded(true); setAgentPanelOpen(true); agentControllerRef.current?.refresh(); }}
          theme={theme}
          expanded={sidebarExpanded || agentPanelOpen}
          chatOpen={agentPanelOpen}
          chatAvailable={agentAvailable}
          onCloseChat={() => setAgentPanelOpen(false)}
          onToggleExpanded={() => { setAgentPanelOpen(false); setSidebarExpanded((value) => !value); }}
          onToggleTheme={handleToggleTheme}
          onReset={handleReset}
          onOpenSettings={handleOpenSettings}
          onOpenPreview={() => setPreviewOpen(true)}
        >
          {agentAvailable && <AgentChat ref={agentControllerRef} key={`${settings.dataset}-${agentEpoch}-${agentSettings.provider}-${agentSettings.model}`} dataset={settings.dataset}
            topK={settings.topK} videoIds={activeIds} enabled={backendReady && !retrievalLoading}
            provider={agentSettings.provider} model={agentSettings.model} workers={agentSettings.workers}
            depth={agentSettings.depth} reasoningEffort={agentSettings.reasoningEffort}
            open={agentPanelOpen} onOpenChange={(open) => { setSidebarExpanded(true); setAgentPanelOpen(open); }} onConnection={handleAgentConnection}
            onCompose={handleComposeSuggestion} onAccepted={handleAgentAccepted}
            onResults={handleAgentResults} onBusyChange={handleAgentBusy} onNewChat={handleNewAgentChat} />}
        </Sidebar>

        <main className={hasResults ? "main-layout has-results" : "main-layout is-home"}>
          <VideoFilterBar key={settings.dataset} dataset={settings.dataset} />
          {!hasResults && (
            <section className="home-panel">
              <div className="backend-status">
                <span className={backendReady ? "backend-dot connected" : "backend-dot"} />
                {backendStatus}
              </div>

              <h1 className="main-title">Find the moment.</h1>

              <SearchBar {...searchBarProps} onSearch={handleSearch} />
            </section>
          )}

          {hasResults && (
            <>
              <section className="display-area">
                <div className="results-header">
                    <ResultToolbar
                      model={model}
                      latency={latency}
                      grouped={grouped}
                      sequenceView={viewFamily === 'sequences'}
                      finalPicks={viewFamily === 'picks'}
                      onGroupedChange={handleGroupedChange}
                      dataset={settings.dataset}
                      availableDatasets={availableDatasets}
                      onCycleDataset={handleCycleDataset}
                      topK={settings.topK}
                      onTopKChange={(value) => handleSettingsChange({ ...settings, topK: value })}
                      onRerank={handleRerank}
                      reranking={reranking}
                      canRerank={Boolean(lastQuery && visibleResults.length && !visibleResults.some(item => item.matched_sequence?.length))}
                      rerankDisabled={loading}
                      hasBoxes={hasBoxes}
                      showBoxes={showBoxes}
                      onToggleBoxes={() => setShowBoxes(value => !value)}
                    />
                </div>

                <div className="result-body">
                  <div className="result-list" ref={attachResultList}>
                    {visibleResults.length === 0 && activeIds.length > 0 ? (
                      <div className="filter-empty-state">No results in the cached video IDs.</div>
                    ) : grouped ? (
                      <GroupedResults
                        results={visibleResults}
                        columns={columns}
                        selectedId={selectedId}
                        onSelect={handleSelectResult}
                        onSubmit={handleResultAction}
                        onPlay={handlePlayResult}
                        onSimilaritySearch={handleSimilaritySearch}
                        onSurroundingImages={handleOpenSurroundingImages}
                        groupOrder={groupOrder}
                        query={lastQuery}
                      />
                    ) : (
                      <ResultGrid
                        scrollRef={resultListRef}
                        scrollElement={resultViewport}
                        revision={resultCommit}
                        results={visibleResults}
                        dataset={settings.dataset}
                        columns={columns}
                        selectedId={selectedId}
                        onSelect={handleSelectResult}
                        onSubmit={handleResultAction}
                        onPlay={handlePlayResult}
                        onSimilaritySearch={handleSimilaritySearch}
                        onSurroundingImages={handleOpenSurroundingImages}
                        query={lastQuery}
                      />
                    )}
                  </div>

                  {selected && (grouped || !visibleResults.some(item => item.matched_sequence?.length)) && (
                    <DetailPanel
                      key={selected.id}
                      result={selected}
                      dataset={selected.dataset || selected.collection || settings.dataset}
                      onClose={handleCloseDetail}
                      onSubmit={handleResultAction}
                      videoSearchOptions={videoSearchOptions}
                    />
                  )}
                </div>
              </section>

              <SearchDock loading={loading}>
                <SearchBar {...searchBarProps} onSearch={handleSearch} />

              </SearchDock>
            </>
          )}

          {error && <p className="error-text">{error}</p>}
        </main>

        <VideoModal
          key={videoResult ? `${videoResult.id}-open` : "video-closed"}
          open={Boolean(videoResult)}
          result={videoResult}
          dataset={videoResult?.dataset || videoResult?.collection || settings.dataset}
          layer={modalLayer("video")}
          onClose={closeAllModals}
          onSubmit={handleResultAction}
          {...videoSearchOptions}
          onSimilaritySearch={handleSimilaritySearch}
          onSurroundingImages={handleOpenSurroundingImages}
        />

        <PreviewVideoModal key={settings.dataset} open={previewOpen} dataset={settings.dataset} onClose={() => setPreviewOpen(false)} onSubmit={handleResultAction} videoSearchOptions={videoSearchOptions} />

        <ColorSearchModal open={colorModalOpen} value={colorGrid} onChange={setColorGrid}
          loading={loading} onClose={() => setColorModalOpen(false)} onSearch={() => {
            setMode("color"); setColorModalOpen(false); focusMainComposer();
          }} />

        {objectCanvasOpen && <ObjectLocationCanvas pins={objectPins} onChange={setObjectPins}
          onClose={() => setObjectCanvasOpen(false)} available={agentAvailable && backendReady}
          loading={loading}
          onSearch={(pins) => {
            const descriptions = pins.map(({ text }, i) => (i + 1) + ". " + text).join("\n");
            setObjectCanvasOpen(false);
            agentControllerRef.current?.send("Object Location Search\n" + descriptions, {
              searchMode: "object_location", objectPins: pins,
            });
          }} />}

        <SettingsPanel
          open={settingsOpen}
          settings={settings}
          availableDatasets={availableDatasets}
          dres={dres}
          activeTask={activeTask}
          taskError={taskError}
          onChange={handleSettingsChange}
          onClose={handleCloseSettings}
          onDresLogin={handleDresLogin}
          onDresLogout={handleDresLogout}
          onDresRefreshEvaluations={handleDresRefreshEvaluations}
          godModeConnected={godModeConnected}
        />

        <SurroundingFramesModal
          open={surroundModal.open}
          centerResult={surroundModal.center}
          frames={surroundModal.frames}
          loading={surroundModal.loading}
          columns={surroundColumns}
          onColumnsChange={setSurroundColumns}
          layer={modalLayer("surround")}
          onClose={closeAllModals}
          onSelect={handleSelectResult}
          onSubmit={handleResultAction}
          onPlay={handlePlayResult}
          onSimilaritySearch={handleSimilaritySearch}
          onSurroundingImages={handleOpenSurroundingImages}
        />

        <SimilarityFramesModal
          open={similarModal.open}
          sourceResult={similarModal.source}
          frames={similarModal.frames}
          loading={similarModal.loading}
          columns={similarColumns}
          onColumnsChange={setSimilarColumns}
          layer={modalLayer("similar")}
          onClose={closeAllModals}
          onSelect={handleSelectResult}
          onSubmit={handleResultAction}
          onPlay={handlePlayResult}
          onSimilaritySearch={handleSimilaritySearch}
          onSurroundingImages={handleOpenSurroundingImages}
        />

        <DraggableQueueButton count={submissionQueue.length} onOpen={() => setSubmissionQueueOpen(true)} />
        <SubmissionQueueModal
          key={activeTaskKey || "no-active-task"}
          videoSearchOptions={videoSearchOptions}
          open={submissionQueueOpen}
          items={submissionQueue}
          activeTask={activeTask}
          taskError={taskError}
          verdicts={submissionVerdicts}
          previewRelay={settings.godMode ? settings.godModeEndpoint || null : undefined}
          submitting={submissionPending}
          onClose={() => setSubmissionQueueOpen(false)}
          onChange={setSubmissionQueue}
          onSubmit={handleSubmitResult}
          onVideoAction={handleResultAction}
        />

        <ToastHost toasts={toasts} />
      </div>
    </div>
    </ResultActionsContext.Provider>
  );
}
