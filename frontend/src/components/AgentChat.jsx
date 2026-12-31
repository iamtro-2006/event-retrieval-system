import { memo, useMemo, useEffect, useImperativeHandle, useRef, useState } from "react";
import { CarFront, ChevronRight, Circle, CircleAlert, CircleCheck, Image, LoaderCircle, Pause, Plus, ScanText, Sparkles, X } from "lucide-react";
import { getAgentStatus, streamAgentChat, getSearchSession, stopSearchSession } from "../api/agentAPI";
import { toolTitle, stepTitle, planStatus, phaseTitle, activityTimeline, assistantText } from "../utils/agentActivity";
import { mergePlans, planProgress, previewPool } from "../utils/agentPools";
import KeyframeImage from "./KeyframeImage";
import { normalizeResults } from "../api/retrievalAPI";
import AssistantMarkdown from "./AssistantMarkdown";
import "./AgentChat.css";

const suggestions = [
  { Icon: Image, title: 'Explore a scene', detail: 'Find an outdoor setting', query: 'Tìm một cảnh ngoài trời và xem thử các ảnh' },
  { Icon: CarFront, title: 'Find an action', detail: 'Someone opening a car door', query: 'Tìm một cảnh có người đang mở cửa xe' },
  { Icon: ScanText, title: 'Find text in video', detail: 'Look for text on a sign', query: 'Tìm cảnh có chữ trên biển hiệu' },
];

function FinalPreview({ pool, dataset, onOpen }) {
  const frames = useMemo(() => normalizeResults(pool?.results?.slice(0, 3), dataset), [pool, dataset]);
  if (!frames.length) return null;
  return <button type="button" className="agent-final-preview" onClick={() => onOpen(pool)}
    aria-label={`Mở ${pool.results.length} ảnh đã chọn`}>
    <span className={`agent-final-frames count-${frames.length}`}>{frames.map((frame, index) =>
      <span key={frame.id} title={`Video ${frame.video_id} · Ảnh ${frame.frame_id}`}>
        <KeyframeImage src={frame.image_url} loading="lazy" alt={`Video ${frame.video_id}, ảnh ${frame.frame_id}`} />
        <small>#{index + 1}</small>
      </span>)}</span>
    <span className="agent-final-caption">
      <strong>{pool.fallback ? "Combined Results" : "Final Picks"}</strong>
      <span>{pool.results.length} ảnh</span><ChevronRight size={14} />
    </span>
  </button>;
}

function StatusIcon({ status, size = 13 }) {
  const Icon = status === 'running' ? LoaderCircle : status === 'completed' ? CircleCheck
    : status === 'failed' || status === 'interrupted' ? CircleAlert
      : status === 'cancelled' || status === 'stopped' ? Pause : Circle;
  return <Icon size={size} aria-hidden="true" className={`agent-status-icon is-${status || 'queued'}${status === 'running' ? ' agent-spin' : ''}`} />;
}

async function readImages(files) {
  if (files.length > 6) throw new Error("Attach at most 6 images per message.");
  return Promise.all(files.map((file) => {
    if (!["image/jpeg", "image/png", "image/webp", "image/gif"].includes(file.type)) throw new Error("Use JPEG, PNG, WebP or GIF for assistant image inputs.");
    if (file.size > 2 * 1024 * 1024) throw new Error("Each assistant image must be at most 2 MB.");
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("Cannot read attached image."));
      reader.readAsDataURL(file);
    });
  }));
}

function displayAssistantText(text) {
  return String(text || "")
    .replace(/\[([^\]]+)\]\s*\\?\(([a-f0-9]{32})\)/gi, "$1")
    .replace(/\bpool\s+ID\s+`?[a-f0-9]{32}`?/gi, "pool")
    .replace(/`?[a-f0-9]{32}`?/gi, "")
    .replace(/[ \t]+([,.;])/g, "$1")
    .replace(/\(\s*\)/g, "");
}

function displayToolArguments(value, key = "") {
  if (Array.isArray(value)) return value.map((item) => displayToolArguments(item));
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([childKey, child]) => [
      childKey,
      displayToolArguments(child, childKey),
    ]));
  }
  const poolNames = { parent_pool_id: 'branch parent pool', scope_pool_id: 'scope pool', pool_id: 'input pool', selected_pool_id: 'selected pool' };
  if (poolNames[key] && typeof value === "string" && /^[a-f0-9]{32}$/i.test(value)) {
    return poolNames[key];
  }
  return value;
}

function formatLatency(ms) {
  if (typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) return "";
  return ms < 1000 ? `${Math.round(ms)}ms` : `${(ms / 1000).toFixed(1)}s`;
}

const AgentMessage = memo(function AgentMessage({
  item, busy, phase, elapsed, provider, dataset, plans, showPool, onCompose, onStopTurn,
}) {
  const phaseLabel = elapsed > 0 ? `${phase || "Processing request"} · ${elapsed}s` : (phase || "Processing request");
  return <article className={`agent-message is-${item.role}`}>
    <span className="agent-message-label">{item.role !== "user" && <span className={`agent-reply-mark${busy ? ' is-active' : ''}`}><Sparkles size={17} strokeWidth={1.6} /></span>}{item.role === "user" ? "You" : provider === "demo" ? "Demo assistant" : "ITWIN-Y"}{busy && item.role !== "user" && onStopTurn && <button type="button" className="agent-turn-stop" onClick={() => onStopTurn(item.id)} aria-label="Stop this search">Stop</button>}</span>
    {item.role === "user" && item.references?.length > 0 && <div className="agent-reference-images">
      {item.references.map((src, index) => <img key={index} src={src} alt={`Search reference ${index + 1}`} />)}
    </div>}
    {busy && (item.deep || (!item.tools?.length && !item.steps?.length)) && <div className="agent-waiting" role="status">
      <span>{phaseLabel}</span><span className="agent-waiting-dots" aria-hidden="true"><i /><i /><i /></span>
    </div>}
    {(item.tools?.length > 0 || item.steps?.length > 0) && <details className={`agent-thinking${busy ? ' is-working' : ''}`}>
      <summary><StatusIcon status={item.status || (busy ? 'running' : 'completed')} />
        <span>{busy && !item.deep ? phaseLabel : "Search activity"}</span><ChevronRight size={14} /></summary>
      <div className="agent-timeline">
        {activityTimeline(item).map(({ kind, data, key }) => {
          const branch = data.plan_id && plans.find(plan => plan.id === data.plan_id);
          const linked = branch || (data.poolId && plans.find(plan => plan.id === data.poolId));
          const running = kind === "tool" ? data.running : data.status === "running";
          const success = kind === "tool" ? data.success : data.status === "completed";
          const status = running ? 'running' : data.stopped || data.status === 'stopped' ? 'cancelled'
            : success ? 'completed' : data.error || data.success === false || data.status === 'failed' ? 'failed' : 'queued';
          return <div key={key} className={`agent-activity is-${status}`}>
            <span className="agent-activity-mark"><StatusIcon status={status} size={13} /></span>
            <div><span>{kind === "tool" ? toolTitle(data.name) : stepTitle(data)}</span>
              {data.output_count != null && <small>{data.output_count} {data.level === "segment" ? "segments" : "frames"}</small>}
              {linked?.status === "completed" && (!branch || data.id === "search" || data.action === "select") &&
                <button type="button" className="agent-pool-link" onClick={() => showPool(linked)}>
                  {linked.plan?.label || 'View results'} ({linked.results?.length ?? 0})<ChevronRight size={12} />
                </button>}
              {data.error && <p className="agent-inline-error">{data.error}</p>}
              {kind === "tool" && <details className="agent-technical"><summary>Details</summary><pre>{JSON.stringify(displayToolArguments(data.args), null, 2)}</pre></details>}
            </div>
          </div>;
        })}
      </div>
    </details>}
    {item.workers?.length > 0 && <div className="agent-workers">{item.workers.map((worker) => <details key={worker.worker_id}>
      <summary><StatusIcon status={worker.running ? 'running' : worker.stopped ? 'cancelled' : worker.success ? 'completed' : 'failed'} />
        <span>{worker.label}</span><small>{worker.running ? "running" : worker.stopped ? "stopped" : worker.success ? "done" : "failed"}</small></summary>
      <AssistantMarkdown>{worker.text || worker.error || "Waiting for report…"}</AssistantMarkdown>
    </details>)}</div>}
    {item.text && (item.role === "user"
      ? <p className="agent-message-text">{item.text}</p>
      : <AssistantMarkdown>{displayAssistantText(item.text)}</AssistantMarkdown>)}
    {item.finalPoolId && <FinalPreview pool={plans.find(p => p.id === item.finalPoolId)}
      dataset={dataset} onOpen={showPool} />}
    {item.results && <button type="button" className="agent-show-results" disabled={busy}
      onClick={() => onCompose("Hiển thị lại nhóm ảnh này và giải thích lựa chọn.", { frameIds: item.results.map((row) => row.id) })}>
      Show {item.results.length} frames in main results ↗</button>}
  </article>;
});

// Transport/history live here; SearchBar is the sole input/send/stop surface.
export default function AgentChat({ ref, dataset, topK, videoIds, enabled, provider, model, workers, depth, reasoningEffort,
  open, onOpenChange, onConnection, onCompose, onAccepted, onResults, onBusyChange, onNewChat }) {
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [nowSec, setNowSec] = useState(() => Math.floor(Date.now() / 1000));
  const [turnMeta, setTurnMeta] = useState({});
  const [error, setError] = useState("");
  const session = useRef(null);
  const [plans, setPlans] = useState([]);
  const [poolsExpanded, setPoolsExpanded] = useState(true);
  const selectedPool = useRef(null);
  const feedbackParentPool = useRef(null);
  const followLatestPool = useRef(true);
  const latestPool = useRef(null);
  const [followingPools, setFollowingPools] = useState(true);
  const [poolSelection, setPoolSelection] = useState(null);
  const [restoringActive, setRestoringActive] = useState(false);
  const filterKey = JSON.stringify(videoIds || []);
  const activeTurns = useRef(new Map());
  const viewport = useRef(null);
  const follow = useRef(true);
  const refreshController = useRef(null);
  const mounted = useRef(true);
  const scrollFrame = useRef(null);
  const progress = planProgress(plans);
  const poolStatus = progress.running || progress.queued ? 'running' : progress.failed ? 'failed' : 'completed';

  function syncBusy() {
    const running = activeTurns.current.size > 0;
    if (running) setNowSec(Math.floor(Date.now() / 1000));
    setBusy(running);
    onBusyChange(running);
  }

  function stopTurn(id) {
    const entry = activeTurns.current.get(id);
    if (!entry) return;
    if (session.current && entry.serverTurnId) {
      stopSearchSession(session.current, entry.serverTurnId).catch(() => {});
    }
    entry.controller.abort();
    setTurnMeta(prev => ({ ...prev, [id]: { ...prev[id], phase: "Đang dừng tìm kiếm…" } }));
  }

  function stopAllTurns() {
    if (session.current) stopSearchSession(session.current).catch(() => {});
    for (const entry of activeTurns.current.values()) {
      entry.controller.abort();
    }
    setTurnMeta(prev => {
      const next = { ...prev };
      for (const id of activeTurns.current.keys()) {
        next[id] = { ...next[id], phase: "Đang dừng tìm kiếm…" };
      }
      return next;
    });
  }

  useEffect(() => {
    mounted.current = true;
    const turns = activeTurns.current;
    return () => {
      mounted.current = false;
      for (const entry of turns.values()) entry.controller.abort();
      turns.clear();
      refreshController.current?.abort();
      cancelAnimationFrame(scrollFrame.current);
      onConnection({ checking: false });
      onBusyChange(false);
    };
  }, [onConnection, onBusyChange]);

  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => setNowSec(Math.floor(Date.now() / 1000)), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    if (!follow.current || !messages.length) return;
    scrollFrame.current = requestAnimationFrame(() => {
      if (viewport.current) viewport.current.scrollTop = viewport.current.scrollHeight;
    });
    return () => cancelAnimationFrame(scrollFrame.current);
  }, [messages, turnMeta, open]);

  async function refreshStatus() {
    refreshController.current?.abort();
    const controller = new AbortController();
    refreshController.current = controller;
    onConnection({ checking: true });
    try {
      const next = await getAgentStatus(controller.signal);
      const status = next.antigravity ?? next.codex;
      if (!controller.signal.aborted) onConnection({ ...status, checking: false });
    } catch (err) {
      if (err.name !== "AbortError") onConnection({ available: false, message: err.message, checking: false });
    }
  }

  useEffect(() => {
    if (provider === "demo") return;
    let cancelled = false;
    session.current = null; selectedPool.current = null; feedbackParentPool.current = null;
    const id = localStorage.getItem(`ers-search-${dataset}`);
    Promise.resolve(id ? getSearchSession(id) : null).catch(() => null).then((saved) => {
      if (cancelled) return;
      setPoolSelection(null);
      if (!saved || JSON.stringify(saved.video_ids || []) !== filterKey) {
        if (!activeTurns.current.size) setMessages([]);
        setPlans([]); setRestoringActive(false); return;
      }
      if (!activeTurns.current.size && saved.history?.length) {
        setMessages(saved.history.map((entry, index) => ({ ...entry, id: `${id}-history-${index}`, tools: [], steps: [], workers: [] })));
      }
      session.current = id;
      feedbackParentPool.current = saved.selected_pool_id || null;
      setPoolSelection(saved.selected_pool_id || null);
      setPlans(saved.plans || []); setRestoringActive(Boolean(saved.running));
    });
    return () => { cancelled = true; };
  }, [dataset, provider, filterKey]);

  useEffect(() => {
    if (busy || !session.current || (!restoringActive && !plans.some((p) => ["queued", "running"].includes(p.status)))) return;
    let cancelled = false;
    const timer = setInterval(() => getSearchSession(session.current).then((saved) => {
      if (cancelled || activeTurns.current.size) return;
      setPlans(old => mergePlans(old, saved.plans || []));
      setRestoringActive(Boolean(saved.running));
      if (!saved.running && saved.history?.length) {
        setMessages(saved.history.map((entry, index) => ({ ...entry, id: `restored-${index}`, tools: [], steps: [], workers: [] })));
      }
    }).catch(() => {}), 1500);
    return () => { cancelled = true; clearInterval(timer); };
  }, [busy, plans, restoringActive]);

  function clearChat() {
    if (session.current) stopSearchSession(session.current).catch(() => {});
    localStorage.removeItem(`ers-search-${dataset}`);
    for (const entry of activeTurns.current.values()) entry.controller.abort();
    activeTurns.current.clear();
    session.current = null; selectedPool.current = null; feedbackParentPool.current = null; setPoolSelection(null); setPlans([]);
    followLatestPool.current = true; latestPool.current = null; setFollowingPools(true);
    setMessages([]); setError(""); setTurnMeta({}); setBusy(false);
    follow.current = true;
    onBusyChange(false); onNewChat();
  }

  function showPool(plan, { automatic = false } = {}) {
    if (plan.status !== "completed") return;
    selectedPool.current = plan.id;
    feedbackParentPool.current = plan.id;
    if (!automatic) {
      followLatestPool.current = false;
      setFollowingPools(false);
    }
    setPoolSelection(plan.id);
    const rows = plan.final && Array.isArray(plan.sources)
      ? (plan.results || []).map((row, idx) => ({
          ...row,
          potential: row.potential || plan.sources[idx]?.potential || null,
        }))
      : (plan.results || []);
    onResults(rows, plan.plan?.query || plan.plan?.label, plan.final ? "final_picks" : plan.plan?.mode, plan.id);
  }

  async function send(text, { files = [], frameIds = [], searchMode = "semantic", colorCells = [], objectPins = [] } = {}) {
    const message = text.trim() || (files.length || frameIds.length ? "Phân tích ảnh đính kèm và tìm các frame liên quan." : "");
    if (!message || !enabled) return;
    if (provider === "demo" && activeTurns.current.size > 0) return;
    if (activeTurns.current.size >= 4) {
      setError("Đang chạy tối đa 4 lượt cùng lúc — chờ 1 lượt xong hoặc bấm Stop.");
      return;
    }
    const controller = new AbortController();
    const id = crypto.randomUUID();
    const startedAt = Math.floor(Date.now() / 1000);
    const turnRecord = { controller, serverTurnId: null };
    activeTurns.current.set(id, turnRecord);
    const selectedPoolId = feedbackParentPool.current;
    let turnPlans = [];
    const hadRunning = activeTurns.current.size > 1;
    if (!hadRunning) {
      // Keep the selection across analysis-only turns.
      followLatestPool.current = true; latestPool.current = null; setFollowingPools(true);
    }
    follow.current = true;
    onOpenChange(true);
    setError("");
    setTurnMeta(prev => ({ ...prev, [id]: { phase: "Processing request", startedAt } }));
    syncBusy();
    const setPhase = (nextPhase) => {
      setTurnMeta(prev => ({ ...prev, [id]: { ...prev[id], phase: nextPhase, startedAt: prev[id]?.startedAt ?? startedAt } }));
    };
    function updateAssistant(update) {
      setMessages((items) => items.map((item) => item.id === id ? update(item) : item));
    }
    try {
      const images = await readImages(files);
      if (controller.signal.aborted) return;
      setMessages((items) => [...items.slice(-40), { id: `${id}-user`, role: "user", text: message,
        references: images },
        { id, role: "assistant", text: "", deep: depth === "deep" && provider !== "demo", status: 'running', tools: [], workers: [], steps: [] }]);
      if (!objectPins.length) onAccepted();
      await streamAgentChat({ message, dataset, provider, model: provider !== "demo" ? model || null : null,
        session_id: session.current, ...(provider === 'demo'
          ? { parent_pool_id: selectedPoolId, top_k: topK, max_workers: workers }
          : { selected_pool_id: selectedPoolId, depth }), top_k_limit: topK, video_ids: videoIds,
        reasoning_effort: reasoningEffort || null,
        images, context_frame_ids: frameIds, search_mode: searchMode, color_cells: colorCells,
        ...(objectPins.length ? { object_pins: objectPins } : {}) }, {
        signal: controller.signal,
        onReferences(frames) {
          if (activeTurns.current.get(id) !== turnRecord || controller.signal.aborted) return;
          setMessages(items => items.map(item => item.id === `${id}-user`
            ? { ...item, references: [...images, ...frames] } : item));
        },
        onEvent(event) {
          if (activeTurns.current.get(id) !== turnRecord || controller.signal.aborted || !mounted.current) return;
          if (event.type === "session") {
            session.current = event.session_id;
            turnRecord.serverTurnId = event.turn_id || null;
            localStorage.setItem(`ers-search-${dataset}`, event.session_id);
          }
          else if (event.type === "plans") {
            turnPlans = mergePlans(turnPlans, event.plans);
            setPlans(old => mergePlans(old, event.plans));
            if (objectPins.length) {
              updateAssistant((item) => {
                const index = item.tools.findLastIndex(tool => ["search", "register_plans"].includes(tool.name));
                if (index < 0) return item;
                const tools = item.tools.map((tool, i) => {
                  if (i !== index) return tool;
                  const plans = event.plans.map(({ plan }, n) => ({
                    ...tool.args?.plans?.[n],
                    label: plan.label,
                    object_conditions: plan.object_conditions,
                  }));
                  return { ...tool, args: { plans } };
                });
                return { ...item, tools };
              });
            }
            setPhase('Plans ready · starting search');
          }
          else if (event.type === 'plan_status') {
            setPlans(old => mergePlans(old, [event]));
            if (event.status === 'running') setPhase(`Đang tìm · ${event.plan?.label || 'nhóm kết quả tiếp theo'}`);
          }
          else if (event.type === "pool") {
            if (event.id) {
              setPlans(old => mergePlans(old, [event]));
            }
            turnPlans = mergePlans(turnPlans, [event]);
            const preview = previewPool(turnPlans, latestPool.current);
            if (preview && preview.id !== latestPool.current?.id) {
              latestPool.current = preview;
              if (followLatestPool.current) showPool(preview, { automatic: true });
            }
            if (event.status === "completed") {
              if (event.final) updateAssistant(item => ({ ...item, finalPoolId: event.id }));
              setPhase(event.final ? 'Đã tổng hợp ứng viên' : 'New results ready · continuing search');
            }
            updateAssistant((item) => {
              const tools = [...item.tools];
              for (let index = tools.length - 1; index >= 0; index -= 1) {
                if (tools[index].name === "run_next_plan" && !tools[index].poolHandled) {
                  const successful = event.status === "completed";
                  tools[index] = { ...tools[index],
                    poolId: successful ? event.id : undefined,
                    poolHandled: true,
                    running: false,
                    success: event.status ? successful : tools[index].success,
                    count: event.count ?? tools[index].count,
                    error: event.error ?? tools[index].error };
                  break;
                }
              }
              return { ...item, tools };
            });
          }
          else if (event.type === "search_step") {
            setPhase(stepTitle(event));
            updateAssistant(item => {
              const key = `${event.plan_id}:${event.id}`;
              const steps = item.steps || [];
              return { ...item, steps: steps.some(step => step.key === key)
                ? steps.map(step => step.key === key ? { ...step, ...event } : step)
                 : [...steps, { ...event, key, order: item.tools.length + steps.length }] };
            });
          }
          else if (event.type === "status") setPhase(phaseTitle(event.message));
          else if (event.type === "delta") {
            updateAssistant((item) => ({ ...item, text: assistantText(item.text, event) }));
          }
          else if (event.type === "tool_start") {
            setPhase(toolTitle(event.name));
            updateAssistant((item) => ({ ...item, tools: [...item.tools, { name: event.name, args: event.arguments, running: true, order: item.tools.length + (item.steps?.length || 0) }] }));
          } else if (event.type === "tool_end") {
            setPhase(event.success === false ? 'Đang điều chỉnh truy vấn' :
              depth === 'deep' ? 'Đang đánh giá kết quả vừa nhận' : 'Continuing search');
            updateAssistant((item) => {
              const index = item.tools.findIndex((tool) => tool.name === event.name && tool.running);
              return { ...item, tools: item.tools.map((tool, i) => i === index ? { ...tool, running: false,
                success: event.success, count: event.count, error: event.error } : tool),
                steps: (item.steps || []).map(step => event.success === false && step.status === "running" ? { ...step, status: "failed" } : step) };
            });
          } else if (event.type === "worker_start") {
            setPhase("Agents working in parallel…");
            updateAssistant((item) => ({ ...item, workers: [...item.workers, { ...event, running: true, text: "" }] }));
          } else if (event.type === "worker_delta" || event.type === "worker_end") {
            updateAssistant((item) => ({ ...item, workers: item.workers.map((worker) => worker.worker_id === event.worker_id
              ? { ...worker, text: worker.text + (event.text || ""), ...(event.type === "worker_end"
                ? { running: false, success: event.success, error: event.error } : {}) } : worker) }));
          } else if (event.type === "results") {
            onResults(event.results, event.query, event.plan?.mode);
            updateAssistant((item) => ({ ...item, results: event.results }));
          } else if (event.type === "done") {
            setPhase("Completed");
            updateAssistant(item => ({ ...item, status: 'completed' }));
          }
        },
      });
    } catch (err) {
      if (activeTurns.current.get(id) !== turnRecord || !mounted.current) return;
      const stopped = err.name === "AbortError";
      if (!stopped) setError(err.message);
      setPhase(stopped ? "Stopped" : "Could not complete the search");
      updateAssistant((item) => ({ ...item, text: item.text || (stopped ? "This chat was stopped." : "This chat did not complete."),
        status: stopped ? 'cancelled' : 'failed',
        tools: item.tools.map((tool) => tool.running ? { ...tool, running: false, stopped } : tool),
        steps: (item.steps || []).map(step => step.status === "running" ? { ...step, status: stopped ? "stopped" : "failed" } : step),
        workers: item.workers.map((worker) => worker.running ? { ...worker, running: false, stopped } : worker) }));
    } finally {
      if (activeTurns.current.get(id) === turnRecord) {
        activeTurns.current.delete(id);
        setTurnMeta(prev => {
          if (!(id in prev)) return prev;
          const next = { ...prev };
          delete next[id];
          return next;
        });
        if (mounted.current) syncBusy();
      }
    }
  }

  useImperativeHandle(ref, () => ({ send, stop: stopAllTurns, refresh: refreshStatus }));

  return <>
    {open && <section className="agent-panel" aria-label="AI search assistant">
      <header className="agent-header">
        <div><span className="agent-avatar"><Sparkles size={19} /></span><div><strong>Search assistant</strong><small><span className="agent-dataset">{dataset.toUpperCase()}</span>{provider === "demo" ? "Demo" : "Antigravity"}</small></div></div>
        <div>
          <button type="button" title="New chat" aria-label="New chat" onClick={clearChat}><Plus size={17} /></button>
          <button type="button" aria-label="Close AI chat" onClick={() => onOpenChange(false)}><X size={17} /></button></div>
      </header>
      {plans.length > 0 && <section className="agent-history" aria-label="Search plans">
        <button type="button" className="agent-history-heading" aria-expanded={poolsExpanded}
          aria-controls="agent-result-pools" onClick={() => setPoolsExpanded(value => !value)}>
          <ChevronRight size={13} className={poolsExpanded ? 'is-expanded' : ''} />
          <span>Result pools</span><span className="agent-pool-count"><StatusIcon status={poolStatus} size={12} />{progress.completed}/{progress.total}</span>
        </button>
        <div id="agent-result-pools" hidden={!poolsExpanded}>
        <p className={`agent-pool-progress is-${poolStatus}`} role="status">{progress.running
          ? `Searching #${plans.findIndex(entry => entry.id === progress.running.id) + 1}: ${progress.running.plan?.label || 'next result pool'}`
          : progress.queued ? `${progress.queued} queued` : `${progress.completed} ready${progress.failed ? ` · ${progress.failed} failed` : ''}`}</p>
        <div className="agent-pool-list">{plans.map((entry, index) => {
          const scope = entry.resolved_scope || entry.plan || {};
          const scopeNames = { dataset: "Dataset", videos: "Selected videos", pool_frames: "Frames in pool", pool_videos: "Videos in pool" };
          return <button key={entry.id} type="button" className={poolSelection === entry.id ? "is-selected" : ""}
            aria-label={`Plan #${index + 1}: ${entry.plan?.label || 'Search results'}`}
            aria-pressed={poolSelection === entry.id} disabled={entry.status !== "completed"} onClick={() => showPool(entry)}>
            <span className="agent-pool-symbol agent-plan-number" aria-hidden="true">{entry.final ? <Sparkles size={14} /> : `#${index + 1}`}</span>
            <span className="agent-pool-copy"><span className="agent-pool-title">{entry.final && !entry.fallback ? "Final Picks" : entry.plan?.label || "Search results"}</span><small title={entry.plan?.query}>{entry.final ? (entry.plan?.query || "Deep Search") : scopeNames[scope.scope || "dataset"]}{entry.status === "completed" && typeof entry.latency_ms === "number" ? ` · ${formatLatency(entry.latency_ms)}` : ""}<span className={`agent-pool-state is-${entry.status}`} title={planStatus(entry.status)} aria-label={planStatus(entry.status)}><StatusIcon status={entry.status} size={11} /></span></small></span>
            <span className="agent-pool-end"><span className="agent-result-count">{entry.results?.length ?? entry.count ?? ""}</span><ChevronRight size={13} /></span>
          </button>;
        })}</div>
        {!followingPools && busy && <button type="button" className="agent-follow-pools" onClick={() => {
          followLatestPool.current = true; setFollowingPools(true);
          if (latestPool.current) showPool(latestPool.current, { automatic: true });
        }}>Follow latest results</button>}
        </div>
      </section>}
      <div className="agent-messages" ref={viewport} onScroll={() => {
        const node = viewport.current; follow.current = node.scrollHeight - node.scrollTop - node.clientHeight < 80;
      }}>
        {!messages.length && <div className="agent-empty"><div className="agent-empty-icon"><Sparkles size={27} strokeWidth={1.5} /></div>
          <span className="agent-empty-eyebrow">LET’S EXPLORE</span>
          <h2>What moment<br />are you looking for?</h2><p>Start with a description, an image, or explore your results further.</p>
          <div className="agent-suggestions">{suggestions.map(({ Icon, title, detail, query }) =>
            <button key={query} type="button" onClick={() => onCompose(query)}><span className="agent-suggestion-icon"><Icon size={18} strokeWidth={1.6} /></span><span><strong>{title}</strong><small>{detail}</small></span><ChevronRight size={14} /></button>)}
          </div>
        </div>}
        {messages.map((item) => {
          const meta = turnMeta[item.id];
          const turnBusy = Boolean(meta && item.status === "running");
          const turnElapsed = turnBusy && meta.startedAt ? Math.max(0, nowSec - meta.startedAt) : 0;
          return <AgentMessage key={item.id} item={item}
            busy={turnBusy} phase={turnBusy ? meta.phase : ""} elapsed={turnElapsed}
            provider={provider} dataset={dataset} plans={plans} showPool={showPool}
            onCompose={onCompose} onStopTurn={stopTurn} />;
        })}
      </div>
      {error && <footer className="agent-log-footer"><p className="agent-error" role="alert">{error}</p></footer>}
    </section>}
  </>;
}
