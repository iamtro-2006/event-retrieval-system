import { useEffect, useImperativeHandle, useRef, useState } from "react";
import { Bot, ChevronRight, Circle, CircleAlert, CircleCheck, LoaderCircle, Pause, Plus, X } from "lucide-react";
import { getAgentStatus, streamAgentChat, getSearchSession, stopSearchSession } from "../api/agentAPI";
import { toolTitle, stepTitle, planStatus, phaseTitle, activityTimeline } from "../utils/agentActivity";
import { mergePlans, planProgress } from "../utils/agentPools";
import AssistantMarkdown from "./AssistantMarkdown";
import "./AgentChat.css";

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

// Transport/history live here; SearchBar is the sole input/send/stop surface.
export default function AgentChat({ ref, dataset, topK, videoIds, enabled, provider, model, workers, reasoningEffort,
  open, onOpenChange, onConnection, onCompose, onAccepted, onResults, onBusyChange, onNewChat }) {
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState("");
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
  const active = useRef(null);
  const viewport = useRef(null);
  const follow = useRef(true);
  const refreshController = useRef(null);
  const mounted = useRef(true);
  const scrollFrame = useRef(null);
  const progress = planProgress(plans);
  const poolStatus = progress.running || progress.queued ? 'running' : progress.failed ? 'failed' : 'completed';
  const phaseStatus = busy ? 'running' : error ? 'failed' : phase === 'Hoàn tất' ? 'completed'
    : /dừng|Stopping/i.test(phase) ? 'cancelled' : 'queued';

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      active.current?.abort();
      refreshController.current?.abort();
      cancelAnimationFrame(scrollFrame.current);
      onConnection({ checking: false });
      onBusyChange(false);
    };
  }, [onConnection, onBusyChange]);

  useEffect(() => {
    if (!follow.current) return;
    scrollFrame.current = requestAnimationFrame(() => {
      if (viewport.current) viewport.current.scrollTop = viewport.current.scrollHeight;
    });
    return () => cancelAnimationFrame(scrollFrame.current);
  }, [messages, phase, open]);

  async function refreshStatus() {
    refreshController.current?.abort();
    const controller = new AbortController();
    refreshController.current = controller;
    onConnection({ checking: true });
    try {
      const next = await getAgentStatus(controller.signal);
      if (!controller.signal.aborted) onConnection({ ...next.codex, checking: false });
    } catch (err) {
      if (err.name !== "AbortError") onConnection({ available: false, message: err.message, checking: false });
    }
  }

  useEffect(() => {
    if (provider !== "codex") return;
    let cancelled = false;
    session.current = null; selectedPool.current = null; feedbackParentPool.current = null;
    const id = localStorage.getItem(`ers-search-${dataset}`);
    Promise.resolve(id ? getSearchSession(id) : null).catch(() => null).then((saved) => {
      if (cancelled) return;
      setPoolSelection(null);
      if (!saved || JSON.stringify(saved.video_ids || []) !== filterKey) {
        setPlans([]); setRestoringActive(false); return;
      }
      session.current = id; setPlans(saved.plans || []); setRestoringActive(Boolean(saved.running));
    });
    return () => { cancelled = true; };
  }, [dataset, provider, filterKey]);

  useEffect(() => {
    if (busy || !session.current || (!restoringActive && !plans.some((p) => ["queued", "running"].includes(p.status)))) return;
    let cancelled = false;
    const timer = setInterval(() => getSearchSession(session.current).then((saved) => {
      if (!cancelled) { setPlans(old => mergePlans(old, saved.plans || [])); setRestoringActive(Boolean(saved.running)); }
    }).catch(() => {}), 1500);
    return () => { cancelled = true; clearInterval(timer); };
  }, [busy, plans, restoringActive]);

  function clearChat() {
    if (session.current) stopSearchSession(session.current).catch(() => {});
    localStorage.removeItem(`ers-search-${dataset}`);
    active.current?.abort(); active.current = null; session.current = null; selectedPool.current = null; feedbackParentPool.current = null; setPoolSelection(null); setPlans([]);
    followLatestPool.current = true; latestPool.current = null; setFollowingPools(true);
    setMessages([]); setError(""); setPhase(""); setBusy(false);
    follow.current = true;
    onBusyChange(false); onNewChat();
  }

  function showPool(plan, { automatic = false } = {}) {
    if (plan.status !== "completed") return;
    selectedPool.current = plan.id;
    if (!automatic) {
      followLatestPool.current = false;
      setFollowingPools(false);
      feedbackParentPool.current = plan.id;
    }
    setPoolSelection(plan.id);
    onResults(plan.results || [], plan.plan?.query || plan.plan?.label, plan.plan?.mode, plan.id);
  }

  async function send(text, { files = [], frameIds = [], searchMode = "semantic", colorCells = [] } = {}) {
    const message = text.trim() || (files.length ? "Phân tích ảnh đính kèm và tìm các frame liên quan." : "");
    if (!message || active.current || !enabled) return;
    const controller = new AbortController();
    active.current = controller;
    const id = crypto.randomUUID();
    const selectedPoolId = feedbackParentPool.current;
    feedbackParentPool.current = null;
    selectedPool.current = null;
    setPoolSelection(null);
    followLatestPool.current = true; latestPool.current = null; setFollowingPools(true);
    follow.current = true;
    onOpenChange(true);
    setBusy(true); setError(""); setPhase("Đang chuẩn bị tìm kiếm"); onBusyChange(true);
    function updateAssistant(update) {
      setMessages((items) => items.map((item) => item.id === id ? update(item) : item));
    }
    try {
      const images = await readImages(files);
      if (controller.signal.aborted) return;
      setMessages((items) => [...items.slice(-30), { id: `${id}-user`, role: "user", text: message,
        imageCount: images.length, frameCount: frameIds.length },
        { id, role: "assistant", text: "", status: 'running', tools: [], workers: [], steps: [] }]);
      onAccepted();
      await streamAgentChat({ message, dataset, provider, model: provider === "codex" ? model || null : null,
        session_id: session.current, ...(provider === 'demo'
          ? { parent_pool_id: selectedPoolId, top_k: topK, max_workers: workers }
          : { selected_pool_id: selectedPoolId }), top_k_limit: topK, video_ids: videoIds,
        reasoning_effort: reasoningEffort || null,
        images, context_frame_ids: frameIds, search_mode: searchMode, color_cells: colorCells }, {
        signal: controller.signal,
        onEvent(event) {
          if (active.current !== controller || controller.signal.aborted || !mounted.current) return;
          if (event.type === "session") {
            session.current = event.session_id;
            localStorage.setItem(`ers-search-${dataset}`, event.session_id);
          }
          else if (event.type === "plans") {
            setPlans(old => mergePlans(old, event.plans));
            setPhase('Đã lập kế hoạch · bắt đầu tìm kiếm');
          }
          else if (event.type === 'plan_status') {
            setPlans(old => mergePlans(old, [event]));
            if (event.status === 'running') setPhase(`Đang tìm: ${event.plan?.label || 'nhóm tiếp theo'}`);
          }
          else if (event.type === "pool") {
            if (event.id) {
              setPlans(old => mergePlans(old, [event]));
            }
            if (event.status === "completed") {
              latestPool.current = event;
              if (followLatestPool.current) showPool(event, { automatic: true });
              setPhase('Có nhóm kết quả mới · tiếp tục các hướng còn lại');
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
          else if (event.type === "delta") updateAssistant((item) => ({ ...item, text: item.text + event.text }));
          else if (event.type === "tool_start") {
            setPhase(toolTitle(event.name));
            updateAssistant((item) => ({ ...item, tools: [...item.tools, { name: event.name, args: event.arguments, running: true, order: item.tools.length + (item.steps?.length || 0) }] }));
          } else if (event.type === "tool_end") {
            setPhase(event.success === false ? 'Đang điều chỉnh yêu cầu tìm kiếm' : 'Tiếp tục tìm kiếm');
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
            setPhase("Hoàn tất");
            updateAssistant(item => ({ ...item, status: 'completed' }));
            const identifier = session.current;
            if (identifier) getSearchSession(identifier).then((saved) => {
              if ((!active.current || active.current === controller) && session.current === identifier && mounted.current)
                setPlans(old => mergePlans(old, saved.plans || []));
            }).catch(() => {});
          }
        },
      });
    } catch (err) {
      if (active.current !== controller || !mounted.current) return;
      const stopped = err.name === "AbortError";
      if (!stopped) setError(err.message);
      setPhase(stopped ? "Đã dừng" : "Không thể hoàn tất");
      updateAssistant((item) => ({ ...item, text: item.text || (stopped ? "Đã dừng lượt chat." : "Lượt chat chưa hoàn tất."),
        status: stopped ? 'cancelled' : 'failed',
        tools: item.tools.map((tool) => tool.running ? { ...tool, running: false, stopped } : tool),
        steps: (item.steps || []).map(step => step.status === "running" ? { ...step, status: stopped ? "stopped" : "failed" } : step),
        workers: item.workers.map((worker) => worker.running ? { ...worker, running: false, stopped } : worker) }));
    } finally {
      if (active.current === controller && mounted.current) {
        active.current = null; setBusy(false); onBusyChange(false);
      }
    }
  }

  useImperativeHandle(ref, () => ({ send, stop: () => { if (session.current) stopSearchSession(session.current).catch(() => {}); active.current?.abort(); setPhase("Stopping after active inference…"); }, refresh: refreshStatus }));

  return <>
    {open && <section className="agent-panel" aria-label="AI search assistant">
      <header className="agent-header">
        <div><span className="agent-avatar"><Bot size={18} /></span><div><strong>Trợ lý tìm kiếm</strong><small>{dataset.toUpperCase()} · {provider === "demo" ? "Demo" : "Codex"}</small></div></div>
        <div><button type="button" title="Cuộc trò chuyện mới" aria-label="New chat" onClick={clearChat}><Plus size={17} /></button>
          <button type="button" aria-label="Close AI chat" onClick={() => onOpenChange(false)}><X size={17} /></button></div>
      </header>
      {plans.length > 0 && <section className="agent-history" aria-label="Search plans">
        <button type="button" className="agent-history-heading" aria-expanded={poolsExpanded}
          aria-controls="agent-result-pools" onClick={() => setPoolsExpanded(value => !value)}>
          <ChevronRight size={13} className={poolsExpanded ? 'is-expanded' : ''} />
          <span>Các nhóm kết quả</span><span className="agent-pool-count"><StatusIcon status={poolStatus} size={12} />{progress.completed}/{progress.total}</span>
        </button>
        <div id="agent-result-pools" hidden={!poolsExpanded}>
        <p className={`agent-pool-progress is-${poolStatus}`} role="status">{progress.running
          ? `Đang tìm: ${progress.running.plan?.label || 'nhóm tiếp theo'}`
          : progress.queued ? `${progress.queued} hướng đang chờ` : `${progress.completed} nhóm đã sẵn sàng${progress.failed ? ` · ${progress.failed} gặp lỗi` : ''}`}</p>
        <div className="agent-pool-list">{plans.map(entry => {
          const scope = entry.resolved_scope || entry.plan || {};
          const scopeNames = { dataset: "Bộ dữ liệu", videos: "Video đã chọn", pool_frames: "Ảnh trong nhóm", pool_videos: "Video trong nhóm" };
          return <button key={entry.id} type="button" className={poolSelection === entry.id ? "is-selected" : ""}
            aria-pressed={poolSelection === entry.id} disabled={entry.status !== "completed"} onClick={() => showPool(entry)}>
            <span>{entry.plan?.label || "Kết quả tìm kiếm"}<small>{scopeNames[scope.scope || "dataset"]}<span className={`agent-pool-state is-${entry.status}`}><StatusIcon status={entry.status} size={11} />{planStatus(entry.status)}</span></small></span>
            <span>{entry.results?.length ?? entry.count ?? ""}<ChevronRight size={13} /></span>
          </button>;
        })}</div>
        {!followingPools && busy && <button type="button" className="agent-follow-pools" onClick={() => {
          followLatestPool.current = true; setFollowingPools(true); feedbackParentPool.current = null;
          if (latestPool.current) showPool(latestPool.current, { automatic: true });
        }}>Theo dõi kết quả mới</button>}
        </div>
      </section>}
      <div className="agent-messages" ref={viewport} onScroll={() => {
        const node = viewport.current; follow.current = node.scrollHeight - node.scrollTop - node.clientHeight < 80;
      }}>
        {!messages.length && <div className="agent-empty"><div className="agent-empty-icon"><Bot size={29} /></div>
          <h2>Bạn muốn tìm khoảnh khắc nào?</h2><p>Mô tả một cảnh, đính kèm ảnh hoặc tìm tiếp từ nhóm kết quả đang xem.</p>
          {["Tìm một cảnh ngoài trời và xem thử các ảnh", "Tìm một cảnh có người đang mở cửa xe", "Tìm cảnh có chữ trên biển hiệu"].map((text) =>
            <button key={text} type="button" onClick={() => onCompose(text)}>{text}<ChevronRight size={14} /></button>)}
        </div>}
        {messages.map((item) => <article key={item.id} className={`agent-message is-${item.role}`}>
          <span className="agent-message-label">{item.role === "user" ? "Bạn" : provider === "demo" ? "Demo assistant" : "Codex"}</span>
          {(item.imageCount > 0 || item.frameCount > 0) && <small className="agent-message-label">{item.imageCount || 0} images · {item.frameCount || 0} frame references</small>}
          {(item.tools?.length > 0 || item.steps?.length > 0) && <details className="agent-thinking" open={busy && item.id === messages.at(-1)?.id ? true : undefined}>
            <summary><StatusIcon status={item.status || (busy && item.id === messages.at(-1)?.id ? 'running' : 'completed')} />
              <span>{busy && item.id === messages.at(-1)?.id ? phase : "Quá trình tìm kiếm"}</span><ChevronRight size={12} /></summary>
            <div className="agent-timeline">
              {activityTimeline(item).map(({ kind, data, key }) => {
                const running = kind === "tool" ? data.running : data.status === "running";
                const success = kind === "tool" ? data.success : data.status === "completed";
                const status = running ? 'running' : data.stopped || data.status === 'stopped' ? 'cancelled'
                  : success ? 'completed' : data.error || data.success === false || data.status === 'failed' ? 'failed' : 'queued';
                return <div key={key} className={`agent-activity is-${status}`}>
                  <span className="agent-activity-mark"><StatusIcon status={status} size={13} /></span>
                  <div><span>{kind === "tool" ? toolTitle(data.name) : stepTitle(data)}</span>
                    {data.output_count != null && <small>{data.output_count} {data.level === "segment" ? "đoạn" : "ảnh"}</small>}
                    {data.poolId && <button type="button" className="agent-pool-link" onClick={() => { const plan = plans.find(candidate => candidate.id === data.poolId); if (plan) showPool(plan); }}>
                      Xem {data.count ?? ""} kết quả <ChevronRight size={12} /></button>}
                    {data.error && <p className="agent-inline-error">{data.error}</p>}
                    {kind === "tool" && <details className="agent-technical"><summary>Chi tiết</summary><pre>{JSON.stringify(displayToolArguments(data.args), null, 2)}</pre></details>}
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
          {item.results && <button type="button" className="agent-show-results" disabled={busy}
            onClick={() => onCompose("Hiển thị lại nhóm ảnh này và giải thích lựa chọn.", { frameIds: item.results.map((row) => row.id) })}>
            Đưa {item.results.length} ảnh vào thanh chính ↗</button>}
        </article>)}
      </div>
      <footer className="agent-log-footer"><div className={`agent-phase is-${phaseStatus}`} role="status"><StatusIcon status={phaseStatus} size={12} />{phase || "Sẵn sàng"}</div>
        {error && <p className="agent-error" role="alert">{error}</p>}
      </footer>
    </section>}
  </>;
}
