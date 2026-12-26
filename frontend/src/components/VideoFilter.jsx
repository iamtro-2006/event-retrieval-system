import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { History, ThumbsDown, ThumbsUp, X } from "lucide-react";

const VideoFilterContext = createContext(null);
// Shared by the composer, sidebar and every frame, including modal frames.
// eslint-disable-next-line react-refresh/only-export-components
export const useVideoFilter = () => useContext(VideoFilterContext);

export function VideoFilterProvider({ children }) {
  const [ids, setIds] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("vireta-video-cache") || "[]");
      return Array.isArray(saved) ? [...new Set(saved.filter((id) => typeof id === "string" && id.trim()))] : [];
    } catch { return []; }
  });
  const [enabled, setEnabled] = useState(false);
  const [open, setOpen] = useState(false);
  const [notice, setNotice] = useState("");
  const currentIds = useRef(ids);
  const timer = useRef(null);
  const notify = (message) => {
    setNotice(message);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setNotice(""), 3500);
  };
  useEffect(() => () => clearTimeout(timer.current), []);
  const save = (value) => {
    const next = typeof value === "function" ? value(currentIds.current) : value;
    currentIds.current = next;
    setIds(next);
    try { localStorage.setItem("vireta-video-cache", JSON.stringify(next)); }
    catch { notify("The video cache could not be saved for the next page load."); }
  };
  const add = (id) => {
    if (!id) return;
    if (currentIds.current.includes(id)) { notify(`${id} is already in the cache.`); return; }
    save([...currentIds.current, id]);
    notify(`Added ${id}.`);
  };
  const remove = (id) => save(currentIds.current.filter((value) => value !== id));
  const activeIds = useMemo(() => enabled && ids.length ? ids : [], [enabled, ids]);
  return <VideoFilterContext.Provider value={{ ids, enabled, setEnabled, open, setOpen, add, remove, save, notify, activeIds }}>
    {children}
    {notice && <div className="video-cache-notice" role="status">{notice}</div>}
  </VideoFilterContext.Provider>;
}

export function VideoFilterBar() {
  const { ids, open, setOpen, remove } = useVideoFilter();
  if (!open) return null;
  return (
    <div className="video-cache-backdrop" onClick={() => setOpen(false)}>
      <section className="video-cache-panel" role="dialog" aria-modal="true" aria-label="Video ID cache" onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          if (event.key === "Escape") setOpen(false);
          if (event.key === "Tab") {
            const buttons = event.currentTarget.querySelectorAll("button");
            const first = buttons[0];
            const last = buttons[buttons.length - 1];
            if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
            else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
          }
        }}>
        <header><strong><History size={16} /> Video ID cache ({ids.length})</strong><button autoFocus type="button" onClick={() => setOpen(false)} aria-label="Close cache"><X size={18} /></button></header>
        <p>The Filter button immediately limits visible results and future searches to cached video IDs. An empty cache shows all videos.</p>
        {!ids.length ? <p>The cache is empty.</p> : <ol>{ids.map((id) => <li key={id}><span>{id}</span><button type="button" onClick={() => remove(id)} aria-label={`Remove ${id}`}><X size={14} /></button></li>)}</ol>}
      </section>
    </div>
  );
}

export function VideoVotes({ videoId }) {
  const filter = useVideoFilter();
  if (!filter) return null;
  return <>
    <button className="vote-button like" type="button" aria-label={`Add ${videoId} to cache`} title="Add video to cache"
      aria-pressed={filter.ids.includes(videoId)} onClick={(event) => { event.stopPropagation(); filter.add(videoId); }}><ThumbsUp size={13} /></button>
    <button className="vote-button dislike" type="button" aria-label={`Remove ${videoId} from cache`} title="Remove video from cache"
      onClick={(event) => { event.stopPropagation(); filter.remove(videoId); }}><ThumbsDown size={13} /></button>
  </>;
}
