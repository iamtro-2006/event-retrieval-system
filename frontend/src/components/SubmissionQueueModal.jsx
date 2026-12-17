import KeyframeImage from "./KeyframeImage";
import { useMemo, useRef, useState } from "react";
import { GripVertical, Send, Trash2, X } from "lucide-react";
import { getVideoPreview } from "../api/retrievalAPI";
import VideoModal from "./VideoModal";

const TASKS = ["kis", "trake", "qa"];

function mediaAnswer(item) {
  const timeMs = Math.round(Number(item.timestamp || 0) * 1000);
  return { mediaItemName: item.video_id, start: timeMs, end: timeMs };
}

export default function SubmissionQueueModal({ open, items, onClose, onChange, onSubmit, onVideoAction, submitting, videoSearchOptions }) {
  const [task, setTask] = useState("kis");
  const [answer, setAnswer] = useState("");
  const [dragIndex, setDragIndex] = useState(null);
  const [videoPreview, setVideoPreview] = useState(null);
  const [previewLoadingId, setPreviewLoadingId] = useState(null);
  const [previewError, setPreviewError] = useState("");
  const previewRequestRef = useRef(0);
  const preview = useMemo(() => {
    if (!items.length) return null;
    if (task === "qa") {
      const item = items[0];
      const timeMs = Math.round(Number(item.timestamp || 0) * 1000);
      return { answerSets: [{ answers: [{ text: `QA-${answer || "<ANSWER>"}-${item.video_id}-${timeMs}` }] }] };
    }
    if (task === "trake") {
      const videoId = items[0].video_id;
      const frameIds = items.map((item) => Number(item.frame_id || 0)).join(",");
      return { answerSets: [{ answers: [{ text: `TR-${videoId}-${frameIds}` }] }] };
    }
    const selected = task === "kis" ? [items[0]] : items;
    return { answerSets: [{ answers: selected.map(mediaAnswer) }] };
  }, [answer, items, task]);
  const invalidTrake = task === "trake" && new Set(items.map((item) => item.video_id)).size > 1;
  if (!open) return null;

  const closeQueue = () => {
    previewRequestRef.current += 1;
    setVideoPreview(null);
    setPreviewLoadingId(null);
    setPreviewError("");
    onClose();
  };

  const openVideoPreview = async (item) => {
    const requestId = ++previewRequestRef.current;
    setPreviewError("");
    setPreviewLoadingId(null);
    if (item.video_url && item.video_url !== "#") {
      setVideoPreview({ ...item, is_preview_timestamp: true, is_preview_frame: false });
      return;
    }

    setPreviewLoadingId(item.queue_id);
    try {
      const result = await getVideoPreview(item.dataset, item.video_id, {
        timestampMs: Math.round(Number(item.timestamp || 0) * 1000),
      });
      if (requestId === previewRequestRef.current) {
        setVideoPreview({ ...result, timestamp: item.timestamp, is_preview_timestamp: true });
      }
    } catch (error) {
      if (requestId === previewRequestRef.current) setPreviewError(error.message || "Cannot load video preview.");
    } finally {
      if (requestId === previewRequestRef.current) setPreviewLoadingId(null);
    }
  };

  const move = (from, to) => {
    if (from == null || from === to) return;
    const next = [...items];
    const [item] = next.splice(from, 1);
    next.splice(to, 0, item);
    onChange(next);
  };

  return <><div className="submission-queue-backdrop" onClick={closeQueue}>
    <section className="submission-queue-modal" onClick={(event) => event.stopPropagation()}>
      <header>
        <div><h2>Submission Queue</h2><p>{items.length} frame(s)</p></div>
        <button type="button" onClick={closeQueue} aria-label="Close"><X size={18} /></button>
      </header>

      <nav className="submission-task-tabs" aria-label="Submission task">
        {TASKS.map((value) => <button key={value} type="button" className={task === value ? "active" : ""} onClick={() => setTask(value)}>{value.toUpperCase()}</button>)}
      </nav>

      <div className="submission-queue-list">
        {items.map((item, index) => <article key={item.queue_id} draggable
          onDragStart={() => setDragIndex(index)} onDragOver={(event) => event.preventDefault()}
          onDrop={() => { move(dragIndex, index); setDragIndex(null); }}>
          <GripVertical size={18} className="queue-grip" />
          <button type="button" className="queue-preview-button" onClick={() => openVideoPreview(item)}
            aria-label={`Preview ${item.video_id} from frame ${item.frame_id}`}
            title="Preview video from this frame" disabled={previewLoadingId === item.queue_id}>
            <KeyframeImage src={item.image_url} alt={`${item.video_id} frame ${item.frame_id}`} />
          </button>
          <div><strong>{item.video_id}</strong><span>Frame {item.frame_id}</span><span>{Number(item.timestamp || 0).toFixed(3)}s · {Math.round(Number(item.timestamp || 0) * 1000)}ms</span></div>
          <button type="button" onClick={() => onChange(items.filter((_, itemIndex) => itemIndex !== index))} aria-label="Remove frame"><Trash2 size={16} /></button>
        </article>)}
        {!items.length && <p className="submission-empty">Add a keyframe or queue a position from the video player.</p>}
      </div>
      {previewError && <p className="submission-validation-error" role="alert">{previewError}</p>}

      {task === "qa" && <label className="submission-answer">Answer<textarea value={answer} onChange={(event) => setAnswer(event.target.value)} placeholder="Enter the QA answer" /></label>}
      {invalidTrake && <p className="submission-validation-error">TRAKE only accepts frames from the same video.</p>}
      <div className="submission-preview"><strong>JSON preview</strong><pre>{preview ? JSON.stringify(preview, null, 2) : "Queue is empty"}</pre></div>
      <footer>
        <button type="button" onClick={() => onChange([])} disabled={!items.length}>Clear</button>
        <button type="button" className="submission-send" disabled={!items.length || submitting || invalidTrake || (task === "qa" && !answer.trim())}
          onClick={() => onSubmit({ task, items, answer })}><Send size={16} />{submitting ? "Submitting…" : `Submit ${task.toUpperCase()}`}</button>
      </footer>
    </section>
  </div>
    <VideoModal key={videoPreview?.queue_id || videoPreview?.id || "queue-video-closed"}
      open={Boolean(videoPreview)} result={videoPreview}
      dataset={videoPreview?.dataset} layer={2200}
      onClose={() => setVideoPreview(null)} onSubmit={onVideoAction} {...videoSearchOptions} />
  </>;
}
