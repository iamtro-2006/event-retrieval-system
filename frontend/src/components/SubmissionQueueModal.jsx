import KeyframeImage from "./KeyframeImage";
import { useEffect, useRef, useState } from "react";
import { Send, Trash2, X } from "lucide-react";
import { getVideoPreview } from "../api/retrievalAPI";
import { blocksDresSubmission, previewDresAnswer, submissionVerdictKey } from "../api/submissionAPI";
import { readTimestampSeconds } from "../utils/videoKeyframes.js";
import VideoModal from "./VideoModal";

export default function SubmissionQueueModal({ open, items, activeTask, taskError, verdicts = {}, previewRelay, onClose, onChange, onSubmit, onVideoAction, submitting, videoSearchOptions }) {
  const task = activeTask?.mode;
  const isVideo = task === "kis-t" || task === "kis-c" || task === "avs";
  const [answer, setAnswer] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [payloadPreview, setPayloadPreview] = useState(null);
  const [videoPreview, setVideoPreview] = useState(null);
  const [previewLoadingId, setPreviewLoadingId] = useState(null);
  const [previewError, setPreviewError] = useState("");
  const previewRequestRef = useRef(0);
  const eligible = item => readTimestampSeconds(item) !== null && !blocksDresSubmission(verdicts[item.queue_id]);
  const remaining = items.filter(eligible);
  const selected = isVideo ? remaining.find(item => item.queue_id === selectedId) || remaining[0] : null;
  const textAnswer = task === "qa" ? answer.trim() : "";
  const qaVerdict = verdicts[submissionVerdictKey(null, textAnswer)];
  const hasDraft = Boolean(selected || textAnswer);
  const previewKey = JSON.stringify([task, selected?.queue_id, textAnswer, previewRelay === null ? null : previewRelay || "backend"]);
  const currentPreview = payloadPreview?.key === previewKey ? payloadPreview : null;

  useEffect(() => {
    if (!open || !hasDraft || previewRelay === null) return undefined;
    const controller = new AbortController();
    previewDresAnswer({ task, item: selected, answer: textAnswer, relay: previewRelay, signal: controller.signal })
      .then(body => {
        if (!controller.signal.aborted) setPayloadPreview({ key: previewKey, body });
      })
      .catch(error => {
        if (!controller.signal.aborted) setPayloadPreview({ key: previewKey, error: error.message });
      });
    return () => controller.abort();
  }, [open, hasDraft, previewKey, previewRelay, selected, task, textAnswer]);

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
    const timestamp = readTimestampSeconds(item);
    if (timestamp === null) {
      setPreviewError("Choose a valid video timestamp before previewing the candidate.");
      return;
    }
    if (item.video_url && item.video_url !== "#") {
      setVideoPreview({ ...item, is_preview_timestamp: true, is_preview_frame: false });
      return;
    }

    setPreviewLoadingId(item.queue_id);
    try {
      const result = await getVideoPreview(item.dataset, item.video_id, {
        timestampMs: Math.round(timestamp * 1000),
      });
      if (requestId === previewRequestRef.current) {
        setVideoPreview({ ...result, timestamp, is_preview_timestamp: true });
      }
    } catch (error) {
      if (requestId === previewRequestRef.current) setPreviewError(error.message || "Cannot load video preview.");
    } finally {
      if (requestId === previewRequestRef.current) setPreviewLoadingId(null);
    }
  };

  return <><div className="submission-queue-backdrop" onClick={closeQueue}>
    <section className="submission-queue-modal" role="dialog" aria-modal="true" aria-labelledby="submission-queue-title"
      onClick={(event) => event.stopPropagation()}>
      <header>
        <div><h2 id="submission-queue-title">Submission Queue</h2>{task !== "qa" && <p>{items.length} frame(s)</p>}</div>
        <button type="button" onClick={closeQueue} aria-label="Close"><X size={18} /></button>
      </header>

      <div className="submission-task-tabs" aria-label="Active DRES task">
        <strong>{task?.toUpperCase() || "No supported active task"}{activeTask?.dataset ? ` · ${activeTask.dataset.toUpperCase()}` : ""}</strong>
        {activeTask && <span>{activeTask.name}</span>}
      </div>
      {!task && <p className="submission-validation-error">{taskError || "Log in and choose an active evaluation in Settings."}</p>}

      {task !== "qa" && <div className={`submission-queue-list${isVideo ? " has-selection" : ""}`}>
        {items.map((item) => {
          const timestamp = readTimestampSeconds(item);
          return <article key={item.queue_id}>
          {isVideo && <input type="radio" name="submission-candidate" checked={selected?.queue_id === item.queue_id} disabled={submitting || !eligible(item)} onChange={() => setSelectedId(item.queue_id)} aria-label={`Select ${item.video_id} at ${item.timestamp}s`} />}
          <button type="button" className="queue-preview-button" onClick={() => openVideoPreview(item)}
            aria-label={`Preview ${item.video_id} from frame ${item.frame_id}`}
            title="Preview video from this frame" disabled={previewLoadingId === item.queue_id}>
            <KeyframeImage src={item.image_url} alt={`${item.video_id} frame ${item.frame_id}`} />
          </button>
          <div><strong>{item.video_id}</strong><span>{String(item.dataset || item.collection || "Unknown dataset").toUpperCase()} · Frame {item.frame_id}</span><span>{timestamp === null ? "Timestamp unavailable" : `${timestamp.toFixed(3)}s · ${Math.round(timestamp * 1000)}ms`}</span>{verdicts[item.queue_id] && <span role="status">{verdicts[item.queue_id].status.toUpperCase()} · {verdicts[item.queue_id].message}</span>}</div>
          <button type="button" disabled={submitting} onClick={() => onChange(items.filter(candidate => candidate.queue_id !== item.queue_id))} aria-label="Remove frame"><Trash2 size={16} /></button>
        </article>;
        })}
        {!items.length && <p className="submission-empty">Add a keyframe or queue a position from the video player.</p>}
      </div>}
      {previewError && <p className="submission-validation-error" role="alert">{previewError}</p>}

      {task === "qa" && <label className="submission-answer">Answer (no frame required)<textarea value={answer} disabled={submitting} onChange={(event) => setAnswer(event.target.value)} placeholder="Enter the QA answer" /></label>}
      {task === "qa" && qaVerdict && <p role="status">{qaVerdict.status.toUpperCase()} · {qaVerdict.message}</p>}
      {hasDraft && <div className="submission-preview">
        <strong>DRES request</strong>
        {currentPreview?.body
          ? <pre>{JSON.stringify(currentPreview.body, null, 2)}</pre>
          : <p>{previewRelay === null ? "Configure the God Mode endpoint to preview the request." : currentPreview?.error || "Loading request…"}</p>}
      </div>}
      <footer>
        {task !== "qa" && <button type="button" onClick={() => onChange([])} disabled={!items.length || submitting}>Clear</button>}
        <button type="button" className="submission-send" disabled={!hasDraft || submitting || blocksDresSubmission(qaVerdict) || previewRelay === null}
          onClick={() => onSubmit({ task, item: selected, answer: textAnswer })}><Send size={16} />{submitting ? "Submitting…" : "Submit"}</button>
      </footer>
    </section>
  </div>
    <VideoModal key={videoPreview?.queue_id || videoPreview?.id || "queue-video-closed"}
      open={Boolean(videoPreview)} result={videoPreview}
      dataset={videoPreview?.dataset} layer={2200}
      onClose={() => setVideoPreview(null)} onSubmit={onVideoAction} {...videoSearchOptions} />
  </>;
}
