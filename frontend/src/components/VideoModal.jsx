import { DEFAULT_TOP_K } from "../searchDefaults.js";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Copy, ListPlus, Send, X } from "lucide-react";
import { getFrameIdxAtTimestamp, getVideoKeyframes, getVideoPreview } from "../api/retrievalAPI";
import { findActiveKeyframe, initialVideoMilliseconds, normalizeVideoKeyframes, readTimestampSeconds } from "../utils/videoKeyframes";
import VideoKeyframeStrip from "./VideoKeyframeStrip";
import SequenceMatchTimeline from './SequenceMatchTimeline';
import RefineButton from './RefineButton';
import VideoSemanticSearch from './VideoSemanticSearch';
import { attachVideoSource, playbackErrorMessage } from '../utils/videoPlayback';
import { usesS3Host } from "../api/mediaUrls";
import "./VideoModal.css";

export default function VideoModal({ open, result, dataset, ...props }) {
  if (!open || !result) return null;
  const initialMs = initialVideoMilliseconds(result);
  return <VideoPlayback key={`${dataset}:${result.video_id}:${initialMs}`} result={result} dataset={dataset} initialMs={initialMs} {...props} />;
}

export function VideoPlayback({ result, dataset, initialMs, onClose, onSubmit, layer = 40, autoPlay = true,
  embedded = false, seekRequest, sequenceMatches = [], selectedSequenceId, onSequenceSelect,
  modelKey, searchTopK = DEFAULT_TOP_K, candidateMultiplier, useTranslate = true, onSimilaritySearch, onSurroundingImages }) {
  const videoRef = useRef(null);
  const pendingSeek = useRef(initialMs);
  const copyTimer = useRef(null);
  const [currentMs, setCurrentMs] = useState(initialMs);
  const [positionSelectedFor, setPositionSelectedFor] = useState(null);
  const [mediaDurationMs, setMediaDurationMs] = useState(null);
  const [stepMs, setStepMs] = useState(500);
  const [strip, setStrip] = useState({ keyframes: [], loading: true, error: "" });
  const [copyState, setCopyState] = useState("");
  const [actionBusy, setActionBusy] = useState(false);
  const [error, setError] = useState("");
  const [playbackError, setPlaybackError] = useState("");
  const videoId = result.video_id;
  const positionKey = JSON.stringify([result.id, initialMs, seekRequest]);
  const hasTimestamp = readTimestampSeconds(result) !== null || positionSelectedFor === positionKey;

  useEffect(() => {
    const controller = new AbortController();
    getVideoKeyframes(dataset, videoId, { signal: controller.signal }).then((data) => {
      if (!controller.signal.aborted) setStrip({ keyframes: normalizeVideoKeyframes(data.keyframes), loading: false, error: "" });
    }).catch((err) => {
      if (!controller.signal.aborted) setStrip({ keyframes: [], loading: false, error: err.message });
    });
    return () => controller.abort();
  }, [dataset, videoId]);

  useEffect(() => {
    const closeOnEscape = (event) => { if (!embedded && event.key === "Escape") onClose?.(); };
    window.addEventListener("keydown", closeOnEscape);
    return () => {
      window.removeEventListener("keydown", closeOnEscape);
      window.clearTimeout(copyTimer.current);
    };
  }, [onClose, embedded]);

  useEffect(() => {
    if (!embedded) return;
    const request = requestAnimationFrame(() => {
      setCurrentMs(initialMs);
      pendingSeek.current = initialMs;
      if (videoRef.current?.readyState >= 1) videoRef.current.currentTime = initialMs / 1000;
    });
    return () => cancelAnimationFrame(request);
  }, [initialMs, seekRequest, embedded]);

  const activeIndex = useMemo(() => findActiveKeyframe(strip.keyframes, currentMs / 1000), [strip.keyframes, currentMs]);
  const activeFrame = strip.keyframes[activeIndex];
  const durationMs = mediaDurationMs ?? Math.max(initialMs + 1000, (strip.keyframes.at(-1)?.timestamp || 0) * 1000 + 1000);
  const fps = Number(activeFrame?.fps ?? result.fps ?? result.raw?.fps);
  const frameIdx = fps > 0 ? Math.round(currentMs / 1000 * fps) : activeFrame?.frame_idx ?? result.frame_idx ?? result.raw?.frame_idx;
  const source = result.video_url && result.video_url !== "#" ? result.video_url : "";
  const [signedUrl, setSignedUrl] = useState("");
  const remote = usesS3Host() && source.includes("/api/media/videos/");
  const videoUrl = remote ? signedUrl : source;

  useEffect(() => {
    if (!remote) return;
    const controller = new AbortController();
    fetch(source + "?signed=true", {
      signal: controller.signal,
      headers: { "ngrok-skip-browser-warning": "true" },
    }).then(response => {
      if (!response.ok) throw new Error("Cannot resolve video");
      return response.json();
    }).then(({ url }) => {
      if (!controller.signal.aborted) setSignedUrl(url);
    }).catch(err => {
      if (!controller.signal.aborted) setPlaybackError(err.message);
    });
    return () => controller.abort();
  }, [remote, source]);

  useEffect(() => attachVideoSource(videoRef.current, videoUrl), [videoUrl]);

  useEffect(() => {
    if (embedded) return;
    // Preview and Queue can open their own player without changing App's stack.
    document.querySelectorAll('video').forEach(video => {
      if (video !== videoRef.current && !video.paused) video.pause();
    });
  }, [embedded]);

  const seekTo = useCallback((value) => {
    if (!Number.isFinite(value)) return;
    const nextMs = Math.round(Math.max(0, Math.min(value, durationMs)));
    setPositionSelectedFor(positionKey);
    setCurrentMs(nextMs);
    pendingSeek.current = nextMs;
    if (videoRef.current?.readyState >= 1) videoRef.current.currentTime = nextMs / 1000;
  }, [durationMs, positionKey]);

  const updatePlaybackTime = (event) => {
    const seconds = event.currentTarget.currentTime;
    if (!Number.isFinite(seconds) || seconds < 0) return;
    if (seconds > 0) setPositionSelectedFor(positionKey);
    setCurrentMs(Math.round(seconds * 1000));
  };

  async function sendCurrent(action) {
    if (!hasTimestamp) return;
    setActionBusy(true);
    setError("");
    try {
      const preview = await getVideoPreview(dataset, videoId, { timestampMs: currentMs });
      const exactFrameId = Number(preview.frame_idx ?? preview.raw?.frame_idx ?? await getFrameIdxAtTimestamp(dataset, videoId, currentMs));
      await onSubmit?.({ ...result, ...preview, video_id: videoId, frame_id: exactFrameId, frame_idx: exactFrameId,
        timestamp: currentMs / 1000, image_url: preview.image_url || result.image_url,
        raw: { ...result.raw, ...preview.raw, frame_idx: exactFrameId } }, action);
    } catch (err) {
      setError(err.message);
    } finally {
      setActionBusy(false);
    }
  }

  async function copyId() {
    try {
      const exactFrameId = await getFrameIdxAtTimestamp(dataset, videoId, currentMs);
      await navigator.clipboard.writeText(`${videoId}, ${exactFrameId}`);
      setCopyState(`Copied ${exactFrameId}`);
    } catch {
      setCopyState("Copy failed");
    }
    window.clearTimeout(copyTimer.current);
    copyTimer.current = window.setTimeout(() => setCopyState(""), 1500);
  }

  return <div className={embedded ? "video-embedded-host" : "video-modal-backdrop"} style={embedded ? undefined : { zIndex: 3000 + layer }} onClick={embedded ? undefined : onClose}>
    <div className={embedded ? "video-playback-embedded video-modal--framework" : "video-modal video-modal--framework video-modal--with-search"} role={embedded ? "region" : "dialog"} aria-modal={embedded ? undefined : "true"} aria-label={`Video ${videoId}`} onClick={(event) => event.stopPropagation()}>
      <div className="video-modal-header">
        <div><h3>{videoId}</h3><p>
          {activeFrame && <>Keyframe {activeFrame.keyframe_id.padStart(6, "0")} · </>}
          {frameIdx != null && <>Frame {String(frameIdx).padStart(6, "0")} · </>}
          {(currentMs / 1000).toFixed(3)}s · {currentMs} ms
        </p></div>
        <div className="video-modal-header-actions">
          {activeFrame && <RefineButton result={{ ...result, ...activeFrame, video_id: videoId, frame_id: Number(activeFrame.keyframe_id),
            frame_name: activeFrame.frame_name || `${activeFrame.keyframe_id.padStart(6, "0")}.jpg` }} />}
          {!embedded && <button type="button" aria-label="Close video" onClick={onClose}><X size={18} /></button>}
        </div>
      </div>
      <div className="video-modal-columns">
        {!embedded && <VideoSemanticSearch key={`${dataset}:${videoId}`} dataset={dataset} videoId={videoId}
          modelKey={modelKey || result.model_key} topK={searchTopK} candidateMultiplier={candidateMultiplier}
          useTranslate={useTranslate} onSeek={seekTo} onSubmit={onSubmit}
          onSimilaritySearch={onSimilaritySearch} onSurroundingImages={onSurroundingImages} />}
        <section className="video-modal-main">
        {videoUrl ? <video ref={videoRef} className="video-player" src={videoUrl} controls autoPlay={autoPlay}
          onLoadedMetadata={(event) => {
            setPlaybackError('');
            const duration = event.currentTarget.duration;
            if (Number.isFinite(duration) && duration > 0) {
              const milliseconds = Math.round(duration * 1000);
              const target = Math.min(pendingSeek.current, milliseconds);
              setMediaDurationMs(milliseconds);
              setCurrentMs(target);
              event.currentTarget.currentTime = target / 1000;
            }
          }}
          onTimeUpdate={updatePlaybackTime}
          onSeeked={updatePlaybackTime}
          onPlaying={() => setPlaybackError('')}
          onError={(event) => setPlaybackError(playbackErrorMessage(event.currentTarget.error))}
        /> : <div className="video-missing">Video file not available.</div>}

        {embedded && sequenceMatches.length > 0 && <SequenceMatchTimeline matches={sequenceMatches}
          durationMs={durationMs} currentMs={currentMs} selectedId={selectedSequenceId} onSelect={onSequenceSelect} />}
        <div className="video-keyframe-row">
          <button type="button" className="video-timeline-step" aria-label={`Seek back ${stepMs} milliseconds`}
            title={`−${stepMs} ms`} onClick={() => seekTo(currentMs - stepMs)}><ChevronLeft size={20} /></button>
          {strip.loading ? <div className="video-keyframe-status" role="status">Loading keyframes…</div>
            : strip.error ? <div className="video-keyframe-status" role="alert">{strip.error}</div>
            : strip.keyframes.length ? <VideoKeyframeStrip keyframes={strip.keyframes} activeIndex={activeIndex} onSeek={seekTo} matches={sequenceMatches} />
            : <div className="video-keyframe-status">No keyframes with valid timestamps.</div>}
          <button type="button" className="video-timeline-step" aria-label={`Seek forward ${stepMs} milliseconds`}
            title={`+${stepMs} ms`} onClick={() => seekTo(currentMs + stepMs)}><ChevronRight size={20} /></button>
        </div>
        {activeFrame?.synthetic_timing && <p className="video-timing-notice">Mock timing: this video has no matching CSV mapping.</p>}
        {!hasTimestamp && <p className="video-timing-notice">Select a keyframe or enter a timestamp before submitting. Press Enter to use the displayed time.</p>}
        {error && <p className="video-playback-error" role="alert">{error}</p>}
        {playbackError && <div className="video-playback-error video-playback-retry" role="alert">
          <span>{playbackError}</span>
          <button type="button" onClick={() => { setPlaybackError(''); videoRef.current?.load(); }}>Retry video</button>
        </div>}

        <div className="video-controls-row">
          <div className="video-submit-row">
            <label>Seek step<select value={stepMs} onChange={(event) => setStepMs(Number(event.target.value))}>
              {[100, 250, 500, 1000].map((step) => <option key={step} value={step}>{step} ms</option>)}
            </select></label>
            <label>Exact ms<input aria-label="Exact video milliseconds" type="number" min="0" max={durationMs} value={currentMs}
              onChange={(event) => seekTo(event.currentTarget.valueAsNumber)}
              onKeyDown={(event) => { if (event.key === "Enter") seekTo(event.currentTarget.valueAsNumber); }} /></label>
          </div>
          <div className="video-action-row">
            <button type="button" onClick={copyId}><Copy size={16} />{copyState || "Copy ID"}</button>
            <button type="button" disabled={actionBusy || !hasTimestamp} onClick={() => sendCurrent("queue")}><ListPlus size={16} />Queue</button>
            <button type="button" className="video-submit-button" disabled={actionBusy || !hasTimestamp} onClick={() => sendCurrent("submit")}><Send size={16} />Submit</button>
          </div>
        </div>
      </section></div>
    </div>
  </div>;
}
