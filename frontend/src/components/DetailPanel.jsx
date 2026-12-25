import KeyframeImage from "./KeyframeImage";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  X,
  Info,
  Play,
  Copy,
  ExternalLink,
  FileImage,
  Clock,
  Video,
  Gauge,
  Star,
  Send,
} from "lucide-react";
import { getNeighborFrames } from "../utils/frameUtils";
import { buildSurroundingFrames } from "../utils/surroundingFrames";
import VideoModal from "./VideoModal";
import RefineButton from './RefineButton';
import ObjectOverlay from './ObjectOverlay';
import { usesS3Host } from "../api/mediaUrls";
import { getFrameInfo, getFrameIdxAtTimestamp, getSurroundingFrames } from "../api/retrievalAPI";

export default function DetailPanel({ result, dataset, onClose, onSubmit, videoSearchOptions }) {
  const [videoOpen, setVideoOpen] = useState(false);
  const [activeResult, setActiveResult] = useState(result);
  const [timelineLoadingId, setTimelineLoadingId] = useState(null);
  const centerRef = useRef(null);
  const [neighbors, setNeighbors] = useState(null);
  const video = activeResult?.video_id;
  const frameId = Number(activeResult?.frame_id ?? activeResult?.keyframe_id);
  const indexed = usesS3Host() && Boolean(video) && Number.isSafeInteger(frameId);
  const radius = 10;
  const rows = neighbors?.video === video && neighbors?.dataset === dataset ? neighbors.rows : null;
  const center = rows?.findIndex(row => Number(row.frame_id) === frameId) ?? -1;
  const needsWindow = indexed && (center < 0 ||
    (center < 3 && neighbors.moreLeft) ||
    (rows.length - center <= 3 && neighbors.moreRight));

  useEffect(() => {
    if (!needsWindow) return;
    const controller = new AbortController();
    getSurroundingFrames(dataset, video, frameId, radius, { signal: controller.signal })
      .then(frames => {
        if (controller.signal.aborted) return;
        const i = frames.findIndex(row => Number(row.frame_id) === frameId);
        if (i < 0) throw new Error("Selected keyframe missing");
        setNeighbors({ video, dataset, rows: frames,
          moreLeft: i === radius, moreRight: frames.length - i - 1 === radius });
      })
      .catch(() => {
        if (!controller.signal.aborted && center < 0) setNeighbors({ video, dataset, rows: [] });
      });
    return () => controller.abort();
  }, [needsWindow, dataset, video, frameId]);

  const surroundingFrames = useMemo(() => {
    if (!activeResult) return [];
    if (!indexed || rows?.length === 0) return buildSurroundingFrames(activeResult, 5);
    if (center < 0) return buildSurroundingFrames(activeResult, 0);
    return rows.map((row, i) => ({
      result: row,
      frameId: row.frame_id,
      frameName: row.frame_name || String(row.frame_id).padStart(6, "0"),
      imageUrl: row.image_url,
      offset: i - center,
      isCurrent: i === center,
    }));
  }, [activeResult, indexed, rows, center]);

  useLayoutEffect(() => {
    const selected = centerRef.current;
    if (!selected) return;
    const strip = selected.parentElement;
    const centerSelected = () => {
      const bounds = strip.getBoundingClientRect();
      const rect = selected.getBoundingClientRect();
      const delta = rect.left + rect.width / 2 - bounds.left - strip.clientWidth / 2;
      if (Math.abs(delta) > 0.5) strip.scrollLeft += delta;
    };
    centerSelected();
    const observer = new ResizeObserver(centerSelected);
    observer.observe(strip);
    return () => observer.disconnect();
  }, [surroundingFrames]);

  if (!activeResult) return null;

  const similarity = Number(activeResult.similarity ?? 0);
  const scoreNumber = Math.max(0, Math.min(similarity * 100, 100));
  const scoreText = scoreNumber.toFixed(1);

  const keyframeId = Number(
    activeResult.raw?.keyframe_id_int ??
      activeResult.raw?.keyframe_id ??
      activeResult.frame_id ??
      0
  );

  const frameIdx = Number(activeResult.raw?.frame_idx ?? activeResult.frame_id ?? 0);
  const { prev, current, next } = getNeighborFrames(keyframeId);

  const timestamp = Number(activeResult.timestamp ?? 0);
  const isSegmentMode = ["asr", "shot", "caption"].includes(activeResult.search_mode);
  const segmentText = Array.isArray(activeResult.matched_texts)
    ? activeResult.matched_texts.join(" ")
    : "";
  const detailText = isSegmentMode
    ? (segmentText || activeResult.caption)
    : activeResult.caption;

  async function handleCopyPath() {
    try {
      await navigator.clipboard.writeText(activeResult.path ?? "");
    } catch {
      console.error("Cannot copy path");
    }
  }

  async function handleCopyFrameId() {
    const videoId = activeResult.video_id ?? "";
    const timestampMs = Math.max(0, Math.round(timestamp * 1000));
    try {
      const frameIdx = await getFrameIdxAtTimestamp(dataset, videoId, timestampMs);
      await navigator.clipboard.writeText(`${videoId}, ${frameIdx}`);
    } catch {
      console.error("Cannot copy frame id");
    }
  }

  async function handleTimelineClick(frame) {
    const clickedKeyframeId = Number(frame.keyframeId ?? frame.frameId ?? 0);

    if (frame.isCurrent || !Number.isFinite(clickedKeyframeId)) {
      return;
    }

    if (!frame.result) setTimelineLoadingId(clickedKeyframeId);

    try {
      const nextResult = frame.result ?? await getFrameInfo(
        dataset,
        activeResult.video_id,
        clickedKeyframeId
      );

      setActiveResult({
        ...nextResult,
        similarity: activeResult.similarity,
        search_mode: activeResult.search_mode,
        matched_texts: activeResult.matched_texts,
        caption: isSegmentMode
          ? (segmentText || activeResult.caption || nextResult.caption || "")
          : (nextResult.caption || activeResult.caption || ""),
      });
    } catch (err) {
      console.error("Cannot load frame info:", err);
    } finally {
      setTimelineLoadingId(null);
    }
  }

  function handleSubmit() {
    onSubmit?.(activeResult);
  }

  return (
    <>
      <aside className="detail-panel">
        <div className="detail-header">
          <h3>
            <Info size={16} />
            Asset Metadata
          </h3>

          <button className="detail-close-button" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="detail-preview">
          <KeyframeImage
            src={activeResult.image_url}
            alt={activeResult.path ?? "selected frame"}
            onError={(e) => {
              e.currentTarget.style.display = "none";
            }}
          />

          <ObjectOverlay result={activeResult} />
          <button
            className="detail-play-button"
            onClick={() => setVideoOpen(true)}
          >
            <Play size={20} fill="currentColor" />
          </button>
        </div>

        <div className="surrounding-timeline">
          {surroundingFrames.map((frame) => {
            const clickedKeyframeId = Number(frame.keyframeId ?? frame.frameId ?? 0);
            const isLoading = timelineLoadingId === clickedKeyframeId;

            return (
              <button
                key={frame.result ? frame.frameId : `${frame.frameId}-${frame.offset}`}
                ref={frame.isCurrent ? centerRef : null}
                type="button"
                className={
                  frame.isCurrent
                    ? "timeline-frame current center"
                    : "timeline-frame"
                }
                title={`${frame.frameName} (${frame.offset})`}
                disabled={isLoading}
                onClick={() => handleTimelineClick(frame)}
              >
                <KeyframeImage src={frame.imageUrl} alt={frame.frameName} />

                {frame.isCurrent && (
                  <span className="timeline-center-star">
                    <Star size={12} fill="currentColor" />
                  </span>
                )}

                <span className="timeline-offset">
                  {isLoading ? "..." : frame.offset === 0 ? "0" : frame.offset}
                </span>
              </button>
            );
          })}
        </div>

        <div className="detail-actions detail-actions-4">
          <RefineButton result={activeResult} />
          <button type="button" onClick={() => setVideoOpen(true)}>
            <Play size={14} />
            Play
          </button>

          <button type="button" onClick={handleCopyPath}>
            <Copy size={14} />
            Copy Path
          </button>

          <button type="button" className="detail-copy-frame" onClick={handleCopyFrameId}>
            <Copy size={14} />
            Copy ID
          </button>

          {activeResult.image_url ? (
            <a href={activeResult.image_url} target="_blank" rel="noreferrer">
              <ExternalLink size={14} />
              Open Image
            </a>
          ) : (
            <button type="button" disabled>
              <ExternalLink size={14} />
              No Image
            </button>
          )}

          <button
            type="button"
            className="detail-submit-inline"
            onClick={handleSubmit}
          >
            <Send size={14} />
            Submit
          </button>
        </div>

        <div className="detail-section">
          <h4>Core Information</h4>

          <MetadataRow
            icon={<FileImage size={14} />}
            label="Keyframe"
            value={activeResult.frame_name ?? current}
          />

          <MetadataRow
            icon={<FileImage size={14} />}
            label="Frame idx"
            value={frameIdx}
          />

          <MetadataRow
            icon={<Video size={14} />}
            label="Video"
            value={activeResult.video_id ?? "Unknown"}
          />

          <MetadataRow
            icon={<Clock size={14} />}
            label="Timestamp"
            value={`${timestamp.toFixed(2)}s`}
          />

          <MetadataRow
            icon={<Gauge size={14} />}
            label="Similarity"
            value={`${scoreText}%`}
            strong
          />

          <div className="detail-score-track">
            <div style={{ width: `${scoreNumber}%` }} />
          </div>
        </div>

        <div className="detail-section">
          <h4>Path</h4>

          <p className="detail-path" title={activeResult.path}>
            {activeResult.path ?? "No path available"}
          </p>
        </div>

        <div className="detail-section">
          <h4>Neighbor Keyframes</h4>

          <div className="neighbor-grid">
            <NeighborFrame label="Previous" value={prev} />
            <NeighborFrame label="Current" value={current} active />
            <NeighborFrame label="Next" value={next} />
          </div>
        </div>

        <div className="detail-section">
          <h4>{activeResult.search_mode === "asr" ? "Transcript" : activeResult.search_mode === "shot" ? "Shot" : "Caption"}</h4>

          <p className="detail-caption">
            {detailText || (activeResult.search_mode === "asr" ? "No transcript available for this segment." : activeResult.search_mode === "shot" ? "Shot segment" : "No caption available for this frame.")}
          </p>
        </div>
      </aside>

      <VideoModal
        key={`${activeResult.id}-${videoOpen ? "open" : "closed"}`}
        open={videoOpen}
        result={activeResult}
        dataset={dataset}
        onClose={() => setVideoOpen(false)}
        onSubmit={onSubmit}
        {...videoSearchOptions}
      />
    </>
  );
}

function MetadataRow({ icon, label, value, strong = false }) {
  return (
    <div className="metadata-row">
      <div className="metadata-label">
        {icon}
        <span>{label}</span>
      </div>

      <span className={strong ? "metadata-value strong" : "metadata-value"}>
        {value}
      </span>
    </div>
  );
}

function NeighborFrame({ label, value, active = false }) {
  return (
    <div className={active ? "neighbor-frame active" : "neighbor-frame"}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
