import KeyframeImage from "./KeyframeImage";
import { memo, useMemo } from "react";
import { Images, ListPlus, Play, Search, Send } from "lucide-react";
import HighlightedSnippet from "./HighlightedSnippet";
import { VideoVotes } from "./VideoFilter";
import RefineButton from './RefineButton';
import ObjectOverlay from './ObjectOverlay';

function makeFrameResult(result, frame, idx) {
  const frameId = Number(frame.frame_id ?? frame.keyframe_id ?? frame.keyframe_id_int ?? idx);
  const timestamp = Number(frame.timestamp_sec ?? frame.timestamp ?? result.timestamp ?? 0);
  const score = Number(frame.score ?? frame.similarity ?? frame.candidate_score ?? result.similarity ?? 0);
  return {
    ...result,
    ...frame,
    search_mode: frame.search_mode ?? result.search_mode,
    matched_texts: frame.matched_texts ?? result.matched_texts ?? [],
    caption: ["asr", "caption"].includes(result.search_mode)
      ? (result.matched_texts?.join(" ") || result.caption || frame.caption || "")
      : (frame.caption || result.caption || ""),
    id: `${result.id}_q${frame.sub_query_idx ?? idx}_${frameId}`,
    video_id: frame.video_id || result.video_id,
    video_url: frame.video_url || result.video_url,
    frame_id: frameId,
    frame_name: frame.frame_name || `${String(frameId).padStart(6, "0")}.jpg`,
    image_url: frame.image_url || result.image_url,
    timestamp,
    similarity: score,
    matched_sequence: [],
    mask_annotations: frame.mask_annotations ?? null,
  };
}

const TemporalSequence = memo(function TemporalSequence({
  result,
  index = 0,
  selectedId,
  onSelect,
  onSubmit,
  onPlay,
  onSimilaritySearch,
  onSurroundingImages,
  query,
  sectionRef,
  deferred = false,
  contained = false,
  onActivate,
  active = false,
}) {
  const sequence = useMemo(
    () => Array.isArray(result?.matched_sequence) ? result.matched_sequence : [],
    [result?.matched_sequence]
  );
  // ASR and caption hits share ONE segment text across every frame in the
  // sequence and show it once in the header below. Temporal hits don't set
  // `matched_texts`.
  const hasSharedSegmentText = Array.isArray(result?.matched_texts) && result.matched_texts.length > 0;
  const frameResults = useMemo(
    () => deferred ? [] : sequence.map((frame, idx) => makeFrameResult(result, frame, idx)),
    [result, sequence, deferred]
  );

  if (!sequence.length) return null;
  if (deferred) {
    return (
      <section ref={sectionRef} className="temporal-sequence-block sequence-placeholder" aria-hidden="true">
        <div className="temporal-frame-row">
          {sequence.map((_, i) => <span key={i} />)}
        </div>
      </section>
    );
  }
  const sequenceOrder = index + 1;
  const segmentId = result.segment_id ?? result.raw?.segment_id;
  const isSegment = ["asr", "caption"].includes(result.search_mode);
  const segmentKind = result.search_mode === "asr" ? "ASR" : "Segment";
  const segmentNumber = segmentId ? String(segmentId).split(":").at(-1) : null;
  const startTime = Number(result.temporal?.start_time ?? result.timestamp ?? 0).toFixed(2);
  const endTime = Number(result.temporal?.end_time ?? result.timestamp ?? 0).toFixed(2);
  const segmentTag = `${segmentKind} #${segmentNumber || sequenceOrder}`;
  const seqTag = segmentNumber ? `Seq ${segmentNumber}` : `Seq #${sequenceOrder}`;
  const headerLabel = isSegment
    ? (contained
      ? `${segmentTag} · ${startTime}–${endTime}s`
      : segmentNumber
        ? `#${sequenceOrder} · ${segmentTag} · ${startTime}–${endTime}s`
        : `${segmentTag} · ${startTime}–${endTime}s`)
    : (contained
      ? `${result.video_id}${segmentNumber ? ` · Seq ${segmentNumber}` : ""} · ${startTime}–${endTime}s`
      : `${seqTag} · ${result.video_id} · ${startTime}–${endTime}s`);

  return (
    <section ref={sectionRef} className={`temporal-sequence-block temporal-events-${Math.min(sequence.length, 6)}${contained ? ' is-contained' : ''}${active ? ' is-previewing' : ''}`} style={{ "--sequence-event-total": sequence.length, "--stagger-index": index }}>
      <div className="temporal-sequence-toolbar temporal-sequence-header">
        <div title={segmentId || result.video_id}>
          {contained && <button type="button" className="sequence-rank-button" onClick={onActivate} aria-pressed={active} aria-label={`Preview sequence ${sequenceOrder}`}>#{sequenceOrder}</button>}
          {contained && isSegment && <span className="sequence-video-id">{result.video_id}</span>}
          <strong>{headerLabel}</strong>
        </div>
        <span className="temporal-sequence-meta">
          {Number(result.temporal?.start_time ?? result.timestamp ?? 0).toFixed(2)}s
          → {Number(result.temporal?.end_time ?? result.timestamp ?? 0).toFixed(2)}s
        </span>
        <div className="temporal-sequence-actions">
          <button type="button" className="temporal-pill-btn" onClick={() => onPlay?.(result)}>
            <Play size={13} fill="currentColor" /><span className="action-label">Play</span>
          </button>
          <button type="button" className="temporal-pill-btn" onClick={() => onSubmit?.(result, "queue")}>
            <ListPlus size={13} /><span className="action-label">Queue</span>
          </button>
          <button type="button" className="temporal-pill-btn temporal-submit-btn" onClick={() => onSubmit?.(result)}>
            <Send size={13} /><span className="action-label">Submit</span>
          </button>
        </div>
      </div>

      <div className={contained ? 'sequence-frames-scroll' : undefined}><div className="temporal-frame-row">
          {sequence.map((frame, idx) => {
            const frameResult = frameResults[idx];
            const isSelected = frameResult.id === selectedId;
            return (
              <article
                key={frameResult.id}
                className={`temporal-frame-card ${isSelected ? "selected" : ""}`}
                onClick={() => onSelect?.(frameResult)}
              >
                <div className="temporal-frame-thumb">
                  <VideoVotes videoId={frameResult.video_id} />
                  <KeyframeImage src={frameResult.image_url} alt={`Event ${idx + 1}`} loading="lazy" decoding="async" />
                  <ObjectOverlay result={frameResult} />
                  <span className="temporal-query-badge">{isSegment ? "F" : "E"}{idx + 1}</span>
                  <button
                    className="play-button"
                    type="button"
                    aria-label={`Play ${frameResult.video_id} from ${frameResult.timestamp.toFixed(2)} seconds`}
                    onClick={(event) => {
                      event.stopPropagation();
                      onPlay?.(frameResult);
                    }}
                  >
                    <Play size={18} fill="currentColor" />
                  </button>
                </div>
                <div className="temporal-frame-footer">
                  <strong>{frameResult.video_id}/{String(frameResult.frame_id).padStart(6, "0")}</strong>
                  <span>{frameResult.timestamp.toFixed(2)}s</span>
                </div>
                <div className="temporal-frame-actions-row">
                  <RefineButton result={frameResult} />
                  <button type="button" aria-label="Find similar frames" title="Similar" onClick={(e) => { e.stopPropagation(); onSimilaritySearch?.(frameResult); }}>
                    <Search size={12} /><span className="action-label">Similar</span>
                  </button>
                  <button type="button" aria-label="Show surrounding frames" title="Surround" onClick={(e) => { e.stopPropagation(); onSurroundingImages?.(frameResult); }}>
                    <Images size={12} /><span className="action-label">Surround</span>
                  </button>
                  <button type="button" aria-label="Add frame to queue" title="Queue" onClick={(e) => { e.stopPropagation(); onSubmit?.(frameResult, "queue"); }}>
                    <ListPlus size={12} /><span className="action-label">Queue</span>
                  </button>
                  <button type="button" aria-label="Submit frame" title="Submit" onClick={(e) => { e.stopPropagation(); onSubmit?.(frameResult); }}>
                    <Send size={12} /><span className="action-label">Submit</span>
                  </button>
                </div>
                {!hasSharedSegmentText && frame.sub_query && (
                  <div className="temporal-frame-query">
                    <HighlightedSnippet
                      text={frame.sub_query}
                      query={query}
                      maxLength={90}
                      highlight={false}
                    />
                  </div>
                )}
              </article>
            );
          })}
      </div></div>
    </section>
  );
});

export default TemporalSequence;
