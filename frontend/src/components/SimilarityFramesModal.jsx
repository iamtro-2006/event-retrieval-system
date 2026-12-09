import { useMemo } from "react";
import { X } from "lucide-react";
import VirtualResultGrid from './VirtualResultGrid';

export default function SimilarityFramesModal({
  open,
  sourceResult,
  frames = [],
  loading = false,
  columns = 5,
  onColumnsChange,
  onClose,
  onSelect,
  onSubmit,
  onPlay,
  onSimilaritySearch,
  onSurroundingImages,
  layer = 1,
}) {
  const sourceIndex = useMemo(() => frames.findIndex(frame => frame.video_id === sourceResult?.video_id &&
    Number(frame.frame_id) === Number(sourceResult?.frame_id)), [frames, sourceResult?.video_id, sourceResult?.frame_id]);

  if (!open || !sourceResult) return null;

  return (
    <div className="surround-modal-backdrop" style={{ zIndex: 3000 + layer }} onClick={onClose}>
      <div className="surround-modal video-frames-browser" onClick={(e) => e.stopPropagation()}>
        <div className="surround-modal-header">
          <div>
            <h2>Similar Frames</h2>
            <p>
              Source: {sourceResult.video_id}/
              {String(sourceResult.frame_id).padStart(6, "0")}
            </p>
          </div>

          <div className="surround-modal-controls">
            <label>
              Columns
              <input
                type="range"
                min="2"
                max="8"
                value={columns}
                onChange={(e) => onColumnsChange?.(Number(e.target.value))}
              />
              <span>{columns}</span>
            </label>

            <button className="modal-close-btn" type="button" aria-label="Close similar frames" onClick={onClose}>
              <X size={18} />
            </button>
          </div>
        </div>

        {loading && (
          <div className="surround-loading">
            Loading similar frames...
          </div>
        )}

        <VirtualResultGrid results={frames} columns={columns} selectedId={frames[sourceIndex]?.id}
          focusIndex={sourceIndex} revision={frames} onSelect={onSelect} onSubmit={onSubmit}
          onPlay={onPlay} onSimilaritySearch={onSimilaritySearch} onSurroundingImages={onSurroundingImages} />
      </div>
    </div>
  );
}
