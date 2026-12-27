import { Sparkles, Cpu, Database, Grid2X2, Rows3, Timer, ArrowDownUp, LoaderCircle } from "lucide-react";
import './ResultToolbar.css';

export default function ResultToolbar({
  model,
  latency,
  grouped,
  sequenceView = false,
  finalPicks = false,
  onGroupedChange,
  dataset,
  availableDatasets = [],
  onCycleDataset,
  topK,
  onTopKChange,
  collapsed = false,
  canRerank = false,
  hasBoxes = false,
  showBoxes = false,
  onToggleBoxes,
  rerankDisabled = false,
  reranking = false,
  onRerank,
}) {
  if (collapsed && !canRerank && !hasBoxes) return null;
  const modelLabel = model === 'qwen3-vl-embedding-2b' ? 'Qwen3 VL · 2B' : model;
  const activeDataset = availableDatasets.find((item) => item.key === dataset);
  const datasetLabel = activeDataset?.label || String(dataset || '').toUpperCase();
  return (
    <div className={`result-toolbar${collapsed ? ' is-compact' : ''}`}>
      {!collapsed && <div className="result-engine" title={finalPicks ? "Deep Search" : model}>
        {finalPicks ? <Sparkles size={15} aria-hidden="true" /> : <Cpu size={15} aria-hidden="true" />}
        <span className="result-engine-name">{finalPicks ? 'Final Picks' : modelLabel}</span>
        {!finalPicks && <span className="result-latency" title="Search latency"><Timer size={13} aria-hidden="true" />{latency ?? '—'} ms</span>}
      </div>}
      <div className="result-view-controls">
        {!collapsed && <>
        {datasetLabel && (
          <button
            type="button"
            className="result-dataset-cycle"
            data-dataset={String(dataset || '').toLowerCase()}
            disabled={availableDatasets.length <= 1}
            onClick={onCycleDataset}
            title={availableDatasets.length > 1 ? `Switch dataset (current: ${datasetLabel})` : datasetLabel}
            aria-label={`Dataset ${datasetLabel}. Click to switch`}
          >
            <Database size={14} aria-hidden="true" />
            <span>{datasetLabel}</span>
          </button>
        )}
        {typeof topK === 'number' && onTopKChange && (
          <label className="result-density result-topk" title="Top K (synced with Settings)">
            <span>Top K</span>
            <input
              type="range"
              min="1"
              max="500"
              value={topK}
              aria-label="Top K"
              onChange={(e) => onTopKChange(Number(e.target.value))}
            />
            <strong>{topK}</strong>
          </label>
        )}
        <button
          type="button" className="result-layout-toggle"
          aria-label={grouped ? 'Group Video Rows' : sequenceView ? 'Flat List' : 'Grid View'}
          title={grouped ? sequenceView ? 'Switch to flat view' : 'Switch to grid view' : 'Group results by video'}
          aria-pressed={grouped}
          onClick={() => onGroupedChange(!grouped)}
        >
          {grouped ? <Rows3 size={15} /> : <Grid2X2 size={15} />}
          <span>{grouped ? 'Group view' : sequenceView ? 'Flat view' : 'Grid view'}</span>
        </button>
        </>}
        {hasBoxes && <button type="button" aria-pressed={showBoxes} onClick={onToggleBoxes}
          title={showBoxes ? "Hide bounding boxes" : "Show bounding boxes"}>
          Object Mask
        </button>}
        {canRerank && <button type="button" className="result-rerank-button"
          disabled={rerankDisabled || reranking} onClick={onRerank}
          title="Reorder the current results using your query" aria-label="Rerank current results">
          {reranking ? <LoaderCircle size={15} className="agent-spin" /> : <ArrowDownUp size={15} />}
          <span>{reranking ? 'Reranking…' : 'Rerank'}</span>
        </button>}
      </div>
    </div>
  );
}
