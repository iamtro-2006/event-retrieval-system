import { Cpu, Grid2X2, Grid3X3, Rows3, Scan, Timer } from "lucide-react";
import './ResultToolbar.css';

export default function ResultToolbar({
  model,
  latency,
  columns,
  grouped,
  onColumnsChange,
  onGroupedChange,
  hasMasks = false,
  masksVisible = false,
  onMasksToggle,
  collapsed = false,
}) {
  if (collapsed && !hasMasks) return null;
  const modelLabel = model === 'qwen3-vl-embedding-2b' ? 'Qwen3 VL · 2B' : model;
  return (
    <div className={`result-toolbar${collapsed ? ' is-compact' : ''}`}>
      {!collapsed && <div className="result-engine" title={model}>
        <Cpu size={15} aria-hidden="true" />
        <span className="result-engine-name">{modelLabel}</span>
        <span className="result-latency" title="Search latency"><Timer size={13} aria-hidden="true" />{latency ?? '—'} ms</span>
      </div>}
      <div className="result-view-controls">
        {!collapsed && <>
        <button
          type="button" className="result-layout-toggle"
          aria-label={grouped ? 'Group Video Rows' : 'Flat List'}
          title={grouped ? 'Switch to grid view' : 'Group results by video'}
          aria-pressed={grouped}
          onClick={() => onGroupedChange(!grouped)}
        >
          {grouped ? <Rows3 size={15} /> : <Grid2X2 size={15} />}
          <span>{grouped ? 'Grouped' : 'Grid'}</span>
        </button>
        </>}
        {hasMasks && <button type="button" className="result-mask-toggle" aria-label="Show matching object masks"
          aria-pressed={masksVisible} onClick={onMasksToggle} title="Show masks matching object filters">
          <Scan size={15} aria-hidden="true" /><span>Object masks</span>
        </button>}
        {!collapsed && <label className="result-density" title="Columns">
        <Grid3X3 size={14} aria-hidden="true" />
        <input
          type="range" aria-label="Result columns"
          min="3"
          max="8"
          value={columns}
          onChange={(e) => onColumnsChange(Number(e.target.value))}
        />

        <strong>{columns}</strong>
        </label>}
      </div>
    </div>
  );
}
