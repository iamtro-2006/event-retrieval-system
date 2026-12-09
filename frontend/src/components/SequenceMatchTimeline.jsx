import { sequenceLabel, sequenceLanes } from '../utils/sequenceMatches';

export default function SequenceMatchTimeline({ matches, durationMs, currentMs, selectedId, onSelect }) {
  const lanes = sequenceLanes(matches);
  const duration = Math.max(durationMs / 1000, ...matches.map(match => match.end), 1);
  const laneCount = Math.max(...lanes.map(match => match.lane + 1), 1);
  return <section className="sequence-match-timeline" aria-label="All matching sequences in this video">
    <div className="sequence-heat-track" style={{ height: laneCount * 22 + 10 }}>
      {lanes.map(match => <button type="button" key={match.id}
        className={`sequence-heat-region${match.id === selectedId ? ' is-selected' : ''}${currentMs / 1000 >= match.start && currentMs / 1000 <= match.end ? ' is-playing' : ''}`}
        style={{ left: `${match.start / duration * 100}%`, width: `${Math.max((match.end - match.start) / duration * 100, .5)}%`,
          top: match.lane * 22 + 5, '--match-strength': Math.max(.3, Math.min(1, Number(match.result.retrieval_score ?? match.result.similarity) || .3)) }}
        title={`#${match.rank} · ${sequenceLabel(match.result)} · ${match.start.toFixed(2)}–${match.end.toFixed(2)}s`}
        aria-label={`Jump to result ${match.rank} at ${match.start.toFixed(2)} seconds`}
        aria-pressed={match.id === selectedId} onClick={() => onSelect(match.result)} />)}
      <span className="sequence-heat-playhead" style={{ left: `${Math.min(100, currentMs / 1000 / duration * 100)}%` }} />
    </div>
    <div className="sequence-heat-scale"><span>0s</span><span>{duration.toFixed(1)}s</span></div>
  </section>;
}
