import { memo, useCallback, useMemo, useState } from 'react';
import { Rows3 } from 'lucide-react';
import { VideoPlayback } from './VideoModal';
import TemporalSequence from './TemporalSequence';
import VirtualRows from './VirtualRows';
import { sequenceBounds, videoSequenceMatches } from '../utils/sequenceMatches';
import './SequenceBrowser.css';

// Scrolling changes the virtual window, not the controls of every retained row.
const SequenceEntry = memo(function SequenceEntry({ result, active, select, ...props }) {
  return (
    <article className={`sequence-browser-entry${active ? ' is-selected' : ''}`}>
      <TemporalSequence {...props} result={result} contained active={active}
        onActivate={() => select(result)}
        onSelect={frame => select(result, frame)}
        onPlay={target => select(result, target.matched_sequence?.length ? null : target)} />
    </article>
  );
});

export default function SequenceBrowser({ results, dataset, onSubmit, onSimilaritySearch, onSurroundingImages, query }) {
  const sequences = useMemo(() => results.filter(result => result.matched_sequence?.length), [results]);
  const [selection, setSelection] = useState({ id: null, revision: 0, frame: null });
  const selected = sequences.find(result => result.id === selection.id) || sequences[0];
  const matches = useMemo(() => videoSequenceMatches(sequences, selected?.video_id), [sequences, selected?.video_id]);
  const select = useCallback((result, frame = null) => {
    setSelection(previous => ({ id: result.id, revision: previous.revision + 1, frame }));
  }, []);
  const keyAt = useCallback(index => sequences[index].id, [sequences]);
  if (!selected) return null;
  const selectedFrame = selection.id === selected.id ? selection.frame : null;
  const startMs = Math.round((selectedFrame?.timestamp ?? sequenceBounds(selected).start) * 1000);
  return <div className="sequence-browser">
    <div className="sequence-browser-left">
      <div className="sequence-browser-list-heading"><span><Rows3 size={14} />Sequences</span><span>{sequences.length} results · ranked</span></div>
      <VirtualRows className="sequence-browser-list" count={sequences.length} revision={sequences}
        getItemKey={keyAt} renderRow={index => {
          const result = sequences[index];
          const active = selected.id === result.id;
          return <SequenceEntry result={result} index={index} active={active} select={select}
            selectedId={active ? selectedFrame?.id : undefined} onSubmit={onSubmit}
            onSimilaritySearch={onSimilaritySearch} onSurroundingImages={onSurroundingImages} query={query} />;
        }} />
    </div>
    <section className="sequence-browser-preview" aria-label="Selected sequence video preview">
      <VideoPlayback key={`${dataset}:${selected.video_id}`} embedded result={selectedFrame ?? selected} dataset={selected.dataset || dataset}
        initialMs={startMs} seekRequest={`${selected.id}:${selection.revision}`} onSubmit={onSubmit}
        sequenceMatches={matches} selectedSequenceId={selected.id} onSequenceSelect={select} />
    </section>
  </div>;
}
