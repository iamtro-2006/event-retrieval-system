import { useMemo, useState } from 'react';
import { Rows3 } from 'lucide-react';
import { VideoPlayback } from './VideoModal';
import TemporalSequence from './TemporalSequence';
import VirtualRows from './VirtualRows';
import { sequenceBounds, videoSequenceMatches } from '../utils/sequenceMatches';
import './SequenceBrowser.css';

export default function SequenceBrowser({ results, dataset, onSubmit, onSimilaritySearch, onSurroundingImages, query }) {
  const sequences = useMemo(() => results.filter(result => result.matched_sequence?.length), [results]);
  const [selection, setSelection] = useState({ id: null, revision: 0, frame: null });
  const selected = sequences.find(result => result.id === selection.id) || sequences[0];
  const matches = useMemo(() => videoSequenceMatches(sequences, selected?.video_id), [sequences, selected?.video_id]);
  if (!selected) return null;
  function select(result, frame = null) {
    setSelection(previous => ({ id: result.id, revision: previous.revision + 1, frame }));
  }
  const selectedFrame = selection.id === selected.id ? selection.frame : null;
  const startMs = Math.round((selectedFrame?.timestamp ?? sequenceBounds(selected).start) * 1000);
  return <div className="sequence-browser">
    <div className="sequence-browser-left">
      <div className="sequence-browser-list-heading"><span><Rows3 size={14} />Sequences</span><span>{sequences.length} results · ranked</span></div>
    <VirtualRows className="sequence-browser-list" count={sequences.length} revision={sequences}
      getItemKey={index => sequences[index].id} renderRow={index => {
        const result = sequences[index];
        const active = selected.id === result.id;
        return <article key={result.id} className={`sequence-browser-entry${active ? ' is-selected' : ''}`}>
            <TemporalSequence result={result} index={index} selectedId={selectedFrame?.id} contained active={active} onActivate={() => select(result)}
              onSelect={frame => select(result, frame)}
              onPlay={target => select(result, target.matched_sequence?.length ? null : target)}
              onSubmit={onSubmit} onSimilaritySearch={onSimilaritySearch}
              onSurroundingImages={onSurroundingImages} query={query} />
        </article>;
      }} />
    </div>
    <section className="sequence-browser-preview" aria-label="Selected sequence video preview">
      <VideoPlayback key={`${dataset}:${selected.video_id}`} embedded result={selected} dataset={selected.dataset || dataset}
        initialMs={startMs} seekRequest={`${selected.id}:${selection.revision}`} onSubmit={onSubmit}
        sequenceMatches={matches} selectedSequenceId={selected.id} onSequenceSelect={select} />
    </section>
  </div>;
}
