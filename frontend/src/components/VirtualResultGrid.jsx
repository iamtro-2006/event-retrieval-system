import ResultCard from './ResultCard';
import VirtualRows from './VirtualRows';

export default function VirtualResultGrid({ results, columns = 2, selectedId, focusIndex, revision, scrollRef, scrollElement, ...actions }) {
  return <VirtualRows scrollRef={scrollRef} scrollElement={scrollElement} count={Math.ceil(results.length / columns)} revision={revision}
    focusIndex={focusIndex >= 0 ? Math.floor(focusIndex / columns) : undefined}
    className="virtual-result-grid" renderRow={row => <div className="virtual-result-row"
      style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
      {results.slice(row * columns, (row + 1) * columns).map((result, offset) =>
        <ResultCard key={result.id ?? `${result.video_id}:${result.frame_id}`} result={result}
          index={row * columns + offset} selected={result.id === selectedId} {...actions} />)}
    </div>} />;
}
