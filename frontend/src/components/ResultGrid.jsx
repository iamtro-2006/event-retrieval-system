import { memo, useMemo } from "react";
import VirtualResultGrid from "./VirtualResultGrid";
import SequenceBrowser from "./SequenceBrowser";

const ResultGrid = memo(function ResultGrid({ scrollRef, scrollElement, revision, results, columns, dataset, selectedId, onSelect, onSubmit, onPlay, onSimilaritySearch, onSurroundingImages, query }) {
  const hasTemporal = useMemo(() => results.some((r) => Array.isArray(r.matched_sequence) && r.matched_sequence.length), [results]);
  if (hasTemporal) {
    return <SequenceBrowser results={results} dataset={dataset} onSubmit={onSubmit}
      onSimilaritySearch={onSimilaritySearch} onSurroundingImages={onSurroundingImages} query={query} />;
  }
  return <VirtualResultGrid scrollRef={scrollRef} scrollElement={scrollElement} revision={revision} results={results}
    columns={columns} selectedId={selectedId} onSelect={onSelect} onSubmit={onSubmit}
    onPlay={onPlay} onSimilaritySearch={onSimilaritySearch}
    onSurroundingImages={onSurroundingImages} query={query} />;
});
export default ResultGrid;
