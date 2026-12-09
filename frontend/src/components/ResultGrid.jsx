import { memo, useMemo } from "react";
import ResultCard from "./ResultCard";
import SequenceBrowser from "./SequenceBrowser";

const ResultGrid = memo(function ResultGrid({ results, columns, dataset, selectedId, onSelect, onSubmit, onPlay, onSimilaritySearch, onSurroundingImages, query }) {
  const hasTemporal = useMemo(() => results.some((r) => Array.isArray(r.matched_sequence) && r.matched_sequence.length), [results]);
  if (hasTemporal) {
    return <SequenceBrowser results={results} dataset={dataset} onSubmit={onSubmit}
      onSimilaritySearch={onSimilaritySearch} onSurroundingImages={onSurroundingImages} query={query} />;
  }
  return <div className="result-grid" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>{results.map((result, index) => <ResultCard key={result.id} result={result} index={index} selected={result.id === selectedId} onSelect={onSelect} onSubmit={onSubmit} onPlay={onPlay} onSimilaritySearch={onSimilaritySearch} onSurroundingImages={onSurroundingImages} query={query} />)}</div>;
});
export default ResultGrid;
