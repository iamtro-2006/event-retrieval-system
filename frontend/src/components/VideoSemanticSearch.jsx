import { DEFAULT_TOP_K } from "../searchDefaults.js";
import { memo, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { LoaderCircle, Search } from 'lucide-react';
import { searchWithinVideo } from '../api/retrievalAPI';
import { readTimestampSeconds } from '../utils/videoKeyframes.js';
import VirtualResultGrid from './VirtualResultGrid';
import { ResultActionsContext } from './resultActions';

const VideoSemanticSearch = memo(function VideoSemanticSearch({ dataset, videoId, modelKey, topK = DEFAULT_TOP_K, candidateMultiplier, useTranslate = true, onSeek, onSubmit, onSimilaritySearch, onSurroundingImages }) {
  const actions = useContext(ResultActionsContext);
  const [query, setQuery] = useState('');
  const [state, setState] = useState({ results: [], loading: false, error: '', searched: false });
  const [selectedId, setSelectedId] = useState(null);
  const request = useRef(null);
  const [compact, setCompact] = useState(() => window.matchMedia('(max-width:850px)').matches);
  useEffect(() => {
    const media = window.matchMedia('(max-width:850px)');
    const change = () => setCompact(media.matches);
    media.addEventListener('change', change);
    return () => media.removeEventListener('change', change);
  }, []);
  useEffect(() => () => request.current?.abort(), []);

  async function search(event) {
    event.preventDefault();
    if (!query.trim()) return;
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setState({ results: [], loading: true, error: '', searched: false });
    setSelectedId(null);
    try {
      const data = await searchWithinVideo({ dataset, videoId, query: query.trim(), modelKey,
        useTranslate, topK, candidateMultiplier, signal: controller.signal });
      if (controller.signal.aborted) return;
      setState({ results: (data.results || []).filter(result => result.video_id === videoId), loading: false, error: '', searched: true });
    } catch (error) {
      if (!controller.signal.aborted) setState({ results: [], loading: false, error: error.message, searched: true });
    }
  }

  const select = useCallback((result) => {
    setSelectedId(result.id);
    const timestamp = readTimestampSeconds(result);
    if (timestamp !== null) onSeek(timestamp * 1000);
  }, [onSeek]);

  return <aside className="video-semantic-search" aria-label={`Semantic search in video ${videoId}`}>
    <form className="video-semantic-form" onSubmit={search}>
      <label htmlFor={`video-query-${videoId}`}>Search in {videoId}</label>
      <div className="video-semantic-input-row">
        <input id={`video-query-${videoId}`} value={query} onChange={event => setQuery(event.target.value)} placeholder="Semantic search…" />
        <button type="submit" disabled={!query.trim()} aria-label="Search within this video" title="Semantic search in this video">
          {state.loading ? <LoaderCircle size={16} className="agent-spin" /> : <Search size={16} />}
        </button>
      </div>
    </form>
    <div className="video-semantic-results" aria-busy={state.loading}>
      {state.loading && <p role="status">Searching this video…</p>}
      {state.error && <p role="alert">{state.error}</p>}
      {!state.searched && !state.loading && <p>Describe a moment to find in this video.</p>}
      {state.searched && !state.error && <p>{state.results.length} keyframes</p>}
      <VirtualResultGrid results={state.results} columns={compact ? 1 : 2} selectedId={selectedId}
          revision={state.results}
          onSelect={select} onPlay={select} onSubmit={onSubmit} onSimilaritySearch={onSimilaritySearch || actions.onSimilaritySearch}
          onSurroundingImages={onSurroundingImages || actions.onSurroundingImages} query={query} />
    </div>
  </aside>;
});

export default VideoSemanticSearch;
