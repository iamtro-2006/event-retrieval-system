import { readTimestampSeconds } from "./videoKeyframes.js";

export function sequenceBounds(result) {
  const frames = result.matched_sequence || [];
  const times = frames.map(readTimestampSeconds).filter(Number.isFinite);
  const start = Number(result.temporal?.start_time ?? result.temporal_start_time ?? result.raw?.temporal_start_time
    ?? (times.length ? Math.min(...times) : result.timestamp ?? 0));
  const end = Number(result.temporal?.end_time ?? result.temporal_end_time ?? result.raw?.temporal_end_time
    ?? (times.length ? Math.max(...times) : start));
  return { start: Math.max(0, Number.isFinite(start) ? start : 0),
    end: Math.max(0, Number.isFinite(start) ? start : 0, Number.isFinite(end) ? end : 0) };
}

export function videoSequenceMatches(results, videoId) {
  return results.flatMap((result, index) => result.video_id === videoId && result.matched_sequence?.length
    ? [{ id: result.id, rank: index + 1, result, ...sequenceBounds(result) }] : []);
}

// Put overlaps on separate lanes so every match remains clickable.
export function sequenceLanes(matches) {
  const ends = [];
  return [...matches].sort((a, b) => a.start - b.start || a.rank - b.rank).map(match => {
    let lane = ends.findIndex(end => end <= match.start);
    if (lane < 0) lane = ends.length;
    ends[lane] = Math.max(match.end, match.start + 0.01);
    return { ...match, lane };
  });
}

export function sequenceLabel(result, fallbackOrder = null) {
  const id = result?.segment_id ?? result?.raw?.segment_id;
  const tail = id ? String(id).split(':').at(-1) : null;
  const shortId = tail && /^\d+$/.test(tail) ? String(Number(tail)) : tail;
  const number = shortId ?? (fallbackOrder != null ? String(fallbackOrder) : null);
  return number ? `Seq ${number}` : 'Seq';
}
