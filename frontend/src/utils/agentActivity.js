const SOURCES = {
  visual: 'visuals', asr: 'speech', ocr: 'on-screen text', object: 'objects', context: 'context',
  temporal: 'ordered events', hierarchical: 'frames and speech', caption: 'captions', color: 'colors',
};

export function assistantText(previous, event) {
  return event.replace ? event.text : previous + event.text;
}

export function toolTitle(name) {
  return {
    list_capabilities: 'Checking search sources',
    register_plans: 'Planning search strategies',
    run_next_plan: 'Finding and selecting results',
    search: 'Finding matching scenes',
    shortlist: 'Đang chọn ứng viên từ các nhánh',
    overview: 'Reviewing candidate images',
    surrounding: 'Đang kiểm tra các ảnh trước và sau',
    inspect: 'Checking visual details',
    similarity_search: 'Finding similar scenes',
    present_results: 'Preparing results',
  }[name] || 'Processing request';
}

export function stepTitle(step) {
  const source = SOURCES[step.source] || 'data';
  return {
    load: 'Loading selected result pool', retrieve: `Searching ${source}`,
    map: 'Mapping matching segments to frames', attach_context: 'Attaching relevant context',
    filter: `Filtering by ${source}`, score: `Scoring ${source}`,
    fuse: 'Fusing scores', combine: 'Combining search branches',
    rank: 'Ranking results', select: 'Selecting matching results', rerank: 'Reranking frames',
  }[step.action] || 'Searching';
}

export function planStatus(status) {
  return { queued: 'Queued', running: 'Searching', completed: 'Completed', failed: 'Failed',
    cancelled: 'Stopped', interrupted: 'Interrupted' }[status] || 'Ready';
}

export function phaseTitle(message) {
  const text = String(message || '');
  if (text.startsWith('Đang ')) return text;
  if (text.startsWith('Visual review requires')) return 'Không có nguồn ảnh để xem, chỉ chạy tìm kiếm';
  if (/connect|prepar|start/i.test(text)) return 'Processing request';
  if (/complet|done/i.test(text)) return 'Completed';
  if (/stop|cancel/i.test(text)) return 'Stopped';
  if (/fail|error/i.test(text)) return 'Could not complete the search';
  if (/calling|tool|reading|search|running/i.test(text)) return 'Finding matching scenes';
  return 'Processing request';
}

export function activityTimeline(item) {
  return [
    ...(item.tools || []).map((data, index) => ({ kind: 'tool', data, key: `tool-${index}`, order: data.order ?? index })),
    ...(item.steps || []).map((data, index) => ({ kind: 'step', data, key: data.key, order: data.order ?? (item.tools?.length || 0) + index })),
  ].sort((a, b) => a.order - b.order);
}
