const SOURCES = { visual: 'hình ảnh', shot: 'bối cảnh đoạn phim', asr: 'lời nói', ocr: 'chữ trên ảnh', object: 'vật thể', context: 'bối cảnh' };

export function toolTitle(name) {
  return {
    list_capabilities: 'Kiểm tra nguồn tìm kiếm',
    register_plans: 'Lập hướng tìm kiếm',
    run_next_plan: 'Tìm và chọn kết quả',
    search: 'Tìm cảnh phù hợp',
    similarity_search: 'Tìm cảnh tương tự',
    present_results: 'Chuẩn bị kết quả',
  }[name] || 'Xử lý yêu cầu';
}

export function stepTitle(step) {
  const source = SOURCES[step.source] || 'dữ liệu';
  return {
    load: 'Dùng nhóm kết quả đã chọn', retrieve: `Tìm theo ${source}`,
    map: 'Chọn ảnh trong các đoạn liên quan', attach_context: 'Lấy bối cảnh liên quan',
    filter: `Lọc theo ${source}`, score: `Đánh giá ${source}`,
    fuse: 'Kết hợp các tín hiệu', combine: 'Kết hợp các hướng tìm',
    rank: 'Sắp xếp kết quả', select: 'Chọn kết quả phù hợp', rerank: 'Đánh giá lại thứ tự ảnh',
  }[step.action] || 'Đang tìm kiếm';
}

export function planStatus(status) {
  return { queued: 'Đang chờ', running: 'Đang tìm', completed: 'Hoàn tất', failed: 'Có lỗi',
    cancelled: 'Đã dừng', interrupted: 'Bị gián đoạn' }[status] || 'Sẵn sàng';
}

export function phaseTitle(message) {
  const text = String(message || '');
  if (/connect|prepar|start/i.test(text)) return 'Đang chuẩn bị tìm kiếm';
  if (/complet|done/i.test(text)) return 'Hoàn tất';
  if (/stop|cancel/i.test(text)) return 'Đã dừng';
  if (/fail|error/i.test(text)) return 'Không thể hoàn tất';
  if (/calling|tool|reading|search|running/i.test(text)) return 'Đang tìm cảnh phù hợp';
  return 'Đang xử lý yêu cầu';
}

export function activityTimeline(item) {
  return [
    ...(item.tools || []).map((data, index) => ({ kind: 'tool', data, key: `tool-${index}`, order: data.order ?? index })),
    ...(item.steps || []).map((data, index) => ({ kind: 'step', data, key: data.key, order: data.order ?? (item.tools?.length || 0) + index })),
  ].sort((a, b) => a.order - b.order);
}
