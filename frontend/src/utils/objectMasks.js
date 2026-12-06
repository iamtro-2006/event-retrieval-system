export function countMaskFrames(results) {
  const keys = new Set();
  for (const result of results) {
    const frames = result.matched_sequence?.length ? result.matched_sequence : [result];
    for (const frame of frames) {
      if (frame.mask_annotations?.objects?.length) {
        keys.add(`${frame.dataset || result.dataset}:${frame.video_id || result.video_id}:${frame.frame_id ?? frame.keyframe_id}`);
      }
    }
  }
  return keys.size;
}
