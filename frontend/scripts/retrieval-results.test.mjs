import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeResults } from '../src/api/retrievalAPI.js';
import { countMaskFrames } from '../src/utils/objectMasks.js';

test('mask requests and rerank evidence survive both API serialization shapes', () => {
  for (const nested of [false, true]) {
    const evidence = { show_masks: true, rerank_status: 'completed', rerank_score: .8, retrieval_score: .6 };
    const [result] = normalizeResults([{ video_id: '00001', frame_id: 3,
      ...(nested ? { raw: evidence } : evidence) }], 'v3c');
    assert.equal(result.show_masks, true);
    assert.equal(result.rerank_status, 'completed');
    assert.equal(result.rerank_score, .8);
    assert.equal(result.retrieval_score, .6);
  }
});

test('only returned mask annotations are normalized; sequence children never inherit parent masks', () => {
  const annotations = { image_size: { width: 100, height: 60 }, objects: [
    { id: 0, label: 'car', bbox: [1,2,20,30], mask_url: '/api/object-masks/v3c/00001/3/0' },
    { id: 1, label: 'car', bbox: [25,2,50,30], mask_url: '/api/object-masks/v3c/00001/3/1' },
  ] };
  const results = normalizeResults([
    { video_id:'00001', frame_id:3, mask_annotations:annotations },
    { video_id:'00002', frame_id:3, show_masks:true },
    { video_id:'00001', frame_id:4, mask_annotations:annotations, matched_sequence:[
      { video_id:'00001', keyframe_id:3, mask_annotations:annotations },
      { video_id:'00001', keyframe_id:4 },
    ] },
  ], 'v3c');
  assert.equal(results[0].mask_annotations.objects.length, 2);
  assert.match(results[0].mask_annotations.objects[0].mask_url, /^http:\/\/127\.0\.0\.1:8000\/api\/object-masks\//);
  assert.equal(results[1].mask_annotations, null);
  assert.equal(results[2].matched_sequence[1].mask_annotations, null);
  assert.equal(countMaskFrames(results), 1);
});
