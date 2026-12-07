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


test('mask transport accepts PNGs, bypasses ngrok and rejects HTML without caching failures', async () => {
  const { loadObjectMask } = await import('../src/api/objectMasks.js');
  const originalFetch = globalThis.fetch;
  const png = new Uint8Array([137,80,78,71,13,10,26,10,0]);
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({url,options});
    return new Response(png, {headers:{'Content-Type':'image/png'}});
  };
  try {
    const local = 'http://127.0.0.1:3174/masks/V3C/00001/000003/0.png';
    await Promise.all([loadObjectMask(local),loadObjectMask(local)]);
    assert.equal(calls.length,1);
    assert.equal(calls[0].options.headers,undefined);
    await loadObjectMask('https://fixture.ngrok-free.dev/api/object-masks/v3c/00001/3/0');
    assert.equal(calls[1].options.headers['ngrok-skip-browser-warning'],'true');
    const failing = 'http://127.0.0.1:3174/masks/missing.png';
    globalThis.fetch = async () => new Response('<html>interstitial</html>',{headers:{'Content-Type':'text/html'}});
    await assert.rejects(loadObjectMask(failing),/did not return a PNG/);
    globalThis.fetch = async () => new Response(png,{headers:{'Content-Type':'image/png'}});
    assert.equal((await loadObjectMask(failing)).type,'image/png');
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('mask overlays can be supplied without bounding boxes', async () => {
  const { normalizeMaskAnnotations } = await import('../src/api/retrievalAPI.js');
  const result = normalizeMaskAnnotations({image_size:{width:16,height:16},objects:[
    {id:0,label:'car',mask_url:'/api/object-masks/v3c/00001/3/0'},
  ]},'v3c');
  assert.equal(result.objects.length,1);
});
