import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeResults, searchWithinVideo, rerankResults } from '../src/api/retrievalAPI.js';
import { countMaskFrames } from '../src/utils/objectMasks.js';

test('in-video semantic search uses the existing endpoint with exactly one video scope', async () => {
  const originalFetch = globalThis.fetch;
  let payload;
  globalThis.fetch = async (url, options) => {
    assert.match(url, /\/api\/search$/);
    payload = JSON.parse(options.body);
    return new Response(JSON.stringify({model_key:'model',results:[{video_id:'00017',frame_id:3,timestamp:7,model_key:'model'}],count:1,search_mode:'semantic'}),
      {headers:{'content-type':'application/json'}});
  };
  try {
    const data = await searchWithinVideo({dataset:'v3c',videoId:'00017',query:'car',modelKey:'model',topK:10,useTranslate:false});
    assert.deepEqual(payload.video_ids,['00017']);
    assert.equal(payload.search_mode,'semantic');
    assert.equal(payload.use_split,true);
    assert.equal(payload.top_k,10);
    assert.equal(data.results[0].timestamp,7);
    assert.throws(() => searchWithinVideo({query:'car'}),/video is required/);
  } finally { globalThis.fetch=originalFetch; }
});

test('closing an in-video search aborts its own request', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (_url, options) => new Promise((_resolve, reject) => {
    options.signal.addEventListener('abort', () => reject(new DOMException('Aborted','AbortError')), {once:true});
  });
  try {
    const controller = new AbortController();
    const pending = searchWithinVideo({dataset:'v3c',videoId:'00017',query:'car',signal:controller.signal});
    controller.abort();
    await assert.rejects(pending,{name:'AbortError'});
  } finally { globalThis.fetch=originalFetch; }
});

test('temporal preview bounds cover all sequence frames when bounds are omitted', () => {
  const [result] = normalizeResults([{video_id:'00001',timestamp:15,search_mode:'temporal',
    matched_sequence:[{video_id:'00001',keyframe_id:2,timestamp_sec:10},
      {video_id:'00001',keyframe_id:3,timestamp_sec:20}]}], 'v3c');
  assert.equal(result.temporal.start_time,10);
  assert.equal(result.temporal.end_time,20);
});

test('segment identities and bounds survive mock and production API shapes', () => {
  for (const nested of [false, true]) {
    const evidence = { segment_id: 'v3c:00017:shot:35', temporal_start_time: 138.71,
      temporal_end_time: 140.84, temporal_duration_sec: 2.13 };
    const [result] = normalizeResults([{ video_id: '00017', frame_id: 35, search_mode: 'shot',
      ...(nested ? { raw: evidence } : evidence) }], 'v3c');
    assert.equal(result.segment_id, evidence.segment_id);
    assert.equal(result.temporal.start_time, 138.71);
    assert.equal(result.temporal.end_time, 140.84);
    assert.equal(result.temporal.duration_sec, 2.13);
  }
});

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


test('explicit rerank uploads local candidate bytes in result order', async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = previousFetch; });
  globalThis.fetch = async (url, options) => {
    if (url.startsWith('http://local/')) {
      assert.equal(options.headers?.['ngrok-skip-browser-warning'], undefined);
      return new Response(url, { headers: { 'Content-Type': 'image/jpeg' } });
    }
    assert.ok(url.endsWith('/api/rerank'));
    assert.ok(options.body instanceof FormData);
    assert.equal(options.headers['Content-Type'], undefined);
    const body = JSON.parse(options.body.get('payload'));
    assert.equal(body.candidate_images, undefined);
    const images = options.body.getAll('images');
    assert.equal(images.length, 2);
    assert.deepEqual(await Promise.all(images.map((image) => image.text())),
      ['http://local/first.jpg', 'http://local/second.jpg']);
    return Response.json({ results: body.results, rerank_status: 'completed' });
  };
  await rerankResults({ query: 'car', results: [
    { video_id: '00001', frame_id: 3, image_url: 'http://local/first.jpg' },
    { video_id: '00001', frame_id: 4, image_url: 'http://local/second.jpg' },
  ] });
});

test('frame uploads retain the bypass header for ngrok media hosts', async (t) => {
  const { readFrameImages } = await import('../src/api/mediaUrls.js');
  const previousFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = previousFetch; });
  globalThis.fetch = async (url, options) => {
    assert.ok(url.startsWith('https://media.ngrok-free.dev/'));
    assert.equal(options.headers['ngrok-skip-browser-warning'], 'true');
    return new Response('jpeg', { headers: { 'Content-Type': 'image/jpeg' } });
  };
  const images = await readFrameImages('v3c', [{ video_id: '00001', frame_id: 0,
    image_url: 'https://media.ngrok-free.dev/keyframes/V3C/00001/000000.jpg' }]);
  assert.equal(images.length, 1);
  assert.equal(images[0].type, 'image/jpeg');
});
