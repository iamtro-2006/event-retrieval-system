import test from "node:test";
import assert from "node:assert/strict";
import { centeredKeyframeOffset, findActiveKeyframe, initialVideoMilliseconds, normalizeVideoKeyframes } from "../src/utils/videoKeyframes.js";
import { createMediaUrlResolver } from "../src/api/mediaUrls.js";
import { sequenceBounds, sequenceLabel, sequenceLanes, videoSequenceMatches } from '../src/utils/sequenceMatches.js';
import { attachVideoSource, playbackErrorMessage } from '../src/utils/videoPlayback.js';
import { DEFAULT_RESULT_VIEWS, resultViewFamily, updateResultView } from '../src/utils/resultView.js';

test('mode changes keep frame and sequence view choices independent', () => {
  let views = {...DEFAULT_RESULT_VIEWS};
  const sequence = [{matched_sequence:[{frame_id:1}]}];
  assert.equal(views[resultViewFamily('shot',sequence)],true);
  views = updateResultView(views,'sequences',false);
  for (const mode of ['semantic','ocr','color','similarity','fusion']) {
    assert.equal(views[resultViewFamily(mode,[{frame_id:2}])],false);
  }
  views = updateResultView(views,'frames',true);
  for (const mode of ['shot','asr','temporal','caption']) {
    assert.equal(views[resultViewFamily(mode,sequence)],false);
  }
  assert.equal(views[resultViewFamily('semantic',[])],true);
  assert.equal(views[resultViewFamily('agent',sequence)],false);
  assert.equal(views[resultViewFamily('agent',[{frame_id:2}])],true);
  assert.equal(DEFAULT_RESULT_VIEWS.sequences,true);
});

test('leaving a video releases its decoder and a StrictMode remount restores its source', () => {
  const events = [];
  let source = 'video.mp4';
  const video = { getAttribute: () => source, setAttribute: (_name, value) => { source=value; events.push('src'); },
    removeAttribute: () => { source=null; events.push('remove'); }, pause: () => events.push('pause'), load: () => events.push('load') };
  const release = attachVideoSource(video, 'video.mp4');
  assert.deepEqual(events, []);
  release();
  assert.deepEqual(events, ['pause','remove','load']);
  attachVideoSource(video, 'video.mp4');
  assert.equal(source,'video.mp4');
  assert.deepEqual(events.slice(-2), ['src','load']);
  assert.match(playbackErrorMessage({code:3,message:'decode failed'}), /decode.*code 3.*decode failed/);
  assert.match(playbackErrorMessage({code:2}), /download failed/);
});

test('preview includes every sequence in the selected video and preserves result ranks', () => {
  const results = [
    {id:'a', video_id:'00001', matched_sequence:[{timestamp:20},{timestamp:30}], temporal:{start_time:0,end_time:10}},
    {id:'b', video_id:'00002', matched_sequence:[{timestamp:40},{timestamp:50}]},
    {id:'c', video_id:'00001', matched_sequence:[{timestamp:60},{timestamp:70}]},
  ];
  const matches = videoSequenceMatches(results, '00001');
  assert.deepEqual(matches.map(({id,rank,start,end}) => ({id,rank,start,end})), [
    {id:'a',rank:1,start:0,end:10}, {id:'c',rank:3,start:60,end:70}]);
  assert.deepEqual(videoSequenceMatches(results,'missing'), []);
  assert.equal(sequenceLabel({search_mode:'asr',segment_id:'v3c:00001:asr:000005'}),'Seq 5');
  assert.equal(sequenceLabel({search_mode:'temporal',segment_id:'v3c:00001:seq:000012'}),'Seq 12');
  assert.equal(sequenceLabel({search_mode:'asr',segment_id:'v3c:00001:asr:000000'}),'Seq 0');
  assert.equal(sequenceLabel({search_mode:'temporal'}, 3),'Seq 3');
  assert.equal(sequenceLabel({search_mode:'temporal'}),'Seq');
  assert.deepEqual(sequenceBounds({raw:{temporal_start_time:3, temporal_end_time:7}}),{start:3,end:7});
});

test('overlapping matches remain on separate heat lanes without changing rank order', () => {
  const matches = [{id:'late',rank:1,start:30,end:40},{id:'wide',rank:2,start:0,end:25},
    {id:'inside',rank:3,start:5,end:10},{id:'after',rank:4,start:25,end:30}];
  const lanes = sequenceLanes(matches);
  assert.deepEqual(lanes.map(({id,lane}) => ({id,lane})), [
    {id:'wide',lane:0},{id:'inside',lane:1},{id:'after',lane:0},{id:'late',lane:0}]);
  assert.equal(matches[0].id,'late');
});

test("ASR playback preserves speech start when the representative frame is later", () => {
  assert.equal(initialVideoMilliseconds({ timestamp: 2397.72, playback_start: 2394.03 }), 2394030);
  assert.equal(initialVideoMilliseconds({ timestamp: 2397.72, raw: { playback_start: 0 } }), 0);
});

test("playback selects the preceding keyframe, updates at boundaries and handles backward seeks", () => {
  const items = [{ timestamp: 1 }, { timestamp: 4 }, { timestamp: 9 }];
  for (const [seconds, expected] of [[0, 0], [1, 0], [3.99, 0], [4, 1], [8, 1], [9, 2], [100, 2], [2, 0]]) {
    assert.equal(findActiveKeyframe(items, seconds), expected);
  }
  assert.equal(findActiveKeyframe([], 0), -1);
});

test("centering clamps naturally at the first/last keyframe without empty padding", () => {
  assert.equal(centeredKeyframeOffset(0, 400, 10), 0);
  assert.equal(centeredKeyframeOffset(4, 400, 10), 318);
  assert.equal(centeredKeyframeOffset(9, 400, 10), 752);
  assert.equal(centeredKeyframeOffset(0, 400, 1), 0);
});

test("keyframe labels retain sparse identities rather than decoded frame numbers", () => {
  const items = normalizeVideoKeyframes([
    { keyframe_id: "000019", frame_idx: 5000, timestamp: 200 },
    { keyframe_id: 3, frame_idx: 100, timestamp: 4 },
    { keyframe_id: 3, frame_idx: 100, timestamp: 4 },
    { keyframe_id: 7, timestamp: null },
    { keyframe_id: 8, timestamp: -1 },
  ]);
  assert.deepEqual(items.map((item) => item.keyframe_id), ["3", "000019"]);
  assert.equal(initialVideoMilliseconds({ is_preview_frame: true, frame_idx: 5000, raw: { fps: 25 } }), 200000);
});

test("both backend URL styles resolve on the configured media host within their dataset", () => {
  const resolve = createMediaUrlResolver({ apiBaseUrl: "https://api.example", mediaBases: { keyframes: "https://media.example/keyframes" } });
  assert.equal(resolve("v3c", "keyframes", "V3C/00001/000003.jpg", "/static/v3c/keyframes/V3C/00001/000003.jpg"), "https://media.example/keyframes/V3C/00001/000003.jpg");
  assert.equal(resolve("lhe", "keyframes", "LHE/LHE01/000003.jpg", "/keyframes/LHE/LHE01/000003.jpg"), "https://media.example/keyframes/LHE/LHE01/000003.jpg");
  const local = createMediaUrlResolver({ apiBaseUrl: "http://127.0.0.1:8001" });
  assert.equal(local("v3c", "keyframes", "V3C/video/3.jpg", "/keyframes/V3C/video/3.jpg"), "http://127.0.0.1:8001/keyframes/V3C/video/3.jpg");
});


test('mask PNGs use the independent local host with new metadata or old backend URLs', () => {
  const resolve = createMediaUrlResolver({apiBaseUrl:'https://api.example',
    mediaBases:{masks:'http://127.0.0.1:3174/masks'}});
  const expected='http://127.0.0.1:3174/masks/V3C/00001/000003/2.png';
  assert.equal(resolve('v3c','masks','V3C/00001/000003/2.png','/api/object-masks/v3c/00001/3/2'),expected);
  assert.equal(resolve('v3c','masks',null,'https://old-api.example/api/object-masks/v3c/00001/3/2'),expected);
  assert.equal(resolve('lhe','masks','LHE/LHE01/000003/2.png','/api/object-masks/lhe/LHE01/3/2'),
    'http://127.0.0.1:3174/masks/LHE/LHE01/000003/2.png');
});

test('Final Picks has its own grid preference independent of shot and semantic', () => {
  const prefs = updateResultView(DEFAULT_RESULT_VIEWS, 'frames', true);
  const family = resultViewFamily('final_picks', [{frame_id:23}]);
  assert.equal(family, 'picks');
  assert.equal(prefs[family], false);
  assert.equal(prefs.frames, true);
  assert.equal(prefs.sequences, true);
});
