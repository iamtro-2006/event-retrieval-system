import test from "node:test";
import assert from "node:assert/strict";
import { streamAgentChat } from "../src/api/agentAPI.js";
import { assistantText } from "../src/utils/agentActivity.js";
import { previewPool } from "../src/utils/agentPools.js";

test("a ready branch appears while another is running and stays until final picks", () => {
  const first = { id: "a", status: "running" };
  const second = { id: "b", status: "completed", results: [1] };
  assert.equal(previewPool([first, second]), second);
  assert.equal(previewPool([{ ...first, status: "completed", results: [2] }, second], second), second);
  for (const status of ["failed", "completed", "cancelled"]) {
    assert.equal(previewPool([{ ...first, status, results: [] }, second]), second);
  }
  const emptyFinal = { id: "c", status: "completed", results: [], final: true };
  assert.equal(previewPool([second, emptyFinal], second), second);
  assert.equal(previewPool([emptyFinal]), emptyFinal);
  const nonEmptyFinal = { id: "d", status: "completed", results: [3], final: true };
  assert.equal(previewPool([second, nonEmptyFinal], second), nonEmptyFinal);
});

function mockFetch(t, text, { status = 200, bytewise = false } = {}) {
  const previous = globalThis.fetch;
  t.after(() => { globalThis.fetch = previous; });
  const bytes = new TextEncoder().encode(text);
  globalThis.fetch = async () => new Response(new ReadableStream({
    start(controller) {
      if (bytewise) for (const value of bytes) controller.enqueue(new Uint8Array([value]));
      else controller.enqueue(bytes);
      controller.close();
    },
  }), { status });
}

test("chat protocol preserves Vietnamese UTF-8 across split network chunks", async (t) => {
  const expected = [{ type: "session", session_id: "one" }, { type: "delta", text: "Đã tìm ảnh" }, { type: "done" }];
  mockFetch(t, expected.map((event) => JSON.stringify(event)).join("\n"), { bytewise: true });
  const events = [];
  await streamAgentChat({ message: "test", dataset: "lhe" }, { onEvent: (event) => events.push(event) });
  assert.deepEqual(events, expected);
});

test("final explanation replaces premature text after the last published pool", async (t) => {
  const final = "Bạn cần diễn tiến trong một shot. Tôi tìm theo shot; đã có ứng viên.";
  const events = [
    { type: "delta", text: "Đang tìm. " },
    { type: "delta", text: "Câu trả lời quá sớm." },
    { type: "pool", id: "last", status: "completed" },
    { type: "delta", text: final, replace: true },
    { type: "done" },
  ];
  mockFetch(t, events.map(event => JSON.stringify(event)).join("\n"), { bytewise: true });
  let text = "";
  const pools = [];
  await streamAgentChat({}, { onEvent(event) {
    if (event.type === "delta") text = assistantText(text, event);
    if (event.type === "pool") pools.push(event.id);
  } });
  assert.equal(text, final);
  assert.deepEqual(pools, ["last"]);
});

test("a disconnected stream is not reported as a completed chat", async (t) => {
  mockFetch(t, '{"type":"delta","text":"partial"}\n');
  await assert.rejects(streamAgentChat({}, { onEvent() {} }), /ended early/);
});

test("backend tool/auth failures are surfaced without a demo fallback", async (t) => {
  mockFetch(t, '{"type":"error","message":"Codex quota exceeded"}\n');
  await assert.rejects(streamAgentChat({}, { onEvent() {} }), /Codex quota exceeded/);
});

test("HTTP session conflicts preserve the actionable backend error", async (t) => {
  mockFetch(t, '{"detail":"Chat session expired. Start a new chat."}', { status: 409 });
  await assert.rejects(streamAgentChat({}, { onEvent() {} }), /session expired/);
});

test("Stop passes the AbortSignal through to fetch", async (t) => {
  const previous = globalThis.fetch;
  t.after(() => { globalThis.fetch = previous; });
  const controller = new AbortController();
  controller.abort();
  globalThis.fetch = async (_url, options) => {
    assert.equal(options.signal, controller.signal);
    options.signal.throwIfAborted();
  };
  await assert.rejects(streamAgentChat({}, { signal: controller.signal, onEvent() {} }), { name: "AbortError" });
});


test("execution updates stay chronological across several plans", async () => {
  const { activityTimeline } = await import("../src/utils/agentActivity.js");
  const item = {tools: [{name:"run_next_plan",order:0}, {name:"run_next_plan",order:2}],
    steps: [{key:"a:frames",action:"retrieve",order:1,status:"completed"}, {key:"b:frames",action:"retrieve",order:3,status:"running"}]};
  assert.deepEqual(activityTimeline(item).map(x=>x.order),[0,1,2,3]);
  assert.equal(activityTimeline(item).at(-1).data.status,"running");
});

test('a completed pool reaches the UI while the next plan is still running', async (t) => {
  const previous = globalThis.fetch;
  t.after(() => { globalThis.fetch = previous; });
  const encoder = new TextEncoder();
  let stream;
  globalThis.fetch = async () => new Response(new ReadableStream({ start(controller) { stream = controller; } }));
  let sawFirst;
  const first = new Promise(resolve => { sawFirst = resolve; });
  const events = [];
  const request = streamAgentChat({}, { onEvent(event) {
    events.push(event);
    if (event.type === 'pool') sawFirst();
  } });
  const emit = event => stream.enqueue(encoder.encode(JSON.stringify(event) + '\n'));
  emit({ type: 'plans', plans: [{ id: 'a', status: 'queued' }, { id: 'b', status: 'queued' }] });
  emit({ type: 'plan_status', id: 'a', status: 'running' });
  emit({ type: 'pool', id: 'a', status: 'completed', results: [{ id: 'frame' }] });
  emit({ type: 'plan_status', id: 'b', status: 'running' });
  await first;
  assert.equal(events.find(event => event.type === 'pool').id, 'a');
  assert.equal(events.some(event => event.type === 'done'), false);
  emit({ type: 'pool', id: 'b', status: 'completed', results: [] });
  emit({ type: 'done' });
  stream.close();
  await request;
  assert.deepEqual(events.filter(event => event.type === 'pool').map(event => event.id), ['a', 'b']);
});

test('stale queued snapshots cannot replace a completed pool or its results', async () => {
  const { mergePlans, planProgress } = await import('../src/utils/agentPools.js');
  let state = mergePlans([], [{ id: 'a', status: 'queued' }, { id: 'b', status: 'queued' }]);
  state = mergePlans(state, [{ id: 'a', status: 'running' }]);
  state = mergePlans(state, [{ id: 'a', status: 'completed', results: [{ id: 'frame' }] }]);
  state = mergePlans(state, [{ id: 'a', status: 'queued' }, { id: 'b', status: 'running', plan: { label: 'next' } }]);
  assert.equal(state[0].status, 'completed');
  assert.deepEqual(state[0].results, [{ id: 'frame' }]);
  assert.deepEqual(planProgress(state), { completed: 1, running: state[1], queued: 0, failed: 0, total: 2 });
});


test("agent reference and rerank images travel from local media through endpoints", async (t) => {
  const previousFetch = globalThis.fetch;
  const previousReader = globalThis.FileReader;
  t.after(() => { globalThis.fetch = previousFetch; globalThis.FileReader = previousReader; });
  globalThis.FileReader = class {
    readAsDataURL(blob) {
      blob.arrayBuffer().then((bytes) => {
        this.result = `data:${blob.type};base64,${Buffer.from(bytes).toString("base64")}`;
        this.onload();
      });
    }
  };
  const requests = [];
  globalThis.fetch = async (url, options) => {
    requests.push(url);
    if (url.includes("/keyframes/")) return new Response("local-image", { headers: { "Content-Type": "image/jpeg" } });

    if (url.endsWith("/api/agent/chat")) {
      const body = JSON.parse(options.body);
      assert.deepEqual(body.context_frame_ids, ["00001_3"]);
      assert.match(body.context_frame_images[0], /^data:image\/jpeg;base64,/);
      return new Response([
        { type: "media_request", session_id: "s", request_id: "r", frames: [
          { video_id: "00002", frame_id: 7, image_rel_path: "00002/000007.jpg" }] },
        { type: "delta", text: "Done" }, { type: "done" },
      ].map((event) => JSON.stringify(event)).join("\n"));
    }
    assert.ok(url.endsWith("/api/agent/sessions/s/media"));
    assert.ok(options.body instanceof FormData);
    assert.equal(options.headers["Content-Type"], undefined);
    assert.equal(options.body.get("request_id"), "r");
    assert.equal(options.body.get("error"), null);
    const files = options.body.getAll("images");
    assert.equal(files.length, 1);
    assert.equal(await files[0].text(), "local-image");
    return Response.json({ accepted: true });
  };
  const events = [];
  let previews;
  await streamAgentChat({ dataset: "v3c", message: "rerank", context_frame_ids: ["00001_3"] },
    { onEvent: (event) => events.push(event.type), onReferences: images => { previews = images; } });
  assert.equal(previews[0], "data:image/jpeg;base64," + Buffer.from("local-image").toString("base64"));
  assert.deepEqual(events, ["delta", "done"]);
  assert.ok(requests[0].endsWith("/keyframes/V3C/00001/000003.jpg"));
  assert.ok(requests[2].endsWith("/keyframes/V3C/00002/000007.jpg"));
});
