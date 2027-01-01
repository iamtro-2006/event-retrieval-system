import test from "node:test";
import assert from "node:assert/strict";
import { fetchDresCurrentTask, previewDresAnswer, submitDresViaBackend } from "../src/api/submissionAPI.js";
import { submitDresViaGodMode } from "../src/api/godmodeAPI.js";

const args = {
  dresUrl: "https://dres.example.com",
  sessionId: "test-session",
  evaluationId: "test-evaluation",
  task: "kis-t",
  expectedTaskName: "kist-mvk-test",
  expectedTaskType: "VBS27_KIST_TYPE",
  items: [{ video_id: "Ambon_Apr2012_000001", frame_id: 7, timestamp: 12.345, dataset: "mvk" }],
  answer: "",
};

test("DRES API keeps dataset, media ID and timestamp seconds on both paths", async (t) => {
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  const requests = [];
  globalThis.fetch = async (url, options) => {
    requests.push({ url, body: JSON.parse(options.body) });
    return Response.json({ status: "pending" });
  };
  await submitDresViaBackend(args);
  await submitDresViaBackend({ ...args, items: [{ ...args.items[0], dataset: undefined, collection: "lhe" }] });
  await submitDresViaGodMode({ ...args, endpoint: "https://relay.example.com" });
  assert.match(requests[0].url, /\/api\/dres\/submit$/);
  assert.deepEqual(requests[0].body.items, args.items);
  assert.deepEqual(requests[1].body.items, [{ ...args.items[0], dataset: "lhe" }]);
  assert.match(requests[2].url, /\/api\/godmode\/submit$/);
  assert.deepEqual(requests[2].body.items, args.items);
  for (const request of requests) {
    assert.equal(request.body.expected_task_name, args.expectedTaskName);
    assert.equal(request.body.expected_task_type, args.expectedTaskType);
    assert.equal(request.body.evaluation_id, args.evaluationId);
  }
});

test("submission surfaces a stale-task rejection", async (t) => {
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  globalThis.fetch = async () => Response.json({ detail: "DRES task changed" }, { status: 409 });
  await assert.rejects(submitDresViaBackend(args), /DRES task changed/);
  await assert.rejects(submitDresViaGodMode({ ...args, endpoint: "https://relay.example.com" }), /DRES task changed/);
});

test("current task lookup requires explicitly selected evaluation", async (t) => {
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  globalThis.fetch = async (url, options) => {
    assert.match(url, /\/api\/dres\/current-task$/);
    assert.deepEqual(JSON.parse(options.body), { dres_url: args.dresUrl, session_id: args.sessionId, evaluation_id: args.evaluationId });
    return Response.json({ task: { name: "qa-v3c-test", mode: "qa" } });
  };
  assert.equal((await fetchDresCurrentTask(args)).task.mode, "qa");
});

test("preview uses the chosen submission server and sends no session", async (t) => {
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  const calls = [];
  const body = { answerSets: [{ answers: [{ mediaItemName: "Ambon_Apr2012_0001", start: 12345, end: 12345 }] }] };
  globalThis.fetch = async (url, options) => {
    calls.push({ url, json: JSON.parse(options.body) });
    return Response.json(body);
  };
  const request = { task: "avs", item: args.items[0], answer: "" };
  assert.deepEqual(await previewDresAnswer(request), body);
  assert.deepEqual(await previewDresAnswer({ ...request, relay: "https://relay.example.com" }), body);
  assert.match(calls[0].url, /\/api\/dres\/preview$/);
  assert.equal(calls[1].url, "https://relay.example.com/api/godmode/preview");
  for (const { json } of calls) assert.deepEqual(json, { task: "avs", items: args.items, answer: "" });
});

test("AVS returns one verdict per call and does not retry a failed request", async (t) => {
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  let calls = 0;
  globalThis.fetch = async (_url, options) => {
    calls += 1;
    assert.equal(JSON.parse(options.body).items.length, 1);
    if (calls === 2) throw new Error("Unknown outcome");
    return Response.json({ status: "pending" });
  };
  const request = { ...args, task: "avs" };
  assert.deepEqual(await submitDresViaBackend(request), { status: "pending" });
  assert.equal(calls, 1);
  await assert.rejects(submitDresViaBackend(request), /Unknown outcome/);
  assert.equal(calls, 2);
});

test("QA sends a text-only request", async (t) => {
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  globalThis.fetch = async (_url, options) => {
    const { task, items, answer } = JSON.parse(options.body);
    assert.deepEqual({ task, items, answer }, { task: "qa", items: [], answer: "blue" });
    return Response.json({ status: "correct" });
  };
  assert.deepEqual(await submitDresViaBackend({ ...args, task: "qa", items: [], answer: "blue" }), { status: "correct" });
});
