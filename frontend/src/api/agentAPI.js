import { readFrameImages } from "./mediaUrls.js";

const BASE = (import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
const NGROK_HEADER = { "ngrok-skip-browser-warning": "true" };

export async function getAgentStatus(signal) {
  const response = await fetch(`${BASE}/api/agent/status`, { signal, headers: NGROK_HEADER });
  if (!response.ok) throw new Error("Agent endpoint unavailable. Start the backend and check /api/agent/status.");
  return response.json();
}

// A POST stream permits structured inputs and cancellation without exposing auth.
export async function streamAgentChat(payload, { signal, onEvent, onReferences }) {
  if (payload.context_frame_ids?.length) {
    const frames = payload.context_frame_ids.map((identifier) => {
      const split = identifier.lastIndexOf("_");
      return { video_id: identifier.slice(0, split), frame_id: Number(identifier.slice(split + 1)) };
    });
    if (frames.length + (payload.images?.length || 0) > 6) throw new Error("At most six reference images are supported");
    // Existing chat reference input is capped at six images; candidate uploads below are files.
    const references = await readFrameImages(payload.dataset, frames, { signal });
    const contextImages = await Promise.all(references.map((image) => new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("Cannot read reference image"));
      reader.readAsDataURL(image);
    })));
    onReferences?.(contextImages);
    payload = { ...payload, context_frame_images: contextImages };
  }
  const response = await fetch(`${BASE}/api/agent/chat`, {
    method: "POST", headers: { "Content-Type": "application/json", ...NGROK_HEADER },
    body: JSON.stringify(payload), signal,
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const detail = Array.isArray(data.detail)
      ? data.detail.map((item) => {
        const field = Array.isArray(item.loc) ? item.loc.filter((part) => part !== "body").join(".") : "request";
        return `${field}: ${item.msg || "Invalid value"}`;
      }).join("; ")
      : data.detail;
    throw new Error(typeof detail === "string" ? detail : `Chat request failed (${response.status})`);
  }
  if (!response.body) throw new Error("Streaming is not supported by this browser.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let terminal = false;
  async function consume(line) {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === "media_request") {
      let images = [], error = null;
      try {
        images = await readFrameImages(payload.dataset, event.frames, { signal });
      } catch (cause) { error = cause.message; }
      const form = new FormData();
      form.append("request_id", event.request_id);
      if (error) form.append("error", error);
      else images.forEach((image, index) => form.append("images", image, `candidate-${index}`));
      const reply = await fetch(`${BASE}/api/agent/sessions/${encodeURIComponent(event.session_id)}/media`, {
        method: "POST", headers: NGROK_HEADER, signal, body: form,
      });
      if (!reply.ok) throw new Error("Could not provide local images for reranking");
      return;
    }
    onEvent(event);
    if (event.type === "error") throw new Error(event.message);
    if (event.type === "done") terminal = true;
  }
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) await consume(line);
    }
    pending += decoder.decode();
    await consume(pending);
    if (!terminal) throw new Error("Chat connection ended early. Retry or start a new chat.");
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export async function getSearchSession(id) {
  const response = await fetch(`${BASE}/api/agent/sessions/${encodeURIComponent(id)}`, { headers: NGROK_HEADER });
  if (!response.ok) throw new Error("Search session unavailable");
  return response.json();
}
export async function stopSearchSession(id, turnId = null) {
  const suffix = turnId ? `?turn_id=${encodeURIComponent(turnId)}` : "";
  return fetch(`${BASE}/api/agent/sessions/${encodeURIComponent(id)}/stop${suffix}`, { method: "POST", headers: NGROK_HEADER });
}
