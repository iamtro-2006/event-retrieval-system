const MEDIA_DIRECTORIES = {
  keyframes: "keyframes",
  videos: "videos",
  masks: "masks",
  mapKeyframes: "map-keyframes",
};

function cleanBase(base) {
  return String(base || "").trim().replace(/\/+$/, "");
}

function cleanRelativePath(path) {
  return String(path || "").replaceAll("\\", "/").replace(/^\/+/, "");
}

function pathWithinDataset(path, dataset) {
  const relative = cleanRelativePath(path);
  const [first, ...rest] = relative.split("/");
  return first.toLowerCase() === dataset ? rest.join("/") : relative;
}

function relativePathFromUrl(url, dataset, directory, apiBaseUrl) {
  if (!url || url === "#") return "";
  try {
    const parts = new URL(url, `${cleanBase(apiBaseUrl)}/`).pathname.split("/").filter(Boolean);
    if (directory === "masks") {
      const index = parts.indexOf("object-masks");
      if (index >= 0 && parts[index + 1]?.toLowerCase() === dataset
        && /^\d+$/.test(parts[index + 3] || "") && /^\d+$/.test(parts[index + 4] || "")) {
        return `${parts[index + 2]}/${String(Number(parts[index + 3])).padStart(6, "0")}/${Number(parts[index + 4])}.png`;
      }
    }
    const directories = directory === "map-keyframes" ? [directory, "mapkeyframes", "map_keyframes"] : [directory];
    for (let i = 0; i < parts.length - 2; i += 1) {
      const left = parts[i].toLowerCase();
      const right = parts[i + 1].toLowerCase();
      if ((left === dataset && directories.includes(right)) || (directories.includes(left) && right === dataset)) {
        return parts.slice(i + 2).join("/");
      }
    }
  } catch { /* Keep the original URL when it cannot be parsed. */ }
  return "";
}

export function createMediaUrlResolver({ apiBaseUrl, mediaBases = {} }) {
  return (dataset, kind, relPath, fallbackUrl) => {
    const collection = String(dataset || "").trim().toLowerCase();
    const directory = MEDIA_DIRECTORIES[kind];
    if (!directory) throw new Error(`Unknown media type: ${kind}`);

    const path = pathWithinDataset(relPath || relativePathFromUrl(fallbackUrl, collection, directory, apiBaseUrl), collection);
    if (usesHfHost() && path && (kind === "keyframes" || kind === "videos")) {
      const relative = kind === "keyframes" ? path.replace(/\.(jpg|jpeg|png)$/i, ".webp") : path;
      return `${api}/api/media/${kind}/${collection.toUpperCase()}/${relative}`;
    }
    if (usesHfHost() && kind === "masks" && fallbackUrl?.startsWith("/api/object-masks/")) {
      return api + fallbackUrl;
    }
    const base = cleanBase(mediaBases[kind]);
    if (base && collection && path) return `${base}/${collection.toUpperCase()}/${path}`;
    if (!fallbackUrl || fallbackUrl === "#") return "#";
    if (/^https?:\/\//i.test(fallbackUrl)) return fallbackUrl;
    return `${cleanBase(apiBaseUrl)}/${cleanRelativePath(fallbackUrl)}`;
  };
}

export const resolveMediaUrl = createMediaUrlResolver({
  apiBaseUrl: import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000",
  mediaBases: {
    keyframes: import.meta.env?.VITE_KEYFRAMES_BASE_URL,
    videos: import.meta.env?.VITE_VIDEOS_BASE_URL,
    masks: import.meta.env?.VITE_MASKS_BASE_URL,
    mapKeyframes: import.meta.env?.VITE_MAP_KEYFRAMES_BASE_URL,
  },
});

export async function referenceImage(url, signal) {
  if (isHF(url)) {
    const blob = await getImage(url);
    signal?.throwIfAborted();
    if (!blob) throw new Error("Could not load the HF reference image");
    return blob;
  }
  const ngrok = /\.ngrok(?:-free)?\.(app|dev|io)$/i.test(new URL(url, globalThis.location?.href).hostname);
  const response = await fetch(url, {
    signal,
    ...(ngrok ? { headers: { "ngrok-skip-browser-warning": "true" } } : {}),
  });
  if (!response.ok) throw new Error(`Could not load reference image (${response.status})`);
  return response.blob();
}

// Query and rerank images use the same source as the result grid.
export async function readFrameImages(dataset, frames, { signal } = {}) {
  const images = new Array(frames.length);
  let next = 0;
  async function worker() {
    while (next < frames.length) {
      const index = next++;
      const frame = frames[index];
      const video = String(frame.video_id);
      const id = Number(frame.frame_id ?? frame.keyframe_id);
      if (!/^[\w-]+$/.test(video) || !Number.isSafeInteger(id) || id < 0) {
        throw new Error("Invalid reference frame");
      }
      const relative = frame.image_rel_path || `${video}/${String(id).padStart(6, "0")}.jpg`;
      const fallback = frame.image_url || `/keyframes/${dataset.toUpperCase()}/${relative}`;
      const url = resolveMediaUrl(dataset, "keyframes", frame.image_rel_path, fallback);
      const blob = await referenceImage(url, signal);
      if (blob.size > 2 * 1024 * 1024) throw new Error(`Frame ${video}/${id} exceeds 2 MB`);
      images[index] = blob;
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, frames.length) }, worker));
  return images;
}

const api = cleanBase(import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000");
let hfHost = false;
export function setMediaSource(config) {
  hfHost = config.media_source === "hf" && !config.mock;
}
export function usesHfHost() { return hfHost; }
// Start the TLS handshake before search without preloading private image bytes.
let lastWarmup = -Infinity;
export async function prepareKeyframes() {
  if (import.meta.env?.MODE !== "mock" || performance.now() - lastWarmup < 600000) return;
  lastWarmup = performance.now();
  try {
    const response = await fetch(api + "/api/mock/keyframes/warm", {
      method: "POST", signal: AbortSignal.timeout(10000),
    });
    if (!response.ok) return;
    const { origin } = await response.json();
    if (!origin || new URL(origin).protocol !== "https:" || !new URL(origin).hostname.endsWith(".hf.co")) return;
    const link = document.createElement("link");
    link.rel = "preconnect";
    link.crossOrigin = "anonymous";
    link.href = origin;
    document.head.appendChild(link);
    setTimeout(() => link.remove(), 30000);
  } catch {
    // Normal on-demand resolution remains available.
  }
}

const limit = 128;
const pending = new Map();
const cache = new Map();
const queue = [];
const ready = [];
let active = 0;
let resolving = 0;
let scheduled = false;

export function isHF(src) {
  if (hfHost) return src?.startsWith(api + "/api/media/keyframes/") && src.endsWith(".webp");
  return import.meta.env?.MODE === "mock" && src?.startsWith(api + "/keyframes/V3C/") && src.endsWith(".webp");
}

function finish(job, blob) {
  pending.delete(job.src);
  if (blob) {
    cache.set(job.src, blob);
    if (cache.size > 512) cache.delete(cache.keys().next().value);
  }
  job.resolve(blob);
}

async function download(job) {
  let blob = null;
  try {
    const response = await fetch(job.url, {
      credentials: "omit",
      referrerPolicy: "no-referrer",
      priority: job.visible ? "high" : "low",
      signal: AbortSignal.timeout(20000),
    });
    if (response.ok && response.headers.get("content-type") === "image/webp") {
      blob = await response.blob();
    }
  } catch {
    // A null result lets the mounted image fall back to the authenticated proxy.
  } finally {
    finish(job, blob);
    active--;
    drain();
  }
}

function drain() {
  while (active < limit && ready.length) {
    active++;
    download(ready.shift());
  }
}

async function resolveBatch(batch) {
  const accept = (index, url) => {
    const job = batch[index];
    if (!job) return;
    batch[index] = null;
    if (!url) return finish(job, null);
    job.url = url;
    if (job.visible) ready.unshift(job);
    else ready.push(job);
    drain();
  };
  try {
    const prefix = hfHost ? api + "/api/media/" : api + "/";
    const response = await fetch(api + (hfHost ? "/api/media/keyframes" : "/api/mock/keyframes"), {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/x-ndjson", "ngrok-skip-browser-warning": "true" },
      body: JSON.stringify(batch.map(({ src }) => src.startsWith(prefix) ? src.slice(prefix.length) : src.replace(/^\//, ""))),
      signal: AbortSignal.timeout(35000),
    });
    if (!response.ok) return;
    if (response.headers.get("content-type")?.includes("application/json")) {
      (await response.json()).forEach((url, index) => accept(index, url));
      return;
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) if (line) accept(...JSON.parse(line));
    }
    if (buffer) accept(...JSON.parse(buffer));
  } catch {
    // Only unresolved entries need fallback if a stream ends early.
  } finally {
    for (const job of batch) if (job) finish(job, null);
    resolving--;
    schedule();
  }
}

function schedule() {
  if (scheduled || !queue.length || resolving >= 2) return;
  scheduled = true;
  queueMicrotask(() => {
    scheduled = false;
    flushQueue();
  });
}

function flushQueue() {
  while (queue.length && resolving < 2) {
    resolving++;
    resolveBatch(queue.splice(0, limit));
  }
}

export function getImage(src, visible = true) {
  if (cache.has(src)) return Promise.resolve(cache.get(src));
  let job = pending.get(src);
  if (!job) {
    job = { src, visible };
    job.promise = new Promise(resolve => { job.resolve = resolve; });
    pending.set(src, job);
    queue.push(job);
    schedule();
  } else if (visible && !job.visible) {
    job.visible = true;
    for (const list of [queue, ready]) {
      const index = list.indexOf(job);
      if (index > 0) list.unshift(...list.splice(index, 1));
    }
  }
  return job.promise;
}

export function preloadKeyframes(rows, prune = true) {
  const wanted = new Set();
  for (const row of rows) {
    if (isHF(row.image_url)) wanted.add(row.image_url);
    for (const frame of row.matched_sequence || []) {
      if (isHF(frame.image_url)) wanted.add(frame.image_url);
    }
    if (wanted.size >= 512) break;
  }
  if (prune) for (const list of [queue, ready]) {
    for (let i = list.length - 1; i >= 0; i--) {
      const job = list[i];
      if (!job.visible && !wanted.has(job.src)) {
        list.splice(i, 1);
        finish(job, null);
      }
    }
  }
  let position = 0;
  for (const src of wanted) getImage(src, position++ < 20);
  // Begin fetching now, even if the next render occupies the main thread.
  if (hfHost && !prune) flushQueue();
}
