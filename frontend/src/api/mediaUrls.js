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
      const response = await fetch(url, { signal, headers: { "ngrok-skip-browser-warning": "true" } });
      if (!response.ok) throw new Error(`Cannot load local frame ${video}/${id} (${response.status})`);
      const blob = await response.blob();
      if (blob.size > 2 * 1024 * 1024) throw new Error(`Frame ${video}/${id} exceeds 2 MB`);
      images[index] = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error(`Cannot read frame ${video}/${id}`));
        reader.readAsDataURL(blob);
      });
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, frames.length) }, worker));
  return images;
}
