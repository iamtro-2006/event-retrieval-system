// Fetch remote masks through the API transport, then use same-origin blob URLs.
// Direct SVG <image href> cannot attach the ngrok bypass header.
const MAX_CACHED_MASKS = 96;
const MAX_CACHE_BYTES = 32 * 1024 * 1024;
const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const cache = new Map();
let cachedBytes = 0;

async function fetchMask(url) {
  const ngrok = /\.ngrok(?:-free)?\.(app|dev|io)$/i.test(new URL(url).hostname);
  const response = await fetch(url, ngrok ? { headers: { 'ngrok-skip-browser-warning': 'true' } } : {});
  if (!response.ok) throw new Error(`Mask request failed (${response.status})`);
  const blob = await response.blob();
  const signature = new Uint8Array(await blob.slice(0, 8).arrayBuffer());
  if (!PNG_SIGNATURE.every((value, index) => signature[index] === value)) {
    throw new Error('The mask endpoint did not return a PNG image');
  }
  return blob.type === 'image/png' ? blob : new Blob([blob], { type: 'image/png' });
}

export function loadObjectMask(url) {
  if (cache.has(url)) {
    const entry = cache.get(url);
    cache.delete(url);
    cache.set(url, entry);
    return entry.promise;
  }
  const entry = { size: 0 };
  entry.promise = fetchMask(url).then(blob => {
    if (cache.get(url) === entry) {
      entry.size = blob.size;
      cachedBytes += entry.size;
      while (cache.size > MAX_CACHED_MASKS || cachedBytes > MAX_CACHE_BYTES) {
        const oldest = cache.keys().next().value;
        cachedBytes -= cache.get(oldest).size;
        cache.delete(oldest);
      }
    }
    return blob;
  }).catch(error => {
    if (cache.get(url) === entry) cache.delete(url);
    throw error;
  });
  cache.set(url, entry);
  return entry.promise;
}
