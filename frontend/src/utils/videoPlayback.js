// Release the previous decoder and pending range requests when leaving a video.
// Setup also restores src after React StrictMode's development cleanup cycle.
export function attachVideoSource(video, url) {
  if (!video || !url) return () => {};
  if (video.getAttribute('src') !== url) {
    video.setAttribute('src', url);
    video.load();
  }
  return () => {
    video.pause();
    video.removeAttribute('src');
    video.load();
  };
}

export function playbackErrorMessage(error) {
  const reasons = { 1: 'Video playback was interrupted', 2: 'Video download failed',
    3: 'The browser could not decode this video', 4: 'The video format or decoder is unavailable' };
  return `${reasons[error?.code] || 'Video playback failed'} (code ${error?.code || 0})${error?.message ? `: ${error.message}` : '.'}`;
}
