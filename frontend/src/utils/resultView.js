export const DEFAULT_RESULT_VIEWS = { frames: false, sequences: true, picks: false };

export function resultViewFamily(mode, results = []) {
  if (mode === 'final_picks') return 'picks';
  if (['temporal', 'asr', 'shot', 'caption'].includes(mode)
    || results.some(result => result.matched_sequence?.length)) return 'sequences';
  return 'frames';
}

export function updateResultView(preferences, family, grouped) {
  return { ...preferences, [family]: Boolean(grouped) };
}
