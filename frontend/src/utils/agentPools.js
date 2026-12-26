const finished = new Set(['completed', 'failed', 'cancelled', 'interrupted']);

export function previewPool(plans, previous) {
  const final = plans.findLast(plan => plan.final && plan.status === 'completed');
  if (final?.results?.length) return final;
  if (previous?.results?.length) return previous;
  return plans.find(plan => plan.status === 'completed' && plan.results?.length) || final || previous || null;
}

// Late polling/registration snapshots must not hide a pool already streamed.
export function mergePlans(current, updates) {
  const plans = new Map(current.map(plan => [plan.id, plan]));
  for (const update of updates) {
    if (!update.id) continue;
    const previous = plans.get(update.id);
    if (finished.has(previous?.status) && !finished.has(update.status)) continue;
    plans.set(update.id, { ...previous, ...update });
  }
  return [...plans.values()];
}

export function planProgress(plans) {
  const completed = plans.filter(plan => plan.status === 'completed').length;
  const running = plans.find(plan => plan.status === 'running');
  const queued = plans.filter(plan => plan.status === 'queued').length;
  const failed = plans.filter(plan => ['failed', 'interrupted'].includes(plan.status)).length;
  return { completed, running, queued, failed, total: plans.length };
}
