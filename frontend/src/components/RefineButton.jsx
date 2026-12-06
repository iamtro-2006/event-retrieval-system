import { useContext } from 'react';
import { WandSparkles } from 'lucide-react';
import { ResultActionsContext } from './resultActions';

export default function RefineButton({ result, className = 'result-mini-btn' }) {
  const { onRefine } = useContext(ResultActionsContext);
  return <button type="button" className={className} aria-label="Refine keyframe"
    title="Refine with this image" disabled={!onRefine || !result?.image_url}
    onClick={event => { event.stopPropagation(); onRefine?.(result); }}>
    <WandSparkles size={15} strokeWidth={2.4} aria-hidden="true" />
    <span className="action-label">Refine</span>
  </button>;
}
