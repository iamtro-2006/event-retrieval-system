import { useContext, useId } from 'react';
import { ResultActionsContext } from './resultActions';

export default function ObjectOverlay({ result }) {
  const maskPrefix = useId().replaceAll(':', '');
  const { masksVisible } = useContext(ResultActionsContext);
  const annotation = result.mask_annotations;
  if (!masksVisible || !annotation?.objects?.length) return null;
  const width = annotation?.image_size?.width || 1;
  const height = annotation?.image_size?.height || 1;
  return <>
    <svg className="object-overlay" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid slice" aria-label={annotation.mock ? 'MOCK matching object masks' : 'Matching object masks'}>
      {annotation.objects.map(object => <g key={object.id}>
        {object.mask_url && <>
          <defs><mask id={maskPrefix + object.id} x="0" y="0" width={width} height={height} maskUnits="userSpaceOnUse" style={{ maskType: 'luminance' }}>
            <image href={object.mask_url} width={width} height={height} />
          </mask></defs>
          <rect width={width} height={height} fill="#65e7b5" opacity=".3" mask={`url(#${maskPrefix}${object.id})`} />
        </>}
        <rect x={object.bbox[0]} y={object.bbox[1]} width={object.bbox[2]-object.bbox[0]} height={object.bbox[3]-object.bbox[1]} fill="none" stroke="#65e7b5" strokeWidth="3" vectorEffect="non-scaling-stroke" />
        <text x={object.bbox[0]+4} y={Math.max(18,object.bbox[1]-5)} fill="white" stroke="#111" strokeWidth="3" paintOrder="stroke" fontSize="20">{annotation.mock ? 'MOCK · ' : ''}{object.label} · {object.primary_color}</text>
      </g>)}
    </svg>
  </>;
}
