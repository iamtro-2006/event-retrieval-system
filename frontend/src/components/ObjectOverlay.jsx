import { useCallback, useContext, useEffect, useId, useState } from 'react';
import { loadObjectMask } from '../api/objectMasks';
import { ResultActionsContext } from './resultActions';

function InstanceMask({ object, width, height, prefix, mock, onFailure }) {
  const [loaded, setLoaded] = useState(null);
  const [failure, setFailure] = useState(null);
  const source = object.mask_url;
  const inlineDemo = mock && source?.startsWith('data:image/');
  const imageUrl = inlineDemo ? source : loaded?.source === source ? loaded.url : null;
  const error = failure?.source === source ? failure.message : null;
  useEffect(() => {
    if (!source || inlineDemo) return;
    let disposed = false;
    let localUrl;
    loadObjectMask(source).then(blob => {
      if (disposed) return;
      localUrl = URL.createObjectURL(blob);
      setLoaded({ source, url: localUrl });
    }).catch(reason => {
      if (!disposed) {
        setFailure({ source, message: reason.message });
        onFailure(source, reason.message);
      }
    });
    return () => {
      disposed = true;
      if (localUrl) URL.revokeObjectURL(localUrl);
    };
  }, [source, inlineDemo, onFailure]);
  if (error) return <g><title>{`${object.label}: ${error}`}</title></g>;
  if (!imageUrl) return null;
  const maskId = `${prefix}-${object.id}`;
  return <g>
    <title>{`${mock ? 'MOCK · ' : ''}${object.label} · ${object.primary_color || ''}`}</title>
    <defs><mask id={maskId} x="0" y="0" width={width} height={height}
      maskUnits="userSpaceOnUse" maskContentUnits="userSpaceOnUse" style={{ maskType: 'luminance' }}>
      <image href={imageUrl} x="0" y="0" width={width} height={height} preserveAspectRatio="none" />
    </mask></defs>
    <rect x="0" y="0" width={width} height={height} fill="#65e7b5" opacity=".42" mask={`url(#${maskId})`} />
  </g>;
}

export default function ObjectOverlay({ result }) {
  const prefix = useId().replaceAll(':', '');
  const { masksVisible } = useContext(ResultActionsContext);
  const annotation = result.mask_annotations;
  const [failures, setFailures] = useState({});
  const onFailure = useCallback((source, message) => {
    setFailures(previous => previous[source] === message ? previous : { ...previous, [source]: message });
  }, []);
  if (!masksVisible || !annotation?.objects?.length) return null;
  const { width, height } = annotation.image_size;
  const failed = annotation.objects.find(object => failures[object.mask_url]);
  return <><svg className="object-overlay" viewBox={`0 0 ${width} ${height}`}
    preserveAspectRatio="xMidYMid slice" aria-label={annotation.mock ? 'MOCK matching object masks' : 'Matching object masks'}>
    {annotation.objects.map(object => <InstanceMask key={object.id} object={object} width={width}
      height={height} prefix={prefix} mock={annotation.mock} onFailure={onFailure} />)}
  </svg>{failed && <span className="object-mask-error" role="status" title={failures[failed.mask_url]}>Mask unavailable</span>}</>;
}
