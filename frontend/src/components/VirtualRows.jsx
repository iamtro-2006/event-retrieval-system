import { useEffect, useRef } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';

// Measure complete rows, including wrapped captions, instead of clipping them
// to an assumed thumbnail height. Only nearby rows own images and card actions.
export default function VirtualRows({ count, renderRow, className = '', estimateSize = 240, focusIndex, revision, getItemKey }) {
  'use no memo';
  const viewport = useRef(null);
  // eslint-disable-next-line react-hooks/incompatible-library
  const virtualizer = useVirtualizer({
    count, getScrollElement: () => viewport.current,
    estimateSize: () => estimateSize, getItemKey,
    overscan: 2, gap: 8,
  });
  useEffect(() => {
    virtualizer.measure();
    if (focusIndex >= 0 && focusIndex < count) virtualizer.scrollToIndex(focusIndex, { align: 'center' });
    else virtualizer.scrollToOffset(0);
  }, [count, focusIndex, revision, virtualizer]);

  return <div ref={viewport} tabIndex={0} className={`virtual-rows ${className}`}>
    <div className="virtual-rows-spacer" style={{ height: virtualizer.getTotalSize() }}>
      {virtualizer.getVirtualItems().map(row => <div key={row.key} ref={virtualizer.measureElement}
        data-index={row.index} className="virtual-row" style={{ transform: `translateY(${row.start}px)` }}>
        {renderRow(row.index)}
      </div>)}
    </div>
  </div>;
}
