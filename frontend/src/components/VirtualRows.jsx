import { useEffect, useRef } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';

// Measure complete rows, including wrapped captions, instead of clipping them
// to an assumed thumbnail height. Only nearby rows own images and card actions.
export default function VirtualRows({ scrollRef, scrollElement, count, renderRow, className = '', estimateSize = 240, focusIndex, revision, getItemKey }) {
  'use no memo';
  const localViewport = useRef(null);
  const viewport = scrollRef ?? localViewport;
  // eslint-disable-next-line react-hooks/incompatible-library
  const virtualizer = useVirtualizer({
    count, getScrollElement: () => scrollElement ?? viewport.current,
    estimateSize: () => estimateSize, getItemKey,
    overscan: 2, gap: 8,
  });
  useEffect(() => {
    // Reused grid rows keep their measured height. Clearing it on result
    // changes leaves unchanged rows at the estimate until the next resize.
    if (scrollRef) return;
    virtualizer.measure();
    if (focusIndex >= 0 && focusIndex < count) virtualizer.scrollToIndex(focusIndex, { align: 'center' });
    else virtualizer.scrollToOffset(0);
  }, [count, focusIndex, revision, virtualizer, scrollRef]);

  const rows = <div className="virtual-rows-spacer" style={{ height: virtualizer.getTotalSize() }}>
      {virtualizer.getVirtualItems().map(row => <div key={row.key} ref={virtualizer.measureElement}
        data-index={row.index} className="virtual-row" style={{ transform: `translateY(${row.start}px)` }}>
        {renderRow(row.index)}
      </div>)}
    </div>;
  if (scrollRef) return rows;
  return <div ref={viewport} tabIndex={0} className={`virtual-rows ${className}`}>{rows}</div>;
}
