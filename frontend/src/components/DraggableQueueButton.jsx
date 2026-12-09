import { useEffect, useRef, useState } from 'react';

const STORAGE_KEY = 'retrieval-queue-position';
function constrain(point, node) {
  const rect = node.getBoundingClientRect();
  return { x: Math.max(8, Math.min(point.x, Math.max(8, window.innerWidth - rect.width - 8))),
    y: Math.max(8, Math.min(point.y, Math.max(8, window.innerHeight - rect.height - 8))) };
}

export default function DraggableQueueButton({ count, onOpen }) {
  const button = useRef(null);
  const drag = useRef(null);
  const moved = useRef(false);
  const point = useRef(null);
  const [position, setPosition] = useState(null);

  useEffect(() => {
    function restore() {
      try {
        const saved = point.current || JSON.parse(localStorage.getItem(STORAGE_KEY));
        if (saved && Number.isFinite(saved.x) && Number.isFinite(saved.y)) {
          point.current = constrain(saved, button.current);
          setPosition(point.current);
        }
      } catch { /* A blocked or stale preference does not prevent using Queue. */ }
    }
    restore();
    window.addEventListener('resize', restore);
    return () => window.removeEventListener('resize', restore);
  }, []);

  function finish(event) {
    if (!drag.current) return;
    if (button.current.hasPointerCapture(event.pointerId)) button.current.releasePointerCapture(event.pointerId);
    drag.current = null;
    if (point.current) {
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify(point.current)); } catch { /* Optional preference. */ }
    }
  }

  return <button ref={button} type="button" className="submission-queue-launcher"
    title="Click to open Queue · drag to move" aria-label={`Open submission queue, ${count} items. Drag to reposition.`}
    style={position ? { left: position.x, top: position.y, right: 'auto', bottom: 'auto' } : undefined}
    onPointerDown={event => {
      if (event.button !== 0 || !event.isPrimary) return;
      const rect = event.currentTarget.getBoundingClientRect();
      drag.current = { x: event.clientX, y: event.clientY, left: rect.left, top: rect.top };
      moved.current = false;
      event.currentTarget.setPointerCapture(event.pointerId);
    }}
    onPointerMove={event => {
      if (!drag.current) return;
      const dx = event.clientX - drag.current.x, dy = event.clientY - drag.current.y;
      if (!moved.current && Math.hypot(dx, dy) < 5) return;
      moved.current = true;
      point.current = constrain({ x: drag.current.left + dx, y: drag.current.top + dy }, event.currentTarget);
      setPosition(point.current);
    }}
    onPointerUp={finish} onPointerCancel={finish}
    onClick={event => {
      if (moved.current) { moved.current = false; event.preventDefault(); return; }
      onOpen();
    }}>
    Queue <span>{count}</span>
  </button>;
}
