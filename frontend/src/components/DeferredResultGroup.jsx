import { useEffect, useRef, useState } from 'react';

// Keep the group's measured space and scroll position while its cards are away.
export default function DeferredResultGroup({ eager = false, children }) {
  const section = useRef(null);
  const scroll = useRef({ left: 0, top: 0 });
  const [height, setHeight] = useState(260);
  const [visible, setVisible] = useState(eager);
  useEffect(() => {
    const node = section.current;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) {
        const viewport = node.querySelector('.video-group-viewport');
        if (viewport) scroll.current = { left: viewport.scrollLeft, top: viewport.scrollTop };
      }
      setVisible(entry.isIntersecting);
    }, { rootMargin: '400px 0px' });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!visible) return;
    const viewport = section.current.querySelector('.video-group-viewport');
    if (viewport) { viewport.scrollLeft = scroll.current.left; viewport.scrollTop = scroll.current.top; }
    const observer = new ResizeObserver(([entry]) => {
      if (!section.current) return;
      setHeight(entry.borderBoxSize?.[0]?.blockSize || section.current.offsetHeight);
    });
    observer.observe(section.current);
    return () => observer.disconnect();
  }, [visible]);
  return <section ref={section} className="video-strip-group" style={visible ? undefined : { minHeight: height }}>
    {visible ? children() : null}
  </section>;
}
