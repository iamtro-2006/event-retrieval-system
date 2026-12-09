import { useEffect, useRef } from 'react';

export default function SearchDock({ loading, children }) {
  const dock = useRef(null);
  useEffect(() => {
    const node = dock.current;
    const layout = node.closest('main');
    function measure() {
      layout.style.setProperty('--search-dock-height', `${Math.ceil(node.getBoundingClientRect().height) + 32}px`);
    }
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => { observer.disconnect(); layout.style.removeProperty('--search-dock-height'); };
  }, []);
  return <div ref={dock} className={`bottom-search-zone ${loading ? 'is-searching' : ''}`}>{children}</div>;
}
