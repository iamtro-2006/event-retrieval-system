import { useEffect, useRef, useState } from "react";
import { getImage, isHF } from "../api/mediaUrls";

export default function KeyframeImage({ src, ...props }) {
  const image = useRef(null);
  const [loaded, setLoaded] = useState(null);
  useEffect(() => {
    if (!isHF(src)) return;
    let disposed = false;
    let url;
    // Off-screen frames in a shot carousel share the preload queue at low priority.
    const node = image.current;
    const inSequence = Boolean(node?.closest(".result-list .temporal-frame-thumb"));
    getImage(src, !inSequence).then(blob => {
      if (disposed) return;
      if (blob) url = URL.createObjectURL(blob);
      setLoaded({ src, url: url || src });
    });
    return () => {
      disposed = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [src]);
  const source = isHF(src) ? (loaded?.src === src ? loaded.url : undefined) : src;
  return <img ref={image} data-keyframe={isHF(src) ? src : ""} {...props} src={source} />;
}
