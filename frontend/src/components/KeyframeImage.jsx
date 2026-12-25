import { useEffect, useRef, useState } from "react";
import { getImage, isS3Frame } from "../api/mediaUrls";

export default function KeyframeImage({ src, ...props }) {
  const image = useRef(null);
  const [loaded, setLoaded] = useState(null);
  useEffect(() => {
    if (!isS3Frame(src)) return;
    let disposed = false;
    getImage(src).then(url => {
      if (!disposed) setLoaded({ src, url: url || src });
    });
    return () => { disposed = true; };
  }, [src]);
  const source = isS3Frame(src) ? (loaded?.src === src ? loaded.url : undefined) : src;
  return <img ref={image} referrerPolicy="no-referrer" data-keyframe={isS3Frame(src) ? src : ""} {...props} src={source} />;
}
