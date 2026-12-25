import { useContext } from "react";
import { ResultActionsContext } from "./resultActions";

export default function ObjectOverlay({ result }) {
  const { showBoxes } = useContext(ResultActionsContext);
  const annotation = result.mask_annotations;
  if (!showBoxes || !annotation?.objects?.length) return null;
  const { width, height } = annotation.image_size;

  return (
    <svg className="object-overlay" viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="xMidYMid slice" fill="none" stroke="#65e7b5" strokeWidth="2"
      aria-label={annotation.mock ? "Mock object boxes" : "Matching object boxes"}>
      {annotation.objects.map(({ id, bbox: [left, top, right, bottom] }) => (
        <rect key={id} x={left} y={top} width={right - left} height={bottom - top}
          vectorEffect="non-scaling-stroke" />
      ))}
    </svg>
  );
}
