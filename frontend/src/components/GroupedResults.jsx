import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import ResultCard from "./ResultCard";
import TemporalSequence from "./TemporalSequence";
import DeferredResultGroup from './DeferredResultGroup';
import { groupByVideoSorted } from "../utils/groupByVideo";

// Keep the same grid tracks and snap points for sequences outside the carousel.
function CarouselSequence({ result, index, ...props }) {
  const slot = useRef(null);
  const [nearby, setNearby] = useState(index < 2);
  useEffect(() => {
    const node = slot.current;
    const viewport = node.closest(".video-group-viewport");
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting && node.contains(document.activeElement)) return;
      setNearby(entry.isIntersecting);
    }, { root: viewport, rootMargin: "0px 360px" });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return <TemporalSequence sectionRef={slot} deferred={!nearby} result={result} index={index} {...props} />;
}

export default function GroupedResults({
  results,
  columns,
  selectedId,
  onSelect,
  onSubmit,
  onPlay,
  onSimilaritySearch,
  onSurroundingImages,
  groupOrder = [],
  query,
}) {
  const verified = useMemo(() => results.filter((item) => item.godmode_verified), [results]);
  const verifiedHasTemporal = useMemo(
    () => verified.some((item) => Array.isArray(item.matched_sequence) && item.matched_sequence.length > 0),
    [verified]
  );
  const groups = useMemo(() => {
    const order = new Map(groupOrder.map((videoId, index) => [videoId, index]));
    return groupByVideoSorted(results.filter((item) => !item.godmode_verified)).sort((a, b) =>
      (order.get(a.videoId) ?? Number.MAX_SAFE_INTEGER) - (order.get(b.videoId) ?? Number.MAX_SAFE_INTEGER)
    );
  }, [groupOrder, results]);
  function moveSequence(event, direction) {
    const viewport = event.currentTarget.closest(".video-strip-main")?.querySelector(".video-group-viewport");
    const list = viewport?.querySelector(".grouped-temporal-sequences-grid");
    if (!viewport) return;
    if (!list) {
      viewport.scrollBy({ left: direction * (viewport.clientWidth + 8), behavior: "smooth" });
      return;
    }

    const viewportLeft = viewport.getBoundingClientRect().left;
    const sequences = Array.from(list.querySelectorAll(":scope > .temporal-sequence-block"));
    const target = direction > 0
      ? sequences.find((sequence) => sequence.getBoundingClientRect().left > viewportLeft + 8)
      : sequences.filter((sequence) => sequence.getBoundingClientRect().left < viewportLeft - 8).at(-1);

    if (target) {
      const offset = target.getBoundingClientRect().left - viewportLeft;
      viewport.scrollTo({ left: viewport.scrollLeft + offset, behavior: "smooth" });
    } else {
      viewport.scrollBy({ left: direction * viewport.clientWidth * 0.85, behavior: "smooth" });
    }
  }

  return (
    <div className="grouped-results">
      {verified.length > 0 && (
        <section className="video-strip-group">
          <div className="video-strip-label"><span>RERANK</span></div>
          <div className="video-strip-main">
            <div className={`video-group-viewport ${verifiedHasTemporal ? "" : "is-expanded"}`}>
              <div
                className={`video-group-items ${verifiedHasTemporal ? "temporal-sequences-grid grouped-temporal-sequences-grid" : ""}`}
                style={verifiedHasTemporal ? { "--sequence-cols": columns } : { gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
              >
                {verified.map((result, index) => result.matched_sequence?.length ? (
                  <CarouselSequence key={result.id} result={result} index={index}
                    selectedId={selectedId} onSelect={onSelect} onSubmit={onSubmit} onPlay={onPlay}
                    onSimilaritySearch={onSimilaritySearch} onSurroundingImages={onSurroundingImages} query={query} />
                ) : (
                  <ResultCard key={result.id} result={result} selected={result.id === selectedId}
                    onSelect={onSelect} onSubmit={onSubmit} onPlay={onPlay} onSimilaritySearch={onSimilaritySearch}
                    onSurroundingImages={onSurroundingImages} query={query} />
                ))}
              </div>
            </div>
          </div>
        </section>
      )}
      {groups.map(({ videoId, items }, groupIndex) => {
        const hasTemporal = items.some(
          (item) => Array.isArray(item.matched_sequence) && item.matched_sequence.length > 0
        );
        const cardGridStyle = hasTemporal
          ? { "--sequence-cols": columns }
          : { "--frame-cols": columns };

        return (
          <DeferredResultGroup key={videoId} eager={groupIndex < 4}>{() => <>
            <div className="video-strip-label">
              <span>{videoId}</span>
            </div>

            <div className="video-strip-main">
              <div className="video-group-stage has-sequence-carousel">
                <div className={`video-group-viewport ${hasTemporal ? "" : "is-frame-carousel"}`} tabIndex={0} aria-label={`Results in video ${videoId}`}>
                  <div className={`video-group-items ${hasTemporal ? "temporal-sequences-grid grouped-temporal-sequences-grid" : "grouped-frame-carousel"}`}
                    style={cardGridStyle}>
                    {items.map((result, index) => result.matched_sequence?.length ? (
                      <CarouselSequence key={result.id} result={result} index={index}
                        selectedId={selectedId} onSelect={onSelect} onSubmit={onSubmit} onPlay={onPlay}
                        onSimilaritySearch={onSimilaritySearch} onSurroundingImages={onSurroundingImages} query={query} />
                    ) : (
                      <ResultCard key={result.id} result={result} selected={result.id === selectedId}
                        onSelect={onSelect} onSubmit={onSubmit} onPlay={onPlay} onSimilaritySearch={onSimilaritySearch}
                        onSurroundingImages={onSurroundingImages} query={query} />
                    ))}
                  </div>
                </div>
                {items.length > (hasTemporal ? 1 : columns) && (
                  <>
                    <button type="button" className="sequence-carousel-nav is-left" onClick={(event) => moveSequence(event, -1)} aria-label={`Previous ${hasTemporal ? "sequence" : "frames"} in ${videoId}`} title={hasTemporal ? "Previous sequence" : "Previous frames"}>
                      <ChevronLeft size={20} />
                    </button>
                    <button type="button" className="sequence-carousel-nav is-right" onClick={(event) => moveSequence(event, 1)} aria-label={`Next ${hasTemporal ? "sequence" : "frames"} in ${videoId}`} title={hasTemporal ? "Next sequence" : "Next frames"}>
                      <ChevronRight size={20} />
                    </button>
                  </>
                )}
              </div>
            </div>
          </>}</DeferredResultGroup>
        );
      })}
    </div>
  );
}
