import { useEffect, useRef, useState } from "react";
import { Redo2, RotateCcw, Search, Undo2, X } from "lucide-react";
import { COLOR_PALETTE, EMPTY_COLOR_GRID, selectedColorCells } from "../utils/colorGrid";
const COLOR_HEX = Object.fromEntries(COLOR_PALETTE);

const clamp = (value, min = 0, max = 1) => Math.min(max, Math.max(min, value));
const percent = value => Math.round(value * 100) + "%";
const coordinate = value => Number(value.toFixed(4));

function rectangle(x, y, width, height) {
  const x1 = clamp(x, 0, 1 - width);
  const y1 = clamp(y, 0, 1 - height);
  return { x1, y1, x2: x1 + width, y2: y1 + height };
}

export function ObjectLocationCanvas({ pins, onChange, onClose, onSearch, available, loading }) {
  const dialog = useRef(null);
  const board = useRef(null);
  const drag = useRef(null);
  const [active, setActive] = useState(pins.length - 1);
  const [preview, setPreview] = useState(null);
  const selected = pins[active];
  useEffect(() => {
    const modal = dialog.current;
    modal.showModal();
    return () => modal.close();
  }, []);

  const point = (event) => {
    const rect = board.current.getBoundingClientRect();
    return { x: clamp((event.clientX - rect.left) / rect.width),
      y: clamp((event.clientY - rect.top) / rect.height) };
  };
  const edit = (index, changes) => onChange(pins.map((pin, i) => i === index ? { ...pin, ...changes } : pin));
  const focusBox = (index) => {
    setActive(index);
    requestAnimationFrame(() => board.current?.querySelectorAll("textarea")[index]?.focus());
  };
  const minimum = () => ({
    w: Math.min(1, 86 / board.current.clientWidth),
    h: Math.min(1, 62 / board.current.clientHeight),
  });
  const draw = (start, end) => {
    const { w, h } = minimum();
    const dx = Math.abs(end.x - start.x), dy = Math.abs(end.y - start.y);
    const click = dx < 0.01 && dy < 0.01;
    const width = Math.max(w, click ? 0.3 : dx);
    const height = Math.max(h, click ? 0.25 : dy);
    return rectangle((start.x + end.x - width) / 2, (start.y + end.y - height) / 2, width, height);
  };
  const add = (box) => {
    if (pins.length >= 12) return;
    onChange([...pins, { id: crypto.randomUUID(), ...box, text: "" }]);
    focusBox(pins.length);
  };
  const startDrag = (event, action, index) => {
    if (event.button !== 0 || drag.current || (action === "draw" && pins.length >= 12)) return;
    event.preventDefault();
    board.current.setPointerCapture(event.pointerId);
    drag.current = { action, index, start: point(event), box: pins[index], pointer: event.pointerId };
    if (action !== "draw") setActive(index);
  };
  const move = (event) => {
    if (drag.current?.pointer !== event.pointerId) return;
    const { start, action, box, index } = drag.current;
    const end = point(event);
    if (action === "draw") return setPreview(draw(start, end));
    const dx = end.x - start.x, dy = end.y - start.y;
    if (action === "move") {
      edit(index, rectangle(box.x1 + dx, box.y1 + dy, box.x2 - box.x1, box.y2 - box.y1));
    } else {
      const { w, h } = minimum();
      edit(index, { x2: clamp(box.x2 + dx, box.x1 + w), y2: clamp(box.y2 + dy, box.y1 + h) });
    }
  };
  const finish = (event) => {
    if (drag.current?.pointer !== event.pointerId) return;
    if (event.type === "pointerup" && drag.current.action === "draw") add(draw(drag.current.start, point(event)));
    drag.current = null;
    setPreview(null);
  };
  const keyboard = (event, box, index, resize) => {
    const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!delta) return;
    event.preventDefault();
    const { w, h } = minimum();
    const dx = delta[0] * 0.01, dy = delta[1] * 0.01;
    edit(index, resize
      ? { x2: clamp(box.x2 + dx, box.x1 + w), y2: clamp(box.y2 + dy, box.y1 + h) }
      : rectangle(box.x1 + dx, box.y1 + dy, box.x2 - box.x1, box.y2 - box.y1));
  };
  const ready = available && !loading && pins.length > 0 && pins.every((pin) => pin.text.trim());
  const submit = () => {
    if (ready) onSearch(pins.map(({ x1, y1, x2, y2, text }) => ({
      x1: coordinate(x1), y1: coordinate(y1), x2: coordinate(x2), y2: coordinate(y2), text: text.trim(),
    })));
  };
  const layout = box => ({
    left: box.x1 * 100 + "%", top: box.y1 * 100 + "%",
    width: (box.x2 - box.x1) * 100 + "%", height: (box.y2 - box.y1) * 100 + "%",
  });

  return <dialog ref={dialog} className="color-modal location-modal" aria-label="Object Location Search"
    onCancel={onClose} onClick={(event) => { if (event.target === dialog.current) onClose(); }}>
    <header><div><strong>Object Location Search</strong>
      <span>Click or drag to draw a box. Move it by its header or resize from the bottom right.</span>
    </div><button type="button" aria-label="Close object canvas" onClick={onClose}><X size={18} /></button></header>
    <div className="color-grid-editor">
      <div className="color-grid-tools">
        <button type="button" disabled={!pins.length} onClick={() => { onChange([]); setActive(-1); }}>
          <RotateCcw size={14} /> Reset
        </button>
        <button type="button" disabled={pins.length === 12} onClick={() => add(draw({x:.5,y:.5}, {x:.5,y:.5}))}>+ Add box</button>
        <span>{pins.length}/12 boxes</span>
      </div>
      <div className="location-board" ref={board} onPointerDown={(event) => {
        if (event.target === event.currentTarget) startDrag(event, "draw");
      }} onPointerMove={move} onPointerUp={finish} onPointerCancel={finish} onLostPointerCapture={finish}>
        {!pins.length && !preview && <div className="location-hint">Draw a box where you expect an object</div>}
        {preview && <div className="location-box is-preview" style={layout(preview)} />}
        {pins.map((box, i) => <div key={box.id} className="location-box" data-active={active === i}
          style={layout(box)} onFocus={() => setActive(i)}>
          <div className="location-bar">
            <button type="button" aria-label={"Move box " + (i + 1)} onPointerDown={e => startDrag(e, "move", i)}
              onKeyDown={e => keyboard(e, box, i, false)}>⠿ {i + 1}</button>
            <button type="button" aria-label={"Remove box " + (i + 1)} onClick={() => {
              onChange(pins.filter((_, index) => index !== i));
              setActive(Math.min(i, pins.length - 2));
            }}><X size={14} /></button>
          </div>
          <textarea aria-label={"Object " + (i + 1)} value={box.text} maxLength={300}
            placeholder="e.g. two red cars" onChange={event => edit(i, { text: event.target.value })}
            onKeyDown={event => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                submit();
              }
            }} />
          <button type="button" className="location-resize" aria-label={"Resize box " + (i + 1)}
            onPointerDown={e => startDrag(e, "resize", i)} onKeyDown={e => keyboard(e, box, i, true)} />
        </div>)}
      </div>
      <div className="location-options">
        <div className="color-grid-tools">
          {pins.map((box, i) => <button type="button" key={box.id} title={box.text}
            aria-pressed={active === i} onClick={() => focusBox(i)}>{i + 1}</button>)}
        </div>
        {selected && <span>Box {active + 1} · ({percent(selected.x1)}, {percent(selected.y1)}) → ({percent(selected.x2)}, {percent(selected.y2)})</span>}
      </div>
      <button className="color-search-submit" type="button" disabled={!ready} onClick={submit}>
        <Search size={16} /> {loading ? "Working…" : "Search with agent"}
      </button>
      <small>{available ? "Each box counts objects whose centers fall inside it. All boxes apply to the same frame."
        : "Connect the Codex agent to search. You can still edit the canvas."}</small>
    </div>
  </dialog>;
}

export function ColorGridEditor({ value, onChange, compact = false, onSearch, loading = false, submitLabel = "Search colors" }) {
  const [selected, setSelected] = useState("blue");
  const [undo, setUndo] = useState([]);
  const [redo, setRedo] = useState([]);
  const painting = useRef(null);
  const commit = (next) => {
    if (next.every((color, index) => color === value[index])) return;
    setUndo((history) => [...history.slice(-29), [...value]]);
    setRedo([]);
    onChange(next);
  };
  const paint = (index, color = selected, record = true) => {
    if (value[index] === color) return;
    const next = [...value]; next[index] = color;
    if (record) commit(next); else onChange(next);
  };
  const undoOnce = () => {
    const previous = undo.at(-1); if (!previous) return;
    setUndo((items) => items.slice(0, -1)); setRedo((items) => [...items, [...value]]); onChange(previous);
  };
  const redoOnce = () => {
    const next = redo.at(-1); if (!next) return;
    setRedo((items) => items.slice(0, -1)); setUndo((items) => [...items, [...value]]); onChange(next);
  };
  return <div className={`color-grid-editor ${compact ? "is-compact" : ""}`}>
    <div className="color-grid-tools">
      <button type="button" onClick={() => commit([...EMPTY_COLOR_GRID])} title="Reset"><RotateCcw size={14} /> Reset</button>
      <button type="button" onClick={undoOnce} disabled={!undo.length} title="Undo"><Undo2 size={14} /></button>
      <button type="button" onClick={redoOnce} disabled={!redo.length} title="Redo"><Redo2 size={14} /></button>
      <span>{selectedColorCells(value).length}/25 cells</span>
    </div>
    <div className="color-editor-body">
      <div className="color-palette" aria-label="Dominant color palette">
        {COLOR_PALETTE.map(([name, hex]) => <button key={name} type="button" aria-label={name}
          aria-pressed={selected === name} title={name} style={{ "--swatch": hex }} onClick={() => setSelected(name)} />)}
      </div>
      <div className="dominant-color-grid" role="grid" aria-label="5 by 5 dominant color grid"
        onPointerUp={() => { painting.current = null; }} onPointerLeave={() => { painting.current = null; }}>
        {value.map((color, index) => <button key={index} type="button" role="gridcell"
          aria-label={`Row ${Math.floor(index / 5) + 1}, column ${index % 5 + 1}${color ? `: ${color}` : ": empty"}`}
          style={{ background: color ? COLOR_HEX[color] : undefined }}
          onContextMenu={(event) => { event.preventDefault(); paint(index, null); }}
          onPointerDown={(event) => {
            if (event.button === 2) return;
            painting.current = { color: selected, snapshot: [...value] };
            paint(index, selected);
          }}
          onPointerEnter={(event) => {
            if (!painting.current || !(event.buttons & 1)) return;
            paint(index, painting.current.color, false);
          }} />)}
      </div>
    </div>
    {onSearch && <button className="color-search-submit" type="button" disabled={loading || !selectedColorCells(value).length} onClick={onSearch}>
      <Search size={16} /> {loading ? "Working..." : submitLabel}
    </button>}
    <small>Click/drag to paint · right-click to clear a cell</small>
  </div>;
}

export default function ColorSearchModal({ open, value, onChange, onClose, onSearch, loading }) {
  useEffect(() => {
    if (!open) return undefined;
    const handle = (event) => {
      if (event.key === "Escape") onClose();
      if (event.key === "Enter" && selectedColorCells(value).length && !loading) onSearch();
    };
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, [loading, onClose, onSearch, open, value]);
  if (!open) return null;
  return <div className="color-modal-backdrop" onClick={onClose}>
    <section className="color-modal" role="dialog" aria-modal="true" aria-label="Dominant color search" onClick={(event) => event.stopPropagation()}>
      <header><div><strong>Dominant Color Search</strong><span>Paint the remembered colors on the 5 × 5 frame grid</span></div>
        <button type="button" onClick={onClose} aria-label="Close color canvas"><X size={18} /></button></header>
      <ColorGridEditor value={value} onChange={onChange} onSearch={onSearch} loading={loading} submitLabel="Use canvas in main search" />
    </section>
  </div>;
}
