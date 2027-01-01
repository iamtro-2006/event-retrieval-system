import { useEffect, useRef, useState } from "react";
import { X, SlidersHorizontal, LogIn, LogOut, ChevronDown, Check, RefreshCw } from "lucide-react";

const EVAL_STATUS_RANK = { ACTIVE: 0, CREATED: 1, TERMINATED: 2 };

export default function SettingsPanel({
  open,
  settings,
  availableDatasets = [],
  dres,
  activeTask,
  taskError,
  onChange,
  onClose,
  onDresLogin,
  onDresLogout,
  onDresRefreshEvaluations,
  godModeConnected,
}) {
  const [datasetOpen, setDatasetOpen] = useState(false);
  const [evalOpen, setEvalOpen] = useState(false);
  const datasetRef = useRef(null);
  const evalRef = useRef(null);
  const datasetMenuOpen = open && datasetOpen;
  const evalMenuOpen = open && evalOpen;

  useEffect(() => {
    if (!open) return;
    function handleKeyDown(event) {
      if (event.key === "Escape") {
        event.preventDefault();
        if (evalMenuOpen) setEvalOpen(false);
        else if (datasetMenuOpen) setDatasetOpen(false);
        else onClose();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, datasetMenuOpen, evalMenuOpen, onClose]);

  useEffect(() => {
    if (!datasetMenuOpen && !evalMenuOpen) return;
    function handlePointerDown(event) {
      if (datasetMenuOpen && datasetRef.current && !datasetRef.current.contains(event.target)) {
        setDatasetOpen(false);
      }
      if (evalMenuOpen && evalRef.current && !evalRef.current.contains(event.target)) {
        setEvalOpen(false);
      }
    }
    window.addEventListener("mousedown", handlePointerDown);
    return () => window.removeEventListener("mousedown", handlePointerDown);
  }, [datasetMenuOpen, evalMenuOpen]);

  const activeDataset = availableDatasets.find(({ key }) => key === settings.dataset);
  const activeDatasetLabel = activeDataset?.label || settings.dataset?.toUpperCase() || "Select dataset";

  const evalList = Array.isArray(dres?.evaluations) ? dres.evaluations : [];
  const sortedEvaluations = [...evalList].sort((a, b) => {
    const ra = EVAL_STATUS_RANK[String(a?.status || "").toUpperCase()] ?? 3;
    const rb = EVAL_STATUS_RANK[String(b?.status || "").toUpperCase()] ?? 3;
    return ra - rb;
  });

  const selectedEval = sortedEvaluations.find((ev) => ev.id === settings.evaluationId);
  const hasEvalId = Boolean(settings.evaluationId);
  const selectedEvalStatus = selectedEval ? String(selectedEval.status || "").toUpperCase() : "";

  function updateField(key, value) {
    onChange({
      ...settings,
      [key]: value,
    });
  }

  return (
    <aside className={open ? "settings-panel open" : "settings-panel"} aria-label="Retrieval settings" inert={!open}>
      <div className="settings-header">
        <h3>
          <SlidersHorizontal size={17} />
          Retrieval Settings
        </h3>

        <button type="button" className="settings-close-button" aria-label="Close settings" title="Close settings (Esc)" onClick={() => { setDatasetOpen(false); setEvalOpen(false); onClose(); }}>
          <X size={17} />
          <span>Close</span>
        </button>
      </div>

      <div className="settings-section dataset-settings-section">
        <h4>Dataset</h4>
        <div className={`dataset-dropdown${datasetMenuOpen ? " open" : ""}`} ref={datasetRef}>
          <button
            type="button"
            className="dataset-dropdown-trigger"
            aria-label="Search dataset"
            aria-haspopup="listbox"
            aria-expanded={datasetMenuOpen}
            disabled={!availableDatasets.length}
            onClick={() => setDatasetOpen((prev) => !prev)}
          >
            <span>{activeDatasetLabel}</span>
            <ChevronDown size={16} className="dataset-dropdown-chevron" aria-hidden="true" />
          </button>
          {datasetMenuOpen && (
            <ul className="dataset-dropdown-menu" role="listbox" aria-label="Available datasets">
              {availableDatasets.map(({ key: dataset, label }) => {
                const selected = settings.dataset === dataset;
                return (
                  <li key={dataset} role="option" aria-selected={selected}>
                    <button
                      type="button"
                      className={selected ? "active" : ""}
                      onClick={() => {
                        updateField("dataset", dataset);
                        setDatasetOpen(false);
                      }}
                    >
                      <span>{label || dataset.toUpperCase()}</span>
                      {selected && <Check size={15} aria-hidden="true" />}
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>

      <div className="settings-section">
        <h4>Search Pipeline</h4>

        <SwitchRow
          label="Translate VI → EN"
          checked={settings.useTranslate}
          onChange={(value) => updateField("useTranslate", value)}
        />

        <label className="setting-slider">
          <div className="setting-slider-header">
            <span>Top K</span>
            <strong>{settings.topK}</strong>
          </div>

          <input
            type="range"
            min="1"
            max="500"
            value={settings.topK}
            onChange={(e) => updateField("topK", Number(e.target.value))}
          />
        </label>
      </div>

      <div className="settings-section">
        <SwitchRow
          label="God Mode"
          checked={settings.godMode}
          onChange={(value) => updateField("godMode", value)}
        />

        <div className={settings.godMode && godModeConnected ? "dres-status connected" : "dres-status"}>
          <span />
          {settings.godMode ? (settings.mockGodMode ? "Mock feed active" : godModeConnected ? "Relay connected" : "Relay disconnected") : "God Mode disabled"}
        </div>

        {settings.godMode && <SwitchRow
          label="Mock God Mode (one answer every 8s)"
          checked={Boolean(settings.mockGodMode)}
          onChange={(value) => updateField("mockGodMode", value)}
        />}

        <label className="setting-field">
          <span>God Mode endpoint</span>
          <input
            value={settings.godModeEndpoint}
            placeholder="https://independent-relay.example.com"
            onChange={(e) => updateField("godModeEndpoint", e.target.value.replace(/\/+$/, ""))}
          />
        </label>
      </div>

      <div className="settings-section">
        <h4>DRES Submission</h4>

        <label className="setting-field">
          <span>DRES URL</span>
          <input
            value={settings.submitUrl}
            placeholder="https://dres-or-ngrok-url"
            onChange={(e) => updateField("submitUrl", e.target.value)}
          />
        </label>

        <div className="setting-field">
          <div className="setting-label-row">
            <span>Evaluation</span>
            <button
              type="button"
              className="eval-refresh-button"
              aria-label="Refresh evaluations"
              title={dres?.sessionId ? "Refresh evaluations from DRES" : "Login DRES first"}
              disabled={!dres?.sessionId || dres?.evaluationsLoading}
              onClick={onDresRefreshEvaluations}
            >
              <RefreshCw size={13} className={dres?.evaluationsLoading ? "spin" : ""} aria-hidden="true" />
            </button>
          </div>
          <div className={`dataset-dropdown eval-dropdown${evalMenuOpen ? " open" : ""}`} ref={evalRef}>
            <button
              type="button"
              className="dataset-dropdown-trigger eval-dropdown-trigger"
              aria-label="Active DRES evaluation"
              aria-haspopup="listbox"
              aria-expanded={evalMenuOpen}
              title={settings.evaluationId || "Set default in VITE_DRES_EVALUATION_ID"}
              onClick={() => setEvalOpen((prev) => !prev)}
            >
              <span className="eval-trigger-main">
                <span className={hasEvalId ? "eval-row-id" : "eval-row-id is-empty"}>
                  {hasEvalId ? selectedEval?.name || settings.evaluationId : "Select evaluation"}
                </span>
                {selectedEvalStatus && (
                  <span className={`eval-dot is-${selectedEvalStatus.toLowerCase()}`} aria-hidden="true" />
                )}
              </span>
              <ChevronDown size={16} className="dataset-dropdown-chevron" aria-hidden="true" />
            </button>
            {evalMenuOpen && (
              <ul className="dataset-dropdown-menu eval-dropdown-menu" role="listbox" aria-label="DRES evaluations">
                <li role="option" aria-selected={!hasEvalId}>
                  <button
                    type="button"
                    className={!hasEvalId ? "active" : ""}
                    onClick={() => {
                      updateField("evaluationId", "");
                      setEvalOpen(false);
                    }}
                  >
                    <span className="eval-trigger-main">
                      <span className="eval-row-id is-empty">None</span>
                    </span>
                    {!hasEvalId && <Check size={14} aria-hidden="true" />}
                  </button>
                </li>
                {sortedEvaluations.map((ev) => {
                  const status = String(ev.status || "UNKNOWN").toUpperCase();
                  const selected = settings.evaluationId === ev.id;
                  return (
                    <li key={ev.id} role="option" aria-selected={selected}>
                      <button
                        type="button"
                        className={selected ? "active" : ""}
                        title={`${ev.name || ev.id} (${status}) · ${ev.id}`}
                        disabled={status !== "ACTIVE"}
                        onClick={() => {
                          updateField("evaluationId", ev.id);
                          setEvalOpen(false);
                        }}
                      >
                        <span className="eval-trigger-main">
                          <span className="eval-row-id">{ev.name || ev.id}</span>
                          <span className={`eval-dot is-${status.toLowerCase()}`} aria-hidden="true" />
                        </span>
                        {selected && <Check size={14} aria-hidden="true" />}
                      </button>
                    </li>
                  );
                })}
                {!sortedEvaluations.length && (
                  <li className="eval-dropdown-empty">
                    {dres?.sessionId ? "No evaluations returned." : "Login DRES to load evaluations."}
                  </li>
                )}
              </ul>
            )}
          </div>
        </div>

        {settings.evaluationId && <div className="setting-field">
          <span>Current DRES task</span>
          {activeTask ? <>
            <strong>{activeTask.mode ? activeTask.mode.toUpperCase() : "Unsupported task"}{activeTask.dataset ? ` · ${activeTask.dataset.toUpperCase()}` : ""}</strong>
            <small>{activeTask.name} · {activeTask.taskType}</small>
          </> : <small>{taskError || "Waiting for active task…"}</small>}
        </div>}

        <label className="setting-field">
          <span>Team ID</span>
          <input
            value={settings.username}
            placeholder="team"
            onChange={(e) => updateField("username", e.target.value)}
          />
        </label>

        <label className="setting-field">
          <span>Password</span>
          <input
            type="password"
            value={settings.password}
            placeholder="password"
            onChange={(e) => updateField("password", e.target.value)}
          />
        </label>

        <div className={dres?.sessionId ? "dres-status connected" : "dres-status"}>
          <span />
          {dres?.sessionId
            ? "DRES logged in"
            : "DRES not logged in"}
        </div>

        <div className="settings-actions">
          <button type="button" onClick={onDresLogin} disabled={dres?.loading}>
            <LogIn size={15} />
            {dres?.loading ? "Logging in..." : "Login DRES"}
          </button>

          <button type="button" onClick={onDresLogout}>
            <LogOut size={15} />
            Clear
          </button>
        </div>
      </div>
    </aside>
  );
}

function SwitchRow({ label, checked, onChange }) {
  return (
    <label className="setting-switch-row">
      <span>{label}</span>

      <button
        type="button"
        className={checked ? "switch-control checked" : "switch-control"}
        onClick={() => onChange(!checked)}
      >
        <span />
      </button>
    </label>
  );
}
