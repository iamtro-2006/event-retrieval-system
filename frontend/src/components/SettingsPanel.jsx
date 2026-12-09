import { useEffect } from "react";
import { X, SlidersHorizontal, ShieldCheck, LogIn, LogOut, Crown } from "lucide-react";

export default function SettingsPanel({
  open,
  settings,
  availableDatasets = [],
  dres,
  onChange,
  onClose,
  onDresLogin,
  onDresLogout,
  godModeConnected,
}) {
  useEffect(() => {
    if (!open) return;
    function handleKeyDown(event) {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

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

        <button type="button" className="settings-close-button" aria-label="Close settings" title="Close settings (Esc)" onClick={onClose}>
          <X size={17} />
          <span>Close</span>
        </button>
      </div>

      <div className="settings-section dataset-settings-section">
        <h4>Dataset</h4>
        <div className="dataset-selector" role="group" aria-label="Search dataset">
          {availableDatasets.map(({ key: dataset, label }) => (
            <button
              key={dataset}
              type="button"
              className={settings.dataset === dataset ? "active" : ""}
              aria-pressed={settings.dataset === dataset}
              onClick={() => updateField("dataset", dataset)}
            >
              {label || dataset.toUpperCase()}
            </button>
          ))}
        </div>
        <p className="settings-warning">All search methods are restricted to the selected physical dataset.</p>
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
        <h4><Crown size={15} /> Collaborative rerank</h4>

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

        <p className="settings-warning">
          {settings.mockGodMode
            ? "Uses the current search results locally to simulate verified answers every 8 seconds. No relay or DRES request is made for the mock feed."
            : "Only correct DRES verdicts are relayed and pinned to reranked results for clients in the same evaluation."}
        </p>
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

        <label className="setting-field">
          <span>Evaluation ID</span>
          <input
            value={settings.evaluationId}
            placeholder="Optional. Empty = legacy v1 submit"
            onChange={(e) => updateField("evaluationId", e.target.value)}
          />
        </label>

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
            ? `DRES logged in · ${dres.sessionId.slice(0, 10)}...`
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

        <p className="settings-warning">
          <ShieldCheck size={14} />
          The frontend calls the backend proxy. The backend communicates with DRES through /api/dres/login and /api/dres/submit.
        </p>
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
