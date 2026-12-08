import { useEffect, useState, type FormEvent } from "react";
import { api } from "../api/client";
import type {
  ConnectionState,
  InternetAvailability,
  NetworkLinkState,
  PipelineId,
  PlatformModels,
  PlatformStatus,
  ResourceSettings,
  RuntimeSnapshot,
  DiagnosticsSettings,
  WorkspaceId,
} from "../types/api";
import {
  IconAlert,
  IconArrowRight,
  IconDownload,
  IconLock,
  IconRefresh,
  IconTrash,
} from "../components/Icons";
import {
  StatusPill,
  connectionLabel,
  internetIndicatorState,
  internetLabel,
  networkLinkIndicatorState,
  networkLinkLabel,
} from "../components/StatusBadge";
import { ThemeSwitcher } from "../components/ThemeSwitcher";

function permissionState(value?: boolean): ConnectionState {
  if (value === undefined) return "checking";
  return value ? "connected" : "unavailable";
}

function permissionText(value?: boolean): string {
  if (value === undefined) return "Checking";
  return value ? "Enabled" : "Disabled (Deny-Only)";
}

const CAPABILITY_BY_PIPELINE: Record<PipelineId, string> = {
  document: "document_processing",
  vision: "vision",
  coding: "coding",
  reasoning: "reasoning",
};

export function SettingsWorkspace({
  inventory,
  status,
  networkConnection,
  internetState,
  runtimeSnapshot,
  onRefresh,
  onRefreshRuntime,
  onNavigate,
}: {
  inventory: PlatformModels | null;
  status: PlatformStatus | null;
  networkConnection: NetworkLinkState;
  internetState: InternetAvailability;
  runtimeSnapshot: RuntimeSnapshot | null;
  onRefresh: () => Promise<void>;
  onRefreshRuntime: () => void;
  onNavigate: (workspace: WorkspaceId) => void;
}) {
  const [pipeline, setPipeline] = useState<PipelineId>("document");
  const [modelId, setModelId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [savedMsg, setSavedMsg] = useState("");
  const [diagnosticSettings, setDiagnosticSettings] = useState<DiagnosticsSettings | null>(null);
  const [diagnosticsEnabled, setDiagnosticsEnabled] = useState(false);
  const [diagnosticsRetention, setDiagnosticsRetention] = useState<24 | 168>(24);
  const [diagnosticsBusy, setDiagnosticsBusy] = useState(false);
  const [diagnosticsError, setDiagnosticsError] = useState("");
  const [diagnosticsMessage, setDiagnosticsMessage] = useState("");
  const [resourceSettings, setResourceSettings] = useState<ResourceSettings | null>(null);
  const [resourceBusy, setResourceBusy] = useState(false);
  const [resourceError, setResourceError] = useState("");
  const [resourceMessage, setResourceMessage] = useState("");

  useEffect(() => {
    let active = true;
    void api.diagnosticsSettings().then((settings) => {
      if (!active) return;
      setDiagnosticSettings(settings);
      setDiagnosticsEnabled(settings.enabled);
      setDiagnosticsRetention(settings.retention_hours);
    }).catch((cause) => {
      if (active) setDiagnosticsError(cause instanceof Error ? cause.message : "Diagnostics settings are unavailable.");
    });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    let active = true;
    void api.resourceSettings().then((settings) => {
      if (active) setResourceSettings(settings);
    }).catch((cause) => {
      if (active) setResourceError(cause instanceof Error ? cause.message : "Resource settings are unavailable.");
    });
    return () => { active = false; };
  }, []);

  const activeModelSelection = modelId || inventory?.defaults[pipeline] || "";
  const eligibleModels =
    inventory?.models.filter(
      (m) =>
        m.approved &&
        m.installed &&
        m.capabilities.includes(CAPABILITY_BY_PIPELINE[pipeline]),
    ) ?? [];

  async function handleSaveDefault(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!activeModelSelection) return;
    setBusy(true);
    setError("");
    setSavedMsg("");
    try {
      await api.setModelDefault(pipeline, activeModelSelection);
      await onRefresh();
      setSavedMsg(`Updated ${pipeline} default to ${activeModelSelection}.`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not save pipeline default.");
    } finally {
      setBusy(false);
    }
  }

  async function saveDiagnostics() {
    setDiagnosticsBusy(true);
    setDiagnosticsError("");
    setDiagnosticsMessage("");
    try {
      const updated = await api.updateDiagnosticsSettings(diagnosticsEnabled, diagnosticsRetention);
      setDiagnosticSettings(updated);
      setDiagnosticsMessage(updated.enabled ? "Diagnostic logging enabled." : "Diagnostic logging disabled.");
    } catch (cause) {
      setDiagnosticsError(cause instanceof Error ? cause.message : "Diagnostic settings could not be saved.");
    } finally {
      setDiagnosticsBusy(false);
    }
  }

  async function saveResourceSettings() {
    if (!resourceSettings) return;
    setResourceBusy(true);
    setResourceError("");
    setResourceMessage("");
    try {
      const updated = await api.updateResourceSettings(resourceSettings);
      setResourceSettings(updated);
      onRefreshRuntime();
      setResourceMessage("Inference resource settings saved.");
    } catch (cause) {
      setResourceError(cause instanceof Error ? cause.message : "Resource settings could not be saved.");
    } finally {
      setResourceBusy(false);
    }
  }

  async function downloadDiagnostics() {
    setDiagnosticsBusy(true);
    setDiagnosticsError("");
    try {
      const blob = await api.downloadDiagnostics();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "sovereign-diagnostics.jsonl";
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (cause) {
      setDiagnosticsError(cause instanceof Error ? cause.message : "Diagnostic logs could not be downloaded.");
    } finally {
      setDiagnosticsBusy(false);
    }
  }

  async function clearDiagnostics() {
    if (!window.confirm("Clear all stored diagnostic logs for this local account?")) return;
    setDiagnosticsBusy(true);
    setDiagnosticsError("");
    setDiagnosticsMessage("");
    try {
      await api.clearDiagnostics();
      setDiagnosticSettings((current) => current ? { ...current, event_count: 0 } : current);
      setDiagnosticsMessage("Diagnostic logs cleared.");
    } catch (cause) {
      setDiagnosticsError(cause instanceof Error ? cause.message : "Diagnostic logs could not be cleared.");
    } finally {
      setDiagnosticsBusy(false);
    }
  }

  const sections = [
    { id: "set-general", label: "General" },
    { id: "set-appearance", label: "Appearance" },
    { id: "set-models", label: "Models & Defaults" },
    { id: "set-resources", label: "Inference Resources" },
    { id: "set-network", label: "Network & Privacy" },
    { id: "set-diagnostics", label: "Diagnostics" },
    { id: "set-execution", label: "Execution Environment" },
    { id: "set-status", label: "System Status" },
  ];

  return (
    <div className="settings-workspace">
      <nav className="settings-tabs" aria-label="Settings sections">
        {sections.map((section) => (
          <button
            key={section.id}
            type="button"
            className="settings-tab-btn"
            onClick={() =>
              document
                .getElementById(section.id)
                ?.scrollIntoView({ behavior: "smooth", block: "start" })
            }
          >
            {section.label}
          </button>
        ))}
        <button
          type="button"
          className="btn btn-ghost btn-sm settings-refresh-btn"
          onClick={() => void onRefresh()}
        >
          <IconRefresh size={13} />
          <span>Refresh</span>
        </button>
      </nav>

      {error && (
        <div className="notice-banner notice-danger" role="alert">
          <IconAlert size={15} />
          <span>{error}</span>
        </div>
      )}
      {savedMsg && (
        <div className="notice-banner notice-success" role="status">
          <span>{savedMsg}</span>
        </div>
      )}

      {/* General */}
      <section id="set-general" className="panel-section settings-block">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">General</span>
            <h3>Local workbench &amp; session</h3>
          </div>
          <span className="badge badge-info">Local-only</span>
        </div>
        <div className="status-rows">
          <div className="status-row-item">
            <div>
              <strong>Local API Session</strong>
              <p>
                SovereignAI&apos;s backend runs locally on this device and restricts API access to local
                connections. Authentication is handled server-side without exposing credentials to
                browser scripts.
              </p>
            </div>
            <StatusPill
              state={
                status?.backend.state === "connected"
                  ? "connected"
                  : status
                    ? "disconnected"
                    : "checking"
              }
              label={
                status?.backend.state === "connected"
                  ? "Connected"
                  : status
                    ? "Disconnected"
                    : "Checking"
              }
            />
          </div>
          <div className="status-row-item">
            <div>
              <strong>Execution Policy</strong>
              <p>
                Local-first operation with no cloud inference fallback, no telemetry, and no
                automatic model or package downloads.
              </p>
            </div>
            <span className="badge badge-neutral">Local-First</span>
          </div>
        </div>
      </section>

      {/* Appearance */}
      <section id="set-appearance" className="panel-section settings-block">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Appearance</span>
            <h3>Interface theme</h3>
          </div>
          <span className="section-caption">Your preference is saved on this device.</span>
        </div>
        <ThemeSwitcher variant="cards" />
        <p className="field-hint">
          Dark (Midnight Operations) is the default for first-time users. Selecting System follows
          your operating system appearance automatically without interrupting active work.
        </p>
      </section>

      {/* Models & Pipeline Defaults */}
      <section id="set-models" className="panel-section settings-block">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Models &amp; Pipeline Defaults</span>
            <h3>Per-pipeline model routing</h3>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onNavigate("models")}
          >
            <span>Open Model Inventory</span>
            <IconArrowRight size={13} />
          </button>
        </div>

        <form className="settings-default-form" onSubmit={(event) => void handleSaveDefault(event)}>
          <label className="field">
            <span className="field-label">Pipeline</span>
            <select
              className="select"
              value={pipeline}
              onChange={(event) => {
                const next = event.target.value as PipelineId;
                setPipeline(next);
                setModelId(inventory?.defaults[next] ?? "");
              }}
            >
              <option value="document">Document</option>
              <option value="vision">Vision</option>
              <option value="coding">Coding</option>
              <option value="reasoning">Reasoning</option>
            </select>
          </label>

          <label className="field">
            <span className="field-label">Registered &amp; installed model</span>
            <select
              className="select"
              value={activeModelSelection}
              onChange={(event) => setModelId(event.target.value)}
            >
              <option value="">Select model…</option>
              {eligibleModels.map((model) => (
                <option key={model.model_id} value={model.model_id}>
                  {model.model_id}
                  {model.estimated_vram_mib !== null
                    ? ` · est. ${model.estimated_vram_mib.toLocaleString()} MiB`
                    : ""}
                </option>
              ))}
            </select>
          </label>

          <button
            type="submit"
            className="btn btn-primary"
            disabled={busy || !activeModelSelection}
          >
            {busy ? "Saving…" : "Save Default"}
          </button>
        </form>
        <p className="field-hint">
          Only registered &amp; approved models installed in Ollama that match the pipeline
          capability are eligible. Estimated VRAM values are admission estimates, not live
          free-memory telemetry.
        </p>
      </section>

      {/* Model Resource Budget */}
      <section id="set-resources" className="panel-section settings-block">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Inference Resources</span>
            <h3>GPU budget and host reserve</h3>
          </div>
          <span className={`badge ${runtimeSnapshot?.resources.gpu_status === "available" ? "badge-success" : "badge-neutral"}`}>
            {runtimeSnapshot?.resources.gpu_status === "available" ? "Live GPU telemetry" : "GPU telemetry unavailable"}
          </span>
        </div>
        <p className="field-hint">
          Automatic mode refreshes detected GPU capacity before model admission. The reserve is withheld from SovereignAI&apos;s admission budget. Ollama chooses GPU and CPU layer placement; it may still reject a model if its runtime allocation fails.
        </p>
        {resourceSettings ? (
          <div className="settings-default-form">
            <label className="field">
              <span className="field-label">Budget mode</span>
              <select
                className="select"
                value={resourceSettings.mode}
                disabled={resourceBusy}
                onChange={(event) => setResourceSettings({
                  ...resourceSettings,
                  mode: event.target.value as ResourceSettings["mode"],
                })}
              >
                <option value="automatic">Automatic</option>
                <option value="manual">Manual</option>
              </select>
            </label>
            <label className="field">
              <span className="field-label">Manual usable budget (MiB)</span>
              <input
                className="input"
                type="number"
                min={512}
                max={131072}
                step={256}
                value={resourceSettings.manual_vram_budget_mib}
                disabled={resourceBusy || resourceSettings.mode !== "manual"}
                onChange={(event) => setResourceSettings({
                  ...resourceSettings,
                  manual_vram_budget_mib: Number(event.target.value),
                })}
              />
            </label>
            <label className="field">
              <span className="field-label">VRAM reserve (MiB)</span>
              <input
                className="input"
                type="number"
                min={0}
                max={65536}
                step={256}
                value={resourceSettings.vram_reserve_mib}
                disabled={resourceBusy}
                onChange={(event) => setResourceSettings({
                  ...resourceSettings,
                  vram_reserve_mib: Number(event.target.value),
                })}
              />
            </label>
            <button
              type="button"
              className="btn btn-primary"
              disabled={resourceBusy}
              onClick={() => void saveResourceSettings()}
            >
              {resourceBusy ? "Saving…" : "Save Resource Settings"}
            </button>
          </div>
        ) : <p className="field-hint">Loading saved resource settings…</p>}
        {resourceError && <div className="notice-banner notice-danger" role="alert"><IconAlert size={14} /><span>{resourceError}</span></div>}
        {resourceMessage && <div className="notice-banner notice-success" role="status">{resourceMessage}</div>}
        <div className="status-rows">
          <div className="status-row-item">
            <div>
              <strong>Detected GPU</strong>
              <p>{runtimeSnapshot?.resources.gpu_name ?? "Unavailable"} · total {runtimeSnapshot?.resources.gpu_total_mib?.toLocaleString() ?? "unknown"} MiB · currently free {runtimeSnapshot?.resources.gpu_free_mib?.toLocaleString() ?? "unknown"} MiB</p>
            </div>
            <span className="badge badge-neutral">Point-in-time</span>
          </div>
          <div className="status-row-item">
            <div>
              <strong>Effective SovereignAI budget</strong>
              <p>{runtimeSnapshot?.resources.effective_budget_mib?.toLocaleString() ?? "Unavailable"} MiB · {runtimeSnapshot?.resources.mode ?? resourceSettings?.mode ?? "unknown"} · reserve {runtimeSnapshot?.resources.reserve_mib?.toLocaleString() ?? resourceSettings?.vram_reserve_mib.toLocaleString() ?? "unknown"} MiB</p>
            </div>
            <span className="badge badge-neutral">Admission budget</span>
          </div>
          <div className="status-row-item">
            <div>
              <strong>Host memory</strong>
              <p>{runtimeSnapshot?.resources.ram_available_mib?.toLocaleString() ?? "unknown"} MiB available of {runtimeSnapshot?.resources.ram_total_mib?.toLocaleString() ?? "unknown"} MiB total · {runtimeSnapshot?.resources.ram_status ?? "not checked"}</p>
            </div>
            <span className="badge badge-neutral">Live when available</span>
          </div>
        </div>
        <p className="field-hint">
          Ollama&apos;s `/api/ps` reports VRAM use per model but not the CPU/GPU layer split. This page does not infer CPU allocation from model file size. Admission telemetry is refreshed for each model selection and periodically for display.
        </p>
      </section>

      {/* Network & Privacy */}
      <section id="set-network" className="panel-section settings-block">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Network &amp; Privacy</span>
            <h3>Outbound permissions</h3>
          </div>
          <span className="badge badge-neutral">
            <IconLock size={11} />
            <span>Deny-only controls</span>
          </span>
        </div>

        <div className="status-rows">
          <div className="status-row-item">
            <div>
              <strong>General Internet Access</strong>
              <p>
                Disabled by policy. Configurable outbound access is not available in this release.
              </p>
            </div>
            <StatusPill
              state={permissionState(status?.network_permissions.allow_internet)}
              label={permissionText(status?.network_permissions.allow_internet)}
            />
          </div>
          <div className="status-row-item">
            <div>
              <strong>Model Downloads</strong>
              <p>
                Disabled. Models must be pre-installed locally in Ollama before SovereignAI can route
                to them.
              </p>
            </div>
            <StatusPill
              state={permissionState(status?.network_permissions.allow_model_downloads)}
              label={permissionText(status?.network_permissions.allow_model_downloads)}
            />
          </div>
          <div className="status-row-item">
            <div>
              <strong>Python Package Installation</strong>
              <p>
                Disabled. Required Python dependencies must be present locally inside the worker
                environment.
              </p>
            </div>
            <StatusPill
              state={permissionState(status?.network_permissions.allow_python_package_install)}
              label={permissionText(status?.network_permissions.allow_python_package_install)}
            />
          </div>
        </div>
      </section>

      {/* Pipeline Diagnostics */}
      <section id="set-diagnostics" className="panel-section settings-block">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Diagnostics</span>
            <h3>Temporary pipeline diagnostics</h3>
          </div>
          <span className={`badge ${diagnosticSettings?.enabled ? "badge-warning" : "badge-neutral"}`}>
            {diagnosticSettings?.enabled ? "Enabled" : "Off"}
          </span>
        </div>
        <p className="field-hint">
          Off by default. When enabled, records execution-linked citation IDs, source-reference
          validation outcomes and rejection reasons. Document contents, prompts, full model responses
          and credentials are excluded.
        </p>
        <div className="settings-diagnostic-controls">
          <label className="diagnostics-enable-option">
            <input
              type="checkbox"
              checked={diagnosticsEnabled}
              disabled={diagnosticsBusy}
              onChange={(event) => setDiagnosticsEnabled(event.target.checked)}
            />
            <span>Enable diagnostic logging</span>
          </label>
          <label className="field">
            <span className="field-label">Log retention</span>
            <select
              className="select"
              value={diagnosticsRetention}
              disabled={diagnosticsBusy}
              onChange={(event) => setDiagnosticsRetention(Number(event.target.value) as 24 | 168)}
            >
              <option value={24}>24 hours</option>
              <option value={168}>7 days</option>
            </select>
          </label>
          <div className="workflow-code-btn-group">
            <button type="button" className="btn btn-primary btn-sm" disabled={diagnosticsBusy} onClick={() => void saveDiagnostics()}>
              {diagnosticsBusy ? "Saving…" : "Save Settings"}
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={diagnosticsBusy || !diagnosticSettings?.event_count}
              onClick={() => void downloadDiagnostics()}
            >
              <IconDownload size={13} /><span>Download Logs ({diagnosticSettings?.event_count ?? 0})</span>
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              disabled={diagnosticsBusy || !diagnosticSettings?.event_count}
              onClick={() => void clearDiagnostics()}
            >
              <IconTrash size={13} /><span>Clear Logs</span>
            </button>
          </div>
        </div>
        {diagnosticsError && <div className="notice-banner notice-danger" role="alert"><IconAlert size={14} /><span>{diagnosticsError}</span></div>}
        {diagnosticsMessage && <div className="notice-banner notice-success" role="status">{diagnosticsMessage}</div>}
        <p className="field-hint">Stored locally for this account. Logs are automatically removed after the selected retention period.</p>
      </section>

      {/* Execution Environment */}
      <section id="set-execution" className="panel-section settings-block">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Execution Environment</span>
            <h3>Secure Execution Sandbox &amp; egress posture</h3>
          </div>
        </div>
        <div className="status-rows">
          <div className="status-row-item">
            <div>
              <strong>Execution Engine</strong>
              <p>
                {status?.execution_engine.source ??
                  "Waiting for authenticated platform status response."}
              </p>
            </div>
            <StatusPill
              state={
                status?.execution_engine.state === "available"
                  ? "connected"
                  : status
                    ? "disconnected"
                    : "checking"
              }
              label={
                status?.execution_engine.state === "available"
                  ? "Available"
                  : status
                    ? "Unavailable"
                    : "Checking"
              }
            />
          </div>
          <div className="status-row-item">
            <div>
              <strong>Host Egress Enforcement</strong>
              <p>
                Host-wide API firewall / egress enforcement is not configured by this application.
                Isolated sandbox workers retain their configured no-network profiles.
              </p>
            </div>
            <StatusPill
              state={
                status?.egress_enforcement === "enforced"
                  ? "connected"
                  : status
                    ? "unavailable"
                    : "checking"
              }
              label={
                status
                  ? status.egress_enforcement === "unavailable"
                    ? "Not configured"
                    : status.egress_enforcement
                  : "Checking"
              }
            />
          </div>
        </div>
      </section>

      {/* System Status */}
      <section id="set-status" className="panel-section settings-block">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">System Status</span>
            <h3>Live host &amp; service diagnostics</h3>
          </div>
        </div>
        <div className="status-rows">
          <div className="status-row-item">
            <div>
              <strong>Backend Connection</strong>
              <p>{status?.backend.source ?? "Waiting for authenticated status response."}</p>
            </div>
            <StatusPill
              state={
                status?.backend.state === "connected"
                  ? "connected"
                  : status
                    ? "disconnected"
                    : "checking"
              }
              label={connectionLabel(
                status?.backend.state === "connected"
                  ? "connected"
                  : status
                    ? "disconnected"
                    : "checking",
              )}
            />
          </div>
          <div className="status-row-item">
            <div>
              <strong>Network Connection (Link)</strong>
              <p>
                {status?.network_connection.source ??
                  "NetworkManager local interface link state. Link connection does not imply Internet availability."}
              </p>
            </div>
            <StatusPill
              state={networkLinkIndicatorState(
                status?.network_connection.state ?? networkConnection,
              )}
              label={networkLinkLabel(status?.network_connection.state ?? networkConnection)}
            />
          </div>
          <div className="status-row-item">
            <div>
              <strong>Internet Connectivity</strong>
              <p>
                {status?.internet_connectivity.source ??
                  "NetworkManager host connectivity classification. SovereignAI does not initiate external connectivity probes."}
              </p>
            </div>
            <StatusPill
              state={internetIndicatorState(internetState)}
              label={internetLabel(internetState)}
            />
          </div>
          <div className="status-row-item">
            <div>
              <strong>Model Runtime (Ollama)</strong>
              <p>{status?.model_runtime.source ?? "Waiting for authenticated status response."}</p>
            </div>
            <StatusPill
              state={
                status?.model_runtime.state === "available"
                  ? "connected"
                  : status
                    ? "disconnected"
                    : "checking"
              }
              label={
                status?.model_runtime.state === "available"
                  ? "Available"
                  : status
                    ? "Unavailable"
                    : "Checking"
              }
            />
          </div>
        </div>
      </section>
    </div>
  );
}
