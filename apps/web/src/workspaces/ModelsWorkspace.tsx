import { useState, type FormEvent } from "react";
import { api } from "../api/client";
import type {
  PipelineId,
  PlatformModel,
  PlatformModels,
  RuntimeSnapshot,
} from "../types/api";
import type { ConfirmRequest } from "../components/ConfirmDialog";
import { IconAlert, IconModels, IconRefresh, IconTrash } from "../components/Icons";
import { PipelineBadge } from "../components/StatusBadge";

const PIPELINES: { id: PipelineId; label: string; capability: string }[] = [
  { id: "document", label: "Document Intelligence", capability: "document_processing" },
  { id: "vision", label: "Vision Intelligence", capability: "vision" },
  { id: "coding", label: "Coding Workspace", capability: "coding" },
  { id: "reasoning", label: "Reasoning Pipeline", capability: "reasoning" },
];

export function ModelsWorkspace({
  inventory,
  runtimeSnapshot,
  onRefresh,
  onRequestConfirm,
}: {
  inventory: PlatformModels | null;
  runtimeSnapshot: RuntimeSnapshot | null;
  onRefresh: () => Promise<void>;
  onRequestConfirm: (req: ConfirmRequest) => void;
}) {
  const [selectedPipeline, setSelectedPipeline] = useState<PipelineId>("document");
  const [selectedModelId, setSelectedModelId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [embeddingChecks, setEmbeddingChecks] = useState<
    Record<string, { status: "verified"; dimensions: number } | { status: "failed" }>
  >({});

  const residentMap = new Map<string, number | null>();
  if (runtimeSnapshot?.status === "available") {
    runtimeSnapshot.models.forEach((m) => residentMap.set(m.model_id, m.vram_mib));
  }

  const allModels = inventory?.models ?? [];
  const residentModels = allModels.filter(
    (m) => residentMap.has(m.model_id) || m.resident_vram_mib !== null,
  );
  const installedModels = allModels.filter((m) => m.installed);

  const defaultValues = inventory ? Object.values(inventory.defaults) : [];

  function pipelinesUsingModel(modelId: string): PipelineId[] {
    if (!inventory) return [];
    return (Object.keys(inventory.defaults) as PipelineId[]).filter(
      (key) => inventory.defaults[key] === modelId,
    );
  }

  const requiredCapability =
    PIPELINES.find((p) => p.id === selectedPipeline)?.capability ?? "document_processing";

  const eligibleForPipeline = allModels.filter(
    (model) =>
      model.approved && model.installed && model.capabilities.includes(requiredCapability),
  );

  async function saveDefault(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const targetId = selectedModelId || inventory?.defaults[selectedPipeline] || "";
    if (!targetId) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await api.setModelDefault(selectedPipeline, targetId);
      await onRefresh();
      setNotice(`Saved ${targetId} as the default model for ${selectedPipeline}.`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The model default could not be saved.");
    } finally {
      setBusy(false);
    }
  }

  async function verifyEmbedding(modelId: string) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const result = await api.verifyEmbeddingModel(modelId);
      setEmbeddingChecks((current) => ({
        ...current,
        [modelId]: { status: "verified", dimensions: result.dimensions },
      }));
      setNotice(`${modelId} completed a local embedding check (${result.dimensions} dimensions).`);
    } catch (cause) {
      setEmbeddingChecks((current) => ({ ...current, [modelId]: { status: "failed" } }));
      setError(cause instanceof Error ? cause.message : "The embedding check failed.");
    } finally {
      setBusy(false);
    }
  }

  function promptRemoveModel(model: PlatformModel) {
    onRequestConfirm({
      title: `Remove ${model.model_id}?`,
      description:
        "This executes a one-use human approval and permanently removes the local Ollama weights for this model. SovereignAI does not re-download models automatically.",
      detail: `Model ID: ${model.model_id} · Source: ${model.catalogue_source}`,
      confirmLabel: "Approve & Remove Model",
      tone: "danger",
      onConfirm: async () => {
        setBusy(true);
        setError("");
        setNotice("");
        try {
          const approval = await api.requestModelRemovalApproval(model.model_id);
          await api.approve(approval.approval_id);
          await api.removeModel(model.model_id, approval.approval_id);
          await onRefresh();
          setNotice(`Removed local model ${model.model_id}.`);
        } catch (cause) {
          setError(cause instanceof Error ? cause.message : "The model could not be removed.");
        } finally {
          setBusy(false);
        }
      },
    });
  }

  return (
    <div className="models-workspace">
      {error && (
        <div className="notice-banner notice-danger" role="alert">
          <IconAlert size={15} />
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div className="notice-banner notice-success" role="status">
          <span>{notice}</span>
        </div>
      )}

      {/* Top Inventory Summary Strip */}
      <section className="overview-strip">
        <div className="strip-cell">
          <span className="meta-label">Local Runtime</span>
          <div className="strip-value">
            <strong>{inventory?.runtime ?? "Checking…"}</strong>
            <span>Ollama inventory</span>
          </div>
        </div>
        <div className="strip-cell">
          <span className="meta-label">Installed on Disk</span>
          <div className="strip-value">
            <strong className="mono">{installedModels.length}</strong>
            <span>{installedModels.length === 1 ? "Model Installed" : "Models Installed"}</span>
          </div>
        </div>
        <div
          className="strip-cell"
          title="Resident models are currently loaded in GPU or system memory as reported by Ollama."
        >
          <span className="meta-label">Resident in Memory</span>
          <div className="strip-value">
            <strong className="mono">{residentModels.length}</strong>
            <span>loaded in memory</span>
          </div>
        </div>
        <div className="strip-cell">
          <span className="meta-label">Online Downloads</span>
          <div className="strip-value">
            <strong>{inventory?.downloads_available ? "Enabled" : "Disabled"}</strong>
            <span>local-only policy</span>
          </div>
        </div>
      </section>

      {/* Resident vs Installed Distinction Table */}
      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Local Model Inventory</span>
            <h3>Installed &amp; resident models</h3>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={busy}
            onClick={() => void onRefresh()}
          >
            <IconRefresh size={13} />
            <span>Refresh Inventory</span>
          </button>
        </div>

        {allModels.length === 0 ? (
          <div className="empty-panel">
            <IconModels size={22} />
            <strong>
              {inventory
                ? inventory.runtime === "available"
                  ? "No installed Ollama models were found."
                  : inventory.reason || "Local model runtime unavailable."
                : "Loading model inventory from Ollama…"}
            </strong>
            <p>
              Models must be pre-installed locally in Ollama. SovereignAI never downloads weights
              automatically.
            </p>
          </div>
        ) : (
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model ID</th>
                  <th>Disk &amp; Memory State</th>
                  <th>Capabilities</th>
                  <th>VRAM (Estimated / Reported)</th>
                  <th>Pipeline Defaults</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {allModels.map((model) => {
                  const liveVram = residentMap.has(model.model_id)
                    ? (residentMap.get(model.model_id) ?? null)
                    : model.resident_vram_mib;
                  const isResident =
                    residentMap.has(model.model_id) || model.resident_vram_mib !== null;
                  const assignedPipelines = pipelinesUsingModel(model.model_id);
                  const isDefault = defaultValues.includes(model.model_id);
                  const canRemove =
                    model.installed && Boolean(inventory?.removal_available) && !isDefault;
                  const embeddingCheck = embeddingChecks[model.model_id];

                  return (
                    <tr key={model.model_id}>
                      <td>
                        <div className="model-cell-id">
                          <code className="mono">{model.model_id}</code>
                          <span
                            className={`badge ${
                              model.approved ? "badge-success" : "badge-warning"
                            }`}
                          >
                            {model.approved ? "Registered & approved" : "Unverified"}
                          </span>
                          {model.capabilities.includes("embedding") && (
                            <span
                              className={`badge ${
                                embeddingCheck?.status === "verified"
                                  ? "badge-success"
                                  : embeddingCheck?.status === "failed"
                                    ? "badge-warning"
                                    : "badge-neutral"
                              }`}
                            >
                              {embeddingCheck?.status === "verified"
                                ? `Operational · ${embeddingCheck.dimensions} dimensions`
                                : embeddingCheck?.status === "failed"
                                  ? "Runtime check failed"
                                  : "Runtime not checked"}
                            </span>
                          )}
                        </div>
                      </td>
                      <td>
                        <div className="model-status-stack">
                          <span
                            className={`badge ${
                              model.installed ? "badge-info" : "badge-neutral"
                            }`}
                          >
                            {model.installed ? "Installed" : "Not installed"}
                          </span>
                          <span
                            className={`badge ${
                              isResident ? "badge-success" : "badge-neutral"
                            }`}
                          >
                            {isResident ? "Resident" : "Not resident"}
                          </span>
                        </div>
                      </td>
                      <td>
                        <div className="cap-chip-list">
                          {model.capabilities.length > 0 ? (
                            model.capabilities.map((cap) => (
                              <span key={cap} className="cap-chip mono">
                                {cap}
                              </span>
                            ))
                          ) : (
                            <span className="muted-text">None registered</span>
                          )}
                        </div>
                      </td>
                      <td className="mono">
                        <div>
                          Estimated:{" "}
                          {model.estimated_vram_mib !== null
                            ? `${model.estimated_vram_mib.toLocaleString()} MiB`
                            : "—"}
                        </div>
                        <div className="muted-text">
                          Reported:{" "}
                          {liveVram !== null ? `${liveVram.toLocaleString()} MiB` : "Not reported"}
                        </div>
                      </td>
                      <td>
                        <div className="cap-chip-list">
                          {assignedPipelines.length > 0 ? (
                            assignedPipelines.map((p) => <PipelineBadge key={p} pipeline={p} />)
                          ) : (
                            <span className="muted-text">—</span>
                          )}
                        </div>
                      </td>
                      <td>
                        {model.capabilities.includes("embedding") && model.installed && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={busy}
                            onClick={() => void verifyEmbedding(model.model_id)}
                          >
                            {busy ? "Checking…" : "Verify embedding"}
                          </button>
                        )}
                        {canRemove ? (
                          <button
                            type="button"
                            className="btn btn-danger-outline btn-sm"
                            disabled={busy}
                            onClick={() => promptRemoveModel(model)}
                          >
                            <IconTrash size={13} />
                            <span>Remove</span>
                          </button>
                        ) : isDefault ? (
                          <span
                            className="muted-text mono"
                            title="Reassign pipeline default before removing"
                          >
                            Active default
                          </span>
                        ) : (
                          <span className="muted-text">—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <p className="field-hint">
          <strong>Estimated VRAM</strong> is a configured admission estimate from the model
          registration, not live free-memory telemetry. <strong>Reported VRAM</strong> reflects
          memory explicitly reported by Ollama when a model is resident. Installed models reside on
          disk; resident models are currently loaded in memory.
        </p>
      </section>

      {/* Pipeline Defaults Configuration */}
      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Routing Policy</span>
            <h3>Pipeline defaults</h3>
          </div>
          <span className="section-caption">No silent model substitution</span>
        </div>

        <div className="defaults-layout">
          <div className="defaults-matrix">
            {PIPELINES.map((item) => (
              <div className="default-row" key={item.id}>
                <div>
                  <PipelineBadge pipeline={item.id} />
                  <strong className="default-row-label">{item.label}</strong>
                </div>
                <code className="mono">{inventory?.defaults[item.id] ?? "Not configured"}</code>
              </div>
            ))}
          </div>

          <form className="defaults-form" onSubmit={(event) => void saveDefault(event)}>
            <label className="field">
              <span className="field-label">Target pipeline</span>
              <select
                className="select"
                value={selectedPipeline}
                onChange={(event) => {
                  const next = event.target.value as PipelineId;
                  setSelectedPipeline(next);
                  setSelectedModelId(inventory?.defaults[next] ?? "");
                }}
              >
                {PIPELINES.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span className="field-label">Eligible registered &amp; installed model</span>
              <select
                className="select"
                value={selectedModelId || inventory?.defaults[selectedPipeline] || ""}
                onChange={(event) => setSelectedModelId(event.target.value)}
              >
                <option value="">Select eligible model…</option>
                {eligibleForPipeline.map((model) => (
                  <option key={model.model_id} value={model.model_id}>
                    {model.model_id}
                    {model.estimated_vram_mib !== null
                      ? ` (est. ${model.estimated_vram_mib.toLocaleString()} MiB)`
                      : ""}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={busy || !(selectedModelId || inventory?.defaults[selectedPipeline])}
            >
              {busy ? "Saving default…" : "Save Pipeline Default"}
            </button>
          </form>
        </div>
      </section>
    </div>
  );
}
