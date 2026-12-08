import type { RuntimeChange, RuntimeSnapshot } from "../types/api";
import { IconActivity, IconClose, IconRefresh } from "./Icons";
import { PipelineBadge, StageStatusBadge, formatTime } from "./StatusBadge";

export function RuntimeMonitor({
  snapshot,
  requestFailed,
  changes,
  open,
  onClose,
  onRefresh,
}: {
  snapshot: RuntimeSnapshot | null;
  requestFailed: boolean;
  changes: RuntimeChange[];
  open: boolean;
  onClose: () => void;
  onRefresh: () => void;
}) {
  if (!open) return null;

  const isAvailable = !requestFailed && snapshot?.status === "available";
  const activeCount =
    (snapshot?.activity.active_inferences.length ?? 0) +
    (snapshot?.activity.workflow_stages.length ?? 0);

  return (
    <aside className="runtime-rail" aria-label="Runtime Monitor">
      <div className="runtime-rail-header">
        <div className="runtime-rail-title">
          <IconActivity size={15} />
          <div>
            <span className="eyebrow-label">Runtime Monitor</span>
            <div className="runtime-state-line">
              <span
                className={`status-dot ${
                  requestFailed || snapshot?.status === "unavailable"
                    ? "dot-danger"
                    : isAvailable
                      ? activeCount > 0
                        ? "dot-active"
                        : "dot-ok"
                      : "dot-warn"
                }`}
              />
              <strong>
                {requestFailed
                  ? "Monitor unavailable"
                  : snapshot?.status === "available"
                    ? activeCount > 0
                      ? "Model active"
                      : "Local runtime ready"
                    : snapshot?.status === "unavailable"
                      ? "Runtime unavailable"
                      : "Checking runtime…"}
              </strong>
            </div>
          </div>
        </div>
        <div className="runtime-rail-controls">
          <button
            type="button"
            className="icon-btn"
            onClick={onRefresh}
            title="Refresh runtime status"
            aria-label="Refresh runtime status"
          >
            <IconRefresh size={14} />
          </button>
          <button
            type="button"
            className="icon-btn runtime-close-btn"
            onClick={onClose}
            title="Collapse Runtime Monitor"
            aria-label="Collapse Runtime Monitor"
          >
            <IconClose size={14} />
          </button>
        </div>
      </div>

      <div className="runtime-rail-body">
        {requestFailed ? (
          <div className="runtime-alert" role="status">
            <strong>Runtime monitor unavailable</strong>
            <p>Could not read live runtime status from the local backend.</p>
          </div>
        ) : snapshot?.status === "unavailable" ? (
          <div className="runtime-alert" role="status">
            <strong>Local model runtime unavailable</strong>
            <p>Ollama could not be reached. No model memory status is claimed.</p>
          </div>
        ) : !snapshot ? (
          <div className="runtime-skeleton">
            <span className="spinner" />
            <span>Checking local runtime…</span>
          </div>
        ) : (
          <>
            {/* 1. Models in Memory */}
            <section className="runtime-section">
              <div className="runtime-section-head">
                <h4>Models in Memory</h4>
                {snapshot.models.length > 0 && (
                  <span className="count-pill mono">{snapshot.models.length}</span>
                )}
              </div>
              {snapshot.models.length > 0 ? (
                <ul className="runtime-model-list">
                  {snapshot.models.map((model) => (
                    <li key={model.model_id} className="runtime-model-item">
                      <code className="runtime-model-id">{model.model_id}</code>
                      <span className="runtime-vram mono">
                        {model.vram_mib === null
                          ? "VRAM not reported"
                          : `${model.vram_mib.toLocaleString()} MiB VRAM reported · CPU split not exposed by Ollama API`}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="runtime-empty">No models currently loaded in memory.</p>
              )}
            </section>

            {/* 2. Current Model Activity */}
            <section className="runtime-section">
              <div className="runtime-section-head">
                <h4>Current Model Activity</h4>
                {snapshot.activity.active_inferences.length > 0 && (
                  <span className="count-pill mono">
                    {snapshot.activity.active_inferences.length}
                  </span>
                )}
              </div>
              {snapshot.activity.active_inferences.length > 0 ? (
                <div className="runtime-stack">
                  {snapshot.activity.active_inferences.map((item) => (
                    <div
                      className="runtime-activity-row active"
                      key={`${item.request_id}-${item.started_at}`}
                    >
                      <div className="runtime-activity-top">
                        <PipelineBadge pipeline={item.pipeline} />
                        <span className="mono">{formatTime(item.started_at)}</span>
                      </div>
                      <code className="runtime-model-id">{item.model_id}</code>
                      <span className="runtime-meta-line">Running inference</span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="runtime-empty">Idle — no active model inference.</p>
              )}

              {snapshot.activity.last_inference && (
                <div className="runtime-last-inference">
                  <div className="runtime-activity-top">
                    <span className="meta-label">Last completed</span>
                    <StageStatusBadge status={snapshot.activity.last_inference.status} />
                  </div>
                  <code className="runtime-model-id">
                    {snapshot.activity.last_inference.model_id ?? "No model selected"}
                  </code>
                  <div className="runtime-meta-line">
                    <span>{snapshot.activity.last_inference.pipeline}</span>
                    <span>·</span>
                    <span className="mono">
                      {formatTime(snapshot.activity.last_inference.completed_at)}
                    </span>
                  </div>
                  {snapshot.activity.last_inference.error_code && (
                    <code className="runtime-err-code">
                      {snapshot.activity.last_inference.error_code}
                    </code>
                  )}
                </div>
              )}
            </section>

            {/* 3. Workflow Activity */}
            <section className="runtime-section">
              <div className="runtime-section-head">
                <h4>Workflow Activity</h4>
                {snapshot.activity.workflow_stages.length > 0 && (
                  <span className="count-pill mono">
                    {snapshot.activity.workflow_stages.length}
                  </span>
                )}
              </div>
              {snapshot.activity.workflow_stages.length > 0 ? (
                <div className="runtime-stack">
                  {snapshot.activity.workflow_stages.map((stage) => (
                    <div
                      className="runtime-activity-row active"
                      key={`${stage.request_id}-${stage.stage_id}`}
                    >
                      <div className="runtime-activity-top">
                        <PipelineBadge pipeline={stage.pipeline} />
                        <span className="mono">{formatTime(stage.started_at)}</span>
                      </div>
                      <code className="runtime-model-id">{stage.stage_id}</code>
                      <span className="runtime-meta-line">Stage running</span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="runtime-empty">No active workflow running.</p>
              )}
            </section>

            {/* Expandable Model Memory Details */}
            <details className="runtime-details-box">
              <summary className="details-summary">Model Memory Details</summary>
              <div className="runtime-details-content">
                <div className="runtime-observed-bar mono">
                  <span>Checked {formatTime(snapshot.observed_at)}</span>
                  <span>10s poll</span>
                </div>
                {changes.length > 0 ? (
                  <ul className="runtime-changes-list">
                    {changes.map((change, idx) => (
                      <li
                        key={`${change.model_id}-${change.observed_at}-${idx}`}
                        className={`runtime-change runtime-change-${change.kind}`}
                      >
                        <code className="runtime-model-id">{change.model_id}</code>
                        <span>
                          {change.kind === "observed_present"
                            ? "Observed present"
                            : "Observed absent"}{" "}
                          between {formatTime(change.from_at)} and {formatTime(change.observed_at)}
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="runtime-empty">No memory changes observed between checks.</p>
                )}
                <p className="runtime-caveat">
                  Model memory snapshots reflect point-in-time checks and do not confirm exact load
                  or unload events.
                </p>
              </div>
            </details>
          </>
        )}
      </div>
    </aside>
  );
}
