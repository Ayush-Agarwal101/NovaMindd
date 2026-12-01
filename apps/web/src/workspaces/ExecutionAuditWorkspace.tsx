import { useState } from "react";
import type { RuntimeSnapshot, SessionExecutionRecord } from "../types/api";
import { IconAudit, IconLock } from "../components/Icons";
import { ModelTracePanel } from "../components/ModelTracePanel";
import { PipelineBadge, StageStatusBadge, formatTime } from "../components/StatusBadge";

export function ExecutionAuditWorkspace({
  sessionRecords,
  runtimeSnapshot,
}: {
  sessionRecords: SessionExecutionRecord[];
  runtimeSnapshot: RuntimeSnapshot | null;
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const selectedRecord =
    sessionRecords.find((item) => item.id === selectedId) ?? sessionRecords[0] ?? null;

  return (
    <div className="audit-workspace">
      <p className="workspace-lead">
        Inspect model orchestration traces, workflow outcomes and available execution activity.
        Audit records are stored locally.
      </p>

      {/* Live Backend Execution Activity */}
      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Live Activity</span>
            <h3>Current backend execution activity</h3>
          </div>
          <span className="mono muted-text">
            {runtimeSnapshot?.status === "available"
              ? `Observed ${formatTime(runtimeSnapshot.observed_at)}`
              : "Runtime unavailable"}
          </span>
        </div>

        <div className="audit-live-grid">
          <div className="audit-live-box">
            <span className="meta-label">Active Inferences</span>
            {runtimeSnapshot?.status === "available" &&
            runtimeSnapshot.activity.active_inferences.length > 0 ? (
              runtimeSnapshot.activity.active_inferences.map((inf) => (
                <div className="audit-live-row" key={`${inf.request_id}-${inf.started_at}`}>
                  <PipelineBadge pipeline={inf.pipeline} />
                  <code className="mono">{inf.model_id}</code>
                  <span className="mono muted-text">{formatTime(inf.started_at)}</span>
                </div>
              ))
            ) : (
              <p className="empty-inline">No active router inference at last poll.</p>
            )}
          </div>

          <div className="audit-live-box">
            <span className="meta-label">Last Traced Inference</span>
            {runtimeSnapshot?.status === "available" && runtimeSnapshot.activity.last_inference ? (
              <div className="audit-live-row">
                <PipelineBadge pipeline={runtimeSnapshot.activity.last_inference.pipeline} />
                <code className="mono">
                  {runtimeSnapshot.activity.last_inference.model_id ?? "No model selected"}
                </code>
                <StageStatusBadge status={runtimeSnapshot.activity.last_inference.status} />
                {runtimeSnapshot.activity.last_inference.duration_ms !== null && (
                  <span className="mono muted-text">
                    {(runtimeSnapshot.activity.last_inference.duration_ms / 1000).toFixed(2)}s
                  </span>
                )}
              </div>
            ) : (
              <p className="empty-inline">No completed inference reported by runtime snapshot.</p>
            )}
          </div>
        </div>
      </section>

      {/* Current-Session Execution Traces */}
      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Current Browser Session</span>
            <h3>Session execution traces</h3>
          </div>
          <span className="count-pill mono">{sessionRecords.length} recorded</span>
        </div>

        {sessionRecords.length === 0 ? (
          <div className="empty-panel">
            <IconAudit size={24} />
            <strong>No executions recorded in this session yet</strong>
            <p>
              Visible execution history is scoped to the current browser session. Run a Unified
              Workflow, Document query, Vision analysis, or Coding operation to inspect model
              selection, timing, and stage outcomes here.
            </p>
          </div>
        ) : (
          <div className="audit-split">
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Category</th>
                    <th>Operation</th>
                    <th>Outcome</th>
                    <th>Traces</th>
                  </tr>
                </thead>
                <tbody>
                  {sessionRecords.map((record) => {
                    const isSelected = selectedRecord?.id === record.id;
                    return (
                      <tr
                        key={record.id}
                        className={isSelected ? "row-selected" : ""}
                        onClick={() => setSelectedId(record.id)}
                        style={{ cursor: "pointer" }}
                      >
                        <td className="mono">{formatTime(record.timestamp)}</td>
                        <td>
                          <span className="badge badge-neutral mono">{record.category}</span>
                        </td>
                        <td>
                          <strong>{record.title}</strong>
                        </td>
                        <td>
                          <StageStatusBadge status={record.status} />
                        </td>
                        <td className="mono">{record.model_trace.length}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {selectedRecord && (
              <div className="audit-detail-panel">
                <div className="audit-detail-head">
                  <div>
                    <span className="eyebrow-label">{selectedRecord.category}</span>
                    <h4>{selectedRecord.title}</h4>
                  </div>
                  <StageStatusBadge status={selectedRecord.status} />
                </div>
                <p className="audit-detail-summary">{selectedRecord.summary}</p>
                {selectedRecord.request_id && (
                  <div className="mono muted-text">Request ID: {selectedRecord.request_id}</div>
                )}

                {selectedRecord.stages && selectedRecord.stages.length > 0 && (
                  <div className="audit-stages-list">
                    <span className="meta-label">Workflow stage outcomes</span>
                    {selectedRecord.stages.map((stage) => (
                      <div className="audit-stage-row" key={stage.stage_id}>
                        <PipelineBadge pipeline={stage.pipeline} />
                        <code className="mono">{stage.stage_id}</code>
                        <StageStatusBadge status={stage.status} />
                        {stage.error_code && (
                          <code className="runtime-err-code">{stage.error_code}</code>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                <div className="audit-trace-section">
                  <span className="meta-label">Model Orchestration Trace</span>
                  <ModelTracePanel events={selectedRecord.model_trace} />
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Governance & Local Audit Storage */}
      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Governance &amp; Provenance</span>
            <h3>Active execution controls</h3>
          </div>
          <IconLock size={15} />
        </div>
        <div className="controls-grid">
          <div className="control-cell">
            <strong>Policy-Gated Tool Gateway</strong>
            <p>
              Registered <code>document.search</code> operations run behind deny-by-default policy
              decisions inside isolated workers.
            </p>
          </div>
          <div className="control-cell">
            <strong>One-Use Human Approvals</strong>
            <p>
              Document deletion, artifact rendering, model removal, and Unified Workflow execution
              require explicit one-use approvals.
            </p>
          </div>
          <div className="control-cell">
            <strong>Private Local Audit Storage</strong>
            <p>
              Policy decisions, approvals, and inference metadata are persisted locally in private
              JSONL audit files without storing raw prompts or document contents.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
