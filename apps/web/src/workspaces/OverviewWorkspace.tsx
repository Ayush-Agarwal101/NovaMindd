import type {
  DocumentInfo,
  PlatformModels,
  PlatformStatus,
  RuntimeSnapshot,
  SessionExecutionRecord,
  WorkspaceId,
} from "../types/api";
import {
  IconArrowRight,
  IconAudit,
  IconCode,
  IconDocument,
  IconLock,
  IconModels,
  IconReasoning,
  IconVision,
  IconWorkflow,
} from "../components/Icons";
import {
  PipelineBadge,
  StageStatusBadge,
  StatusPill,
  formatTime,
} from "../components/StatusBadge";

type PipelineCard = {
  id: WorkspaceId;
  name: string;
  detail: string;
};

const PIPELINES: PipelineCard[] = [
  {
    id: "unified",
    name: "Unified Workspace",
    detail: "Coordinate multiple AI capabilities through one reviewed workflow.",
  },
  {
    id: "documents",
    name: "Document Intelligence",
    detail:
      "Analyse PDFs, extract information, ask questions and generate reports with page references.",
  },
  {
    id: "vision",
    name: "Vision Intelligence",
    detail: "Understand images, inspect diagrams and interpret charts.",
  },
  {
    id: "coding",
    name: "Coding Workspace",
    detail:
      "Generate, review, validate and explicitly execute Python code in an isolated environment.",
  },
  // Hidden until standalone Reasoning backend is complete
  // {
  //   id: "reasoning",
  //   name: "Reasoning Workspace",
  //   detail: "Combine information from documents and images to produce structured answers.",
  // },
];

function PipelineIcon({ id }: { id: WorkspaceId }) {
  switch (id) {
    case "unified":
      return <IconWorkflow size={16} />;
    case "documents":
      return <IconDocument size={16} />;
    case "vision":
      return <IconVision size={16} />;
    case "coding":
      return <IconCode size={16} />;
    case "reasoning":
      return <IconReasoning size={16} />;
    default:
      return <IconModels size={16} />;
  }
}

export function OverviewWorkspace({
  documents,
  runtimeSnapshot,
  runtimeFailed,
  platformModels,
  platformStatus,
  sessionRecords,
  onNavigate,
}: {
  serviceOnline: boolean | null;
  authenticated: boolean | null;
  documents: DocumentInfo[];
  runtimeSnapshot: RuntimeSnapshot | null;
  runtimeFailed: boolean;
  platformModels: PlatformModels | null;
  platformStatus: PlatformStatus | null;
  sessionRecords: SessionExecutionRecord[];
  onNavigate: (workspace: WorkspaceId) => void;
}) {
  const installedModels = platformModels?.models.filter((m) => m.installed) ?? [];

  return (
    <div className="overview-workspace">
      {/* Hero Banner */}
      <section className="overview-banner">
        <div className="overview-banner-main">
          <span className="eyebrow-label mono">LOCAL-FIRST AI WORKSPACE</span>
          <h2 className="overview-hero-title">SovereignAI</h2>
          <p className="overview-hero-subtitle">Local-first AI execution workspace</p>
          <p>
            Analyse confidential documents, understand images, generate and validate code, and
            combine these capabilities into controlled AI workflows.
          </p>
          <div className="overview-banner-actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => onNavigate("unified")}
            >
              <IconWorkflow size={15} />
              <span>Open Unified Workspace</span>
              <IconArrowRight size={15} />
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => onNavigate("documents")}
            >
              <IconDocument size={15} />
              <span>Document Library ({documents.length})</span>
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => onNavigate("models")}
            >
              <IconModels size={15} />
              <span>Model Inventory</span>
            </button>
          </div>
        </div>

        <div className="overview-posture">
          <div className="posture-head">
            <IconLock size={14} />
            <span className="eyebrow-label">Runtime Posture</span>
          </div>
          <dl className="posture-list">
            <div>
              <dt>Model Runtime</dt>
              <dd>
                <StatusPill
                  state={
                    runtimeFailed || runtimeSnapshot?.status === "unavailable"
                      ? "disconnected"
                      : runtimeSnapshot?.status === "available"
                        ? "connected"
                        : "checking"
                  }
                  label={
                    runtimeFailed
                      ? "Unavailable"
                      : runtimeSnapshot?.status === "available"
                        ? "Connected"
                        : runtimeSnapshot?.status === "unavailable"
                          ? "Unavailable"
                          : "Checking"
                  }
                />
              </dd>
            </div>
            <div>
              <dt>Execution Sandbox</dt>
              <dd>
                <StatusPill
                  state={
                    platformStatus?.execution_engine.state === "available"
                      ? "connected"
                      : platformStatus
                        ? "disconnected"
                        : "checking"
                  }
                  label={
                    platformStatus?.execution_engine.state === "available"
                      ? "Available"
                      : platformStatus
                        ? "Unavailable"
                        : "Checking"
                  }
                />
              </dd>
            </div>
          </dl>
        </div>
      </section>

      {/* Focused Statistics Strip (Models Installed + Local Documents) */}
      <section className="overview-strip overview-strip-two" aria-label="Local workspace summary">
        <div className="strip-cell">
          <span className="meta-label">Models Installed</span>
          <div className="strip-value">
            {platformModels ? (
              <>
                <strong className="mono">{installedModels.length}</strong>
                <span>
                  {installedModels.length === 1 ? "Model Installed" : "Models Installed"}
                </span>
              </>
            ) : (
              <span className="strip-unavail">Checking inventory…</span>
            )}
          </div>
        </div>
        <div className="strip-cell">
          <span className="meta-label">Local Documents</span>
          <div className="strip-value">
            <strong className="mono">{documents.length}</strong>
            <span>{documents.length === 1 ? "document ready" : "documents ready"}</span>
          </div>
        </div>
      </section>

      {/* Split Lower Grid: Available Pipelines + Recent Activity */}
      <div className="overview-grid">
        <section className="panel-section">
          <div className="section-head">
            <div>
              <span className="eyebrow-label">Capabilities</span>
              <h3>Available Pipelines</h3>
            </div>
          </div>

          <div className="pipeline-matrix">
            {PIPELINES.map((item) => (
              <button
                key={item.id}
                type="button"
                className="pipeline-row-btn"
                onClick={() => onNavigate(item.id)}
              >
                <div className="pipeline-row-icon">
                  <PipelineIcon id={item.id} />
                </div>
                <div className="pipeline-row-body">
                  <div className="pipeline-row-top">
                    <strong>{item.name}</strong>
                  </div>
                  <p>{item.detail}</p>
                </div>
                <span className="pipeline-row-arrow">
                  <IconArrowRight size={15} />
                </span>
              </button>
            ))}
          </div>
        </section>

        <section className="panel-section">
          <div className="section-head">
            <div>
              <span className="eyebrow-label">Session</span>
              <h3>Recent Activity</h3>
              <p className="section-subnote">Actual executions from this browser session.</p>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => onNavigate("execution")}
            >
              <IconAudit size={13} />
              <span>Execution &amp; Trace</span>
            </button>
          </div>

          {runtimeSnapshot?.status === "available" && runtimeSnapshot.activity.last_inference && (
            <div className="overview-last-trace">
              <div className="overview-last-trace-top">
                <span className="meta-label">Last completed model call</span>
                <StageStatusBadge status={runtimeSnapshot.activity.last_inference.status} />
              </div>
              <div className="overview-last-trace-body">
                <PipelineBadge pipeline={runtimeSnapshot.activity.last_inference.pipeline} />
                <code className="mono">
                  {runtimeSnapshot.activity.last_inference.model_id ?? "No model selected"}
                </code>
                <span className="mono muted-text">
                  {formatTime(runtimeSnapshot.activity.last_inference.completed_at)}
                </span>
              </div>
            </div>
          )}

          {sessionRecords.length === 0 ? (
            <div className="empty-panel">
              <strong>No executions recorded in this session yet.</strong>
              <p>
                Run a Unified Workflow, Document question, Vision analysis, or Coding task to view
                real outcomes here.
              </p>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onNavigate("unified")}
              >
                Start a Workflow
              </button>
            </div>
          ) : (
            <div className="session-feed">
              {sessionRecords.slice(0, 6).map((record) => (
                <article className="session-feed-item" key={record.id}>
                  <div className="session-feed-top">
                    <span className="session-feed-title">{record.title}</span>
                    <StageStatusBadge status={record.status} />
                  </div>
                  <p className="session-feed-summary">{record.summary}</p>
                  <div className="session-feed-meta mono">
                    <span>{record.category.toUpperCase()}</span>
                    <span>·</span>
                    <span>{formatTime(record.timestamp)}</span>
                    {record.model_trace.length > 0 && (
                      <>
                        <span>·</span>
                        <span>
                          {record.model_trace.length} trace
                          {record.model_trace.length === 1 ? "" : "s"}
                        </span>
                      </>
                    )}
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
