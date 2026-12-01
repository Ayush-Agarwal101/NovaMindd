import type { ModelTrace } from "../types/api";
import { PipelineBadge, StageStatusBadge, formatTime } from "./StatusBadge";

function memoryStatusText(value: boolean | null): string {
  if (value === null) return "Unknown";
  return value ? "In memory" : "Not in memory";
}

export function ModelTracePanel({
  events,
  emptyMessage = "No inference record was returned; model use is not claimed.",
}: {
  events: ModelTrace[];
  emptyMessage?: string;
}) {
  if (!events.length) {
    return <p className="empty-inline">{emptyMessage}</p>;
  }

  return (
    <div className="trace-timeline">
      {events.map((event, index) => (
        <article className="trace-entry" key={`${event.request_id}-${index}`}>
          <div className="trace-rail" aria-hidden="true">
            <span className={`trace-node trace-node-${event.status}`} />
            {index < events.length - 1 && <span className="trace-line" />}
          </div>
          <div className="trace-body">
            <div className="trace-header">
              <div className="trace-title-group">
                <PipelineBadge pipeline={event.pipeline} />
                <code className="trace-model-id">{event.model_id ?? "No model selected"}</code>
              </div>
              <div className="trace-status-group">
                {event.duration_ms !== null && (
                  <span className="trace-duration mono">{(event.duration_ms / 1000).toFixed(2)}s</span>
                )}
                <StageStatusBadge status={event.status} />
              </div>
            </div>

            <div className="trace-meta-grid">
              <div>
                <span className="meta-label">Model selection</span>
                <span>{event.selected_by_router ? "Selected by router" : "No eligible model"}</span>
              </div>
              <div>
                <span className="meta-label">Inference use</span>
                <span>
                  {event.used_for_inference
                    ? "Confirmed used"
                    : event.inference_started_at
                      ? "Attempted; use not confirmed"
                      : "Inference not started"}
                </span>
              </div>
              <div>
                <span className="meta-label">Model memory status (before → after)</span>
                <span>
                  {memoryStatusText(event.resident_before)} → {memoryStatusText(event.resident_after)}
                </span>
              </div>
              <div>
                <span className="meta-label">Memory check times</span>
                <span className="mono">
                  {formatTime(event.residency_checked_before_at)} →{" "}
                  {formatTime(event.residency_checked_after_at)}
                </span>
              </div>
            </div>

            <div className="trace-footer mono">
              <span>req: {event.request_id}</span>
              {event.inference_started_at && (
                <span>
                  {formatTime(event.inference_started_at)} → {formatTime(event.completed_at)}
                </span>
              )}
            </div>

            {event.error_code && (
              <div className="trace-error-code">
                Error code: <code>{event.error_code}</code>
              </div>
            )}
          </div>
        </article>
      ))}
      <p className="trace-caveat">
        Model memory status reflects point-in-time checks and does not confirm exact load or unload
        events.
      </p>
    </div>
  );
}
