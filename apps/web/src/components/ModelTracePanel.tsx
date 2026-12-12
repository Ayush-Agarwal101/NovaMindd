import type { DetailedCapture, ModelTrace } from "../types/api";
import { PipelineBadge, StageStatusBadge, formatTime } from "./StatusBadge";

export type CaptureEvent = DetailedCapture["events"][number];

export type CapturedCallSequence = {
  stage: string;
  purpose: string;
  events: CaptureEvent[];
};

export type IndexedTraceCall = {
  event: ModelTrace;
  pipelineCallIndex: number;
};

export type TraceGroup = {
  key: string;
  pipeline: ModelTrace["pipeline"];
  modelId: string | null;
  calls: IndexedTraceCall[];
  totalDurationMs: number;
  hasDuration: boolean;
  status: string;
  completedCount: number;
  failedCount: number;
};

function memoryStatusText(value: boolean | null): string {
  if (value === null) return "Unknown";
  return value ? "In memory" : "Not in memory";
}

function describeCapturePurpose(stage: string, templateValue: unknown): string {
  if (templateValue && typeof templateValue === "object") {
    const record = templateValue as Record<string, unknown>;
    if (record.phase === "map") {
      if (typeof record.batch_index === "number" && typeof record.total_batches === "number") {
        return `Document summary · map batch ${record.batch_index} of ${record.total_batches}`;
      }
      return "Document summary · map batch";
    }
    if (record.phase === "reduce") return "Document summary · final reduce";
    if (record.phase === "verify") return "Document summary · support verification";
    if (record.name === "summary_support_check") return "Document summary · support verification";
    if (record.name === "_summary_prompt") {
      return record.final ? "Document summary · final reduce" : "Document summary · map batch";
    }
    if (record.name === "_answer_prompt") return "Document Q&A answer";
    if (record.name === "rerank_document_evidence") return "Document evidence reranking";
    if (record.template === "single_vision") return "Vision analysis (single image)";
    if (record.template === "joint_vision") return "Vision analysis (joint images)";
    if (record.operation === "correction") return "Coding syntax correction";
    if (typeof record.operation === "string") return `Coding · ${record.operation}`;
    if (record.name === "unified_reasoning") return "Unified reasoning synthesis";
    if (record.name === "industrial_reasoning") return "Industrial reasoning synthesis";
  }
  return stage;
}

function captureMatchesPipeline(stage: string, pipeline: ModelTrace["pipeline"]): boolean {
  if (pipeline === "document") return stage.startsWith("document");
  if (pipeline === "vision") return stage === "vision" || stage === "document.visual";
  if (pipeline === "coding") return stage.startsWith("coding");
  if (pipeline === "reasoning") return stage === "reasoning";
  return false;
}

export function extractCapturedSequences(
  captureEvents: CaptureEvent[] | undefined,
  pipeline: ModelTrace["pipeline"],
): CapturedCallSequence[] {
  if (!captureEvents || captureEvents.length === 0) return [];
  const relevant = captureEvents.filter((event) => captureMatchesPipeline(event.stage, pipeline));
  const sequences: CapturedCallSequence[] = [];
  let current: CapturedCallSequence | null = null;

  for (const event of relevant) {
    if (event.kind === "prompt_template") {
      current = {
        stage: event.stage,
        purpose: describeCapturePurpose(event.stage, event.value),
        events: [event],
      };
      sequences.push(current);
    } else if (
      current &&
      (event.kind === "assembled_prompt" ||
        event.kind === "raw_response" ||
        event.kind === "parsed_result" ||
        event.kind === "validated_output" ||
        event.kind === "error") &&
      (event.stage === current.stage ||
        (event.kind === "validated_output" && captureMatchesPipeline(event.stage, pipeline)))
    ) {
      current.events.push(event);
    }
  }
  return sequences;
}

export function groupModelTraces(events: ModelTrace[]): TraceGroup[] {
  const groups = new Map<string, TraceGroup>();
  const pipelineCounts = new Map<ModelTrace["pipeline"], number>();
  for (const event of events) {
    const pipelineCallIndex = pipelineCounts.get(event.pipeline) ?? 0;
    pipelineCounts.set(event.pipeline, pipelineCallIndex + 1);
    const key = `${event.pipeline}::${event.model_id ?? ""}`;
    let group = groups.get(key);
    if (!group) {
      group = {
        key,
        pipeline: event.pipeline,
        modelId: event.model_id,
        calls: [],
        totalDurationMs: 0,
        hasDuration: false,
        status: event.status,
        completedCount: 0,
        failedCount: 0,
      };
      groups.set(key, group);
    }
    group.calls.push({ event, pipelineCallIndex });
    if (event.duration_ms !== null) {
      group.totalDurationMs += event.duration_ms;
      group.hasDuration = true;
    }
    if (event.status === "completed") {
      group.completedCount += 1;
    } else {
      group.failedCount += 1;
    }
    group.status =
      group.failedCount === 0
        ? "completed"
        : group.completedCount === 0
          ? "failed"
          : "failed";
  }
  return Array.from(groups.values());
}

export function ModelTraceGroupEntry({
  group,
  captureEvents,
}: {
  group: TraceGroup;
  captureEvents?: CaptureEvent[];
}) {
  const first = group.calls[0].event;
  const last = group.calls[group.calls.length - 1].event;
  const sequences = extractCapturedSequences(captureEvents, group.pipeline);
  const statusSummary =
    group.failedCount > 0 && group.completedCount > 0
      ? `${group.completedCount} completed, ${group.failedCount} failed`
      : group.status;

  return (
    <article className="trace-entry">
      <div className="trace-rail" aria-hidden="true">
        <span className={`trace-node trace-node-${group.status}`} />
      </div>
      <div className="trace-body">
        <div className="trace-header">
          <div className="trace-title-group">
            <PipelineBadge pipeline={group.pipeline} />
            <code className="trace-model-id">{group.modelId ?? "No model selected"}</code>
            <span className="count-pill mono">
              {group.calls.length} {group.calls.length === 1 ? "call" : "calls"}
            </span>
          </div>
          <div className="trace-status-group">
            {group.hasDuration && (
              <span className="trace-duration mono">
                {(group.totalDurationMs / 1000).toFixed(2)}s total
              </span>
            )}
            <StageStatusBadge status={group.status} />
          </div>
        </div>

        <div className="trace-meta-grid">
          <div>
            <span className="meta-label">Inference calls</span>
            <span>
              {group.calls.length} ({statusSummary})
            </span>
          </div>
          <div>
            <span className="meta-label">Model selection</span>
            <span>{first.selected_by_router ? "Selected by router" : "No eligible model"}</span>
          </div>
          <div>
            <span className="meta-label">Point-in-time memory (first → last check)</span>
            <span>
              {memoryStatusText(first.resident_before)} →{" "}
              {memoryStatusText(last.resident_after)}
            </span>
          </div>
          <div>
            <span className="meta-label">Memory check times</span>
            <span className="mono">
              {formatTime(first.residency_checked_before_at)} →{" "}
              {formatTime(last.residency_checked_after_at)}
            </span>
          </div>
        </div>

        <details className="trace-accordion" style={{ marginTop: "0.5rem" }}>
          <summary>
            Inspect {group.calls.length} individual inference{" "}
            {group.calls.length === 1 ? "call" : "calls"}
          </summary>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem", padding: "0.5rem" }}>
            {group.calls.map(({ event, pipelineCallIndex }, callIndex) => {
              const matched = sequences[pipelineCallIndex];
              return (
                <details key={`${event.request_id}-${callIndex}`} className="trace-accordion">
                  <summary>
                    Call {callIndex + 1} of {group.calls.length}
                    {matched ? ` · ${matched.purpose}` : ` · ${event.pipeline}`}
                    {event.duration_ms !== null
                      ? ` · ${(event.duration_ms / 1000).toFixed(2)}s`
                      : ""}
                    {" · "}
                    {event.status}
                  </summary>
                  <div style={{ padding: "0.5rem 0.75rem" }}>
                    <div className="trace-meta-grid">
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
                        <span className="meta-label">Memory check (before → after)</span>
                        <span>
                          {memoryStatusText(event.resident_before)} →{" "}
                          {memoryStatusText(event.resident_after)}
                        </span>
                      </div>
                      <div>
                        <span className="meta-label">Timing</span>
                        <span className="mono">
                          {event.inference_started_at
                            ? `${formatTime(event.inference_started_at)} → ${formatTime(event.completed_at)}`
                            : formatTime(event.completed_at)}
                        </span>
                      </div>
                      <div>
                        <span className="meta-label">Stage / Request ID</span>
                        <span className="mono">{matched?.stage ?? event.pipeline} · {event.request_id}</span>
                      </div>
                    </div>
                    {event.error_code && (
                      <div className="trace-error-code">
                        Error code: <code>{event.error_code}</code>
                      </div>
                    )}
                    {matched && matched.events.length > 0 && (
                      <div style={{ marginTop: "0.5rem" }}>
                        {matched.events.map((capEv, capIdx) => (
                          <details key={`${capEv.kind}-${capIdx}`} className="trace-accordion">
                            <summary>
                              {capEv.stage} · {capEv.kind} · {formatTime(capEv.timestamp)}
                            </summary>
                            <pre className="code-block">
                              {typeof capEv.value === "string"
                                ? capEv.value
                                : JSON.stringify(capEv.value, null, 2)}
                            </pre>
                          </details>
                        ))}
                      </div>
                    )}
                  </div>
                </details>
              );
            })}
          </div>
        </details>
      </div>
    </article>
  );
}

export function ModelTracePanel({
  events,
  captureEvents,
  emptyMessage = "No inference record was returned; model use is not claimed.",
}: {
  events: ModelTrace[];
  captureEvents?: CaptureEvent[];
  emptyMessage?: string;
}) {
  if (!events.length) {
    return <p className="empty-inline">{emptyMessage}</p>;
  }

  const groups = groupModelTraces(events);

  return (
    <div className="trace-timeline">
      {groups.map((group) => (
        <ModelTraceGroupEntry key={group.key} group={group} captureEvents={captureEvents} />
      ))}
      <p className="trace-caveat">
        Model memory status reflects point-in-time checks and does not confirm exact load or unload
        events. Inference call counts reflect distinct model invocations recorded by the router.
      </p>
    </div>
  );
}
