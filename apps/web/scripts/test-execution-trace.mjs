import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { build } from "esbuild";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

const cacheDirectory = path.join(process.cwd(), "node_modules", ".cache");
await mkdir(cacheDirectory, { recursive: true });
const temporary = await mkdtemp(path.join(cacheDirectory, "trace-ui-"));

try {
  const outputDirectory = path.join(temporary, "compiled");
  await build({
    entryPoints: {
      ModelTracePanel: path.join(process.cwd(), "src/components/ModelTracePanel.tsx"),
      ExecutionAuditWorkspace: path.join(
        process.cwd(),
        "src/workspaces/ExecutionAuditWorkspace.tsx",
      ),
    },
    outdir: outputDirectory,
    bundle: true,
    format: "esm",
    platform: "node",
    packages: "external",
  });

  const { ModelTracePanel, groupModelTraces } = await import(
    pathToFileURL(path.join(outputDirectory, "ModelTracePanel.js")).href
  );
  const { ExecutionDetailView, buildUnifiedTimeline, filterExecutionTimelineStages } = await import(
    pathToFileURL(path.join(outputDirectory, "ExecutionAuditWorkspace.js")).href
  );

  const execId = "0d650371-ad3c-4db9-8111-11bb82ba4e37";
  const durations = [59490, 4230, 3790, 2870, 6230, 950];
  const modelTrace = durations.map((ms, index) => ({
    pipeline: "document",
    request_id: execId,
    model_id: "qwen2.5:3b",
    selected_by_router: true,
    resident_before: index > 0,
    residency_checked_before_at: "2026-12-10T11:48:00Z",
    resident_after: true,
    residency_checked_after_at: "2026-12-10T11:49:00Z",
    inference_started_at: "2026-12-10T11:48:00Z",
    completed_at: "2026-12-10T11:49:17Z",
    duration_ms: ms,
    used_for_inference: true,
    status: "completed",
    error_code: null,
  }));

  const groups = groupModelTraces(modelTrace);
  assert.equal(groups.length, 1);
  assert.equal(groups[0].calls.length, 6);
  assert.equal(groups[0].totalDurationMs, 77560);

  const captureEvents = [
    { timestamp: "2026-12-10T11:48:00Z", stage: "document", kind: "intermediate_input", value: { pages: 4 } },
    ...[1, 2, 3, 4].flatMap((batch) => [
      {
        timestamp: "2026-12-10T11:48:01Z",
        stage: "document.summary",
        kind: "prompt_template",
        value: { name: "_summary_prompt", phase: "map", batch_index: batch, total_batches: 4 },
      },
      {
        timestamp: "2026-12-10T11:48:01Z",
        stage: "document.summary",
        kind: "assembled_prompt",
        value: `MAP_PROMPT_${batch}`,
      },
      {
        timestamp: "2026-12-10T11:48:02Z",
        stage: "document.summary",
        kind: "raw_response",
        value: `MAP_RAW_${batch}`,
      },
    ]),
    {
      timestamp: "2026-12-10T11:49:10Z",
      stage: "document.summary",
      kind: "prompt_template",
      value: { name: "_summary_prompt", phase: "reduce", final: true },
    },
    {
      timestamp: "2026-12-10T11:49:10Z",
      stage: "document.summary",
      kind: "assembled_prompt",
      value: "REDUCE_PROMPT",
    },
    {
      timestamp: "2026-12-10T11:49:16Z",
      stage: "document.summary",
      kind: "raw_response",
      value: "REDUCE_RAW",
    },
    {
      timestamp: "2026-12-10T11:49:16Z",
      stage: "document.summary",
      kind: "prompt_template",
      value: { name: "summary_support_check", phase: "verify" },
    },
    {
      timestamp: "2026-12-10T11:49:16Z",
      stage: "document.summary",
      kind: "assembled_prompt",
      value: "VERIFY_PROMPT",
    },
    {
      timestamp: "2026-12-10T11:49:17Z",
      stage: "document.summary",
      kind: "raw_response",
      value: "VERIFY_RAW",
    },
    {
      timestamp: "2026-12-10T11:49:17Z",
      stage: "document.summary",
      kind: "validated_output",
      value: { summary: "VALIDATED_SUMMARY" },
    },
  ];

  const traceHtml = renderToStaticMarkup(
    createElement(ModelTracePanel, { events: modelTrace, captureEvents }),
  );
  assert.ok(traceHtml.includes("6 calls"));
  assert.ok(traceHtml.includes("77.56s total"));
  assert.ok(traceHtml.includes("Document summary · map batch 1 of 4"));
  assert.ok(traceHtml.includes("Document summary · map batch 4 of 4"));
  assert.ok(traceHtml.includes("Document summary · final reduce"));
  assert.ok(traceHtml.includes("Document summary · support verification"));
  assert.ok(traceHtml.includes("MAP_PROMPT_1"));
  assert.ok(traceHtml.includes("REDUCE_RAW"));
  assert.ok(traceHtml.includes("VERIFY_PROMPT"));
  assert.ok(traceHtml.includes("VALIDATED_SUMMARY"));

  const detail = {
    overview: {
      timestamp: "2026-12-10T11:48:00Z",
      request_id: execId,
      execution_id: execId,
      action: "document.answer",
      outcome: "completed",
      reason_code: "explicit_policy_allow",
      pipeline: "document",
      label: "Document Q&amp;A",
      model_id: "qwen2.5:3b",
      models: ["qwen2.5:3b"],
      duration_ms: 77560,
      has_detailed_capture: true,
      detailed_capture_enabled: true,
      capture_expires_at: "2026-12-11T11:48:00Z",
    },
    stages: [
      {
        source: "audit",
        stage_id: "document.answer",
        event_type: "audit_event",
        timestamp: "2026-12-10T11:48:00Z",
        duration_ms: null,
        outcome: "allowed",
        model_id: null,
        counts: {},
        error_category: null,
        details: { request_id: execId },
      },
      {
        source: "diagnostics",
        stage_id: "document.summary",
        event_type: "operational_stage",
        timestamp: "2026-12-10T11:49:17Z",
        duration_ms: 77560,
        outcome: "completed",
        model_id: "qwen2.5:3b",
        counts: { citation_count: 2 },
        error_category: null,
        details: null,
      },
      ...durations.map((ms) => ({
        source: "audit",
        stage_id: "inference.document",
        event_type: "audit_event",
        timestamp: "2026-12-10T11:49:17Z",
        duration_ms: ms,
        outcome: "completed",
        model_id: "qwen2.5:3b",
        counts: {},
        error_category: null,
        details: { request_id: execId },
      })),
    ],
    model_trace: modelTrace,
    capture: {
      execution_id: execId,
      created_at: "2026-12-10T11:48:00Z",
      expires_at: "2026-12-11T11:48:00Z",
      events: captureEvents,
    },
  };

  const filteredStages = filterExecutionTimelineStages(detail.stages, detail.model_trace);
  assert.deepEqual(
    filteredStages.map((s) => s.stage_id),
    ["document.answer", "document.summary"],
  );

  const unifiedItems = buildUnifiedTimeline(detail);
  assert.deepEqual(
    unifiedItems.map((item) => (item.kind === "model_group" ? "model_group" : item.stage.stage_id)),
    ["document.answer", "model_group", "document.summary"],
  );

  const detailHtml = renderToStaticMarkup(createElement(ExecutionDetailView, { executionDetail: detail }));
  assert.ok(!detailHtml.includes("Grouped Model Traces"));
  assert.ok(detailHtml.includes("Execution Timeline (3 steps)"));
  assert.ok(!detailHtml.includes("All Detailed Capture Events"));
  assert.ok(!detailHtml.includes("inference.document"));
  // Prompt/raw response appear once (inside the grouped model call in the unified timeline)
  assert.equal(detailHtml.split("MAP_PROMPT_1").length - 1, 1);

  // Without detailed capture, grouped model trace still renders in timeline without prompts
  const metadataOnlyDetail = {
    ...detail,
    overview: { ...detail.overview, detailed_capture_enabled: false, capture_expires_at: null },
    capture: null,
  };
  const metadataHtml = renderToStaticMarkup(
    createElement(ExecutionDetailView, { executionDetail: metadataOnlyDetail }),
  );
  assert.ok(!metadataHtml.includes("Grouped Model Traces"));
  assert.ok(metadataHtml.includes("Execution Timeline (3 steps)"));
  assert.ok(metadataHtml.includes("6 calls"));
  assert.ok(!metadataHtml.includes("MAP_PROMPT_1"));
  assert.ok(metadataHtml.includes("Detailed content was not captured"));

  console.log("Execution trace presentation tests passed.");
} finally {
  await rm(temporary, { recursive: true, force: true });
}
