import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { api } from "../api/client";
import type {
  CodingResult,
  DetailedCaptureMode,
  DocumentInfo,
  PlanStage,
  ProposedPlan,
  RuntimeSnapshot,
  SessionExecutionRecord,
  WorkflowExecutionSnapshot,
  WorkflowRunResult,
  WorkflowStageOutcome,
} from "../types/api";
import {
  IconAlert,
  IconArrowRight,
  IconCheck,
  IconClose,
  IconCode,
  IconCopy,
  IconDocument,
  IconDownload,
  IconLock,
  IconPlay,
  IconTerminal,
  IconTrash,
  IconUpload,
  IconVision,
  IconWorkflow,
} from "../components/Icons";
import { EvidenceAccordion } from "../components/EvidenceAccordion";
import { MarkdownContent } from "../components/MarkdownContent";
import { ModelTracePanel } from "../components/ModelTracePanel";
import { ReportExportActions } from "../components/ReportExportActions";
import { PipelineBadge, StageStatusBadge } from "../components/StatusBadge";
import { DEFAULT_REPORT_LIMITATIONS, findDirectionMismatches, reportCitations, reportText, sourceNameByDocumentId } from "./reportText";
import {
  clearUnifiedWorkspaceDraft,
  loadUnifiedWorkspaceDraft,
  saveUnifiedWorkspaceDraft,
  type UnifiedWorkspaceDraft,
} from "./unifiedDraft";
import {
  MAX_CODING_FILES,
  MAX_VISION_IMAGES,
  codingFileTypeLabel,
  decodedBase64Size,
  downloadCodingOutputFile,
  encodeCodingFiles,
  formatBytes,
  mergeCodingFiles,
  mergeVisionImages,
} from "../utils/codingFiles";

type ImagePreviewItem = {
  id: string;
  file: File;
  url: string;
};

const WORKFLOW_SESSION_KEY = "sovereign.unified.last-plan-ids";

function rememberedWorkflowIds(): string[] {
  try {
    const parsed: unknown = JSON.parse(sessionStorage.getItem(WORKFLOW_SESSION_KEY) ?? "[]");
    return Array.isArray(parsed)
      ? parsed.filter((value): value is string => typeof value === "string").slice(0, 8)
      : [];
  } catch {
    return [];
  }
}

function rememberWorkflow(planId: string) {
  try {
    const ids = rememberedWorkflowIds().filter((id) => id !== planId);
    sessionStorage.setItem(WORKFLOW_SESSION_KEY, JSON.stringify([planId, ...ids].slice(0, 8)));
  } catch {
    // The authenticated backend registry remains authoritative for this tab session.
  }
}

function forgetRememberedWorkflows() {
  try {
    sessionStorage.removeItem(WORKFLOW_SESSION_KEY);
  } catch {
    // Draft clearing should not depend on optional session storage.
  }
}

function restoreWorkflowSnapshot(snapshot: WorkflowExecutionSnapshot): ProposedPlan {
  return {
    plan_id: snapshot.plan_id,
    approval_id: "",
    plan: snapshot.plan,
    planner_model_id: null,
    model_trace: [],
    expires_in_seconds: 0,
  };
}

const WORKFLOW_STEPS = [
  "Describe Task",
  "Add Files",
  "Review Plan",
  "Approve",
  "Execute",
  "View Results",
];

type ExampleTask = {
  label: string;
  prompt: string;
  needs?: "document" | "image";
};

const EXAMPLE_TASKS: ExampleTask[] = [
  {
    label: "Analyse a financial report",
    prompt:
      "Analyse the attached financial report, summarise key revenue and margin trends, and cite supporting pages for each finding.",
    needs: "document",
  },
  {
    label: "Inspect an engineering diagram",
    prompt:
      "Inspect the attached engineering diagram, identify its primary components and flow connections, and highlight any unclear labels.",
    needs: "image",
  },
  {
    label: "Compare research results",
    prompt:
      "Compare the key findings, methods, and reported limitations across the attached documents with page references.",
    needs: "document",
  },
  {
    label: "Generate a Python analysis script",
    prompt:
      "Extract the reported figures from the attached inputs and generate a self-contained Python analysis script to compute summary metrics.",
  },
];

function extractGeneratedCode(output: unknown): string | null {
  if (!output || typeof output !== "object") return null;
  const record = output as Record<string, unknown>;
  if (typeof record.generated_code === "string" && record.generated_code.trim()) {
    return record.generated_code;
  }
  if (typeof record.code === "string" && record.code.trim()) {
    return record.code;
  }
  return null;
}

function extractSourceRefs(finalResult: unknown): { id: string; detail: string }[] {
  if (!finalResult || typeof finalResult !== "object") return [];
  const obj = finalResult as Record<string, unknown>;
  const refs: { id: string; detail: string }[] = [];

  if (Array.isArray(obj.citations)) {
    obj.citations.forEach((item, idx) => {
      if (item && typeof item === "object") {
        const c = item as Record<string, unknown>;
        const id = String(c.evidence_id ?? c.source_ref ?? `source-${idx + 1}`);
        const page = c.page_number !== undefined ? `Page ${String(c.page_number)}` : "";
        const excerpt =
          typeof c.excerpt === "string" ? c.excerpt : typeof c.text === "string" ? c.text : "";
        refs.push({ id, detail: [page, excerpt].filter(Boolean).join(" — ") || id });
      }
    });
  } else if (Array.isArray(obj.source_refs)) {
    obj.source_refs.forEach((item) => {
      if (typeof item === "string") {
        refs.push({ id: item, detail: item });
      }
    });
  }
  return refs;
}

function displayKey(key: string): string {
  return key.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function WorkflowResultValue({ value }: { value: unknown }) {
  if (value === null || value === undefined || value === "") return null;
  if (typeof value === "string") return <MarkdownContent content={value} />;
  if (typeof value === "number" || typeof value === "boolean") return <p>{String(value)}</p>;
  if (Array.isArray(value)) {
    if (value.every((item) => item && typeof item === "object" && !Array.isArray(item))) {
      const rows = value as Record<string, unknown>[];
      const columns = Array.from(new Set(rows.flatMap((row) => Object.keys(row))));
      return (
        <div className="table-scroll"><table className="data-table">
          <thead><tr>{columns.map((column) => <th key={column}>{displayKey(column)}</th>)}</tr></thead>
          <tbody>{rows.map((row, index) => <tr key={index}>{columns.map((column) => (
            <td key={column}><WorkflowResultValue value={row[column]} /></td>
          ))}</tr>)}</tbody>
        </table></div>
      );
    }
    return <ul>{value.map((item, index) => <li key={index}><WorkflowResultValue value={item} /></li>)}</ul>;
  }
  if (typeof value === "object") {
    return <dl className="workflow-result-fields">{Object.entries(value as Record<string, unknown>)
      .filter(([key, item]) => item !== null && item !== undefined && item !== "" && !["citations", "source_refs"].includes(key))
      .map(([key, item]) => <div key={key}><dt>{displayKey(key)}</dt><dd><WorkflowResultValue value={item} /></dd></div>)}</dl>;
  }
  return null;
}

function normalizeComparable(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9\s]/g, " ").replace(/\s+/g, " ").trim();
}

function deduplicateFindings(findings: string[], executiveSummary?: string): string[] {
  const execNorm = executiveSummary ? normalizeComparable(executiveSummary) : "";
  const seen: string[] = [];
  return findings.filter((item) => {
    const norm = normalizeComparable(item);
    if (!norm) return false;
    if (execNorm && (norm === execNorm || (norm.length > 36 && execNorm.includes(norm)))) {
      return false;
    }
    if (seen.some((prev) => prev === norm || (norm.length > 36 && prev.includes(norm)))) {
      return false;
    }
    seen.push(norm);
    return true;
  });
}

function collectDocumentFindings(stages: WorkflowStageOutcome[]): string[] {
  const findings: string[] = [];
  const visit = (value: unknown) => {
    if (Array.isArray(value)) {
      value.forEach(visit);
      return;
    }
    if (!value || typeof value !== "object") return;
    const record = value as Record<string, unknown>;
    if (Array.isArray(record.claims)) {
      for (const claim of record.claims) {
        if (claim && typeof claim === "object") {
          const text = (claim as Record<string, unknown>).text;
          if (typeof text === "string" && text.trim() && !findings.includes(text.trim())) {
            findings.push(text.trim());
          }
        }
      }
    }
    for (const [key, item] of Object.entries(record)) {
      if (!["claims", "citations", "source_refs", "excerpt", "text"].includes(key)) visit(item);
    }
  };
  stages.filter((stage) => stage.pipeline === "document" && stage.status === "completed")
    .forEach((stage) => visit(stage.output));
  return findings;
}

function WorkflowGraph({
  stages,
  outcomes,
  activeStageIds,
  selectedStageId,
  onSelectStage,
}: {
  stages: PlanStage[];
  outcomes?: WorkflowStageOutcome[];
  activeStageIds: Set<string>;
  selectedStageId: string | null;
  onSelectStage: (stageId: string) => void;
}) {
  const layout = useMemo(() => {
    const depthMap = new Map<string, number>();
    const getDepth = (stage: PlanStage, visited = new Set<string>()): number => {
      if (depthMap.has(stage.stage_id)) return depthMap.get(stage.stage_id)!;
      if (visited.has(stage.stage_id) || stage.depends_on.length === 0) {
        depthMap.set(stage.stage_id, 0);
        return 0;
      }
      visited.add(stage.stage_id);
      let maxParent = 0;
      for (const depId of stage.depends_on) {
        const parent = stages.find((s) => s.stage_id === depId);
        if (parent) {
          maxParent = Math.max(maxParent, getDepth(parent, visited) + 1);
        }
      }
      depthMap.set(stage.stage_id, maxParent);
      return maxParent;
    };

    stages.forEach((s) => getDepth(s));

    const columns = new Map<number, PlanStage[]>();
    stages.forEach((s) => {
      const col = depthMap.get(s.stage_id) ?? 0;
      const list = columns.get(col) ?? [];
      list.push(s);
      columns.set(col, list);
    });

    const nodeW = 248;
    const nodeH = 116;
    const colGap = 72;
    const rowGap = 26;
    const padX = 24;
    const padY = 24;

    const positions = new Map<string, { x: number; y: number }>();
    const colIndices = [...columns.keys()].sort((a, b) => a - b);
    let maxRows = 1;
    colIndices.forEach((col) => {
      const list = columns.get(col) ?? [];
      maxRows = Math.max(maxRows, list.length);
    });

    const totalHeight = padY * 2 + maxRows * nodeH + Math.max(0, maxRows - 1) * rowGap;
    const totalWidth =
      padX * 2 + colIndices.length * nodeW + Math.max(0, colIndices.length - 1) * colGap;

    colIndices.forEach((col, cIdx) => {
      const list = columns.get(col) ?? [];
      const colHeight = list.length * nodeH + Math.max(0, list.length - 1) * rowGap;
      const startY = (totalHeight - colHeight) / 2;
      list.forEach((stage, rIdx) => {
        positions.set(stage.stage_id, {
          x: padX + cIdx * (nodeW + colGap),
          y: startY + rIdx * (nodeH + rowGap),
        });
      });
    });

    const edges: { from: string; to: string; d: string }[] = [];
    stages.forEach((stage) => {
      const target = positions.get(stage.stage_id);
      if (!target) return;
      stage.depends_on.forEach((depId) => {
        const source = positions.get(depId);
        if (!source) return;
        const x1 = source.x + nodeW;
        const y1 = source.y + nodeH / 2;
        const x2 = target.x;
        const y2 = target.y + nodeH / 2;
        const midX = (x1 + x2) / 2;
        edges.push({
          from: depId,
          to: stage.stage_id,
          d: `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`,
        });
      });
    });

    return { positions, edges, nodeW, nodeH, totalWidth, totalHeight };
  }, [stages]);

  return (
    <div className="dag-scroll-container">
      <div
        className="dag-canvas"
        style={{ width: layout.totalWidth, height: layout.totalHeight }}
        role="group"
        aria-label="Workflow execution graph"
      >
        <svg
          className="dag-edges"
          width={layout.totalWidth}
          height={layout.totalHeight}
          aria-hidden="true"
        >
          <defs>
            <marker
              id="dag-arrow"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="currentColor" />
            </marker>
          </defs>
          {layout.edges.map((edge) => {
            const targetOutcome = outcomes?.find((o) => o.stage_id === edge.to);
            const active = activeStageIds.has(edge.to);
            const edgeClass = active
              ? "dag-edge active"
              : targetOutcome?.status === "completed"
                ? "dag-edge completed"
                : targetOutcome?.status === "failed"
                  ? "dag-edge failed"
                  : "dag-edge";
            return (
              <path
                key={`${edge.from}->${edge.to}`}
                d={edge.d}
                className={edgeClass}
                markerEnd="url(#dag-arrow)"
              />
            );
          })}
        </svg>

        {stages.map((stage) => {
          const pos = layout.positions.get(stage.stage_id);
          if (!pos) return null;
          const outcome = outcomes?.find((o) => o.stage_id === stage.stage_id);
          const isRunning = activeStageIds.has(stage.stage_id);
          const statusLabel = isRunning ? "running" : (outcome?.status ?? "planned");
          const isSelected = selectedStageId === stage.stage_id;

          return (
            <button
              key={stage.stage_id}
              type="button"
              className={`dag-node dag-node-${stage.pipeline} dag-status-${statusLabel} ${isSelected ? "selected" : ""}`}
              style={{
                left: pos.x,
                top: pos.y,
                width: layout.nodeW,
                height: layout.nodeH,
              }}
              onClick={() => onSelectStage(stage.stage_id)}
            >
              <div className="dag-node-top">
                <PipelineBadge pipeline={stage.pipeline} />
                <span className={`dag-state-pill dag-state-${statusLabel}`}>
                  {isRunning && <span className="spinner" />}
                  {statusLabel}
                </span>
              </div>
              <code className="dag-node-id">{stage.stage_id}</code>
              <p className="dag-node-instruction">{stage.instruction}</p>
              <div className="dag-node-meta mono">
                {stage.document_ids.length > 0 && <span>{stage.document_ids.length} doc</span>}
                {stage.image_ids.length > 0 && <span>{stage.image_ids.length} img</span>}
                {stage.depends_on.length > 0 && <span>deps: {stage.depends_on.join(", ")}</span>}
                {stage.document_ids.length === 0 &&
                  stage.image_ids.length === 0 &&
                  stage.depends_on.length === 0 && <span>entry stage</span>}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function UnifiedWorkspace({
  documents,
  upload,
  uploading,
  removeDocument,
  runtimeSnapshot,
  detailedCaptureMode = "off",
  onCaptureConsumed,
  onSendCodeToCoding,
  onRecordSession,
}: {
  documents: DocumentInfo[];
  upload: (file?: File) => Promise<DocumentInfo | undefined>;
  uploading: boolean;
  removeDocument?: (documentId: string) => void;
  runtimeSnapshot: RuntimeSnapshot | null;
  detailedCaptureMode?: DetailedCaptureMode;
  onCaptureConsumed?: () => void;
  onSendCodeToCoding: (code: string, taskContext: string, files?: File[]) => void;
  onRecordSession: (record: Omit<SessionExecutionRecord, "id" | "timestamp">) => void;
}) {
  const [task, setTask] = useState("");
  const [draftHydrated, setDraftHydrated] = useState(false);
  const [selectedExample, setSelectedExample] = useState<ExampleTask | null>(null);
  const [documentIds, setDocumentIds] = useState<string[]>([]);
  const [imageItems, setImageItems] = useState<ImagePreviewItem[]>([]);
  const [codingFiles, setCodingFiles] = useState<File[]>([]);
  const [attachmentError, setAttachmentError] = useState("");
  const [docPickerOpen, setDocPickerOpen] = useState(false);
  const docPickerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!docPickerOpen) return;
    const onPointerDown = (event: MouseEvent) => {
      if (docPickerRef.current && !docPickerRef.current.contains(event.target as Node)) {
        setDocPickerOpen(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setDocPickerOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [docPickerOpen]);
  const [busyMode, setBusyMode] = useState<"" | "planning" | "executing">("");
  const [executionSubmitted, setExecutionSubmitted] = useState(false);
  const [error, setError] = useState("");
  const [proposed, setProposed] = useState<ProposedPlan | null>(null);
  const [runResult, setRunResult] = useState<WorkflowRunResult | null>(null);
  const [remoteStageOutcomes, setRemoteStageOutcomes] = useState<WorkflowStageOutcome[]>([]);
  const [selectedStageId, setSelectedStageId] = useState<string | null>(null);

  // Inline generated code inspection, editing, syntax validation & explicit execution
  const [editableCode, setEditableCode] = useState("");
  const [originalGeneratedCode, setOriginalGeneratedCode] = useState("");
  const [codeEdited, setCodeEdited] = useState(false);
  const [codeSyntaxState, setCodeSyntaxState] = useState<"initial" | "none" | "valid" | "invalid">(
    "initial",
  );
  const [originalCodeSyntaxState, setOriginalCodeSyntaxState] = useState<
    "initial" | "valid" | "invalid"
  >("initial");
  const [codeBusy, setCodeBusy] = useState<"" | "analyze" | "execute">("");
  const [codeExecResult, setCodeExecResult] = useState<CodingResult | null>(null);
  const [codeError, setCodeError] = useState("");
  const [copiedCode, setCopiedCode] = useState(false);
  const [captureDetails, setCaptureDetails] = useState(false);
  const draftPersistenceRef = useRef<{
    ready: boolean;
    busyMode: string;
    draft: UnifiedWorkspaceDraft;
  } | null>(null);
  draftPersistenceRef.current = {
    ready: draftHydrated,
    busyMode,
    draft: {
      task,
      documentIds,
      images: imageItems.map((item) => ({
        id: item.id,
        name: item.file.name,
        type: item.file.type,
        lastModified: item.file.lastModified,
        blob: item.file,
      })),
      codingFiles: codingFiles.map((file, idx) => ({
        id: `${file.name}-${file.lastModified}-${idx}`,
        name: file.name,
        type: file.type,
        lastModified: file.lastModified,
        blob: file,
      })),
    },
  };

  useEffect(() => {
    return () => {
      imageItems.forEach((item) => URL.revokeObjectURL(item.url));
    };
  }, [imageItems]);

  useEffect(() => {
    let alive = true;
    void loadUnifiedWorkspaceDraft()
      .then((draft) => {
        if (!alive || !draft) return;
        setTask(draft.task);
        setDocumentIds(draft.documentIds);
        setImageItems(
          draft.images.map((image) => ({
            id: image.id,
            file: new File([image.blob], image.name, {
              type: image.type,
              lastModified: image.lastModified,
            }),
            url: URL.createObjectURL(image.blob),
          })),
        );
        setCodingFiles(
          (draft.codingFiles ?? []).map(
            (cf) =>
              new File([cf.blob], cf.name, {
                type: cf.type,
                lastModified: cf.lastModified,
              }),
          ),
        );
      })
      .catch(() => {
        // Browser storage can be disabled; the workspace remains usable in memory.
      })
      .finally(() => {
        if (alive) setDraftHydrated(true);
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!draftHydrated || busyMode === "executing") return;
    const timer = window.setTimeout(() => {
      const current = draftPersistenceRef.current;
      if (!current) return;
      void saveUnifiedWorkspaceDraft(current.draft).catch(() => {
        // Keep editing available if IndexedDB is unavailable or full.
      });
    }, 250);
    return () => window.clearTimeout(timer);
  }, [task, documentIds, imageItems, codingFiles, draftHydrated, busyMode]);

  useEffect(() => {
    const flushDraft = () => {
      const current = draftPersistenceRef.current;
      if (current?.ready && current.busyMode !== "executing") {
        void saveUnifiedWorkspaceDraft(current.draft).catch(() => {
          // Preserve the current workflow if a best-effort unmount save fails.
        });
      }
    };
    window.addEventListener("pagehide", flushDraft);
    return () => {
      window.removeEventListener("pagehide", flushDraft);
      flushDraft();
    };
  }, []);

  useEffect(() => {
    let alive = true;
    const planId = rememberedWorkflowIds()[0];
    if (!planId) return;
    void api.getWorkflowExecution(planId).then((snapshot) => {
      if (!alive) return;
      setProposed(restoreWorkflowSnapshot(snapshot));
      setRemoteStageOutcomes(snapshot.stages);
      setRunResult(snapshot.result);
      setBusyMode(snapshot.status === "running" ? "executing" : "");
      setExecutionSubmitted(snapshot.status === "running");
      const selected = snapshot.stages.find((stage) => stage.status === "failed" || stage.status === "running");
      setSelectedStageId(
        selected?.stage_id ?? snapshot.plan.stages[snapshot.plan.stages.length - 1]?.stage_id ?? null,
      );
    }).catch(() => {
      // A stale tab-local ID can happen after the short-lived backend registry expires.
    });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!executionSubmitted || busyMode !== "executing" || !proposed?.plan_id || runResult) return;
    let alive = true;
    const poll = async () => {
      try {
        const snapshot = await api.getWorkflowExecution(proposed.plan_id);
        if (!alive) return;
        setRemoteStageOutcomes(snapshot.stages);
        if (snapshot.result) {
          setRunResult(snapshot.result);
          setBusyMode("");
          setExecutionSubmitted(false);
          setSelectedStageId(
            snapshot.stages.find((stage) => stage.status === "failed")?.stage_id ??
              snapshot.plan.stages[snapshot.plan.stages.length - 1]?.stage_id ?? null,
          );
        }
      } catch {
        // Brief reconnect failures should not clear the active execution state.
      }
    };
    void poll();
    const interval = window.setInterval(() => void poll(), 1500);
    return () => {
      alive = false;
      window.clearInterval(interval);
    };
  }, [busyMode, executionSubmitted, proposed?.plan_id, runResult]);

  const activeStageIds = useMemo(() => {
    const set = new Set<string>();
    if (runtimeSnapshot?.status === "available") {
      runtimeSnapshot.activity.workflow_stages.forEach((s) => set.add(s.stage_id));
    }
    return set;
  }, [runtimeSnapshot]);

  const currentStep = useMemo(() => {
    if (runResult) return 5;
    if (busyMode === "executing") return 4;
    if (proposed) return 2;
    if (documentIds.length > 0 || imageItems.length > 0 || codingFiles.length > 0) return 1;
    return 0;
  }, [runResult, busyMode, proposed, documentIds.length, imageItems.length, codingFiles.length]);

  const codingStageOutcome = useMemo(() => {
    if (!runResult) return null;
    return (
      runResult.stages.find(
        (stage) =>
          stage.pipeline === "coding" &&
          (extractGeneratedCode(stage.output) !== null ||
            extractGeneratedCode(stage.error_details) !== null),
      ) ?? null
    );
  }, [runResult]);

  const generatedCodeDiagnostics = useMemo(() => {
    const details = asRecord(codingStageOutcome?.error_details);
    return Array.isArray(details?.diagnostics)
      ? details.diagnostics.filter((item): item is string => typeof item === "string")
      : [];
  }, [codingStageOutcome]);

  // Keep code available when generation succeeds even if syntax validation fails.
  useEffect(() => {
    const code = codingStageOutcome
      ? extractGeneratedCode(codingStageOutcome.output) ??
        extractGeneratedCode(codingStageOutcome.error_details)
      : null;
    if (code) {
      const output = asRecord(codingStageOutcome?.output);
      const details = asRecord(codingStageOutcome?.error_details);
      const validationStatus =
        output?.validation_status === "valid" || details?.validation_status === "valid"
          ? "valid"
          : output?.validation_status === "invalid" || details?.validation_status === "invalid"
            ? "invalid"
            : "initial";
      setEditableCode(code);
      setOriginalGeneratedCode(code);
      setCodeEdited(false);
      setOriginalCodeSyntaxState(validationStatus);
      setCodeSyntaxState(validationStatus);
      setCodeExecResult(null);
      setCodeError("");
    } else {
      setEditableCode("");
      setOriginalGeneratedCode("");
      setCodeEdited(false);
      setOriginalCodeSyntaxState("initial");
      setCodeSyntaxState("initial");
      setCodeExecResult(null);
      setCodeError("");
    }
  }, [codingStageOutcome]);

  function toggleDocument(docId: string) {
    setDocumentIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  }

  function addImages(files: FileList | null) {
    if (!files || files.length === 0) return;
    const existingFiles = imageItems.map((item) => item.file);
    const { files: merged, error: imgError } = mergeVisionImages(existingFiles, Array.from(files));
    setAttachmentError(imgError);
    if (imgError) return;
    const added = merged.slice(existingFiles.length);
    const additions: ImagePreviewItem[] = added.map((file, idx) => ({
      id: `${file.name}-${file.size}-${Date.now()}-${idx}`,
      file,
      url: URL.createObjectURL(file),
    }));
    setImageItems((prev) => [...prev, ...additions]);
  }

  function addCodingFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    const { files: merged, error: cfError } = mergeCodingFiles(codingFiles, Array.from(files));
    setAttachmentError(cfError);
    if (!cfError) {
      setCodingFiles(merged);
    }
  }

  function removeCodingFile(filename: string) {
    setAttachmentError("");
    setCodingFiles((prev) => prev.filter((file) => file.name !== filename));
  }

  function removeImage(id: string) {
    setImageItems((prev) => {
      const target = prev.find((item) => item.id === id);
      if (target) URL.revokeObjectURL(target.url);
      return prev.filter((item) => item.id !== id);
    });
  }

  async function uploadPdf(file?: File) {
    if (!file || uploading || Boolean(busyMode)) return;
    if (file.type !== "application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) {
      setError("Choose a PDF file to upload.");
      return;
    }
    setError("");
    const created = await upload(file);
    if (created) {
      setDocumentIds((ids) =>
        ids.includes(created.document_id) ? ids : [...ids, created.document_id],
      );
    }
  }

  async function proposePlan(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!task.trim()) return;
    setBusyMode("planning");
    setError("");
    setProposed(null);
    setRunResult(null);
    setSelectedStageId(null);
    try {
      const plan = await api.createWorkflowPlan(
        task.trim(),
        documentIds,
        imageItems.map((item) => item.file),
        codingFiles,
      );
      setProposed(plan);
      setSelectedStageId(plan.plan.stages[0]?.stage_id ?? null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Plan generation failed.");
    } finally {
      setBusyMode("");
    }
  }

  async function startFreshTask() {
    if (busyMode || executionSubmitted) return;
    setTask("");
    setSelectedExample(null);
    setDocumentIds([]);
    setImageItems([]);
    setCodingFiles([]);
    setAttachmentError("");
    setProposed(null);
    setRunResult(null);
    setRemoteStageOutcomes([]);
    setSelectedStageId(null);
    setError("");
    forgetRememberedWorkflows();
    try {
      await clearUnifiedWorkspaceDraft();
    } catch {
      // The new task is still cleared in the current workspace when storage is unavailable.
    }
  }

  async function approveAndExecute() {
    if (!proposed) return;
    const capture = captureDetails;
    setCaptureDetails(false);
    let submitted = false;
    setBusyMode("executing");
    setError("");
    try {
      await api.approve(proposed.approval_id);
      rememberWorkflow(proposed.plan_id);
      submitted = true;
      setExecutionSubmitted(true);
      const outcome = await api.executeWorkflowPlan(proposed.plan_id, capture);
      setRunResult(outcome);
      setRemoteStageOutcomes(outcome.stages);
      setBusyMode("");
      setExecutionSubmitted(false);
      const failedStage = outcome.stages.find((s) => s.status === "failed");
      setSelectedStageId(
        failedStage?.stage_id ?? outcome.stages[outcome.stages.length - 1]?.stage_id ?? null,
      );

      onRecordSession({
        workspace: "unified",
        category: "workflow",
        title: proposed.plan.summary || "Unified Workflow execution",
        status: outcome.status === "cancelled" ? "failed" : outcome.status,
        summary: `${outcome.stages.length} stage(s): ${outcome.stages.map((s) => `${s.pipeline} (${s.status})`).join(" → ")}`,
        request_id: outcome.execution_id ?? outcome.inference_trace[0]?.request_id ?? null,
        model_trace: outcome.inference_trace,
        stages: outcome.stages,
        sourceDocuments: documents.filter((document) => documentIds.includes(document.document_id)),
      });
    } catch (cause) {
      const msg = cause instanceof Error ? cause.message : "Workflow execution failed.";
      setError(msg);
      onRecordSession({
        workspace: "unified",
        category: "workflow",
        title: proposed.plan.summary || "Unified Workflow execution",
        status: "failed",
        summary: msg,
        model_trace: [],
      });
    } finally {
      if (!submitted) {
        setBusyMode("");
        setExecutionSubmitted(false);
      }
      onCaptureConsumed?.();
    }
  }

  async function cancelWorkflow() {
    if (!proposed) return;
    try {
      const snapshot = await api.cancelWorkflowExecution(proposed.plan_id);
      setRemoteStageOutcomes(snapshot.stages);
      if (snapshot.result) setRunResult(snapshot.result);
      setExecutionSubmitted(false);
      setBusyMode("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The workflow could not be cancelled.");
    }
  }

  function handleEditableCodeChange(next: string) {
    setEditableCode(next);
    const edited = next !== originalGeneratedCode;
    setCodeEdited(edited);
    setCodeSyntaxState(edited ? "none" : originalCodeSyntaxState);
    setCodeExecResult(null);
    setCodeError("");
  }

  async function validateWorkflowCode() {
    if (!editableCode.trim() || codeBusy) return;
    setCodeBusy("analyze");
    setCodeError("");
    try {
      const res = await api.runCodingTask("analyze", editableCode, task);
      setCodeExecResult(res);
      setCodeSyntaxState(res.status === "completed" ? "valid" : "invalid");
    } catch (cause) {
      setCodeError(cause instanceof Error ? cause.message : "Syntax validation failed.");
      setCodeSyntaxState("invalid");
    } finally {
      setCodeBusy("");
    }
  }

  async function runWorkflowCode() {
    if (!editableCode.trim() || codeBusy) return;
    if (codeSyntaxState !== "valid") {
      setCodeError("Run Code is available after syntax validation passes.");
      return;
    }
    setCodeBusy("execute");
    setCodeError("");
    try {
      const encodedFiles =
        codingFiles.length > 0 ? await encodeCodingFiles(codingFiles) : undefined;
      const res = await api.runCodingTask("execute", editableCode, task, encodedFiles);
      setCodeExecResult(res);
      onRecordSession({
        workspace: "unified",
        category: "coding",
        title: "Workflow script · explicit execution",
        status: res.status,
        summary: `Executed in isolated sandbox (exit ${res.exit_code ?? "n/a"})`,
        request_id: res.model_trace[0]?.request_id ?? null,
        model_trace: res.model_trace,
      });
    } catch (cause) {
      const msg = cause instanceof Error ? cause.message : "Code execution failed.";
      setCodeError(msg);
      onRecordSession({
        workspace: "unified",
        category: "coding",
        title: "Workflow script · explicit execution",
        status: "failed",
        summary: msg,
        model_trace: [],
      });
    } finally {
      setCodeBusy("");
    }
  }

  function copyScript() {
    if (navigator.clipboard && editableCode) {
      void navigator.clipboard.writeText(editableCode).then(() => {
        setCopiedCode(true);
        window.setTimeout(() => setCopiedCode(false), 1800);
      });
    }
  }

  function downloadPyScript() {
    if (!editableCode) return;
    const blob = new Blob([editableCode], { type: "text/x-python;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "sovereign_workflow_script.py";
    anchor.click();
    URL.revokeObjectURL(url);
  }

  const selectedStagePlan = proposed?.plan.stages.find((s) => s.stage_id === selectedStageId) ?? null;
  const selectedStageOutcome = (runResult?.stages ?? remoteStageOutcomes).find(
    (stage) => stage.stage_id === selectedStageId,
  ) ?? null;
  const finalResultRecord = asRecord(runResult?.final_result) ?? {};
  const reportDocuments = documents.filter((document) => documentIds.includes(document.document_id));
  const reportSubject = reportDocuments.map((document) => document.filename).join(", ") || "Workflow analysis";
  const sourceRefs = useMemo(() => extractSourceRefs(runResult?.final_result), [runResult]);
  const hasFinalContent = Boolean(
    runResult &&
      runResult.status === "completed" &&
      runResult.final_result !== null &&
      runResult.final_result !== undefined &&
      (typeof runResult.final_result !== "object" ||
        Object.keys(runResult.final_result as Record<string, unknown>).length > 0),
  );
  const failureSummary = useMemo(() => {
    if (!runResult || runResult.status === "completed") return null;
    const failedStage = runResult.stages.find(
      (stage) => stage.status === "failed" || stage.status === "cancelled",
    );
    const resultRecord = asRecord(runResult.final_result);
    const code = failedStage?.error_code ?? resultRecord?.error_code;
    const message = failedStage?.error_message ?? resultRecord?.message;
    const hasGeneratedCode = Boolean(
      extractGeneratedCode(failedStage?.output) ??
        extractGeneratedCode(failedStage?.error_details),
    );
    return {
      stage: failedStage?.pipeline ?? "workflow",
      message:
        code === "coding_output_invalid"
          ? hasGeneratedCode
            ? "Python code was generated but failed syntax validation. Review and edit the code below, then validate it before running."
            : "Code generation did not produce usable Python source."
          : typeof message === "string" && message.trim()
            ? message
            : "The workflow stopped before all planned stages could complete.",
      code: typeof code === "string" ? code : "workflow_failed",
      completedStages: runResult.stages.filter((stage) => stage.status === "completed"),
      cancelled: runResult.status === "cancelled",
    };
  }, [runResult]);
  const visibleCodeDiagnostics =
    codeExecResult?.operation === "analyze"
      ? codeExecResult.diagnostics
      : generatedCodeDiagnostics;

  const missingDocReminder =
    selectedExample?.needs === "document" && documentIds.length === 0;
  const missingImageReminder =
    selectedExample?.needs === "image" && imageItems.length === 0;

  return (
    <div className="unified-workspace">
      {/* Lifecycle Progress Bar */}
      <ol className="workflow-stepper" aria-label="Workflow steps">
        {WORKFLOW_STEPS.map((label, index) => {
          const completed =
            index < currentStep || (runResult?.status === "completed" && index === 5);
          const current = index === currentStep;
          return (
            <li
              key={label}
              className={`stepper-step ${completed ? "completed" : ""} ${current ? "current" : ""}`}
            >
              <span className="stepper-index mono">
                {completed ? <IconCheck size={11} /> : `0${index + 1}`}
              </span>
              <span className="stepper-label">{label}</span>
            </li>
          );
        })}
      </ol>

      {/* Composer + Attachments Split */}
      <form className="unified-composer-grid" onSubmit={(event) => void proposePlan(event)}>
        <div className="composer-primary">
          <div className="section-head">
            <div>
              <span className="eyebrow-label">Unified AI Execution Workspace</span>
              <h2>Describe your task</h2>
            </div>
          </div>

          <p className="composer-intro">
            SovereignAI organises the steps needed to complete your task. Review the proposed steps
            before approving execution.
          </p>

          <label className="field">
            <span className="field-label">Task description</span>
            <textarea
              className="textarea composer-textarea"
              required
              minLength={3}
              maxLength={4000}
              value={task}
              disabled={Boolean(busyMode) || !draftHydrated}
              onChange={(event) => {
                setTask(event.target.value);
                if (selectedExample && event.target.value !== selectedExample.prompt) {
                  setSelectedExample(null);
                }
              }}
              placeholder="Describe what you want SovereignAI to analyse, inspect, compare, or generate…"
            />
          </label>

          {/* Selectable Example Tasks */}
          <div className="example-tasks">
            <span className="example-tasks-label">Try an example task:</span>
            <div className="example-chip-row">
              {EXAMPLE_TASKS.map((example) => (
                <button
                  key={example.label}
                  type="button"
                  className={`example-chip ${selectedExample?.label === example.label ? "active" : ""}`}
                  disabled={Boolean(busyMode) || !draftHydrated}
                  onClick={() => {
                    setTask(example.prompt);
                    setSelectedExample(example);
                  }}
                >
                  {example.label}
                </button>
              ))}
            </div>
          </div>

          {(missingDocReminder || missingImageReminder) && (
            <div className="notice-banner notice-info" role="status">
              <IconAlert size={15} />
              <span>
                {missingDocReminder
                  ? "This example needs a PDF document. Upload or select a document on the right before creating the plan."
                  : "This example needs an image. Add a PNG, JPEG, or TIFF image on the right before creating the plan."}
              </span>
            </div>
          )}

          <div className="composer-boundaries">
            <span>Generated code is never run automatically. Review it before choosing to execute it.</span>
          </div>

          <div className="composer-submit-bar">
            <span className="mono muted-text">
              {documentIds.length} document{documentIds.length === 1 ? "" : "s"} ·{" "}
              {imageItems.length} image{imageItems.length === 1 ? "" : "s"} ·{" "}
              {codingFiles.length} data file{codingFiles.length === 1 ? "" : "s"} attached
            </span>
            <div className="workflow-code-btn-group">
              <button
                type="button"
                className="btn btn-secondary"
                disabled={Boolean(busyMode) || !draftHydrated}
                onClick={() => void startFreshTask()}
              >
                Start fresh task
              </button>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={Boolean(busyMode) || uploading || !draftHydrated || task.trim().length < 3}
              >
                {busyMode === "planning" ? (
                  <>
                    <span className="spinner" />
                    <span>Building execution plan…</span>
                  </>
                ) : (
                  <>
                    <IconWorkflow size={15} />
                    <span>Create Execution Plan</span>
                    <IconArrowRight size={15} />
                  </>
                )}
              </button>
            </div>
          </div>
        </div>

        {/* Inputs & Attachments Panel */}
        <aside className="composer-attachments">
          <div className="attachment-block">
            <div className="attachment-head">
              <div className="attachment-title">
                <IconDocument size={14} />
                <strong>Documents</strong>
              </div>
              <label
                className={`btn btn-secondary btn-sm upload-inline-btn ${uploading || busyMode || !draftHydrated ? "disabled" : ""}`}
              >
                <IconUpload size={13} />
                <span>{uploading ? "Uploading…" : "Upload PDF"}</span>
                <input
                  type="file"
                  accept="application/pdf,.pdf"
                  disabled={uploading || Boolean(busyMode) || !draftHydrated}
                  onChange={(event) => {
                    void uploadPdf(event.target.files?.[0]);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
            </div>

            {uploading && (
              <div className="inline-working">
                <span className="spinner" />
                <span>Uploading and processing PDF…</span>
              </div>
            )}

            {documents.length === 0 ? (
              <p className="attachment-empty">
                No documents uploaded yet. Upload a PDF above or add files in Document Intelligence.
              </p>
            ) : (
              <div className="doc-selector" ref={docPickerRef}>
                <button
                  type="button"
                  className={`doc-selector-trigger ${docPickerOpen ? "open" : ""}`}
                  aria-expanded={docPickerOpen}
                  aria-haspopup="listbox"
                  disabled={uploading || Boolean(busyMode) || !draftHydrated}
                  onClick={() => setDocPickerOpen((open) => !open)}
                >
                  <span className="doc-selector-label">
                    Documents ({documentIds.length} selected)
                  </span>
                  <span className="doc-selector-meta mono">
                    {documents.length} available
                    <span className="doc-selector-caret" aria-hidden="true">
                      {docPickerOpen ? "▴" : "▾"}
                    </span>
                  </span>
                </button>

                {!docPickerOpen && reportDocuments.length > 0 && (
                  <div className="selected-doc-chips">
                    {reportDocuments.map((doc) => (
                      <span
                        key={doc.document_id}
                        className="selected-doc-chip"
                        title={doc.filename}
                      >
                        <span className="selected-doc-chip-name">{doc.filename}</span>
                        <span className="mono muted-text">{doc.page_count}p</span>
                        <button
                          type="button"
                          className="icon-btn"
                          disabled={Boolean(busyMode)}
                          onClick={() => toggleDocument(doc.document_id)}
                          aria-label={`Deselect ${doc.filename}`}
                        >
                          <IconClose size={11} />
                        </button>
                      </span>
                    ))}
                  </div>
                )}

                {docPickerOpen && (
                  <div className="doc-selector-popover" role="dialog" aria-label="Select documents">
                    <div className="doc-selector-list" role="group" aria-label="Available documents">
                      {documents.map((doc) => {
                        const checked = documentIds.includes(doc.document_id);
                        return (
                          <div
                            key={doc.document_id}
                            className={`doc-selector-row ${checked ? "selected" : ""}`}
                          >
                            <label
                              className="doc-selector-option filename-tooltip-host"
                              title={doc.filename}
                              data-fullname={doc.filename}
                            >
                              <input
                                type="checkbox"
                                checked={checked}
                                disabled={uploading || Boolean(busyMode) || !draftHydrated}
                                onChange={() => toggleDocument(doc.document_id)}
                                aria-label={`Attach ${doc.filename}`}
                              />
                              <span className="doc-check-name">{doc.filename}</span>
                              <span className="doc-check-pages mono">{doc.page_count}p</span>
                            </label>
                            {removeDocument && (
                              <button
                                type="button"
                                className="icon-btn doc-delete-btn"
                                disabled={uploading || Boolean(busyMode)}
                                title={`Delete ${doc.filename}`}
                                aria-label={`Delete ${doc.filename}`}
                                onClick={() => removeDocument(doc.document_id)}
                              >
                                <IconTrash size={13} />
                              </button>
                            )}
                          </div>
                        );
                      })}
                    </div>
                    <div className="doc-selector-footer">
                      <span className="mono muted-text">
                        {documentIds.length} of {documents.length} selected
                      </span>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() => setDocPickerOpen(false)}
                      >
                        Done
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="attachment-block">
            <div className="attachment-head">
              <div className="attachment-title">
                <IconVision size={14} />
                <strong>Images ({imageItems.length}/{MAX_VISION_IMAGES})</strong>
              </div>
              <label
                className={`btn btn-secondary btn-sm upload-inline-btn ${busyMode || !draftHydrated ? "disabled" : ""}`}
              >
                <IconUpload size={13} />
                <span>Add images</span>
                <input
                  type="file"
                  multiple
                  accept="image/png,.png,image/jpeg,.jpg,.jpeg,image/tiff,.tif,.tiff"
                  disabled={Boolean(busyMode) || !draftHydrated}
                  onChange={(event) => {
                    addImages(event.target.files);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
            </div>

            {imageItems.length === 0 ? (
              <p className="attachment-empty">
                Attach PNG, JPEG, or TIFF images for visual analysis. Observations remain unverified
                model output.
              </p>
            ) : (
              <div className="image-preview-grid">
                {imageItems.map((item) => (
                  <div className="image-thumb-card" key={item.id}>
                    <img src={item.url} alt={item.file.name} />
                    <div className="image-thumb-footer">
                      <span title={item.file.name}>{item.file.name}</span>
                      <button
                        type="button"
                        className="icon-btn"
                        onClick={() => removeImage(item.id)}
                        disabled={Boolean(busyMode)}
                        aria-label={`Remove ${item.file.name}`}
                      >
                        <IconClose size={12} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="attachment-block">
            <div className="attachment-head">
              <div className="attachment-title">
                <IconCode size={14} />
                <strong>Coding Input Files</strong>
              </div>
              <label
                className={`btn btn-secondary btn-sm upload-inline-btn ${
                  busyMode || !draftHydrated || codingFiles.length >= MAX_CODING_FILES
                    ? "disabled"
                    : ""
                }`}
              >
                <IconUpload size={13} />
                <span>Add CSV / JSON</span>
                <input
                  type="file"
                  multiple
                  accept=".csv,.json,text/csv,application/json"
                  disabled={
                    Boolean(busyMode) ||
                    !draftHydrated ||
                    codingFiles.length >= MAX_CODING_FILES
                  }
                  onChange={(event) => {
                    addCodingFiles(event.target.files);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
            </div>

            {attachmentError && (
              <div className="notice-banner notice-danger" role="alert">
                <IconAlert size={14} />
                <span>{attachmentError}</span>
              </div>
            )}

            {codingFiles.length === 0 ? (
              <p className="attachment-empty">
                Optional CSV or JSON files (up to {MAX_CODING_FILES} files, 8 MiB combined). Sent
                as previews during code generation and retained locally for explicit execution.
              </p>
            ) : (
              <div className="doc-check-list" role="list" aria-label="Attached coding input files">
                {codingFiles.map((file) => (
                  <div
                    key={file.name}
                    role="listitem"
                    className="doc-check-item selected filename-tooltip-host"
                    title={file.name}
                    data-fullname={file.name}
                  >
                    <span className="badge badge-neutral mono">
                      {codingFileTypeLabel(file.name)}
                    </span>
                    <span className="doc-check-name">{file.name}</span>
                    <span className="doc-check-pages mono">{formatBytes(file.size)}</span>
                    <button
                      type="button"
                      className="icon-btn"
                      onClick={() => removeCodingFile(file.name)}
                      disabled={Boolean(busyMode)}
                      aria-label={`Remove ${file.name}`}
                    >
                      <IconClose size={12} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </aside>
      </form>

      {error && (
        <div className="notice-banner notice-danger" role="alert">
          <IconAlert size={16} />
          <div>
            <strong>Workflow error:</strong> {error}
          </div>
        </div>
      )}

      {/* Workflow Graph & Human Approval Review */}
      {proposed && (
        <section className="workflow-graph-panel" aria-live="polite">
          <div className="workflow-graph-header">
            <div>
              <div className="workflow-meta-pills">
                <span className="eyebrow-label">Review Plan</span>
                <span className="badge badge-neutral mono">
                  Expires in {proposed.expires_in_seconds}s
                </span>
              </div>
              <h3>{proposed.plan.summary}</h3>
            </div>

            {!runResult && busyMode !== "executing" && (
              <div className="workflow-code-btn-group">
                <label className="diagnostics-enable-option">
                  <input
                    type="checkbox"
                    checked={captureDetails || detailedCaptureMode === "always" || detailedCaptureMode === "next"}
                    disabled={Boolean(busyMode) || detailedCaptureMode === "always" || detailedCaptureMode === "next"}
                    onChange={(event) => setCaptureDetails(event.target.checked)}
                  />
                  <span>
                    {detailedCaptureMode === "always"
                      ? "Detailed execution capture enabled globally (Settings)"
                      : detailedCaptureMode === "next"
                        ? "Detailed execution capture armed for next run (Settings)"
                        : "Capture detailed execution for next run"}
                  </span>
                </label>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={Boolean(busyMode)}
                  onClick={() => void approveAndExecute()}
                >
                  <>
                    <IconLock size={14} />
                    <span>Approve Plan &amp; Execute</span>
                    <IconPlay size={14} />
                  </>
                </button>
              </div>
            )}
            {!runResult && busyMode === "executing" && !executionSubmitted && (
              <span className="badge badge-neutral">Starting approved workflow…</span>
            )}
            {!runResult && busyMode === "executing" && executionSubmitted && (
              <button type="button" className="btn btn-secondary" onClick={() => void cancelWorkflow()}>
                Cancel workflow
              </button>
            )}
          </div>

          <WorkflowGraph
            stages={proposed.plan.stages}
            outcomes={runResult?.stages ?? remoteStageOutcomes}
            activeStageIds={activeStageIds}
            selectedStageId={selectedStageId}
            onSelectStage={setSelectedStageId}
          />

          {/* Selected Stage Detail Inspector */}
          {selectedStagePlan && (
            <div className="stage-inspector">
              <div className="stage-inspector-head">
                <div className="stage-inspector-title">
                  <PipelineBadge pipeline={selectedStagePlan.pipeline} />
                  <code className="mono">{selectedStagePlan.stage_id}</code>
                  {selectedStageOutcome && <StageStatusBadge status={selectedStageOutcome.status} />}
                </div>
                <span className="mono muted-text">
                  Depends on: {selectedStagePlan.depends_on.join(", ") || "none"}
                </span>
              </div>
              <p className="stage-inspector-desc">{selectedStagePlan.instruction}</p>

              {selectedStageOutcome?.error_message && (
                <details className="trace-accordion workflow-error-details">
                  <summary className="details-summary">Technical stage error details</summary>
                  <div className="notice-banner notice-danger">
                    <IconAlert size={15} />
                    <div>
                      <strong>{selectedStageOutcome.error_code ?? "Stage failed"}:</strong>{" "}
                      {selectedStageOutcome.error_message}
                    </div>
                  </div>
                </details>
              )}

              {selectedStageOutcome?.output !== undefined && (
                <details>
                  <summary className="details-summary">Inspect stage output</summary>
                  <pre className="code-block">
                    {JSON.stringify(selectedStageOutcome.output, null, 2)}
                  </pre>
                </details>
              )}
            </div>
          )}

          {!runResult && (
            <div className="notice-banner notice-info">
              <IconLock size={15} />
              <div>
                Approving runs this exact reviewed plan. Generated code is never run automatically.
                Review it before choosing to execute it.
              </div>
            </div>
          )}
        </section>
      )}

      {/* Generated Code Panel (Inspect, Edit, Copy, Download .py, Validate, Explicit Run Code) */}
      {editableCode && (
        <section className="panel-section workflow-code-panel" aria-live="polite">
          <div className="section-head">
            <div>
              <span className="eyebrow-label">Generated Python Script</span>
              <h3>Review &amp; run generated code</h3>
            </div>
            <div className="coding-state-badges">
              <span className="badge badge-info">
                {codeEdited ? "Edited" : "Generated (not executed)"}
              </span>
              <span
                className={`badge ${
                  codeSyntaxState === "valid"
                    ? "badge-success"
                    : codeSyntaxState === "invalid"
                      ? "badge-danger"
                      : "badge-warning"
                }`}
              >
                {codeSyntaxState === "valid"
                  ? "Syntax valid"
                  : codeSyntaxState === "invalid"
                    ? "Syntax invalid"
                    : codeSyntaxState === "none"
                      ? "Revalidation required"
                      : "Syntax validation pending"}
              </span>
            </div>
          </div>

          <textarea
            className="code-block workflow-code-editor mono"
            aria-label="Generated Python script editor"
            value={editableCode}
            spellCheck={false}
            disabled={Boolean(codeBusy)}
            onChange={(event) => handleEditableCodeChange(event.target.value)}
          />

          <div className="workflow-code-actions">
            <div className="workflow-code-btn-group">
              <button type="button" className="btn btn-ghost btn-sm" onClick={copyScript}>
                <IconCopy size={13} />
                <span>{copiedCode ? "Copied" : "Copy"}</span>
              </button>
              <button type="button" className="btn btn-ghost btn-sm" onClick={downloadPyScript}>
                <IconDownload size={13} />
                <span>Download .py</span>
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onSendCodeToCoding(editableCode, task, codingFiles)}
              >
                <IconCode size={13} />
                <span>Open in Coding Workspace</span>
              </button>
            </div>

            <div className="workflow-code-btn-group">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={Boolean(codeBusy) || !editableCode.trim()}
                onClick={() => void validateWorkflowCode()}
              >
                {codeBusy === "analyze" ? <span className="spinner" /> : <IconCheck size={13} />}
                <span>Validate Syntax</span>
              </button>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={
                  Boolean(codeBusy) ||
                  !editableCode.trim() ||
                  codeSyntaxState !== "valid"
                }
                title={
                  codeSyntaxState !== "valid"
                    ? "Validate this Python script and resolve syntax errors before executing it"
                    : "Run this script explicitly in the isolated sandbox"
                }
                onClick={() => void runWorkflowCode()}
              >
                {codeBusy === "execute" ? <span className="spinner" /> : <IconPlay size={13} />}
                <span>Run Code</span>
              </button>
            </div>
          </div>

          {codeSyntaxState === "invalid" && (
            <div className="notice-banner notice-danger" role="status">
              <IconAlert size={15} />
              <div>
                <strong>Code was generated, but syntax validation failed.</strong>
                {visibleCodeDiagnostics.length > 0 && (
                  <ul className="diagnostics-list mono">
                    {visibleCodeDiagnostics
                      .filter((diagnostic) => diagnostic !== "Python syntax is valid.")
                      .map((diagnostic, index) => <li key={index}>{diagnostic}</li>)}
                  </ul>
                )}
              </div>
            </div>
          )}
          {codeSyntaxState === "none" && codeEdited && (
            <div className="notice-banner notice-warning" role="status">
              <IconAlert size={15} />
              <span>Code has changed. Validate syntax again before running it.</span>
            </div>
          )}

          {codeError && (
            <div className="notice-banner notice-danger" role="alert">
              <IconAlert size={15} />
              <span>{codeError}</span>
            </div>
          )}

          {codeExecResult && (
            <div className="workflow-code-output">
              <div className="console-badges">
                <IconTerminal size={14} />
                <span className="badge badge-neutral mono">{codeExecResult.operation}</span>
                <StageStatusBadge status={codeExecResult.status} />
                {codeExecResult.exit_code !== null && (
                  <span
                    className={`badge mono ${
                      codeExecResult.exit_code === 0 ? "badge-success" : "badge-danger"
                    }`}
                  >
                    exit {codeExecResult.exit_code}
                  </span>
                )}
              </div>
              {codeExecResult.diagnostics.length > 0 && (
                <ul className="diagnostics-list mono">
                  {codeExecResult.diagnostics.map((d, i) => (
                    <li key={i}>{d}</li>
                  ))}
                </ul>
              )}
              {codeExecResult.stdout && (
                <div className="console-block">
                  <span className="meta-label">Standard Output (stdout)</span>
                  <pre className="code-block terminal-stdout">{codeExecResult.stdout}</pre>
                </div>
              )}
              {codeExecResult.stderr && (
                <div className="console-block">
                  <span className="meta-label">Standard Error (stderr)</span>
                  <pre className="code-block terminal-stderr">{codeExecResult.stderr}</pre>
                </div>
              )}
              {codeExecResult.output_files && codeExecResult.output_files.length > 0 && (
                <div className="console-block">
                  <span className="meta-label">
                    Generated Output Files ({codeExecResult.output_files.length})
                  </span>
                  <ul className="coding-output-list">
                    {codeExecResult.output_files.map((outFile) => (
                      <li className="coding-output-row" key={outFile.filename}>
                        <div className="coding-output-meta">
                          <span className="badge badge-info mono">
                            {codingFileTypeLabel(outFile.filename)}
                          </span>
                          <code className="mono">{outFile.filename}</code>
                          <span className="mono muted-text">
                            {formatBytes(decodedBase64Size(outFile.content_base64))}
                          </span>
                        </div>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => downloadCodingOutputFile(outFile)}
                        >
                          <IconDownload size={13} />
                          <span>Download</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              {codeExecResult.operation === "execute" &&
                !codeExecResult.stdout &&
                !codeExecResult.stderr &&
                !(codeExecResult.output_files && codeExecResult.output_files.length > 0) && (
                  <p className="empty-inline mono">
                    Process finished with exit code {codeExecResult.exit_code ?? "n/a"} and no
                    output.
                  </p>
                )}
            </div>
          )}
        </section>
      )}

      {/* Execution Results (Full-Width Primary) + Collapsible Model Orchestration Trace Below */}
      {runResult && (
        <div className="workflow-results-stack">
          <section className="panel-section workflow-final-result-card">
            <div className="section-head">
              <div>
                <span className="eyebrow-label">Final Result</span>
                <h3>Workflow Analysis</h3>
              </div>
              <StageStatusBadge status={runResult.status} />
            </div>

            {hasFinalContent && (
              <div className="workflow-export-bar">
                <ReportExportActions
                  title={proposed?.plan.summary || "Unified Workflow Results"}
                  content={reportText({
                    subject: reportSubject,
                    executiveSummary:
                      typeof finalResultRecord.result === "string"
                        ? finalResultRecord.result
                        : undefined,
                    findings: collectDocumentFindings(runResult.stages),
                    structuredAnalysis: {
                      key_metrics: finalResultRecord.key_metrics ?? finalResultRecord.metrics,
                      comparisons: finalResultRecord.comparisons,
                      calculations: finalResultRecord.calculations,
                      findings: finalResultRecord.findings,
                    },
                    citations: reportCitations(
                      finalResultRecord.citations,
                      sourceNameByDocumentId(reportDocuments),
                    ),
                  })}
                />
                {editableCode.trim() && (
                  <button type="button" className="btn btn-secondary btn-sm" onClick={downloadPyScript}>
                    <IconDownload size={13} /><span>Download code (.py)</span>
                  </button>
                )}
              </div>
            )}

            {runResult.status !== "completed" && failureSummary ? (
              <div className="workflow-failure-state" role="alert">
                <div className="workflow-failure-heading">
                  <IconAlert size={17} />
                  <div>
                    <span className="eyebrow-label">Workflow stopped</span>
                    <h4>
                      {failureSummary.cancelled
                        ? "Workflow cancelled"
                        : `${displayKey(failureSummary.stage)} stage failed`}
                    </h4>
                  </div>
                </div>
                <p>{failureSummary.message}</p>
                <div className="workflow-completed-stages">
                  <strong>Completed stages</strong>
                  {failureSummary.completedStages.length > 0 ? (
                    <ul>
                      {failureSummary.completedStages.map((stage) => (
                        <li key={stage.stage_id}>
                          <PipelineBadge pipeline={stage.pipeline} /> {stage.stage_id}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p>No stages completed.</p>
                  )}
                </div>
                <details className="trace-accordion">
                  <summary className="details-summary">Technical error details</summary>
                  <dl className="workflow-result-fields">
                    <div><dt>Error code</dt><dd><code>{failureSummary.code}</code></dd></div>
                    <div><dt>Message</dt><dd>{failureSummary.message}</dd></div>
                  </dl>
                </details>
              </div>
            ) : null}

            {runResult.status === "completed" && (() => {
              const executiveSummary =
                typeof finalResultRecord.result === "string"
                  ? finalResultRecord.result.trim()
                  : undefined;
              const rawFindings = collectDocumentFindings(runResult.stages);
              const distinctFindings = deduplicateFindings(rawFindings, executiveSummary);
              const structuredPayload: Record<string, unknown> = {};
              const metricsVal = finalResultRecord.key_metrics ?? finalResultRecord.metrics;
              if (metricsVal !== undefined && metricsVal !== null && metricsVal !== "") {
                structuredPayload.key_metrics = metricsVal;
              }
              if (finalResultRecord.comparisons !== undefined && finalResultRecord.comparisons !== null && finalResultRecord.comparisons !== "") {
                structuredPayload.comparisons = finalResultRecord.comparisons;
              }
              if (finalResultRecord.calculations !== undefined && finalResultRecord.calculations !== null && finalResultRecord.calculations !== "") {
                structuredPayload.calculations = finalResultRecord.calculations;
              }
              if (finalResultRecord.findings !== undefined && finalResultRecord.findings !== null && finalResultRecord.findings !== "") {
                structuredPayload.findings = finalResultRecord.findings;
              }
              const hasStructured = Object.keys(structuredPayload).length > 0;
              const reviewFlags = findDirectionMismatches([
                executiveSummary ?? "",
                ...rawFindings,
              ]);
              const backendLimitations = Array.isArray(finalResultRecord.limitations)
                ? finalResultRecord.limitations.filter(
                    (item): item is string => typeof item === "string" && item.trim().length > 0,
                  )
                : [];
              const limitationItems =
                backendLimitations.length > 0 ? backendLimitations : DEFAULT_REPORT_LIMITATIONS;
              const primaryValue =
                runResult.final_result &&
                typeof runResult.final_result === "object" &&
                "result" in runResult.final_result
                  ? (runResult.final_result as { result: unknown }).result
                  : runResult.final_result;

              return (
                <div className="workflow-result-document">
                  <section className="result-section" aria-label="Executive Summary">
                    <h4 className="result-section-title">Executive Summary</h4>
                    <div className="workflow-result-content">
                      <WorkflowResultValue value={primaryValue} />
                    </div>
                  </section>

                  {distinctFindings.length > 0 && (
                    <section className="result-section" aria-label="Detailed Findings">
                      <h4 className="result-section-title">
                        Detailed Findings
                        <span className="count-pill mono">{distinctFindings.length}</span>
                      </h4>
                      <ul className="result-findings-list">
                        {distinctFindings.map((finding, idx) => (
                          <li key={idx}>
                            <MarkdownContent content={finding} />
                          </li>
                        ))}
                      </ul>
                    </section>
                  )}

                  {hasStructured && (
                    <section className="result-section" aria-label="Analysis Details">
                      <h4 className="result-section-title">Analysis Details</h4>
                      <div className="workflow-result-content">
                        <WorkflowResultValue value={structuredPayload} />
                      </div>
                    </section>
                  )}

                  {reviewFlags.length > 0 && (
                    <section className="result-section" aria-label="Review Flags">
                      <div className="notice-banner notice-warning">
                        <IconAlert size={15} />
                        <div>
                          <strong>Verification check</strong>
                          <ul className="ambiguity-list">
                            {reviewFlags.map((flag, idx) => (
                              <li key={idx}>{flag}</li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    </section>
                  )}

                  {sourceRefs.length > 0 && (
                    <EvidenceAccordion
                      countLabel={`${sourceRefs.length} reference${sourceRefs.length === 1 ? "" : "s"}`}
                    >
                      <ul className="evidence-ref-list">
                        {sourceRefs.map((ref) => (
                          <li key={ref.id}>
                            <code className="mono">{ref.id}</code>
                            <span>{ref.detail}</span>
                          </li>
                        ))}
                      </ul>
                    </EvidenceAccordion>
                  )}

                  <section className="result-limitations-box" aria-label="Limitations and Verification Notes">
                    <h4 className="result-limitations-title">Limitations &amp; Verification Notes</h4>
                    <ul className="result-limitations-list">
                      {limitationItems.map((note, idx) => (
                        <li key={idx}>{note}</li>
                      ))}
                    </ul>
                  </section>
                </div>
              );
            })()}
          </section>

          <details className="evidence-accordion workflow-trace-collapsible">
            <summary className="evidence-accordion-summary">
              <span className="evidence-accordion-title">Model Orchestration Trace</span>
              <span className="evidence-accordion-count mono">
                {runResult.inference_trace.length}{" "}
                {runResult.inference_trace.length === 1 ? "event" : "events"}
              </span>
            </summary>
            <div className="evidence-accordion-body">
              <ModelTracePanel events={runResult.inference_trace} />
            </div>
          </details>
        </div>
      )}
    </div>
  );
}
