import type {
  Answer,
  ApiErrorDetail,
  ApiErrorEnvelope,
  ArtifactPreview,
  CodingFilePayload,
  CodingExecutionApproval,
  CodingOperation,
  CodingResult,
  ConnectivityResponse,
  DiagnosticsSettings,
  DetailedCapture,
  DetailedCaptureMode,
  ExecutionDetail,
  PersistedExecutionEvent,
  DeleteApproval,
  DocumentInfo,
  EmbeddingVerification,
  PipelineId,
  PlatformModels,
  PlatformStatus,
  ProposedPlan,
  RuntimeSnapshot,
  ResourceSettings,
  VisionBatchResult,
  VisionTaskKind,
  WorkflowRunResult,
  WorkflowExecutionSnapshot,
} from "../types/api";

export class ApiRequestError extends Error {
  constructor(
    message: string,
    readonly detail: ApiErrorDetail,
  ) {
    super(message);
    this.name = "ApiRequestError";
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  const response = await fetch(path, { ...init, headers });
  const body = (await response.json().catch(() => ({}))) as T & ApiErrorEnvelope;
  if (!response.ok) {
    const message = body.error?.message ?? "The request could not be completed.";
    const requestId = body.error?.request_id;
    throw new ApiRequestError(
      requestId ? `${message} (request ${requestId})` : message,
      body.error ?? {},
    );
  }
  return body;
}

export const api = {
  health: () => request<{ status: string }>("/health"),

  connectivity: () => request<ConnectivityResponse>("/api/platform/connectivity"),

  runtime: () => request<RuntimeSnapshot>("/api/platform/runtime"),

  resourceSettings: () => request<ResourceSettings>("/api/platform/resource-settings"),

  updateResourceSettings: (settings: ResourceSettings) =>
    request<ResourceSettings>("/api/platform/resource-settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    }),

  platformModels: () => request<PlatformModels>("/api/platform/models"),

  verifyEmbeddingModel: (modelId: string) =>
    request<EmbeddingVerification>("/api/platform/models/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    }),

  platformStatus: () => request<PlatformStatus>("/api/platform/status"),

  diagnosticsSettings: () => request<DiagnosticsSettings>("/api/settings/diagnostics"),

  updateDiagnosticsSettings: (enabled: boolean, retentionHours: 24 | 168) =>
    request<DiagnosticsSettings>("/api/settings/diagnostics", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled, retention_hours: retentionHours }),
    }),

  clearDiagnostics: () =>
    request<{ cleared_events: number }>("/api/settings/diagnostics", { method: "DELETE" }),

  downloadDiagnostics: async () => {
    const response = await fetch("/api/settings/diagnostics/download");
    if (!response.ok) throw new Error("Diagnostic logs could not be downloaded.");
    const payload: unknown = await response.json();
    return new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  },

  executionCapture: (executionId: string) =>
    request<DetailedCapture>(`/api/execution-captures/${encodeURIComponent(executionId)}`),

  executionHistory: (limit = 200) =>
    request<{ records: PersistedExecutionEvent[] }>(`/api/execution-history?limit=${limit}`),

  executionDetail: (executionId: string) =>
    request<ExecutionDetail>(`/api/execution-history/${encodeURIComponent(executionId)}`),

  clearExecutionCaptures: () =>
    request<{ cleared_captures: number }>("/api/execution-captures", { method: "DELETE" }),

  clearAllObservabilityData: () =>
    request<{
      cleared_captures: number;
      cleared_diagnostic_events: number;
      cleared_audit_events: number;
    }>("/api/observability-data", { method: "DELETE" }),

  detailedCaptureSettings: () =>
    request<{ mode: DetailedCaptureMode }>("/api/settings/detailed-capture"),

  updateDetailedCaptureSettings: (mode: DetailedCaptureMode) =>
    request<{ mode: DetailedCaptureMode }>("/api/settings/detailed-capture", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    }),

  setModelDefault: (pipeline: PipelineId, modelId: string) =>
    request<void>("/api/platform/model-default", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pipeline, model_id: modelId }),
    }),

  updateInternetAccess: (allowInternet: boolean) =>
    request<{
      permissions: PlatformStatus["network_permissions"];
      enforcement: string;
    }>("/api/platform/network-permissions", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        allow_internet: allowInternet,
        allow_model_downloads: false,
        allow_python_package_install: false,
      }),
    }),

  requestModelRemovalApproval: (modelId: string) =>
    request<{ approval_id: string }>("/api/platform/model-removal-approval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    }),

  removeModel: (modelId: string, approvalId: string) =>
    request<void>("/api/platform/models/remove", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Approval-ID": approvalId,
      },
      body: JSON.stringify({ model_id: modelId }),
    }),

  approve: (approvalId: string) =>
    request<void>(`/api/approvals/${approvalId}/approve`, { method: "POST" }),

  listDocuments: () => request<DocumentInfo[]>("/api/documents"),

  uploadDocument: (file: File) => {
    const form = new FormData();
    form.set("file", file);
    return request<DocumentInfo>("/api/documents", { method: "POST", body: form });
  },

  requestDeleteDocumentApproval: (documentId: string) =>
    request<DeleteApproval>(`/api/documents/${documentId}/delete-approval`, {
      method: "POST",
    }),

  deleteDocument: (documentId: string, approvalId: string) =>
    request<void>(`/api/documents/${documentId}`, {
      method: "DELETE",
      headers: { "X-Approval-ID": approvalId },
    }),

  askDocument: (documentId: string, question: string, captureDetails = false) =>
    request<Answer>(`/api/documents/${documentId}/questions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, capture_details: captureDetails }),
    }),

  askDocuments: (documentIds: string[], question: string, captureDetails = false) =>
    documentIds.length === 1
      ? request<Answer>(`/api/documents/${documentIds[0]}/questions`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, capture_details: captureDetails }),
        })
      : request<Answer>("/api/documents/questions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            document_ids: documentIds,
            question,
            capture_details: captureDetails,
          }),
        }),

  prepareArtifactPreview: (
    documentId: string,
    objective: string,
    outputFormat: "docx" | "xlsx" | "pptx",
  ) =>
    request<ArtifactPreview>(`/api/documents/${documentId}/artifact-previews`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ objective, output_format: outputFormat }),
    }),

  renderArtifact: (approvalId: string) =>
    request<{ download_url: string; filename: string }>(
      `/api/artifact-previews/${approvalId}/render`,
      { method: "POST" },
    ),

  prepareWorkspaceExport: (title: string, content: string, outputFormat: "pdf" | "docx") =>
    request<{
      approval_id: string;
      title: string;
      output_format: "pdf" | "docx";
      expires_in_seconds: number;
    }>("/api/exports/previews", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, content, output_format: outputFormat }),
    }),

  renderWorkspaceExport: (approvalId: string) =>
    request<{ download_url: string; filename: string }>(
      `/api/exports/previews/${approvalId}/render`,
      { method: "POST" },
    ),

  analyzeVision: (files: File[], taskKind: VisionTaskKind, question?: string, captureDetails = false) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file, file.name));
    form.set("task_kind", taskKind);
    if (question?.trim()) form.set("question", question.trim());
    form.set("capture_details", String(captureDetails));
    return request<VisionBatchResult>("/api/vision/analyze", { method: "POST", body: form });
  },

  runCodingTask: (
    operation: CodingOperation,
    code: string,
    task: string,
    inputFiles?: CodingFilePayload[],
    approvalId?: string,
    captureDetails = false,
  ) =>
    request<CodingResult>("/api/coding/tasks", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(approvalId ? { "X-Approval-ID": approvalId } : {}),
      },
      body: JSON.stringify({
        operation,
        code,
        task,
        capture_details: captureDetails,
        ...(inputFiles && inputFiles.length > 0 ? { input_files: inputFiles } : {}),
      }),
    }),

  requestCodingExecutionApproval: (
    code: string,
    task: string,
    inputFiles?: CodingFilePayload[],
    captureDetails = false,
  ) =>
    request<CodingExecutionApproval>("/api/coding/execution-approval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        operation: "execute",
        code,
        task,
        capture_details: captureDetails,
        ...(inputFiles && inputFiles.length > 0 ? { input_files: inputFiles } : {}),
      }),
    }),

  createWorkflowPlan: (
    task: string,
    documentIds: string[],
    images: File[] = [],
    codingFiles: File[] = [],
  ) => {
    const body = new FormData();
    body.set("task", task);
    body.set("document_ids", JSON.stringify(documentIds));
    images.forEach((image) => body.append("images", image, image.name));
    codingFiles.forEach((file) => body.append("coding_files", file, file.name));
    return request<ProposedPlan>("/api/workflows/plan", { method: "POST", body });
  },

  executeWorkflowPlan: (planId: string, captureDetails = false) =>
    request<WorkflowRunResult>(
      `/api/workflows/${planId}/execute?capture_details=${captureDetails ? "true" : "false"}`,
      { method: "POST" },
    ),

  getWorkflowExecution: (planId: string) =>
    request<WorkflowExecutionSnapshot>(`/api/workflows/${planId}`),

  cancelWorkflowExecution: (planId: string) =>
    request<WorkflowExecutionSnapshot>(`/api/workflows/${planId}/cancel`, { method: "POST" }),
};
