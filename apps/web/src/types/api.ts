export type WorkspaceId =
  | "overview"
  | "unified"
  | "documents"
  | "vision"
  | "coding"
  | "reasoning"
  | "models"
  | "execution"
  | "settings";

export type PipelineId = "document" | "vision" | "reasoning" | "coding";

export type CapabilityState = "Available" | "Partial" | "Unavailable" | "Planned";
export type ConnectionState = "connected" | "disconnected" | "checking" | "unavailable";
export type NetworkLinkState = "connected_wifi" | "connected_ethernet" | "disconnected" | "unknown";
export type InternetAvailability = "available" | "no_internet" | "checking" | "unknown";

export type DocumentInfo = {
  document_id: string;
  filename: string;
  page_count: number;
  created_at: string;
  ingestion_status: "ready";
};

export type Citation = {
  evidence_id: string;
  document_id: string;
  document_name?: string | null;
  page_number: number;
  section?: string | null;
  excerpt: string;
};

export type ModelTrace = {
  pipeline: PipelineId;
  request_id: string;
  model_id: string | null;
  selected_by_router: boolean;
  resident_before: boolean | null;
  residency_checked_before_at: string | null;
  resident_after: boolean | null;
  residency_checked_after_at: string | null;
  inference_started_at: string | null;
  completed_at: string;
  duration_ms: number | null;
  used_for_inference: boolean;
  status: "completed" | "failed";
  error_code: string | null;
};

export type PipelineTrace = {
  pipeline: PipelineId;
  request_id: string | null;
  status: "completed" | "failed" | "skipped";
  error_code: string | null;
  model_trace: ModelTrace[];
};

export type Answer = {
  status: "answered" | "insufficient_evidence";
  claims: { text: string; citations: Citation[] }[];
  message?: string | null;
  model_trace?: ModelTrace[];
  execution_id?: string | null;
};

export type RuntimeModel = {
  model_id: string;
  vram_mib: number | null;
};

export type RuntimeActiveInference = {
  request_id: string | null;
  pipeline: string;
  model_id: string;
  started_at: string;
};

export type RuntimeLastInference = {
  request_id: string;
  pipeline: string;
  model_id: string | null;
  selected_by_router: boolean;
  used_for_inference: boolean;
  status: "completed" | "failed";
  error_code: string | null;
  started_at: string | null;
  completed_at: string;
  duration_ms: number | null;
};

export type RuntimeWorkflowStage = {
  request_id: string;
  stage_id: string;
  pipeline: string;
  started_at: string;
};

export type RuntimeSnapshot = {
  status: "available" | "unavailable";
  observed_at: string;
  models: RuntimeModel[];
  resources: RuntimeResources;
  activity: {
    active_inferences: RuntimeActiveInference[];
    last_inference: RuntimeLastInference | null;
    workflow_stages: RuntimeWorkflowStage[];
  };
};

export type RuntimeResources = {
  mode: "automatic" | "manual";
  reserve_mib: number;
  configured_budget_mib: number | null;
  effective_budget_mib: number | null;
  available_vram_mib: number | null;
  gpu_name: string | null;
  gpu_total_mib: number | null;
  gpu_free_mib: number | null;
  gpu_status: "available" | "unavailable";
  ram_total_mib: number | null;
  ram_available_mib: number | null;
  ram_status: "available" | "unavailable";
};

export type ResourceSettings = {
  mode: "automatic" | "manual";
  manual_vram_budget_mib: number;
  vram_reserve_mib: number;
};

export type RuntimeChange = {
  model_id: string;
  kind: "observed_present" | "observed_absent";
  from_at: string;
  observed_at: string;
};

export type ApiErrorDetail = {
  code?: string;
  message?: string;
  request_id?: string;
  inference_trace?: ModelTrace[];
  execution_trace?: PipelineTrace[];
};

export type ApiErrorEnvelope = {
  error?: ApiErrorDetail;
};

export type DeleteApproval = {
  approval_id: string;
  document_id: string;
  filename: string;
};

export type ArtifactPreview = {
  approval_id: string;
  document_id: string;
  output_format: "docx" | "xlsx" | "pptx";
  title: string;
  preview: Record<string, unknown>;
  evidence: { evidence_id: string; page_number: number; text: string }[];
  steps: {
    step_id: string;
    purpose: string;
    tool_id: "document.search";
    query: string;
    evidence_ids: string[];
  }[];
  expires_in_seconds: number;
};

export type VisionTaskKind =
  | "description"
  | "visual_question"
  | "diagram_interpretation"
  | "chart_interpretation";

export type VisionResult = {
  task_id: string;
  image_index?: number;
  image_count?: number;
  task_kind: VisionTaskKind;
  source_ref: string;
  model_id: string;
  media_type: "image/png";
  grounding_status: "model_output_unverified";
  width: number;
  height: number;
  source_document_id: string | null;
  page_number: number | null;
  description: string;
  answer: string | null;
  observations: { kind: string; description: string; region: string | null }[];
  ambiguities: string[];
  model_trace: ModelTrace[];
};

export type VisionBatchResult = {
  results: VisionResult[];
  model_trace: ModelTrace[];
  final_answer?: string | null;
  images_analyzed?: number[];
  images_used?: number[];
  supporting_findings?: {
    finding_id: string;
    statement: string;
    value: string | null;
    answer_critical: boolean;
    evidence_status: "directly_readable" | "visual_estimate" | "unavailable";
    image_indices: number[];
    source_refs: string[];
  }[];
  conflicts?: { finding_ids: string[]; description: string; source_refs: string[] }[];
  unresolved_information?: { description: string; image_indices: number[] }[];
  execution_id?: string | null;
};

export type DetailedCaptureMode = "off" | "next" | "always";

export type DetailedCapture = {
  execution_id: string;
  created_at: string;
  expires_at: string;
  events: { timestamp: string; stage: string; kind: string; value: unknown }[];
};

export type PersistedExecutionEvent = {
  timestamp: string;
  completed_at?: string;
  request_id: string;
  execution_id?: string;
  action: string;
  outcome: string;
  reason_code: string;
  pipeline: string | null;
  label?: string;
  model_id: string | null;
  models?: string[];
  duration_ms: number | null;
  has_detailed_capture?: boolean;
  stage_count?: number;
};

export type ExecutionStageRecord = {
  source: "diagnostics" | "audit";
  stage_id: string;
  event_type: string;
  timestamp: string;
  duration_ms: number | null;
  outcome: string;
  model_id: string | null;
  counts?: Record<string, number>;
  error_category: string | null;
  details: Record<string, unknown> | null;
};

export type ExecutionDetail = {
  overview: PersistedExecutionEvent & {
    detailed_capture_enabled: boolean;
    capture_expires_at: string | null;
  };
  stages: ExecutionStageRecord[];
  model_trace?: ModelTrace[];
  capture: DetailedCapture | null;
};

export type CodingOperation = "analyze" | "execute" | "generate" | "explain" | "review";

export type CodingFilePayload = {
  filename: string;
  content_base64: string;
};

export type CodingExecutionApproval = {
  approval_id: string;
  code_sha256: string;
  expires_in_seconds: number;
};

export type CodingResult = {
  operation: CodingOperation;
  status: "completed" | "failed" | "unavailable";
  code_sha256: string | null;
  diagnostics: string[];
  stdout: string;
  stderr: string;
  exit_code: number | null;
  message: string | null;
  generated_code?: string | null;
  original_generated_output?: string | null;
  validation_status?: "valid" | "invalid" | null;
  explanation?: string | null;
  model_id?: string | null;
  output_files?: CodingFilePayload[];
  model_trace: ModelTrace[];
  execution_id?: string | null;
};

export type PlanStage = {
  stage_id: string;
  pipeline: PipelineId;
  instruction: string;
  depends_on: string[];
  document_ids: string[];
  image_ids: string[];
};

export type ProposedPlan = {
  plan_id: string;
  approval_id: string;
  plan: {
    summary: string;
    stages: PlanStage[];
  };
  planner_model_id: string | null;
  model_trace: ModelTrace[];
  expires_in_seconds: number;
};

export type WorkflowStageOutcome = {
  stage_id: string;
  pipeline: string;
  status: string;
  error_code?: string;
  error_message?: string;
  error_details?: Record<string, unknown>;
  output?: unknown;
};

export type WorkflowRunResult = {
  execution_id?: string | null;
  status: "completed" | "failed" | "cancelled";
  stages: WorkflowStageOutcome[];
  inference_trace: ModelTrace[];
  final_result: unknown;
};

export type WorkflowExecutionSnapshot = {
  plan_id: string;
  plan: ProposedPlan["plan"];
  status: "running" | "completed" | "failed" | "cancelled";
  active_stage_id: string | null;
  stages: WorkflowStageOutcome[];
  result: WorkflowRunResult | null;
};

export type PlatformModel = {
  model_id: string;
  capabilities: string[];
  estimated_vram_mib: number | null;
  installed: boolean;
  resident_vram_mib: number | null;
  approved: boolean;
  catalogue_source: string;
};

export type PlatformModels = {
  runtime: string;
  models: PlatformModel[];
  defaults: Record<PipelineId, string | null>;
  downloads_available: boolean;
  removal_available: boolean;
  reason: string;
};

export type EmbeddingVerification = {
  model_id: string;
  capability: "embedding";
  status: "verified";
  dimensions: number;
};

export type StatusValue = {
  state: string;
  source: string;
};

export type PlatformStatus = {
  backend: StatusValue;
  internet_connectivity: { state: Exclude<InternetAvailability, "checking">; source: string };
  network_connection: { state: NetworkLinkState; source: string };
  internet_permission: StatusValue;
  model_runtime: StatusValue;
  execution_engine: StatusValue;
  egress_enforcement: string;
  network_permissions: {
    allow_internet: boolean;
    allow_model_downloads: boolean;
    allow_python_package_install: boolean;
  };
};

export type DiagnosticsSettings = {
  enabled: boolean;
  retention_hours: 24 | 168;
  event_count: number;
};

export type ConnectivityResponse = {
  network_connection: NetworkLinkState;
  internet_connectivity: Exclude<InternetAvailability, "checking">;
};

export type SessionExecutionRecord = {
  id: string;
  timestamp: string;
  workspace: WorkspaceId;
  category: "workflow" | "document" | "vision" | "coding" | "reasoning" | "artifact" | "approval";
  title: string;
  status: "completed" | "failed" | "insufficient_evidence" | "unavailable";
  summary: string;
  request_id?: string | null;
  model_trace: ModelTrace[];
  stages?: WorkflowStageOutcome[];
  sourceDocuments?: { document_id: string; filename: string }[];
};
