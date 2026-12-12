import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { api, ApiRequestError } from "./api/client";
import type {
  Answer,
  ArtifactPreview,
  DetailedCaptureMode,
  DocumentInfo,
  InternetAvailability,
  ModelTrace,
  NetworkLinkState,
  PlatformModels,
  PlatformStatus,
  RuntimeChange,
  RuntimeSnapshot,
  SessionExecutionRecord,
  VisionBatchResult,
  VisionTaskKind,
  WorkspaceId,
} from "./types/api";
import { MAX_VISION_TOTAL_BYTES } from "./utils/codingFiles";
import { AppShell, NAV_ITEMS } from "./components/AppShell";
import { ConfirmDialog, type ConfirmRequest } from "./components/ConfirmDialog";
import { CodingWorkspace } from "./workspaces/CodingWorkspace";
import { DocumentWorkspace } from "./workspaces/DocumentWorkspace";
import { ExecutionAuditWorkspace } from "./workspaces/ExecutionAuditWorkspace";
import { ModelsWorkspace } from "./workspaces/ModelsWorkspace";
import { OverviewWorkspace } from "./workspaces/OverviewWorkspace";
// Retained in src/workspaces/ReasoningWorkspace.tsx; hidden from routing until standalone backend is complete.
// import { ReasoningWorkspace } from "./workspaces/ReasoningWorkspace";
import { SettingsWorkspace } from "./workspaces/SettingsWorkspace";
import { UnifiedWorkspace } from "./workspaces/UnifiedWorkspace";
import { VisionWorkspace } from "./workspaces/VisionWorkspace";

function readWorkspaceFromHash(): WorkspaceId {
  const raw = window.location.hash.slice(1);
  // Preserve backward compatibility with previous #industrial hash
  if (raw === "industrial") return "unified";
  return NAV_ITEMS.some((item) => item.id === raw) ? (raw as WorkspaceId) : "overview";
}

export default function App() {
  const [workspace, setWorkspace] = useState<WorkspaceId>(readWorkspaceFromHash);
  const [serviceOnline, setServiceOnline] = useState<boolean | null>(null);
  const [authenticated, setAuthenticated] = useState<boolean | null>(null);
  const [networkConnection, setNetworkConnection] = useState<NetworkLinkState>("unknown");
  const [internetState, setInternetState] = useState<InternetAvailability>("checking");

  // Shared backend state
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [platformModels, setPlatformModels] = useState<PlatformModels | null>(null);
  const [platformStatus, setPlatformStatus] = useState<PlatformStatus | null>(null);

  // Live Runtime Monitor state (10s polling)
  const [runtimeSnapshot, setRuntimeSnapshot] = useState<RuntimeSnapshot | null>(null);
  const [runtimeFailed, setRuntimeFailed] = useState(false);
  const [runtimeChanges, setRuntimeChanges] = useState<RuntimeChange[]>([]);
  const [runtimeOpen, setRuntimeOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth >= 1180 : true,
  );
  const prevRuntimeRef = useRef<RuntimeSnapshot | null>(null);

  // Document Intelligence state
  const [selectedDocId, setSelectedDocId] = useState("");
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [answerKind, setAnswerKind] = useState<"answer" | "summary">("answer");
  const [artifactObjective, setArtifactObjective] = useState("");
  const [artifactFormat, setArtifactFormat] = useState<"docx" | "xlsx" | "pptx">("docx");
  const [artifactPreview, setArtifactPreview] = useState<ArtifactPreview | null>(null);
  const [artifactLink, setArtifactLink] = useState("");

  // Vision Intelligence state (persisted across workspace navigation)
  const [visionKind, setVisionKind] = useState<VisionTaskKind>("description");
  const [visionQuestion, setVisionQuestion] = useState("");
  const [visionFiles, setVisionFiles] = useState<File[]>([]);
  const [visionResult, setVisionResult] = useState<VisionBatchResult | null>(null);

  // Coding Workspace state (persisted across workspace navigation + Unified handoff)
  const [incomingCode, setIncomingCode] = useState("");
  const [incomingTask, setIncomingTask] = useState("");
  const [codingInputFiles, setCodingInputFiles] = useState<File[]>([]);

  // Session-observed execution log (strictly real backend responses from this session)
  const [sessionRecords, setSessionRecords] = useState<SessionExecutionRecord[]>([]);
  const [detailedCaptureMode, setDetailedCaptureMode] = useState<DetailedCaptureMode>("off");

  // Global busy, error & human-approval dialog state
  const [busyAction, setBusyAction] = useState("");
  const [globalError, setGlobalError] = useState("");
  const [errorTrace, setErrorTrace] = useState<ModelTrace[]>([]);
  const [confirmRequest, setConfirmRequest] = useState<ConfirmRequest | null>(null);
  const [confirmBusy, setConfirmBusy] = useState(false);

  const recordSession = useCallback(
    (entry: Omit<SessionExecutionRecord, "id" | "timestamp">) => {
      const record: SessionExecutionRecord = {
        ...entry,
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        timestamp: new Date().toISOString(),
      };
      setSessionRecords((prev) => [record, ...prev].slice(0, 40));
    },
    [],
  );

  const refreshCaptureMode = useCallback(async () => {
    try {
      const result = await api.detailedCaptureSettings();
      setDetailedCaptureMode(result.mode);
    } catch {
      // Preserve current mode indicator if settings endpoint is temporarily unavailable.
    }
  }, []);

  const refreshPlatform = useCallback(async () => {
    try {
      const [models, status, captureRes] = await Promise.all([
        api.platformModels(),
        api.platformStatus(),
        api.detailedCaptureSettings().catch(() => ({ mode: "off" as DetailedCaptureMode })),
      ]);
      setPlatformModels(models);
      setPlatformStatus(status);
      setDetailedCaptureMode(captureRes.mode);
    } catch {
      // Handled gracefully by individual workspaces showing unavailable states.
    }
  }, []);

  const refreshCore = useCallback(async () => {
    let online = false;
    try {
      const health = await api.health();
      online = health.status === "ok";
      setServiceOnline(online);
    } catch {
      setServiceOnline(false);
    }

    if (!online) {
      setAuthenticated(null);
      setDocuments([]);
      return;
    }

    try {
      const items = await api.listDocuments();
      setDocuments(items);
      setAuthenticated(true);
      setSelectedDocId((current) =>
        items.some((item) => item.document_id === current)
          ? current
          : (items[0]?.document_id ?? ""),
      );
      void refreshPlatform();
    } catch (cause) {
      setAuthenticated(false);
      setDocuments([]);
      setGlobalError(
        cause instanceof Error ? cause.message : "Authenticated API access is unavailable.",
      );
    }
  }, [refreshPlatform]);

  useEffect(() => {
    void refreshCore();
  }, [refreshCore]);

  // Connectivity polling (20s + browser online/offline triggers)
  const refreshConnectivity = useCallback(async () => {
    setInternetState("checking");
    try {
      const res = await api.connectivity();
      setNetworkConnection(res.network_connection);
      setInternetState(res.internet_connectivity);
    } catch {
      setNetworkConnection("unknown");
      setInternetState("unknown");
    }
  }, []);

  useEffect(() => {
    void refreshConnectivity();
    const interval = window.setInterval(() => void refreshConnectivity(), 20_000);
    const onNetChange = () => void refreshConnectivity();
    window.addEventListener("online", onNetChange);
    window.addEventListener("offline", onNetChange);
    return () => {
      window.clearInterval(interval);
      window.removeEventListener("online", onNetChange);
      window.removeEventListener("offline", onNetChange);
    };
  }, [refreshConnectivity]);

  // Live Runtime Monitor polling (10s sequential)
  const pollRuntimeOnce = useCallback(async () => {
    try {
      const current = await api.runtime();
      setRuntimeFailed(false);
      if (current.status === "available") {
        const prior = prevRuntimeRef.current;
        if (prior?.status === "available") {
          const before = new Set(prior.models.map((m) => m.model_id));
          const after = new Set(current.models.map((m) => m.model_id));
          const found: RuntimeChange[] = [
            ...[...after]
              .filter((id) => !before.has(id))
              .map((model_id) => ({
                model_id,
                kind: "observed_present" as const,
                from_at: prior.observed_at,
                observed_at: current.observed_at,
              })),
            ...[...before]
              .filter((id) => !after.has(id))
              .map((model_id) => ({
                model_id,
                kind: "observed_absent" as const,
                from_at: prior.observed_at,
                observed_at: current.observed_at,
              })),
          ];
          if (found.length > 0) {
            setRuntimeChanges((prev) => [...found, ...prev].slice(0, 10));
          }
        }
        prevRuntimeRef.current = current;
      }
      setRuntimeSnapshot(current);
    } catch {
      setRuntimeFailed(true);
      setRuntimeSnapshot(null);
    }
  }, []);

  useEffect(() => {
    let alive = true;
    let timer = 0;
    const loop = async () => {
      await pollRuntimeOnce();
      if (alive) {
        timer = window.setTimeout(() => void loop(), 10_000);
      }
    };
    void loop();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [pollRuntimeOnce]);

  // Hash navigation sync
  useEffect(() => {
    const onHash = () => setWorkspace(readWorkspaceFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  function navigate(next: WorkspaceId) {
    window.location.hash = next;
    setWorkspace(next);
    setGlobalError("");
    setErrorTrace([]);
  }

  async function uploadDocument(file?: File): Promise<DocumentInfo | undefined> {
    if (!file) return undefined;
    setGlobalError("");
    setErrorTrace([]);
    setAnswer(null);
    if (file.size > 25 * 1024 * 1024) {
      setGlobalError("This file exceeds the 25 MiB upload limit.");
      return undefined;
    }
    setBusyAction("upload");
    try {
      const created = await api.uploadDocument(file);
      setDocuments((items) => [
        created,
        ...items.filter((item) => item.document_id !== created.document_id),
      ]);
      setSelectedDocId(created.document_id);
      setSelectedDocIds([created.document_id]);
      return created;
    } catch (cause) {
      setGlobalError(cause instanceof Error ? cause.message : "The document could not be uploaded.");
      return undefined;
    } finally {
      setBusyAction("");
    }
  }

  async function askDocument(text: string, kind: "answer" | "summary", captureDetails = false) {
    const activeIds =
      selectedDocIds.length > 0 ? selectedDocIds : selectedDocId ? [selectedDocId] : [];
    if (activeIds.length === 0 || !text.trim()) return;
    if (kind === "summary" && activeIds.length > 1) {
      setGlobalError("Full-document summary supports one document at a time.");
      return;
    }
    setQuestion(text);
    setAnswer(null);
    setAnswerKind(kind);
    setGlobalError("");
    setErrorTrace([]);
    setBusyAction(kind === "summary" ? "summarize" : "answer");
    try {
      const result =
        kind === "summary"
          ? await api.askDocument(activeIds[0], text, captureDetails)
          : await api.askDocuments(activeIds, text, captureDetails);
      setAnswer(result);
      recordSession({
        workspace: "documents",
        category: "document",
        title:
          kind === "summary"
            ? "Document full summary"
            : activeIds.length > 1
              ? `Multi-document Q&A (${activeIds.length} docs)`
              : "Document Q&A",
        status: result.status === "answered" ? "completed" : "insufficient_evidence",
        summary:
          result.status === "answered"
            ? `${result.claims.length} evidence-linked claim(s) returned`
            : (result.message ?? "Insufficient evidence"),
        request_id: result.execution_id ?? result.model_trace?.[0]?.request_id ?? null,
        model_trace: result.model_trace ?? [],
      });
    } catch (cause) {
      const msg =
        cause instanceof Error ? cause.message : "The document request could not be completed.";
      setGlobalError(msg);
      const trace = cause instanceof ApiRequestError ? (cause.detail.inference_trace ?? []) : [];
      setErrorTrace(trace);
      recordSession({
        workspace: "documents",
        category: "document",
        title: kind === "summary" ? "Document full summary" : "Document Q&A",
        status: "failed",
        summary: msg,
        model_trace: trace,
      });
    } finally {
      setBusyAction("");
      void refreshCaptureMode();
    }
  }

  async function prepareArtifact(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedDocId || !artifactObjective.trim()) return;
    setBusyAction("artifact");
    setGlobalError("");
    setArtifactPreview(null);
    setArtifactLink("");
    try {
      const preview = await api.prepareArtifactPreview(
        selectedDocId,
        artifactObjective,
        artifactFormat,
      );
      setArtifactPreview(preview);
    } catch (cause) {
      setGlobalError(
        cause instanceof Error ? cause.message : "The artifact preview could not be prepared.",
      );
    } finally {
      setBusyAction("");
    }
  }

  function promptApproveAndRender() {
    if (!artifactPreview) return;
    const pages = [...new Set(artifactPreview.evidence.map((item) => item.page_number))].join(", ");
    setConfirmRequest({
      title: `Render ${artifactPreview.output_format.toUpperCase()} artifact?`,
      description: `Approving consumes a one-use approval bound to “${artifactPreview.title}” and renders the deterministic deliverable from the previewed evidence.`,
      detail: `Format: ${artifactPreview.output_format.toUpperCase()} · Source pages: ${pages || "none"} · Approval ID: ${artifactPreview.approval_id}`,
      confirmLabel: "Approve & Render",
      tone: "accent",
      onConfirm: async () => {
        setConfirmBusy(true);
        setBusyAction("render");
        setGlobalError("");
        try {
          await api.approve(artifactPreview.approval_id);
          const created = await api.renderArtifact(artifactPreview.approval_id);
          const response = await fetch(created.download_url);
          if (!response.ok) throw new Error("The artifact could not be downloaded.");
          const url = URL.createObjectURL(await response.blob());
          const anchor = document.createElement("a");
          anchor.href = url;
          anchor.download = created.filename;
          anchor.click();
          URL.revokeObjectURL(url);
          setArtifactLink(created.filename);
          setArtifactPreview(null);
          recordSession({
            workspace: "documents",
            category: "artifact",
            title: `Artifact rendered · ${created.filename}`,
            status: "completed",
            summary: `Approved ${artifactPreview.output_format.toUpperCase()} deliverable rendered from source pages ${pages || "n/a"}`,
            model_trace: [],
          });
        } catch (cause) {
          setGlobalError(
            cause instanceof Error ? cause.message : "The artifact could not be rendered.",
          );
        } finally {
          setConfirmBusy(false);
          setBusyAction("");
          setConfirmRequest(null);
        }
      },
    });
  }

  function promptRemoveDocument(documentId: string) {
    const doc = documents.find((item) => item.document_id === documentId);
    if (!doc) return;
    setConfirmRequest({
      title: `Permanently delete “${doc.filename}”?`,
      description:
        "This requests a short-lived one-use human approval and permanently deletes the ingested document and extracted pages from the local store.",
      detail: `Document ID: ${doc.document_id} · ${doc.page_count} page(s)`,
      confirmLabel: "Approve & Delete",
      tone: "danger",
      onConfirm: async () => {
        setConfirmBusy(true);
        setBusyAction("delete");
        setGlobalError("");
        try {
          const approval = await api.requestDeleteDocumentApproval(documentId);
          await api.approve(approval.approval_id);
          await api.deleteDocument(documentId, approval.approval_id);
          setDocuments((items) => items.filter((item) => item.document_id !== documentId));
          setSelectedDocIds((prev) => {
            const next = prev.filter((id) => id !== documentId);
            if (selectedDocId === documentId) {
              setSelectedDocId(next[0] ?? "");
            }
            return next;
          });
          if (selectedDocId === documentId) {
            setAnswer(null);
            setAnswer(null);
            setArtifactPreview(null);
          }
          recordSession({
            workspace: "documents",
            category: "approval",
            title: `Deleted document · ${doc.filename}`,
            status: "completed",
            summary: `One-use approval ${approval.approval_id} executed`,
            model_trace: [],
          });
        } catch (cause) {
          setGlobalError(
            cause instanceof Error ? cause.message : "The document could not be deleted.",
          );
        } finally {
          setConfirmBusy(false);
          setBusyAction("");
          setConfirmRequest(null);
        }
      },
    });
  }

  async function analyzeVision(event: FormEvent<HTMLFormElement>, captureDetails = false) {
    event.preventDefault();
    if (visionFiles.length === 0 || (visionKind === "visual_question" && !visionQuestion.trim())) {
      return;
    }
    const totalBytes = visionFiles.reduce((sum, file) => sum + file.size, 0);
    if (totalBytes > MAX_VISION_TOTAL_BYTES) {
      setGlobalError("The selected images exceed the 25 MiB combined upload limit.");
      return;
    }
    setGlobalError("");
    setErrorTrace([]);
    setVisionResult(null);
    setBusyAction("vision");
    try {
      const batch = await api.analyzeVision(visionFiles, visionKind, visionQuestion, captureDetails);
      setVisionResult(batch);
      const first = batch.results[0];
      recordSession({
        workspace: "vision",
        category: "vision",
        title: `Vision · ${visionKind.replaceAll("_", " ")} (${batch.results.length} image${batch.results.length === 1 ? "" : "s"})`,
        status: "completed",
        summary: first
          ? `Model ${first.model_id} analyzed ${batch.results.length} image${batch.results.length === 1 ? "" : "s"}`
          : "Visual analysis completed",
        request_id: batch.execution_id ?? batch.model_trace[0]?.request_id ?? null,
        model_trace: batch.model_trace,
      });
    } catch (cause) {
      const msg =
        cause instanceof Error ? cause.message : "Visual analysis could not be completed.";
      setGlobalError(msg);
      const trace = cause instanceof ApiRequestError ? (cause.detail.inference_trace ?? []) : [];
      setErrorTrace(trace);
      recordSession({
        workspace: "vision",
        category: "vision",
        title: `Vision · ${visionKind.replaceAll("_", " ")}`,
        status: "failed",
        summary: msg,
        model_trace: trace,
      });
    } finally {
      setBusyAction("");
      void refreshCaptureMode();
    }
  }

  function handleSendCodeToCoding(code: string, taskContext: string, files?: File[]) {
    setIncomingCode(code);
    setIncomingTask(taskContext);
    if (files && files.length > 0) {
      setCodingInputFiles(files);
    }
    navigate("coding");
  }

  const selectedDocument = documents.find((item) => item.document_id === selectedDocId);

  return (
    <>
      <AppShell
        workspace={workspace}
        onNavigate={navigate}
        serviceOnline={serviceOnline}
        authenticated={authenticated}
        networkConnection={networkConnection}
        internetState={internetState}
        runtimeSnapshot={runtimeSnapshot}
        runtimeFailed={runtimeFailed}
        runtimeChanges={runtimeChanges}
        runtimeOpen={runtimeOpen}
        onToggleRuntime={() => setRuntimeOpen((open) => !open)}
        onRefreshRuntime={() => void pollRuntimeOnce()}
        globalError={globalError}
        errorTrace={errorTrace}
        onDismissError={() => {
          setGlobalError("");
          setErrorTrace([]);
        }}
      >
        {workspace === "overview" && (
          <OverviewWorkspace
            serviceOnline={serviceOnline}
            authenticated={authenticated}
            documents={documents}
            runtimeSnapshot={runtimeSnapshot}
            runtimeFailed={runtimeFailed}
            platformModels={platformModels}
            platformStatus={platformStatus}
            sessionRecords={sessionRecords}
            onNavigate={navigate}
          />
        )}

        {workspace === "unified" && (
          <UnifiedWorkspace
            documents={documents}
            upload={uploadDocument}
            uploading={busyAction === "upload"}
            removeDocument={promptRemoveDocument}
            runtimeSnapshot={runtimeSnapshot}
            detailedCaptureMode={detailedCaptureMode}
            onCaptureConsumed={() => void refreshCaptureMode()}
            onSendCodeToCoding={handleSendCodeToCoding}
            onRecordSession={recordSession}
          />
        )}

        {workspace === "documents" && (
          <DocumentWorkspace
            documents={documents}
            selectedId={selectedDocId}
            selectedIds={selectedDocIds}
            selectedDocument={selectedDocument}
            answer={answer}
            answerKind={answerKind}
            question={question}
            busyAction={busyAction}
            detailedCaptureMode={detailedCaptureMode}
            artifactObjective={artifactObjective}
            artifactFormat={artifactFormat}
            artifactPreview={artifactPreview}
            artifactLink={artifactLink}
            setSelectedId={(id) => {
              setSelectedDocId(id);
              setSelectedDocIds(id ? [id] : []);
              setAnswer(null);
              setArtifactPreview(null);
            }}
            setSelectedIds={(ids) => {
              const unique = Array.from(new Set(ids)).slice(0, 8);
              setSelectedDocIds(unique);
              setSelectedDocId((prev) => (prev && unique.includes(prev) ? prev : (unique[0] ?? "")));
              setAnswer(null);
              setArtifactPreview(null);
            }}
            setQuestion={setQuestion}
            setArtifactObjective={setArtifactObjective}
            setArtifactFormat={setArtifactFormat}
            upload={uploadDocument}
            ask={askDocument}
            prepareArtifact={prepareArtifact}
            approveAndRender={promptApproveAndRender}
            removeDocument={promptRemoveDocument}
          />
        )}

        {workspace === "vision" && (
          <VisionWorkspace
            files={visionFiles}
            taskKind={visionKind}
            question={visionQuestion}
            result={visionResult}
            busy={busyAction === "vision"}
            detailedCaptureMode={detailedCaptureMode}
            setFiles={(files) => {
              setVisionFiles(files);
              setVisionResult(null);
            }}
            setTaskKind={(kind) => {
              setVisionKind(kind);
              setVisionResult(null);
            }}
            setQuestion={setVisionQuestion}
            submit={analyzeVision}
          />
        )}

        {workspace === "coding" && (
          <CodingWorkspace
            incomingCode={incomingCode}
            incomingTask={incomingTask}
            onClearIncoming={() => {
              setIncomingCode("");
              setIncomingTask("");
            }}
            inputFiles={codingInputFiles}
            setInputFiles={setCodingInputFiles}
            platformModels={platformModels}
            detailedCaptureMode={detailedCaptureMode}
            onCaptureConsumed={() => void refreshCaptureMode()}
            onRecordSession={recordSession}
            onRequestConfirm={(req) => {
              setConfirmRequest({
                ...req,
                onConfirm: async () => {
                  setConfirmBusy(true);
                  try {
                    await req.onConfirm();
                  } finally {
                    setConfirmBusy(false);
                    setConfirmRequest(null);
                  }
                },
              });
            }}
          />
        )}

        {/* Standalone Reasoning Workspace route hidden until backend implementation is complete */}

        {workspace === "models" && (
          <ModelsWorkspace
            inventory={platformModels}
            runtimeSnapshot={runtimeSnapshot}
            onRefresh={refreshPlatform}
            onRequestConfirm={(req) => {
              setConfirmRequest({
                ...req,
                onConfirm: async () => {
                  setConfirmBusy(true);
                  try {
                    await req.onConfirm();
                  } finally {
                    setConfirmBusy(false);
                    setConfirmRequest(null);
                  }
                },
              });
            }}
          />
        )}

        {workspace === "execution" && (
          <ExecutionAuditWorkspace
            sessionRecords={sessionRecords}
            runtimeSnapshot={runtimeSnapshot}
            onClearSessionRecords={() => setSessionRecords([])}
            onRequestConfirm={(req) => {
              setConfirmRequest({
                ...req,
                onConfirm: async () => {
                  setConfirmBusy(true);
                  try {
                    await req.onConfirm();
                  } finally {
                    setConfirmBusy(false);
                    setConfirmRequest(null);
                  }
                },
              });
            }}
          />
        )}

        {workspace === "settings" && (
          <SettingsWorkspace
            inventory={platformModels}
            status={platformStatus}
            networkConnection={networkConnection}
            internetState={internetState}
            runtimeSnapshot={runtimeSnapshot}
            detailedCaptureMode={detailedCaptureMode}
            onCaptureModeChange={setDetailedCaptureMode}
            onRefresh={refreshPlatform}
            onRefreshRuntime={() => void pollRuntimeOnce()}
            onNavigate={navigate}
          />
        )}
      </AppShell>

      <ConfirmDialog
        request={confirmRequest}
        busy={confirmBusy}
        onClose={() => setConfirmRequest(null)}
      />
    </>
  );
}
