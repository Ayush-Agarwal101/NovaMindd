import type {
  ConnectionState,
  InternetAvailability,
  NetworkLinkState,
} from "../types/api";

export function internetLabel(state: InternetAvailability): string {
  if (state === "available") return "Internet: Available";
  if (state === "no_internet") return "Internet: No Internet";
  if (state === "checking") return "Internet: Checking";
  return "Internet: Unknown";
}

export function networkLinkLabel(state: NetworkLinkState): string {
  if (state === "connected_wifi") return "Network: Wi-Fi Connected";
  if (state === "connected_ethernet") return "Network: Ethernet Connected";
  if (state === "disconnected") return "Network: Disconnected";
  return "Network: Unknown";
}

export function networkLinkIndicatorState(state: NetworkLinkState): ConnectionState {
  if (state === "connected_wifi" || state === "connected_ethernet") return "connected";
  if (state === "disconnected") return "disconnected";
  return "unavailable";
}

export function internetIndicatorState(state: InternetAvailability): ConnectionState {
  if (state === "available") return "connected";
  if (state === "no_internet") return "disconnected";
  if (state === "checking") return "checking";
  return "unavailable";
}

export function connectionLabel(state: ConnectionState): string {
  if (state === "connected") return "Connected";
  if (state === "disconnected") return "Disconnected";
  if (state === "checking") return "Checking";
  return "Unavailable";
}

export function formatTime(value?: string | null): string {
  if (!value) return "Not observed";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleTimeString();
}

export function formatDateTime(value?: string | null): string {
  if (!value) return "Not observed";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
}

export function StatusPill({
  state,
  label,
  title,
}: {
  state: ConnectionState;
  label: string;
  title?: string;
}) {
  return (
    <span className={`status-pill status-pill-${state}`} role="status" aria-live="polite" title={title}>
      <span className="status-dot" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function PipelineBadge({ pipeline }: { pipeline: string }) {
  const normalized = pipeline.toLowerCase();
  return <span className={`pipeline-tag pipeline-${normalized}`}>{pipeline}</span>;
}

export function StageStatusBadge({ status }: { status: string }) {
  const normalized = status.toLowerCase();
  const tone =
    normalized === "completed" || normalized === "valid" || normalized === "answered"
      ? "success"
      : normalized === "failed" || normalized === "invalid"
        ? "danger"
        : normalized === "skipped" || normalized === "insufficient_evidence"
          ? "warning"
          : "neutral";
  return <span className={`badge badge-${tone}`}>{status.replaceAll("_", " ")}</span>;
}
