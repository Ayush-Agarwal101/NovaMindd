import { useState, type ReactNode } from "react";
import type {
  InternetAvailability,
  ModelTrace,
  NetworkLinkState,
  RuntimeChange,
  RuntimeSnapshot,
  WorkspaceId,
} from "../types/api";
import { BrandMark } from "./BrandMark";
import {
  IconAudit,
  IconClose,
  IconCode,
  IconDocument,
  IconMenu,
  IconModels,
  IconOverview,
  IconPanelRight,
  IconReasoning,
  IconSettings,
  IconVision,
  IconWorkflow,
} from "./Icons";
import { ModelTracePanel } from "./ModelTracePanel";
import { RuntimeMonitor } from "./RuntimeMonitor";
import {
  StatusPill,
  internetIndicatorState,
  internetLabel,
  networkLinkIndicatorState,
  networkLinkLabel,
} from "./StatusBadge";
import { ThemeSwitcher } from "./ThemeSwitcher";

export type NavItem = {
  id: WorkspaceId;
  label: string;
  shortLabel: string;
  group: "core" | "pipelines" | "system";
};

export const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview", shortLabel: "Overview", group: "core" },
  { id: "unified", label: "Unified Workspace", shortLabel: "Unified", group: "core" },
  {
    id: "documents",
    label: "Document Intelligence",
    shortLabel: "Documents",
    group: "pipelines",
  },
  { id: "vision", label: "Vision Intelligence", shortLabel: "Vision", group: "pipelines" },
  { id: "coding", label: "Coding Workspace", shortLabel: "Coding", group: "pipelines" },
  // Hidden until standalone Reasoning backend is complete (implementation retained in workspaces/ReasoningWorkspace.tsx)
  // {
  //   id: "reasoning",
  //   label: "Reasoning Workspace",
  //   shortLabel: "Reasoning",
  //   group: "pipelines",
  // },
  { id: "models", label: "Models", shortLabel: "Models", group: "system" },
  { id: "execution", label: "Execution & Trace", shortLabel: "Trace", group: "system" },
  { id: "settings", label: "Settings", shortLabel: "Settings", group: "system" },
];

function NavIcon({ id }: { id: WorkspaceId }) {
  switch (id) {
    case "overview":
      return <IconOverview size={16} />;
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
    case "models":
      return <IconModels size={16} />;
    case "execution":
      return <IconAudit size={16} />;
    case "settings":
      return <IconSettings size={16} />;
  }
}

export function AppShell({
  workspace,
  onNavigate,
  serviceOnline,
  authenticated,
  networkConnection,
  internetState,
  runtimeSnapshot,
  runtimeFailed,
  runtimeChanges,
  runtimeOpen,
  onToggleRuntime,
  onRefreshRuntime,
  globalError,
  errorTrace,
  onDismissError,
  children,
}: {
  workspace: WorkspaceId;
  onNavigate: (next: WorkspaceId) => void;
  serviceOnline: boolean | null;
  authenticated: boolean | null;
  networkConnection: NetworkLinkState;
  internetState: InternetAvailability;
  runtimeSnapshot: RuntimeSnapshot | null;
  runtimeFailed: boolean;
  runtimeChanges: RuntimeChange[];
  runtimeOpen: boolean;
  onToggleRuntime: () => void;
  onRefreshRuntime: () => void;
  globalError: string;
  errorTrace: ModelTrace[];
  onDismissError: () => void;
  children: ReactNode;
}) {
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const activeNav = NAV_ITEMS.find((item) => item.id === workspace) ?? NAV_ITEMS[0];

  const runtimeActiveWork =
    !runtimeFailed &&
    runtimeSnapshot?.status === "available" &&
    (runtimeSnapshot.activity.active_inferences.length > 0 ||
      runtimeSnapshot.activity.workflow_stages.length > 0);

  const runtimeDotClass =
    runtimeFailed || runtimeSnapshot?.status === "unavailable"
      ? "dot-danger"
      : runtimeSnapshot?.status === "available"
        ? runtimeActiveWork
          ? "dot-active"
          : "dot-ok"
        : "dot-warn";

  const groups: { key: NavItem["group"]; label: string }[] = [
    { key: "core", label: "Workspace" },
    { key: "pipelines", label: "Intelligence" },
    { key: "system", label: "System" },
  ];

  function handleSelect(id: WorkspaceId) {
    onNavigate(id);
    setMobileNavOpen(false);
  }

  return (
    <div className={`app-shell ${runtimeOpen ? "with-runtime" : "no-runtime"}`}>
      {mobileNavOpen && (
        <div
          className="mobile-nav-backdrop"
          onClick={() => setMobileNavOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside className={`sidebar ${mobileNavOpen ? "open" : ""}`} aria-label="Primary navigation">
        <div className="sidebar-header">
          <a
            href="#overview"
            className="sidebar-brand"
            onClick={(event) => {
              event.preventDefault();
              handleSelect("overview");
            }}
            aria-label="SovereignAI Overview"
          >
            <BrandMark />
          </a>
          <button
            type="button"
            className="icon-btn mobile-close-btn"
            onClick={() => setMobileNavOpen(false)}
            aria-label="Close navigation"
          >
            <IconClose size={16} />
          </button>
        </div>

        <nav className="sidebar-nav">
          {groups.map((group) => (
            <div className="nav-group" key={group.key}>
              <div className="nav-group-label">{group.label}</div>
              {NAV_ITEMS.filter((item) => item.group === group.key).map((item) => {
                const isActive = workspace === item.id;
                return (
                  <a
                    key={item.id}
                    href={`#${item.id}`}
                    className={`nav-item ${isActive ? "active" : ""}`}
                    aria-current={isActive ? "page" : undefined}
                    onClick={(event) => {
                      event.preventDefault();
                      handleSelect(item.id);
                    }}
                  >
                    <span className="nav-icon">
                      <NavIcon id={item.id} />
                    </span>
                    <span className="nav-label">{item.label}</span>
                  </a>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div
            className="sidebar-runtime-box"
            title="API access is restricted to local connections on this device."
          >
            <div className="sidebar-runtime-row">
              <span
                className={`status-dot ${
                  serviceOnline === true && authenticated === true
                    ? "dot-ok"
                    : serviceOnline === false || authenticated === false
                      ? "dot-danger"
                      : "dot-warn"
                }`}
              />
              <span className="sidebar-runtime-label">
                {serviceOnline === true
                  ? authenticated === true
                    ? "Local API Connected"
                    : authenticated === false
                      ? "API Auth Failed"
                      : "Verifying Session"
                  : serviceOnline === false
                    ? "Local API Offline"
                    : "Connecting…"}
              </span>
            </div>
            <p className="sidebar-runtime-note">
              Backend running locally. No remote inference fallback or automatic model downloads.
            </p>
          </div>
        </div>
      </aside>

      <div className="shell-main">
        <header className="global-header">
          <div className="header-left">
            <button
              type="button"
              className="icon-btn mobile-menu-btn"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation"
            >
              <IconMenu size={18} />
            </button>
            <div className="header-title-block">
              <div className="header-title-row">
                <h1>{activeNav.label}</h1>
              </div>
            </div>
          </div>

          <div className="header-right">
            <div className="header-indicators">
              <StatusPill
                state={networkLinkIndicatorState(networkConnection)}
                label={networkLinkLabel(networkConnection)}
                title="Local network interface link state reported by NetworkManager"
              />
              <StatusPill
                state={internetIndicatorState(internetState)}
                label={internetLabel(internetState)}
                title="Host Internet connectivity classification reported by NetworkManager"
              />
            </div>

            <ThemeSwitcher variant="compact" />

            <button
              type="button"
              className={`runtime-toggle-btn ${runtimeOpen ? "active" : ""}`}
              onClick={onToggleRuntime}
              aria-pressed={runtimeOpen}
              title={runtimeOpen ? "Collapse Runtime Monitor" : "Expand Runtime Monitor"}
            >
              <span className={`status-dot ${runtimeDotClass}`} aria-hidden="true" />
              <IconPanelRight size={14} />
              <span className="runtime-toggle-label">Runtime Monitor</span>
            </button>
          </div>
        </header>

        <div className="shell-body">
          <main className="workspace-stage">
            {globalError && (
              <div className="global-alert" role="alert">
                <div className="global-alert-main">
                  <strong>Request failed</strong>
                  <span>{globalError}</span>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={onDismissError}
                    aria-label="Dismiss error"
                  >
                    <IconClose size={15} />
                  </button>
                </div>
                {errorTrace.length > 0 && (
                  <details className="alert-trace-details">
                    <summary>Inspect model execution trace ({errorTrace.length})</summary>
                    <ModelTracePanel events={errorTrace} />
                  </details>
                )}
              </div>
            )}

            <div className="workspace-container">{children}</div>

            <footer className="workspace-footer mono">
              <span>LOCAL AI · HUMAN APPROVAL · SOURCE REFERENCES</span>
              <span>SOVEREIGNAI</span>
            </footer>
          </main>

          <RuntimeMonitor
            snapshot={runtimeSnapshot}
            requestFailed={runtimeFailed}
            changes={runtimeChanges}
            open={runtimeOpen}
            onClose={onToggleRuntime}
            onRefresh={onRefreshRuntime}
          />
        </div>
      </div>
    </div>
  );
}
