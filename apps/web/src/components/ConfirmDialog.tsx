import { useEffect } from "react";
import { IconAlert, IconClose, IconLock } from "./Icons";

export type ConfirmRequest = {
  title: string;
  description: string;
  detail?: string;
  confirmLabel: string;
  tone?: "accent" | "danger";
  onConfirm: () => void | Promise<void>;
};

export function ConfirmDialog({
  request,
  busy = false,
  onClose,
}: {
  request: ConfirmRequest | null;
  busy?: boolean;
  onClose: () => void;
}) {
  useEffect(() => {
    if (!request) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !busy) onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [request, busy, onClose]);

  if (!request) return null;

  return (
    <div className="modal-backdrop" role="presentation" onClick={() => !busy && onClose()}>
      <div
        className="modal-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="confirm-dialog-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <div className="modal-title-row">
            <span className={`modal-icon modal-icon-${request.tone ?? "accent"}`}>
              {request.tone === "danger" ? <IconAlert size={16} /> : <IconLock size={16} />}
            </span>
            <div>
              <span className="eyebrow-label">HUMAN APPROVAL REQUIRED</span>
              <h3 id="confirm-dialog-title">{request.title}</h3>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            disabled={busy}
            aria-label="Cancel approval"
          >
            <IconClose size={16} />
          </button>
        </div>

        <div className="modal-body">
          <p>{request.description}</p>
          {request.detail && <div className="modal-detail mono">{request.detail}</div>}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn btn-ghost" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button
            type="button"
            className={`btn ${request.tone === "danger" ? "btn-danger" : "btn-primary"}`}
            disabled={busy}
            onClick={() => {
              void request.onConfirm();
            }}
          >
            {busy ? "Processing…" : request.confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
