import type { ReactNode } from "react";

export function EvidenceAccordion({
  countLabel,
  children,
}: {
  countLabel?: string;
  children: ReactNode;
}) {
  return (
    <details className="evidence-accordion">
      <summary className="evidence-accordion-summary">
        <span className="evidence-accordion-title">Evidence &amp; References</span>
        {countLabel && <span className="evidence-accordion-count mono">{countLabel}</span>}
      </summary>
      <div className="evidence-accordion-body">{children}</div>
    </details>
  );
}
