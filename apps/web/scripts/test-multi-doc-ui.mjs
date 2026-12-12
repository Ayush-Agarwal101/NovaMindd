import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { build } from "esbuild";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

const cacheDirectory = path.join(process.cwd(), "node_modules", ".cache");
await mkdir(cacheDirectory, { recursive: true });
const temporary = await mkdtemp(path.join(cacheDirectory, "multi-doc-ui-"));

try {
  const outputDirectory = path.join(temporary, "compiled");
  await build({
    entryPoints: {
      DocumentWorkspace: path.join(process.cwd(), "src/workspaces/DocumentWorkspace.tsx"),
    },
    outdir: outputDirectory,
    bundle: true,
    format: "esm",
    platform: "node",
    packages: "external",
  });

  const { DocumentWorkspace, MAX_DOCUMENT_SELECTION, toggleSelectedDocumentIds } = await import(
    pathToFileURL(path.join(outputDirectory, "DocumentWorkspace.js")).href
  );

  // 1) Selection toggle & max limit (8)
  assert.equal(MAX_DOCUMENT_SELECTION, 8);
  let ids = [];
  for (let i = 1; i <= 8; i += 1) {
    const res = toggleSelectedDocumentIds(ids, `doc-${i}`);
    assert.equal(res.limitReached, false);
    ids = res.next;
  }
  assert.equal(ids.length, 8);
  const overLimit = toggleSelectedDocumentIds(ids, "doc-9");
  assert.equal(overLimit.limitReached, true);
  assert.equal(overLimit.next.length, 8);
  const removed = toggleSelectedDocumentIds(ids, "doc-2");
  assert.equal(removed.limitReached, false);
  assert.equal(removed.next.includes("doc-2"), false);

  const docs = [
    {
      document_id: "doc-1",
      filename: "cooling_manual.pdf",
      page_count: 4,
      created_at: "2026-12-10T10:00:00Z",
      ingestion_status: "ready",
    },
    {
      document_id: "doc-2",
      filename: "valve_manual.pdf",
      page_count: 3,
      created_at: "2026-12-10T10:05:00Z",
      ingestion_status: "ready",
    },
  ];

  const baseProps = {
    documents: docs,
    selectedId: "doc-1",
    selectedIds: ["doc-1", "doc-2"],
    selectedDocument: docs[0],
    answer: {
      status: "answered",
      claims: [
        {
          text: "Cooling limit is 42.5 bar and valves calibrate every 90 days.",
          citations: [
            {
              evidence_id: "doc-1:p1:c0",
              document_id: "doc-1",
              document_name: "cooling_manual.pdf",
              page_number: 1,
              section: "1.1 Cooling Loop",
              excerpt: "Primary chiller pressure limit is 42.5 bar.",
            },
            {
              evidence_id: "doc-2:p2:c0",
              document_id: "doc-2",
              document_name: "valve_manual.pdf",
              page_number: 2,
              section: "2.1 Valve Schedule",
              excerpt: "Intake valve calibration runs every 90 days.",
            },
          ],
        },
      ],
    },
    answerKind: "answer",
    question: "Compare cooling limits and valve schedules.",
    busyAction: "",
    detailedCaptureMode: "off",
    artifactObjective: "",
    artifactFormat: "docx",
    artifactPreview: null,
    artifactLink: "",
    setSelectedId: () => {},
    setSelectedIds: () => {},
    setQuestion: () => {},
    setArtifactObjective: () => {},
    setArtifactFormat: () => {},
    upload: async () => undefined,
    ask: async () => {},
    prepareArtifact: async () => {},
    approveAndRender: () => {},
    removeDocument: () => {},
  };

  // 2) Multi-document UI renders chips, disabled summary, and document-attributed citations
  const multiHtml = renderToStaticMarkup(createElement(DocumentWorkspace, baseProps));
  assert(multiHtml.includes("Selected Documents (2 / 8)"));
  assert(multiHtml.includes("Remove cooling_manual.pdf from selection"));
  assert(multiHtml.includes("Remove valve_manual.pdf from selection"));
  assert(multiHtml.includes("1.1 Cooling Loop"));
  assert(multiHtml.includes("2.1 Valve Schedule"));
  assert(multiHtml.includes("Page 1"));
  assert(multiHtml.includes("Page 2"));
  assert(multiHtml.includes("Full-document summary supports one document at a time."));

  // 3) Single-document UI preserves single-document header and summary button
  const singleHtml = renderToStaticMarkup(
    createElement(DocumentWorkspace, {
      ...baseProps,
      selectedIds: ["doc-1"],
      answer: null,
    }),
  );
  assert(singleHtml.includes("Selected Document"));
  assert(singleHtml.includes("Document Details"));
  assert(!singleHtml.includes("Full-document summary supports one document at a time."));

  // 4) Insufficient evidence state renders warning banner
  const insufficientHtml = renderToStaticMarkup(
    createElement(DocumentWorkspace, {
      ...baseProps,
      answer: {
        status: "insufficient_evidence",
        claims: [],
        message: "Not enough matching evidence across selected documents.",
      },
    }),
  );
  assert(insufficientHtml.includes("Insufficient evidence:"));
  assert(insufficientHtml.includes("Not enough matching evidence across selected documents."));

  console.log("Multi-document DocumentWorkspace UI tests passed.");
} finally {
  await rm(temporary, { recursive: true, force: true });
}
