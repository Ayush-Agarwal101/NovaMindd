import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { build } from "esbuild";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

const cacheDirectory = path.join(process.cwd(), "node_modules", ".cache");
await mkdir(cacheDirectory, { recursive: true });
const temporary = await mkdtemp(path.join(cacheDirectory, "md-render-"));
try {
  const outputDirectory = path.join(temporary, "compiled");
  await build({
    entryPoints: {
      MarkdownContent: path.join(process.cwd(), "src/components/MarkdownContent.tsx"),
      visionAnswer: path.join(process.cwd(), "src/workspaces/visionAnswer.ts"),
    },
    outdir: outputDirectory,
    bundle: true,
    format: "esm",
    platform: "node",
    packages: "external",
  });
  const { MarkdownContent } = await import(pathToFileURL(path.join(outputDirectory, "MarkdownContent.js")).href);
  const { formatVisionAnswer } = await import(pathToFileURL(path.join(outputDirectory, "visionAnswer.js")).href);
  const html = renderToStaticMarkup(createElement(MarkdownContent, {
    content: [
      "# Heading",
      "",
      "A **bold** and *italic* `code` sample with \\* escaped marks and [inert](https://example.invalid).",
      "",
      "- outer",
      "  - nested",
      "",
      "1. first step",
      "2. second step",
      "",
      "> quoted **text**",
      "",
      "---",
      "",
      "| Name | Value |",
      "| --- | --- |",
      "| cell | 42 |",
      "",
      "```txt",
      "<not markup>",
    ].join("\n"),
  }));

  for (const expected of [
    "<h2", "<strong>bold</strong>", "<em>italic</em>", "<code", "escaped marks",
    "<ul", "nested", "<ol", "first step", "<p", "<blockquote", "<hr", "<table", "&lt;not markup&gt;",
  ]) assert.ok(html.includes(expected), `expected rendered output to contain ${expected}`);
  assert.equal((html.match(/<ul/g) ?? []).length, 2, "nested list should remain nested");
  assert.ok(!html.includes("<a "), "Markdown links must not become active anchors");
  assert.ok(!html.includes("<img"), "Markdown images must not load remote images");

  const plainJointAnswer = "Cell C3 has the highest defect rate at 17.4% (Image 1). Cell C3 is the top defect-rate cell at 17.4% (Image 1). Maintenance delays are the largest downtime cause at 31% (Image 2); bearing failure ranks second at 24% (Image 2). The top two causes combine for 55% (Image 2). The bearing label is partly obscured, so its 24% reading is uncertain.";
  const findings = [
    { statement: "Cell C3 has the highest defect rate.", value: "17.4%", answer_critical: true, image_indices: [1] },
    { statement: "Maintenance delays are the largest downtime cause.", value: "31%", answer_critical: true, image_indices: [2] },
    { statement: "Bearing failure ranks second.", value: "24%", answer_critical: true, image_indices: [2] },
    { statement: "The top two causes have a combined share.", value: "55%", answer_critical: true, image_indices: [2] },
  ];
  const structuredFallback = formatVisionAnswer(plainJointAnswer, findings);
  assert.ok(structuredFallback.includes("### Image 1") && structuredFallback.includes("### Image 2"));
  assert.equal((structuredFallback.match(/^- /gm) ?? []).length, 4);
  assert.ok(!structuredFallback.includes("Cell C3 is the top defect-rate cell"), "duplicate prose should be replaced");
  assert.ok(structuredFallback.includes("17.4%") && structuredFallback.includes("31%"));
  assert.ok(structuredFallback.includes("24%") && structuredFallback.includes("55%"));
  assert.ok(structuredFallback.includes("partly obscured") && structuredFallback.includes("uncertain"));
  const fallbackHtml = renderToStaticMarkup(createElement(MarkdownContent, { content: structuredFallback }));
  assert.ok(fallbackHtml.includes("<h4"), "image groups should render as headings");
  assert.ok(fallbackHtml.includes("<ul"), "restructured findings should render as a list");
  assert.ok(fallbackHtml.includes("Image 1") && fallbackHtml.includes("Image 2"));
  assert.equal(
    formatVisionAnswer("## Existing structure\n\n- Existing item", findings),
    "## Existing structure\n\n- Existing item",
    "model-authored Markdown must pass through unchanged",
  );
  assert.equal(
    formatVisionAnswer("First paragraph.\n\nSecond paragraph.", findings),
    "First paragraph.\n\nSecond paragraph.",
    "existing paragraph structure must pass through unchanged",
  );
} finally {
  await rm(temporary, { recursive: true, force: true });
}
