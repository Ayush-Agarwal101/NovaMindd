type CitationReference = {
  sourceName: string;
  pageNumber?: number | null;
};

type AnalysisReportInput = {
  subject: string;
  executiveSummary?: string;
  findings?: string[];
  structuredAnalysis?: unknown;
  citations?: CitationReference[];
  limitations?: string[];
};

export const DEFAULT_REPORT_LIMITATIONS = [
  "Reference checks confirm that cited sources resolve; they do not independently verify factual claims, calculations, or consistency. Review gaps and possible contradictions against the cited pages.",
];

const PRIVATE_OR_TECHNICAL_FIELD =
  /(?:^|_)(?:ids?|uuids?|traces?|requests?|prompts?|excerpts?|evidence|source_refs?|citations?|executions?|models?)(?:_|$)/i;

function label(value: string): string {
  return value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function safeReportText(value: string): string {
  return value
    .replace(/\b[0-9a-f]{8}-[0-9a-f-]{27,}:p\d+:[cs]\d+\b/gi, "[reference]")
    .replace(/\b[0-9a-f]{8}-[0-9a-f-]{27}\b/gi, "[reference]")
    .replace(/\bsource[-_]\d+\b/gi, "[reference]")
    .trim();
}

function safeStructuredText(value: unknown): string {
  if (typeof value === "string") return safeReportText(value);
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) {
    if (!value.length) return "";
    if (value.every((item) => item && typeof item === "object" && !Array.isArray(item))) {
      const rows = value as Record<string, unknown>[];
      const columns = Array.from(
        new Set(rows.flatMap((row) => Object.keys(row))).values(),
      ).filter((column) => !PRIVATE_OR_TECHNICAL_FIELD.test(column));
      if (!columns.length) return "";
      return [
        `| ${columns.map(label).join(" | ")} |`,
        `| ${columns.map(() => "---").join(" | ")} |`,
        ...rows.map(
          (row) =>
            `| ${columns
              .map((column) => safeStructuredText(row[column]).replaceAll("|", "\\|").replaceAll("\n", " "))
              .join(" | ")} |`,
        ),
      ].join("\n");
    }
    return value.map(safeStructuredText).filter(Boolean).map((item) => `- ${item}`).join("\n");
  }
  if (!value || typeof value !== "object") return "";
  return Object.entries(value as Record<string, unknown>)
    .filter(
      ([key, item]) =>
        !PRIVATE_OR_TECHNICAL_FIELD.test(key) &&
        item !== null &&
        item !== undefined &&
        item !== "",
    )
    .map(([key, item]) => `### ${label(key)}\n${safeStructuredText(item)}`)
    .filter((section) => !section.endsWith("\n"))
    .join("\n\n");
}

export function reportText(input: AnalysisReportInput): string {
  const sections = [`Subject: ${safeReportText(input.subject) || "Not specified"}`];
  if (input.executiveSummary?.trim()) {
    sections.push(`## Executive Summary\n${safeReportText(input.executiveSummary)}`);
  }
  const findings = (input.findings ?? []).map(safeReportText).filter(Boolean);
  if (findings.length) {
    sections.push(`## Findings\n${findings.map((finding) => `- ${finding}`).join("\n")}`);
  }
  const reviewFlags = findDirectionMismatches([
    input.executiveSummary ?? "",
    ...findings,
  ]);
  if (reviewFlags.length) {
    sections.push(`## Review Flags\n${reviewFlags.map((flag) => `- ${flag}`).join("\n")}`);
  }
  const structuredAnalysis = safeStructuredText(input.structuredAnalysis);
  if (structuredAnalysis) sections.push(`## Analysis Details\n${structuredAnalysis}`);
  const references = (input.citations ?? []).filter(
      (citation) =>
        citation.sourceName.trim() &&
        (citation.pageNumber === null ||
          citation.pageNumber === undefined ||
          Number.isInteger(citation.pageNumber)),
  );
  if (references.length) {
    const unique = Array.from(
      new Map(
        references.map((citation) => [
          `${citation.sourceName}|${citation.pageNumber}`,
          citation,
        ]),
      ).values(),
    );
    sections.push(
      `## Source References\n${unique
        .map((citation) =>
          citation.pageNumber === null || citation.pageNumber === undefined
            ? `- ${safeReportText(citation.sourceName)}`
            : `- ${safeReportText(citation.sourceName)}, page ${citation.pageNumber}`,
        )
        .join("\n")}`,
    );
  }
  const limitations = (input.limitations ?? DEFAULT_REPORT_LIMITATIONS)
    .map((item) => item.trim())
    .filter(Boolean);
  if (limitations.length) {
    sections.push(`## Limitations\n${limitations.map(safeReportText).map((item) => `- ${item}`).join("\n")}`);
  }
  return sections.join("\n\n");
}

export function findDirectionMismatches(texts: string[]): string[] {
  const warnings = new Set<string>();
  const assertion =
    /(?<metric>[\p{L}][\p{L}\p{N} %()./_-]{0,48}?)\s+(?<direction>decreased|declined|fell|dropped|increased|rose|grew|improved)\b.{0,32}?\bfrom\s+(?<first>-?[\d,.]+%?)\s+to\s+(?<second>-?[\d,.]+%?)/giu;
  for (const text of texts) {
    for (const match of text.matchAll(assertion)) {
      const first = Number((match.groups?.first ?? "").replace(/[,%]/g, ""));
      const second = Number((match.groups?.second ?? "").replace(/[,%]/g, ""));
      const direction = match.groups?.direction?.toLowerCase();
      const metric = match.groups?.metric?.trim();
      const saysDown = ["decreased", "declined", "fell", "dropped"].includes(direction ?? "");
      if (
        !metric ||
        !Number.isFinite(first) ||
        !Number.isFinite(second) ||
        first === second ||
        (saysDown ? second < first : second > first)
      ) {
        continue;
      }
      warnings.add(
        `The stated ${saysDown ? "decrease" : "increase"} for “${metric}” conflicts with the accompanying values (${match.groups?.first} to ${match.groups?.second}). Confirm the direction against the cited source.`,
      );
    }
  }
  return [...warnings];
}

export function reportCitations(
  value: unknown,
  documentNames: Map<string, string>,
): CitationReference[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item, index) => {
    if (!item || typeof item !== "object") return [];
    const citation = item as Record<string, unknown>;
    const pageNumber = citation.page_number;
    if (typeof pageNumber === "number" && !Number.isInteger(pageNumber)) return [];
    const documentId = typeof citation.document_id === "string" ? citation.document_id : "";
    const sourceName = documentNames.get(documentId) ?? `Source ${index + 1}`;
    return [
      {
        sourceName,
        pageNumber: Number.isInteger(pageNumber) ? (pageNumber as number) : null,
      },
    ];
  });
}

export function sourceNameByDocumentId(documents: { document_id: string; filename: string }[]) {
  return new Map(documents.map((document) => [document.document_id, document.filename]));
}
