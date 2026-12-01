import type { ReactNode } from "react";

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const tokens: ReactNode[] = [];
  const pattern = /(\*\*[^*\n]+?\*\*|`[^`\n]+?`|\*[^*\n]+?\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let tokenIdx = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      tokens.push(text.slice(lastIndex, match.index));
    }
    const raw = match[0];
    if (raw.startsWith("**") && raw.endsWith("**")) {
      tokens.push(<strong key={`${keyPrefix}-b-${tokenIdx++}`}>{raw.slice(2, -2)}</strong>);
    } else if (raw.startsWith("`") && raw.endsWith("`")) {
      tokens.push(
        <code className="md-inline-code mono" key={`${keyPrefix}-c-${tokenIdx++}`}>
          {raw.slice(1, -1)}
        </code>,
      );
    } else if (raw.startsWith("*") && raw.endsWith("*")) {
      tokens.push(<em key={`${keyPrefix}-i-${tokenIdx++}`}>{raw.slice(1, -1)}</em>);
    } else {
      tokens.push(raw);
    }
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    tokens.push(text.slice(lastIndex));
  }
  return tokens;
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes("|")) return false;
  const cells = trimmed
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
  return cells.length > 0 && cells.every((c) => /^:?-{3,}:?$/.test(c));
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

export function MarkdownContent({ content }: { content: string }) {
  const lines = content.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  let blockKey = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith("```")) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push(
        <pre className="code-block md-code-block" key={`code-${blockKey++}`}>
          {codeLines.join("\n")}
        </pre>,
      );
      continue;
    }

    // Heading (# .. ####)
    const headingMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const headingText = headingMatch[2].trim();
      const k = `h-${blockKey++}`;
      if (level === 1) {
        blocks.push(<h3 className="md-h1" key={k}>{renderInline(headingText, k)}</h3>);
      } else if (level === 2) {
        blocks.push(<h4 className="md-h2" key={k}>{renderInline(headingText, k)}</h4>);
      } else {
        blocks.push(<h5 className="md-h3" key={k}>{renderInline(headingText, k)}</h5>);
      }
      i += 1;
      continue;
    }

    // Markdown table
    if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const k = `tbl-${blockKey++}`;
      blocks.push(
        <div className="table-scroll md-table-wrap" key={k}>
          <table className="data-table">
            <thead>
              <tr>
                {headers.map((h, hIdx) => (
                  <th key={`${k}-h-${hIdx}`}>{renderInline(h, `${k}-h-${hIdx}`)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rIdx) => (
                <tr key={`${k}-r-${rIdx}`}>
                  {headers.map((_, cIdx) => (
                    <td key={`${k}-r-${rIdx}-c-${cIdx}`}>
                      {renderInline(row[cIdx] ?? "", `${k}-r-${rIdx}-c-${cIdx}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Unordered bullet list
    if (/^[-*•]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ""));
        i += 1;
      }
      const k = `ul-${blockKey++}`;
      blocks.push(
        <ul className="md-list" key={k}>
          {items.map((item, idx) => (
            <li key={`${k}-${idx}`}>{renderInline(item, `${k}-${idx}`)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    // Ordered numbered list
    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+[.)]\s+/, ""));
        i += 1;
      }
      const k = `ol-${blockKey++}`;
      blocks.push(
        <ol className="md-list md-ol" key={k}>
          {items.map((item, idx) => (
            <li key={`${k}-${idx}`}>{renderInline(item, `${k}-${idx}`)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    // Paragraph (collect consecutive non-special lines; keep single-newline bold section lead-ins separate)
    const paraLines: string[] = [];
    while (i < lines.length) {
      const current = lines[i].trim();
      if (
        !current ||
        current.startsWith("```") ||
        /^#{1,4}\s+/.test(current) ||
        /^[-*•]\s+/.test(current) ||
        /^\d+[.)]\s+/.test(current) ||
        (current.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) ||
        (paraLines.length > 0 && /^\*\*[^*\n]{2,60}:\*\*/.test(current))
      ) {
        break;
      }
      paraLines.push(current);
      i += 1;
    }
    const k = `p-${blockKey++}`;
    blocks.push(
      <p className="md-paragraph" key={k}>
        {renderInline(paraLines.join(" "), k)}
      </p>,
    );
  }

  return <div className="md-document">{blocks}</div>;
}
