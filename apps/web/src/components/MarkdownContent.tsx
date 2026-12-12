import { createElement, type ReactNode } from "react";

/**
 * Safe answer renderer for headings, paragraphs, emphasis, code, lists, quotes, rules, and tables.
 * Links and images stay inert text; this intentionally supports only a small Markdown subset.
 */
function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const result: ReactNode[] = [];
  const pattern = /\\([\\`*_[\]{}()#+.!>|~-])|(`+)([^`]*?)\2|(!?)\[([^\]]*)\]\([^)]*\)|(\*\*|__)(?=\S)(.+?\S)\6|([*_])(?=\S)(.+?\S)\8/g;
  let cursor = 0;
  let match: RegExpExecArray | null;
  let index = 0;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > cursor) result.push(text.slice(cursor, match.index));
    const key = `${keyPrefix}-${index++}`;
    if (match[1] !== undefined) {
      result.push(match[1]);
    } else if (match[2]) {
      result.push(<code className="md-inline-code mono" key={key}>{match[3]}</code>);
    } else if (match[4] !== undefined) {
      // Keep link labels readable, but never create active links or remote images.
      result.push(match[5]);
    } else if (match[6]) {
      result.push(<strong key={key}>{match[7]}</strong>);
    } else if (match[8]) {
      result.push(<em key={key}>{match[9]}</em>);
    }
    cursor = pattern.lastIndex;
  }
  if (cursor < text.length) result.push(text.slice(cursor));
  return result;
}

function cells(line: string): string[] {
  const value = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  // Escaped pipes are not table separators in this small Markdown subset.
  return value.split(/(?<!\\)\|/).map((cell) => cell.trim().replace(/\\\|/g, "|"));
}

function isTableSeparator(line: string): boolean {
  return line.includes("|") && cells(line).every((cell) => /^:?-{3,}:?$/.test(cell));
}

function listMarker(line: string): { indent: number; ordered: boolean; text: string } | null {
  const match = /^(\s*)(?:([-+*])|(\d+)[.)])\s+(.+?)\s*$/.exec(line);
  return match
    ? { indent: match[1].replace(/\t/g, "  ").length, ordered: Boolean(match[3]), text: match[4] }
    : null;
}

function isBlockStart(lines: string[], index: number): boolean {
  const line = lines[index]?.trim() ?? "";
  return !line || /^(```+|~~~+)/.test(line) || /^#{1,6}\s+/.test(line) ||
    /^>/.test(line) || /^(?:[-*_]\s*){3,}$/.test(line) || Boolean(listMarker(lines[index])) ||
    (index + 1 < lines.length && isTableSeparator(lines[index + 1]));
}

function renderList(lines: string[], start: number, key: string): { node: ReactNode; next: number } {
  const first = listMarker(lines[start])!;
  const baseIndent = first.indent;
  const items: ReactNode[] = [];
  let index = start;
  while (index < lines.length) {
    const marker = listMarker(lines[index]);
    if (!marker || marker.indent < baseIndent) break;
    if (marker.indent > baseIndent) break;
    const itemKey = `${key}-item-${items.length}`;
    const content: ReactNode[] = [renderInline(marker.text, itemKey)];
    index += 1;
    while (index < lines.length) {
      const nextMarker = listMarker(lines[index]);
      if (nextMarker && nextMarker.indent <= baseIndent) break;
      if (!lines[index].trim()) {
        let lookahead = index + 1;
        while (lookahead < lines.length && !lines[lookahead].trim()) lookahead += 1;
        if (listMarker(lines[lookahead])?.indent! > baseIndent) { index += 1; continue; }
        break;
      }
      if (nextMarker && nextMarker.indent > baseIndent) {
        const nested = renderList(lines, index, `${itemKey}-nested-${content.length}`);
        content.push(nested.node);
        index = nested.next;
      } else if (/^\s+\S/.test(lines[index])) {
        content.push(<span className="md-list-continuation" key={`${itemKey}-cont-${content.length}`}>{renderInline(lines[index].trim(), `${itemKey}-cont-${content.length}`)}</span>);
        index += 1;
      } else break;
    }
    items.push(<li key={itemKey}>{content}</li>);
  }
  const Tag = first.ordered ? "ol" : "ul";
  return { node: createElement(Tag, { className: `md-list${first.ordered ? " md-ol" : ""}`, key }, items), next: index };
}

function renderBlocks(input: string[], keyPrefix: string): ReactNode[] {
  const lines = input;
  const output: ReactNode[] = [];
  let index = 0;
  let block = 0;
  while (index < lines.length) {
    const raw = lines[index];
    const line = raw.trim();
    const key = `${keyPrefix}-b${block++}`;
    if (!line) { index += 1; continue; }
    const fence = /^(```+|~~~+)(.*)$/.exec(line);
    if (fence) {
      const code: string[] = [];
      index += 1;
      while (index < lines.length && !new RegExp(`^\\s*${fence[1][0]}{${fence[1].length},}`).test(lines[index])) code.push(lines[index++]);
      if (index < lines.length) index += 1;
      output.push(<pre className="code-block md-code-block" key={key}><code>{code.join("\n")}</code></pre>);
      continue;
    }
    const heading = /^(#{1,6})\s+(.+?)\s*#*$/.exec(line);
    if (heading) {
      const level = Math.min(heading[1].length, 4) + 1;
      output.push(createElement(`h${level}`, { className: `md-heading md-h${Math.min(level - 1, 4)}`, key }, renderInline(heading[2], key)));
      index += 1;
      continue;
    }
    if (/^(?:[-*_]\s*){3,}$/.test(line)) { output.push(<hr className="md-rule" key={key} />); index += 1; continue; }
    if (line.startsWith(">")) {
      const quote: string[] = [];
      while (index < lines.length && /^\s*>/.test(lines[index])) quote.push(lines[index++].replace(/^\s*> ?/, ""));
      output.push(<blockquote className="md-quote" key={key}>{renderBlocks(quote, key)}</blockquote>);
      continue;
    }
    if (index + 1 < lines.length && isTableSeparator(lines[index + 1]) && line.includes("|")) {
      const headers = cells(line); index += 2; const rows: string[][] = [];
      while (index < lines.length && lines[index].trim().includes("|") && lines[index].trim()) rows.push(cells(lines[index++]));
      output.push(<div className="table-scroll md-table-wrap" key={key}><table className="data-table md-table"><thead><tr>{headers.map((cell, col) => <th key={`${key}-h${col}`}>{renderInline(cell, `${key}-h${col}`)}</th>)}</tr></thead><tbody>{rows.map((row, r) => <tr key={`${key}-r${r}`}>{headers.map((_, col) => <td key={`${key}-r${r}c${col}`}>{renderInline(row[col] ?? "", `${key}-r${r}c${col}`)}</td>)}</tr>)}</tbody></table></div>);
      continue;
    }
    if (listMarker(raw)) {
      const parsed = renderList(lines, index, key);
      output.push(parsed.node);
      index = Math.max(parsed.next, index + 1);
      continue;
    }
    const paragraph: string[] = [];
    while (index < lines.length && !isBlockStart(lines, index)) paragraph.push(lines[index++].trim());
    if (!paragraph.length) { paragraph.push(lines[index++].trim()); }
    output.push(<p className="md-paragraph" key={key}>{renderInline(paragraph.join(" "), key)}</p>);
  }
  return output;
}

export function MarkdownContent({ content }: { content: string }) {
  return <div className="md-document">{renderBlocks(content.replace(/\r\n?/g, "\n").split("\n"), "md")}</div>;
}
