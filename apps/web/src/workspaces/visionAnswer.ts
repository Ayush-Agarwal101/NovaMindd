type VisionFindingForDisplay = {
  statement: string;
  value: string | null;
  answer_critical: boolean;
  image_indices: number[];
};

const BLOCK_MARKDOWN = /^(?:\s{0,3}(?:#{1,6}\s|[-+*]\s|\d+[.)]\s|>|```|~~~)|\s*\|.*\|\s*)/m;
const NUMBER_OR_UNIT = /(?<![A-Za-z0-9])\d+(?:[.,]\d+)?\s*(?:%|percent|hours?|minutes?|seconds?|days?|kg|g|km|m|cm|mm)?/gi;
const IMAGE_REFERENCE = /\bImage\s+(\d+)\b/gi;
const QUALIFIERS = /\b(?:but|however|although|whereas|may|might|could|possibly|probably|likely|unlikely|suggests?|indicates?|recommend(?:s|ation)?|unclear|uncertain|not|cannot|unable|insufficient|except|unless)\b/i;
const STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "by", "for", "from", "has", "have", "in",
  "is", "it", "of", "on", "or", "the", "this", "to", "was", "were", "with",
]);

function normalizedWords(text: string): string[] {
  return text.toLocaleLowerCase().match(/[\p{L}\p{N}%]+/gu)?.filter((word) => !STOP_WORDS.has(word)) ?? [];
}

function isSupportedRepetition(sentence: string, findings: VisionFindingForDisplay[]): boolean {
  if (QUALIFIERS.test(sentence)) return false;
  const evidence = findings.map((finding) => `${finding.statement} ${finding.value ?? ""}`).join(" ");
  const sentenceWithoutImages = sentence.replace(IMAGE_REFERENCE, "");
  const evidenceWithoutImages = evidence.replace(IMAGE_REFERENCE, "");
  const sentenceNumbers = sentenceWithoutImages.match(NUMBER_OR_UNIT) ?? [];
  const evidenceNumbers = new Set(evidenceWithoutImages.match(NUMBER_OR_UNIT) ?? []);
  if (sentenceNumbers.some((number) => !evidenceNumbers.has(number))) return false;

  const sentenceImages = [...sentence.matchAll(IMAGE_REFERENCE)].map((match) => Number(match[1]));
  const evidenceImages = new Set(findings.flatMap((finding) => finding.image_indices));
  if (sentenceImages.some((image) => !evidenceImages.has(image))) return false;

  const sentenceWords = normalizedWords(sentenceWithoutImages);
  const evidenceWords = normalizedWords(evidenceWithoutImages);
  if (!sentenceWords.length || !evidenceWords.length) return false;
  const overlap = sentenceWords.filter((word) => evidenceWords.includes(word)).length;
  return overlap / Math.min(sentenceWords.length, evidenceWords.length) >= 0.6;
}

function groupFindings(findings: VisionFindingForDisplay[]): [string, VisionFindingForDisplay[]][] {
  const groups = new Map<string, VisionFindingForDisplay[]>();
  for (const finding of findings) {
    const images = [...new Set(finding.image_indices)].sort((a, b) => a - b);
    const heading = images.length === 1
      ? `Image ${images[0]}`
      : images.length > 1
        ? "Cross-image findings"
        : "Other findings";
    groups.set(heading, [...(groups.get(heading) ?? []), finding]);
  }
  return [...groups.entries()];
}

/**
 * Preserve model-authored block structure. Rebuild repetitive prose from validated findings and
 * retain original sentences that add distinct interpretation, values, or limitations.
 */
export function formatVisionAnswer(
  answer: string,
  findings: VisionFindingForDisplay[] = [],
): string {
  const text = answer.trim();
  const critical = findings.filter(
    (finding) => finding.answer_critical && finding.statement.trim(),
  );
  if (
    !text ||
    critical.length < 2 ||
    BLOCK_MARKDOWN.test(text)
  ) {
    return text;
  }

  const sentences = text.split(/(?<=[.!?;])\s+(?=[A-Z0-9])/u);
  const retainedSentences = sentences.filter(
    (sentence) => !isSupportedRepetition(sentence, critical),
  );
  const repeatedCount = sentences.length - retainedSentences.length;
  const proseOnly = !/\n\s*\n/.test(text);
  if (!repeatedCount && !proseOnly) return text;
  if (!proseOnly && repeatedCount / sentences.length < 0.5) return text;

  const sections = groupFindings(critical).map(([heading, sectionFindings]) => {
    const entries = sectionFindings.map((finding) => {
      const statement = finding.statement.trim();
      const value = finding.value?.trim();
      const detail = value && !statement.toLocaleLowerCase().includes(value.toLocaleLowerCase())
        ? `${statement} — ${value}`
        : statement;
      const images = [...new Set(finding.image_indices)].sort((a, b) => a - b);
      const source = images.length ? ` (Image ${images.join(", Image ")})` : "";
      return `- ${detail}${source}`;
    });
    return `### ${heading}\n\n${entries.join("\n")}`;
  });
  const additionalContext = retainedSentences.join(" ").trim();
  if (additionalContext) sections.push(`### Additional context\n\n${additionalContext}`);
  return sections.join("\n\n");
}
