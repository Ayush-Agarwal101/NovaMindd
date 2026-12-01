import type { CodingFilePayload } from "../types/api";

export const MAX_CODING_FILES = 8;
export const MAX_CODING_TOTAL_BYTES = 8 * 1024 * 1024;
export const MAX_CODING_FILENAME_LENGTH = 120;

export const MAX_VISION_IMAGES = 4;
export const MAX_VISION_TOTAL_BYTES = 25 * 1024 * 1024;

export function isSupportedCodingFile(file: File): boolean {
  const lower = file.name.toLowerCase();
  return lower.endsWith(".csv") || lower.endsWith(".json");
}

export function codingFileTypeLabel(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".csv")) return "CSV";
  if (lower.endsWith(".json")) return "JSON";
  const ext = filename.split(".").pop();
  return ext ? ext.slice(0, 6).toUpperCase() : "FILE";
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

export function mergeCodingFiles(
  existing: File[],
  incoming: File[],
): { files: File[]; error: string } {
  const next = [...existing];
  for (const file of incoming) {
    if (!isSupportedCodingFile(file)) {
      return {
        files: existing,
        error: `“${file.name}” is not supported. Only CSV (.csv) and JSON (.json) files are allowed.`,
      };
    }
    if (file.name.length > MAX_CODING_FILENAME_LENGTH) {
      return {
        files: existing,
        error: `“${file.name}” exceeds the ${MAX_CODING_FILENAME_LENGTH}-character filename limit.`,
      };
    }
    const existingIndex = next.findIndex((item) => item.name === file.name);
    if (existingIndex >= 0) {
      next[existingIndex] = file;
    } else {
      next.push(file);
    }
  }

  if (next.length > MAX_CODING_FILES) {
    return {
      files: existing,
      error: `You can attach up to ${MAX_CODING_FILES} CSV/JSON files at a time.`,
    };
  }

  const totalBytes = next.reduce((sum, item) => sum + item.size, 0);
  if (totalBytes > MAX_CODING_TOTAL_BYTES) {
    return {
      files: existing,
      error: `Combined coding files (${formatBytes(totalBytes)}) exceed the 8 MiB limit.`,
    };
  }

  return { files: next, error: "" };
}

export function mergeVisionImages(
  existing: File[],
  incoming: File[],
): { files: File[]; error: string } {
  const next = [...existing];
  for (const file of incoming) {
    if (file.size > MAX_VISION_TOTAL_BYTES) {
      return {
        files: existing,
        error: `“${file.name}” exceeds the 25 MiB image upload limit.`,
      };
    }
    next.push(file);
  }
  if (next.length > MAX_VISION_IMAGES) {
    return {
      files: existing,
      error: `You can upload up to ${MAX_VISION_IMAGES} images at a time.`,
    };
  }
  const totalBytes = next.reduce((sum, item) => sum + item.size, 0);
  if (totalBytes > MAX_VISION_TOTAL_BYTES) {
    return {
      files: existing,
      error: `Combined images (${formatBytes(totalBytes)}) exceed the 25 MiB upload limit.`,
    };
  }
  return { files: next, error: "" };
}

export async function fileToBase64(file: File): Promise<string> {
  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    const slice = bytes.subarray(offset, offset + chunkSize);
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

export async function encodeCodingFiles(files: File[]): Promise<CodingFilePayload[]> {
  return Promise.all(
    files.map(async (file) => ({
      filename: file.name,
      content_base64: await fileToBase64(file),
    })),
  );
}

export function decodedBase64Bytes(contentBase64: string): Uint8Array {
  const binary = atob(contentBase64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export function decodedBase64Size(contentBase64: string): number {
  const trimmed = contentBase64.trim();
  if (!trimmed) return 0;
  const padding = trimmed.endsWith("==") ? 2 : trimmed.endsWith("=") ? 1 : 0;
  return Math.max(0, Math.floor((trimmed.length * 3) / 4) - padding);
}

function guessMimeType(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".json")) return "application/json;charset=utf-8";
  if (lower.endsWith(".csv")) return "text/csv;charset=utf-8";
  if (lower.endsWith(".txt") || lower.endsWith(".log") || lower.endsWith(".md")) {
    return "text/plain;charset=utf-8";
  }
  if (lower.endsWith(".png")) return "image/png";
  if (lower.endsWith(".svg")) return "image/svg+xml";
  return "application/octet-stream";
}

export function downloadCodingOutputFile(file: CodingFilePayload) {
  const bytes = decodedBase64Bytes(file.content_base64);
  const blob = new Blob([bytes.buffer as ArrayBuffer], { type: guessMimeType(file.filename) });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = file.filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
