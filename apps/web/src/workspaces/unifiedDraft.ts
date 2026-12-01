export type UnifiedDraftFile = {
  id: string;
  name: string;
  type: string;
  lastModified: number;
  blob: Blob;
};

export type UnifiedDraftImage = UnifiedDraftFile;

export type UnifiedWorkspaceDraft = {
  task: string;
  documentIds: string[];
  images: UnifiedDraftImage[];
  codingFiles: UnifiedDraftFile[];
};

const DATABASE_NAME = "sovereign-unified-workspace";
const DATABASE_VERSION = 1;
const STORE_NAME = "drafts";
const DRAFT_KEY = "current";

function openDraftDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE_NAME, DATABASE_VERSION);
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(STORE_NAME)) {
        request.result.createObjectStore(STORE_NAME);
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("Draft storage is unavailable."));
    request.onblocked = () => reject(new Error("Draft storage is busy in another tab."));
  });
}

function isDraftFile(item: unknown): item is UnifiedDraftFile {
  if (!item || typeof item !== "object") return false;
  const candidate = item as Partial<UnifiedDraftFile>;
  return (
    typeof candidate.id === "string" &&
    typeof candidate.name === "string" &&
    typeof candidate.type === "string" &&
    typeof candidate.lastModified === "number" &&
    candidate.blob instanceof Blob
  );
}

export async function loadUnifiedWorkspaceDraft(): Promise<UnifiedWorkspaceDraft | null> {
  if (typeof indexedDB === "undefined") return null;
  const database = await openDraftDatabase();
  try {
    const value = await new Promise<unknown>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readonly");
      const request = transaction.objectStore(STORE_NAME).get(DRAFT_KEY);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error ?? new Error("Draft could not be read."));
    });
    if (!value || typeof value !== "object") return null;
    const draft = value as Partial<UnifiedWorkspaceDraft>;
    if (
      typeof draft.task !== "string" ||
      !Array.isArray(draft.documentIds) ||
      !draft.documentIds.every((id) => typeof id === "string") ||
      !Array.isArray(draft.images)
    ) {
      return null;
    }
    const images = draft.images.filter(isDraftFile);
    const codingFiles = Array.isArray(draft.codingFiles)
      ? draft.codingFiles.filter(isDraftFile)
      : [];
    return { task: draft.task, documentIds: draft.documentIds, images, codingFiles };
  } finally {
    database.close();
  }
}

export async function saveUnifiedWorkspaceDraft(draft: UnifiedWorkspaceDraft): Promise<void> {
  if (typeof indexedDB === "undefined") return;
  const database = await openDraftDatabase();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readwrite");
      transaction.objectStore(STORE_NAME).put(draft, DRAFT_KEY);
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error ?? new Error("Draft could not be saved."));
      transaction.onabort = () => reject(transaction.error ?? new Error("Draft save was cancelled."));
    });
  } finally {
    database.close();
  }
}

export async function clearUnifiedWorkspaceDraft(): Promise<void> {
  if (typeof indexedDB === "undefined") return;
  const database = await openDraftDatabase();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readwrite");
      transaction.objectStore(STORE_NAME).delete(DRAFT_KEY);
      transaction.oncomplete = () => resolve();
      transaction.onerror = () =>
        reject(transaction.error ?? new Error("Draft could not be cleared."));
      transaction.onabort = () =>
        reject(transaction.error ?? new Error("Draft clear was cancelled."));
    });
  } finally {
    database.close();
  }
}
