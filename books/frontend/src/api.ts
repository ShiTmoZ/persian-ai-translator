import type {
  BookBlock,
  BookMeta,
  ChapterContentResponse,
  ChapterMeta,
  GlossaryEntry,
  LineExplanation,
  ModelsResponse,
  Register,
  RuntimeModelStatus,
  TranslationConfig,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (data && typeof data.detail === "string") {
        detail = data.detail;
      }
    } catch {
      // ignore JSON parse failure
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function listBooks(): Promise<BookMeta[]> {
  return requestJson<BookMeta[]>("/api/books");
}

export async function uploadBook(file: File, title?: string): Promise<{ book: BookMeta; chapters: ChapterMeta[] }> {
  const form = new FormData();
  form.append("file", file);
  if (title && title.trim()) {
    form.append("title", title.trim());
  }
  return requestJson<{ book: BookMeta; chapters: ChapterMeta[] }>("/api/books/upload", {
    method: "POST",
    body: form,
  });
}

export async function deleteBook(bookId: string): Promise<void> {
  await requestJson(`/api/books/${encodeURIComponent(bookId)}`, { method: "DELETE" });
}

export async function fetchChapter(bookId: string, chapterIndex: number): Promise<ChapterContentResponse> {
  return requestJson<ChapterContentResponse>(
    `/api/books/${encodeURIComponent(bookId)}/chapters/${chapterIndex}`
  );
}

export async function translateBlocks(
  bookId: string,
  blockIds: string[],
  options?: {
    register?: Register;
    two_pass?: boolean;
    force_refresh?: boolean;
    model_override?: string;
  }
): Promise<{ book: BookMeta; blocks: BookBlock[] }> {
  return requestJson<{ book: BookMeta; blocks: BookBlock[] }>(
    `/api/books/${encodeURIComponent(bookId)}/translate-blocks`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        block_ids: blockIds,
        ...options,
      }),
    }
  );
}

export async function updateBlockTranslation(
  bookId: string,
  blockId: string,
  translatedText: string,
  register?: Register
): Promise<{ block: BookBlock; golden_pair_id: number; book: BookMeta }> {
  return requestJson<{ block: BookBlock; golden_pair_id: number; book: BookMeta }>(
    `/api/books/${encodeURIComponent(bookId)}/blocks/${encodeURIComponent(blockId)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        translated_text: translatedText,
        register: register ?? null,
      }),
    }
  );
}

export async function explainBlock(bookId: string, blockId: string): Promise<LineExplanation> {
  const res = await requestJson<{ block_id: string; explanation: LineExplanation }>(
    `/api/books/${encodeURIComponent(bookId)}/blocks/${encodeURIComponent(blockId)}/explain`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    }
  );
  return res.explanation;
}

export async function startBatchTranslation(
  bookId: string,
  options?: {
    chapter_indices?: number[];
    register?: Register;
    two_pass?: boolean;
    force_refresh?: boolean;
  }
): Promise<{ status: string; total: number; book: BookMeta }> {
  return requestJson<{ status: string; total: number; book: BookMeta }>(
    `/api/books/${encodeURIComponent(bookId)}/batch/start`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options ?? {}),
    }
  );
}

export async function stopBatchTranslation(bookId: string): Promise<{ status: string; book: BookMeta }> {
  return requestJson<{ status: string; book: BookMeta }>(
    `/api/books/${encodeURIComponent(bookId)}/batch/stop`,
    { method: "POST" }
  );
}

export async function listGlossary(bookId: string): Promise<GlossaryEntry[]> {
  const res = await requestJson<{ book_id: string; entries: GlossaryEntry[] }>(
    `/api/books/${encodeURIComponent(bookId)}/glossary`
  );
  return res.entries;
}

export async function upsertGlossary(
  bookId: string,
  entry: { source_term: string; target_term: string; note?: string }
): Promise<GlossaryEntry[]> {
  const res = await requestJson<{ book_id: string; entries: GlossaryEntry[] }>(
    `/api/books/${encodeURIComponent(bookId)}/glossary`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source_term: entry.source_term,
        target_term: entry.target_term,
        note: entry.note ?? "",
      }),
    }
  );
  return res.entries;
}

export async function deleteGlossary(bookId: string, sourceTerm: string): Promise<GlossaryEntry[]> {
  const res = await requestJson<{ book_id: string; entries: GlossaryEntry[] }>(
    `/api/books/${encodeURIComponent(bookId)}/glossary?source_term=${encodeURIComponent(sourceTerm)}`,
    { method: "DELETE" }
  );
  return res.entries;
}

export async function suggestGlossary(
  bookId: string,
  options?: { scope?: "book" | "chapter"; chapterIndex?: number }
): Promise<GlossaryEntry[]> {
  const res = await requestJson<{ book_id: string; entries: GlossaryEntry[] }>(
    `/api/books/${encodeURIComponent(bookId)}/glossary/suggest`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scope: options?.scope ?? "book",
        chapter_index: options?.chapterIndex ?? null,
      }),
    }
  );
  return res.entries;
}

export async function getSettings(): Promise<TranslationConfig> {
  return requestJson<TranslationConfig>("/api/settings");
}

export async function saveSettings(cfg: TranslationConfig): Promise<TranslationConfig> {
  return requestJson<TranslationConfig>("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
}

export async function fetchModels(): Promise<ModelsResponse> {
  return requestJson<ModelsResponse>("/api/models");
}

export async function fetchRuntimeStatus(): Promise<{ running_models: RuntimeModelStatus[] }> {
  return requestJson<{ running_models: RuntimeModelStatus[] }>("/api/runtime");
}

export function getExportUrl(
  bookId: string,
  format: "epub" | "pdf" | "html",
  mode: "bilingual" | "persian"
): string {
  return `/api/books/${encodeURIComponent(bookId)}/export?format=${format}&mode=${mode}`;
}
