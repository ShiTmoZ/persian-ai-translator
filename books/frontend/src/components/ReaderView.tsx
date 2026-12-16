import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  BookMarked,
  Check,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Download,
  Edit3,
  Languages,
  List,
  Loader2,
  MessageSquareText,
  Play,
  RefreshCw,
  Rows3,
  Settings,
  Square,
  X,
} from "lucide-react";
import {
  explainBlock,
  fetchChapter,
  startBatchTranslation,
  stopBatchTranslation,
  translateBlocks,
  updateBlockTranslation,
} from "../api";
import type {
  BookBlock,
  BookMeta,
  ChapterMeta,
  LineExplanation,
  ReaderMode,
  Register,
  ThemeMode,
} from "../types";
import { ExportModal } from "./ExportModal";
import { GlossaryDrawer } from "./GlossaryDrawer";

interface ReaderViewProps {
  initialBook: BookMeta;
  theme: ThemeMode;
  onCycleTheme: () => void;
  onOpenSettings: () => void;
  onBackToLibrary: () => void;
  onBookUpdated: (book: BookMeta) => void;
}

const REGISTERS: Array<{ value: Register; label: string }> = [
  { value: "auto", label: "Auto" },
  { value: "literary", label: "Literary" },
  { value: "colloquial", label: "Colloquial" },
  { value: "technical", label: "Technical" },
  { value: "formal", label: "Formal" },
];

export const ReaderView: React.FC<ReaderViewProps> = ({
  initialBook,
  theme,
  onCycleTheme,
  onOpenSettings,
  onBackToLibrary,
  onBookUpdated,
}) => {
  const [book, setBook] = useState<BookMeta>(initialBook);
  const [chapters, setChapters] = useState<ChapterMeta[]>([]);
  const [chapterIdx, setChapterIdx] = useState<number>(0);
  const [blocks, setBlocks] = useState<BookBlock[]>([]);
  const [loadingChapter, setLoadingChapter] = useState<boolean>(true);
  const [readerMode, setReaderMode] = useState<ReaderMode>("interleaved");
  const [tocOpen, setTocOpen] = useState<boolean>(true);
  const [glossaryOpen, setGlossaryOpen] = useState<boolean>(false);
  const [exportOpen, setExportOpen] = useState<boolean>(false);

  const [selectedBlockId, setSelectedBlockId] = useState<string | null>(null);
  const [editingBlockId, setEditingBlockId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState<string>("");
  const [busyBlockIds, setBusyBlockIds] = useState<Set<string>>(new Set());
  const [explanations, setExplanations] = useState<Record<string, LineExplanation>>({});
  const [explainingId, setExplainingId] = useState<string | null>(null);
  const [translatingChapter, setTranslatingChapter] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [batchStatus, setBatchStatus] = useState<BookMeta["batch_status"]>(initialBook.batch_status);
  const [batchTotal, setBatchTotal] = useState<number>(initialBook.batch_total);
  const [batchCompleted, setBatchCompleted] = useState<number>(initialBook.batch_completed);

  const sseRef = useRef<EventSource | null>(null);

  const loadChapter = useCallback(
    async (idx: number) => {
      setLoadingChapter(true);
      setErrorBanner(null);
      try {
        const res = await fetchChapter(book.id, idx);
        setBook(res.book);
        onBookUpdated(res.book);
        setChapters(res.chapters);
        setBlocks(res.blocks);
        setBatchStatus(res.book.batch_status);
        setBatchTotal(res.book.batch_total);
        setBatchCompleted(res.book.batch_completed);
        setSelectedBlockId(null);
        setEditingBlockId(null);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Failed to load chapter");
      } finally {
        setLoadingChapter(false);
      }
    },
    [book.id, onBookUpdated]
  );

  useEffect(() => {
    loadChapter(chapterIdx);
  }, [chapterIdx, loadChapter]);

  const connectBatchEvents = useCallback(() => {
    if (sseRef.current) {
      sseRef.current.close();
      sseRef.current = null;
    }
    const es = new EventSource(`/api/books/${encodeURIComponent(book.id)}/batch/events`);
    sseRef.current = es;

    const handleProgress = (evt: MessageEvent) => {
      try {
        const data = JSON.parse(evt.data);
        if (data.status) setBatchStatus(data.status);
        if (typeof data.total === "number") setBatchTotal(data.total);
        if (typeof data.completed === "number") setBatchCompleted(data.completed);
        if (data.block) {
          const updatedBlk: BookBlock = data.block;
          setBlocks((prev) => prev.map((b) => (b.id === updatedBlk.id ? updatedBlk : b)));
        }
      } catch {
        // ignore malformed SSE JSON
      }
    };

    const handleDone = (evt: MessageEvent) => {
      handleProgress(evt);
      es.close();
      sseRef.current = null;
      fetchChapter(book.id, chapterIdx)
        .then((res) => {
          setBook(res.book);
          onBookUpdated(res.book);
          setChapters(res.chapters);
          setBlocks(res.blocks);
        })
        .catch(() => {});
    };

    es.addEventListener("snapshot", handleProgress);
    es.addEventListener("started", handleProgress);
    es.addEventListener("progress", handleProgress);
    es.addEventListener("completed", handleDone);
    es.addEventListener("stopped", handleDone);
    es.addEventListener("error", (evt) => {
      if (evt instanceof MessageEvent && evt.data) {
        try {
          const d = JSON.parse(evt.data);
          if (d.error) setErrorBanner(`Batch error: ${d.error}`);
        } catch {
          // ignore
        }
      }
      es.close();
      sseRef.current = null;
      setBatchStatus((prev) => (prev === "running" ? "stopped" : prev));
    });
  }, [book.id, chapterIdx, onBookUpdated]);

  useEffect(() => {
    if (batchStatus === "running") {
      connectBatchEvents();
    }
    return () => {
      if (sseRef.current) {
        sseRef.current.close();
        sseRef.current = null;
      }
    };
  }, [batchStatus, connectBatchEvents]);

  const visibleBlocks = useMemo(
    () => blocks.filter((b) => b.block_type !== "header_footer"),
    [blocks]
  );

  const handleTranslateOne = async (
    block: BookBlock,
    options?: { force_refresh?: boolean; register?: Register }
  ) => {
    setErrorBanner(null);
    setBusyBlockIds((prev) => new Set(prev).add(block.id));
    try {
      const res = await translateBlocks(book.id, [block.id], options);
      const updated = res.blocks[0];
      if (updated) {
        setBlocks((prev) => prev.map((b) => (b.id === updated.id ? updated : b)));
      }
      setBook(res.book);
      onBookUpdated(res.book);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Translation failed");
    } finally {
      setBusyBlockIds((prev) => {
        const next = new Set(prev);
        next.delete(block.id);
        return next;
      });
    }
  };

  const handleTranslateChapter = async () => {
    const targets = visibleBlocks.filter(
      (b) => b.translatable && b.source_text.trim() && !b.translated_text.trim()
    );
    if (targets.length === 0) return;
    setTranslatingChapter(true);
    setErrorBanner(null);
    try {
      const res = await startBatchTranslation(book.id, {
        chapter_indices: [chapterIdx],
      });
      setBook(res.book);
      onBookUpdated(res.book);
      setBatchTotal(res.total);
      setBatchCompleted(0);
      setBatchStatus(res.status === "completed" ? "completed" : "running");
      if (res.status === "running") {
        connectBatchEvents();
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Chapter translation failed");
    } finally {
      setTranslatingChapter(false);
    }
  };

  const handleStartBatch = async () => {
    setErrorBanner(null);
    try {
      const res = await startBatchTranslation(book.id);
      setBook(res.book);
      onBookUpdated(res.book);
      setBatchTotal(res.total);
      setBatchCompleted(0);
      setBatchStatus(res.status === "completed" ? "completed" : "running");
      if (res.status === "running") {
        connectBatchEvents();
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to start batch translation");
    }
  };

  const handleStopBatch = async () => {
    try {
      const res = await stopBatchTranslation(book.id);
      setBook(res.book);
      onBookUpdated(res.book);
      setBatchStatus("stopped");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to stop batch translation");
    }
  };

  const handleExplain = async (block: BookBlock) => {
    setExplainingId(block.id);
    setErrorBanner(null);
    try {
      const exp = await explainBlock(book.id, block.id);
      setExplanations((prev) => ({ ...prev, [block.id]: exp }));
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Explanation failed");
    } finally {
      setExplainingId(null);
    }
  };

  const handleSaveEdit = async (block: BookBlock) => {
    setErrorBanner(null);
    try {
      const res = await updateBlockTranslation(book.id, block.id, editDraft);
      setBlocks((prev) => prev.map((b) => (b.id === res.block.id ? res.block : b)));
      setBook(res.book);
      onBookUpdated(res.book);
      setEditingBlockId(null);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to save edit");
    }
  };

  const renderPreservedBlock = (blk: BookBlock) => {
    if (blk.block_type === "code") {
      return (
        <div
          key={blk.id}
          className="my-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--code-bg)] p-4"
        >
          <div className="mb-1.5 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
            <span>Code · Preserved</span>
          </div>
          <pre
            dir="ltr"
            className="overflow-x-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-[var(--text-primary)]"
          >
            <code>{blk.source_text}</code>
          </pre>
        </div>
      );
    }

    if (blk.block_type === "math") {
      return (
        <div
          key={blk.id}
          dir="ltr"
          className="my-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3 text-center font-serif text-sm text-[var(--text-primary)]"
        >
          <div className="mb-1 text-left text-[11px] text-[var(--text-muted)]">Math · Preserved</div>
          <div>{blk.source_text}</div>
        </div>
      );
    }

    if (blk.block_type === "table") {
      return (
        <div
          key={blk.id}
          dir="ltr"
          className="preserved-table my-4 overflow-x-auto rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3"
        >
          {blk.html_fragment ? (
            <div dangerouslySetInnerHTML={{ __html: blk.html_fragment }} />
          ) : (
            <pre className="whitespace-pre-wrap font-mono text-xs">{blk.source_text}</pre>
          )}
        </div>
      );
    }

    if (blk.block_type === "image") {
      const assetUrl = blk.asset_path
        ? `/api/books/${encodeURIComponent(book.id)}/assets/${blk.asset_path
            .split("/")
            .map(encodeURIComponent)
            .join("/")}`
        : "";
      return (
        <figure
          key={blk.id}
          className="my-5 flex flex-col items-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4"
        >
          {assetUrl && (
            <img
              src={assetUrl}
              alt={blk.source_text}
              className="max-h-96 max-w-full rounded object-contain"
              loading="lazy"
            />
          )}
          {blk.source_text && blk.source_text !== "[Image]" && (
            <figcaption className="mt-2 text-center text-xs text-[var(--text-muted)]">
              {blk.source_text}
            </figcaption>
          )}
        </figure>
      );
    }

    return null;
  };

  const renderActionToolbar = (blk: BookBlock) => {
    const isBusy = busyBlockIds.has(blk.id);
    const isExplaining = explainingId === blk.id;
    const isEditing = editingBlockId === blk.id;

    return (
      <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-[var(--border-subtle)] pt-2 text-xs">
        <button
          type="button"
          disabled={isBusy}
          onClick={(e) => {
            e.stopPropagation();
            handleTranslateOne(blk, { force_refresh: Boolean(blk.translated_text) });
          }}
          className="inline-flex items-center gap-1 rounded-md bg-[var(--accent-soft)] px-2.5 py-1 font-medium text-[var(--accent)] hover:opacity-90 disabled:opacity-50"
        >
          {isBusy ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            <RefreshCw className="h-3 w-3" />
          )}
          {blk.translated_text ? "Re-translate" : "Translate"}
        </button>

        <select
          aria-label="Switch register"
          value={(blk.register_used as Register) || "auto"}
          disabled={isBusy}
          onClick={(e) => e.stopPropagation()}
          onChange={(e) => {
            handleTranslateOne(blk, {
              register: e.target.value as Register,
              force_refresh: true,
            });
          }}
          className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 text-xs text-[var(--text-secondary)]"
        >
          {REGISTERS.map((r) => (
            <option key={r.value} value={r.value}>
              Register: {r.label}
            </option>
          ))}
        </select>

        <button
          type="button"
          disabled={isExplaining}
          onClick={(e) => {
            e.stopPropagation();
            handleExplain(blk);
          }}
          className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
        >
          {isExplaining ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            <MessageSquareText className="h-3 w-3" />
          )}
          Explain Idioms
        </button>

        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            if (isEditing) {
              setEditingBlockId(null);
            } else {
              setEditingBlockId(blk.id);
              setEditDraft(blk.translated_text);
            }
          }}
          className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
        >
          <Edit3 className="h-3 w-3" />
          {isEditing ? "Cancel Edit" : "Edit Translation"}
        </button>

        {blk.model_used && (
          <span className="ml-auto text-[11px] text-[var(--text-muted)]">
            {blk.model_used}
            {blk.is_edited ? " · edited" : ""}
          </span>
        )}
      </div>
    );
  };

  const renderExplanationCard = (blk: BookBlock) => {
    const exp = explanations[blk.id];
    if (!exp) return null;
    return (
      <div
        onClick={(e) => e.stopPropagation()}
        className="mt-3 rounded-xl border border-[var(--accent)]/30 bg-[var(--bg-elevated)] p-3.5 text-xs"
      >
        <div className="flex items-center justify-between">
          <span className="font-semibold text-[var(--accent)]">Idiom &amp; Register Breakdown</span>
          <button
            type="button"
            onClick={() =>
              setExplanations((prev) => {
                const copy = { ...prev };
                delete copy[blk.id];
                return copy;
              })
            }
            className="rounded p-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          <div>
            <div className="text-[11px] text-[var(--text-muted)]">Natural Persian</div>
            <div className="persian-text mt-0.5 text-sm text-[var(--text-primary)]">
              {exp.natural_translation}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--text-muted)]">Literal Sense</div>
            <div className="persian-text mt-0.5 text-sm text-[var(--text-secondary)]">
              {exp.literal_translation}
            </div>
          </div>
        </div>
        {exp.register_note && (
          <p className="mt-2 text-[var(--text-secondary)]">
            <strong className="text-[var(--text-primary)]">Register note:</strong> {exp.register_note}
          </p>
        )}
        {exp.idioms_and_slang.length > 0 && (
          <div className="mt-2 space-y-1">
            {exp.idioms_and_slang.map((item, idx) => (
              <div key={idx} className="rounded bg-[var(--bg-surface)] px-2.5 py-1.5">
                <span className="font-medium text-[var(--text-primary)]">
                  {item.expression || Object.values(item)[0]}
                </span>
                {item.meaning && (
                  <span className="text-[var(--text-secondary)]"> — {item.meaning}</span>
                )}
                {item.persian_equivalent && (
                  <span className="persian-text block text-xs text-[var(--accent)]">
                    {item.persian_equivalent}
                  </span>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    );
  };

  const renderEditBox = (blk: BookBlock) => {
    if (editingBlockId !== blk.id) return null;
    return (
      <div onClick={(e) => e.stopPropagation()} className="mt-3 space-y-2">
        <textarea
          rows={3}
          dir="rtl"
          value={editDraft}
          onChange={(e) => setEditDraft(e.target.value)}
          placeholder="ترجمه فارسی را ویرایش کنید..."
          className="persian-text w-full rounded-lg border border-[var(--accent)] bg-[var(--bg-canvas)] p-3 text-sm text-[var(--text-primary)] outline-none"
        />
        <div className="flex justify-end gap-2">
          <button
            type="button"
            onClick={() => setEditingBlockId(null)}
            className="rounded-md border border-[var(--border-subtle)] px-3 py-1 text-xs text-[var(--text-secondary)]"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={() => handleSaveEdit(blk)}
            className="inline-flex items-center gap-1 rounded-md bg-[var(--accent-solid)] px-3 py-1 text-xs font-medium text-white"
          >
            <Check className="h-3.5 w-3.5" />
            Save Golden Edit
          </button>
        </div>
      </div>
    );
  };

  const renderTranslatableBlock = (blk: BookBlock) => {
    const isSelected = selectedBlockId === blk.id;
    const isBusy = busyBlockIds.has(blk.id);
    const isHeading = blk.block_type === "heading";
    const isFootnote = blk.block_type === "footnote";

    const headingSize =
      blk.level === 1
        ? "text-2xl font-bold"
        : blk.level === 2
        ? "text-xl font-semibold"
        : "text-lg font-semibold";

    return (
      <div
        key={blk.id}
        onClick={() => setSelectedBlockId(isSelected ? null : blk.id)}
        className={`group cursor-pointer rounded-xl px-4 py-3 transition-colors ${
          isSelected
            ? "border border-[var(--accent)]/50 bg-[var(--bg-surface)]"
            : "border border-transparent hover:border-[var(--border-subtle)] hover:bg-[var(--bg-surface)]/70"
        }`}
      >
        {readerMode === "side-by-side" ? (
          <div className="grid gap-5 md:grid-cols-2 md:items-start">
            <div
              className={`english-prose ${
                isHeading ? headingSize : isFootnote ? "text-sm text-[var(--text-secondary)]" : "text-[16.5px]"
              } text-[var(--text-primary)]`}
            >
              {blk.source_text}
            </div>
            <div className="rounded-lg border-r-[3px] border-[var(--accent)] bg-[var(--bg-trans)] px-3.5 py-2.5">
              {isBusy && !blk.translated_text ? (
                <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Translating...
                </div>
              ) : blk.translated_text ? (
                <div
                  className={`persian-text ${
                    isHeading ? "text-lg font-bold" : isFootnote ? "text-sm" : "text-[16px]"
                  } text-[var(--text-primary)]`}
                >
                  {blk.translated_text}
                </div>
              ) : (
                <div className="text-xs italic text-[var(--text-muted)]">
                  Click to translate paragraph
                </div>
              )}
            </div>
          </div>
        ) : readerMode === "persian" ? (
          <div>
            {isBusy && !blk.translated_text ? (
              <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Translating...
              </div>
            ) : blk.translated_text ? (
              <div
                className={`persian-text ${
                  isHeading ? "text-xl font-bold mt-2" : isFootnote ? "text-sm text-[var(--text-secondary)]" : "text-[17px]"
                } text-[var(--text-primary)]`}
              >
                {blk.translated_text}
              </div>
            ) : (
              <div className="english-prose text-sm text-[var(--text-muted)]">
                {blk.source_text}
              </div>
            )}
          </div>
        ) : (
          /* Interleaved mode (Immersive Translate style) */
          <div>
            <div
              className={`english-prose ${
                isHeading ? headingSize : isFootnote ? "text-sm text-[var(--text-secondary)]" : "text-[16.5px]"
              } text-[var(--text-primary)]`}
            >
              {blk.source_text}
            </div>
            {(blk.translated_text || isBusy) && (
              <div className="mt-2.5 rounded-lg border-r-[3px] border-[var(--accent)] bg-[var(--bg-trans)] px-4 py-2.5">
                {isBusy && !blk.translated_text ? (
                  <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Translating to Persian...
                  </div>
                ) : (
                  <div
                    className={`persian-text ${
                      isHeading ? "text-lg font-bold" : isFootnote ? "text-sm" : "text-[16px]"
                    } text-[var(--text-primary)]`}
                  >
                    {blk.translated_text}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {renderEditBox(blk)}
        {renderExplanationCard(blk)}
        {isSelected && renderActionToolbar(blk)}
      </div>
    );
  };

  const activeChapter = chapters.find((c) => c.index === chapterIdx);
  const overallPct =
    book.translatable_count > 0
      ? Math.round((book.translated_count / book.translatable_count) * 100)
      : 0;

  return (
    <div className="flex min-h-screen flex-col">
      {/* Top Reader Bar */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/95 backdrop-blur">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onBackToLibrary}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Library
            </button>
            <button
              type="button"
              onClick={() => setTocOpen((v) => !v)}
              title="Toggle Table of Contents"
              className={`rounded-lg border px-2.5 py-1.5 text-xs ${
                tocOpen
                  ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "border-[var(--border-subtle)] text-[var(--text-secondary)]"
              }`}
            >
              <List className="h-3.5 w-3.5" />
            </button>
            <div className="min-w-0">
              <div className="max-w-[240px] truncate text-sm font-semibold text-[var(--text-primary)] sm:max-w-xs">
                {book.title}
              </div>
              <div className="text-[11px] text-[var(--text-muted)]">
                {activeChapter?.title ?? `Chapter ${chapterIdx + 1}`} · {overallPct}% translated
              </div>
            </div>
          </div>

          {/* Center View Mode Switcher */}
          <div className="flex items-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setReaderMode("interleaved")}
              className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium ${
                readerMode === "interleaved"
                  ? "bg-[var(--accent-solid)] text-white"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Rows3 className="h-3.5 w-3.5" />
              Interleaved
            </button>
            <button
              type="button"
              onClick={() => setReaderMode("side-by-side")}
              className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium ${
                readerMode === "side-by-side"
                  ? "bg-[var(--accent-solid)] text-white"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" />
              Side-by-Side
            </button>
            <button
              type="button"
              onClick={() => setReaderMode("persian")}
              className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium ${
                readerMode === "persian"
                  ? "bg-[var(--accent-solid)] text-white"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Languages className="h-3.5 w-3.5" />
              Persian Only
            </button>
          </div>

          {/* Right Actions */}
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <button
              type="button"
              disabled={translatingChapter || loadingChapter || batchStatus === "running"}
              onClick={handleTranslateChapter}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent-solid)] px-3 py-1.5 font-medium text-white hover:opacity-95 disabled:opacity-50"
            >
              {translatingChapter || batchStatus === "running" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Languages className="h-3.5 w-3.5" />
              )}
              Translate Chapter
            </button>

            {batchStatus === "running" ? (
              <button
                type="button"
                onClick={handleStopBatch}
                className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/15 px-3 py-1.5 font-medium text-red-400 hover:bg-red-500/25"
              >
                <Square className="h-3 w-3 fill-current" />
                Stop ({batchCompleted}/{batchTotal})
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStartBatch}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5 font-medium text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              >
                <Play className="h-3 w-3" />
                Full Book
              </button>
            )}

            <button
              type="button"
              onClick={() => setGlossaryOpen(true)}
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <BookMarked className="h-3.5 w-3.5" />
              Glossary
            </button>

            <button
              type="button"
              onClick={() => setExportOpen(true)}
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <Download className="h-3.5 w-3.5" />
              Export
            </button>

            <button
              type="button"
              onClick={onCycleTheme}
              className="rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 capitalize text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              {theme}
            </button>

            <button
              type="button"
              onClick={onOpenSettings}
              title="Translation Settings"
              className="rounded-lg border border-[var(--border-subtle)] p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <Settings className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Live Batch Progress Bar */}
        {batchStatus === "running" && (
          <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4 py-1.5">
            <div className="flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
              <span>Background translation in progress...</span>
              <span>
                {batchCompleted} / {batchTotal} blocks (
                {batchTotal > 0 ? Math.round((batchCompleted / batchTotal) * 100) : 0}%)
              </span>
            </div>
            <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
              <div
                className="h-full bg-[var(--accent-solid)] transition-all"
                style={{
                  width: `${batchTotal > 0 ? Math.round((batchCompleted / batchTotal) * 100) : 0}%`,
                }}
              />
            </div>
          </div>
        )}
      </header>

      <div className="flex flex-1">
        {/* Collapsible TOC Sidebar */}
        {tocOpen && (
          <aside className="w-64 shrink-0 border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3 max-md:fixed max-md:inset-y-14 max-md:left-0 max-md:z-20 max-md:shadow-xl">
            <div className="mb-2 px-2 text-xs font-semibold text-[var(--text-secondary)]">
              Table of Contents
            </div>
            <nav className="space-y-1 overflow-y-auto max-h-[calc(100vh-140px)]">
              {chapters.map((ch) => {
                const active = ch.index === chapterIdx;
                return (
                  <button
                    key={ch.index}
                    type="button"
                    onClick={() => setChapterIdx(ch.index)}
                    className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-xs transition-colors ${
                      active
                        ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                        : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <span className="line-clamp-2 pr-2">{ch.title}</span>
                    <span className="shrink-0 text-[10px] text-[var(--text-muted)]">
                      {ch.translated_count}/{ch.translatable_count}
                    </span>
                  </button>
                );
              })}
            </nav>
          </aside>
        )}

        {/* Main Reading Canvas */}
        <main className="flex-1 overflow-y-auto px-4 py-8 sm:px-8">
          <div
            className={`mx-auto ${
              readerMode === "side-by-side" ? "max-w-6xl" : "max-w-[78ch]"
            }`}
          >
            {errorBanner && (
              <div className="mb-5 flex items-center justify-between rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-xs text-red-400">
                <span>{errorBanner}</span>
                <button type="button" onClick={() => setErrorBanner(null)}>
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            )}

            {loadingChapter ? (
              <div className="flex items-center gap-2 py-20 text-sm text-[var(--text-muted)]">
                <Loader2 className="h-4 w-4 animate-spin" />
                Loading chapter...
              </div>
            ) : visibleBlocks.length === 0 ? (
              <p className="py-16 text-center text-sm text-[var(--text-muted)]">
                This chapter has no displayable content blocks.
              </p>
            ) : (
              <div className="space-y-2">
                {visibleBlocks.map((blk) =>
                  blk.translatable
                    ? renderTranslatableBlock(blk)
                    : renderPreservedBlock(blk)
                )}
              </div>
            )}

            {/* Chapter Pagination */}
            {chapters.length > 1 && (
              <div className="mt-12 flex items-center justify-between border-t border-[var(--border-subtle)] pt-6 text-xs">
                <button
                  type="button"
                  disabled={chapterIdx <= 0}
                  onClick={() => setChapterIdx((i) => Math.max(0, i - 1))}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-3.5 py-2 font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-surface)] disabled:opacity-40"
                >
                  <ChevronLeft className="h-4 w-4" />
                  Previous Chapter
                </button>
                <span className="text-[var(--text-muted)]">
                  {chapterIdx + 1} / {chapters.length}
                </span>
                <button
                  type="button"
                  disabled={chapterIdx >= chapters.length - 1}
                  onClick={() => setChapterIdx((i) => Math.min(chapters.length - 1, i + 1))}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-3.5 py-2 font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-surface)] disabled:opacity-40"
                >
                  Next Chapter
                  <ChevronRight className="h-4 w-4" />
                </button>
              </div>
            )}
          </div>
        </main>
      </div>

      <GlossaryDrawer
        bookId={book.id}
        chapterIndex={chapterIdx}
        open={glossaryOpen}
        onClose={() => setGlossaryOpen(false)}
      />

      <ExportModal
        book={book}
        open={exportOpen}
        onClose={() => setExportOpen(false)}
      />
    </div>
  );
};
