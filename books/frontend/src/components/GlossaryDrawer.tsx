import React, { useEffect, useMemo, useState } from "react";
import { BookOpen, CheckCheck, FileText, Loader2, Plus, Trash2, X } from "lucide-react";
import { deleteGlossary, listGlossary, suggestGlossary, upsertGlossary } from "../api";
import type { GlossaryEntry } from "../types";

interface GlossaryDrawerProps {
  bookId: string;
  chapterIndex: number;
  open: boolean;
  onClose: () => void;
}

export const GlossaryDrawer: React.FC<GlossaryDrawerProps> = ({
  bookId,
  chapterIndex,
  open,
  onClose,
}) => {
  const [entries, setEntries] = useState<GlossaryEntry[]>([]);
  const [suggestions, setSuggestions] = useState<GlossaryEntry[]>([]);
  const [suggestScope, setSuggestScope] = useState<"book" | "chapter">("book");
  const [sourceTerm, setSourceTerm] = useState("");
  const [targetTerm, setTargetTerm] = useState("");
  const [note, setNote] = useState("");
  const [loading, setLoading] = useState(false);
  const [suggestingScope, setSuggestingScope] = useState<"book" | "chapter" | null>(null);
  const [acceptingAll, setAcceptingAll] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setLoading(true);
    setError(null);
    listGlossary(bookId)
      .then(setEntries)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load glossary"))
      .finally(() => setLoading(false));
  }, [bookId, open]);

  const savedTermSet = useMemo(
    () => new Set(entries.map((e) => e.source_term.trim().toLowerCase())),
    [entries]
  );

  const visibleSuggestions = useMemo(
    () =>
      suggestions.filter(
        (s) => !savedTermSet.has(s.source_term.trim().toLowerCase())
      ),
    [suggestions, savedTermSet]
  );

  if (!open) return null;

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sourceTerm.trim() || !targetTerm.trim()) return;
    setError(null);
    try {
      const updated = await upsertGlossary(bookId, {
        source_term: sourceTerm.trim(),
        target_term: targetTerm.trim(),
        note: note.trim(),
      });
      setEntries(updated);
      setSourceTerm("");
      setTargetTerm("");
      setNote("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save entry");
    }
  };

  const handleDelete = async (term: string) => {
    setError(null);
    try {
      const updated = await deleteGlossary(bookId, term);
      setEntries(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete entry");
    }
  };

  const handleSuggest = async (scope: "book" | "chapter" = "book") => {
    setSuggestingScope(scope);
    setSuggestScope(scope);
    setError(null);
    try {
      const found = await suggestGlossary(
        bookId,
        scope === "chapter" ? { scope: "chapter", chapterIndex } : { scope: "book" }
      );
      setSuggestions(
        found.filter((s) => !savedTermSet.has(s.source_term.trim().toLowerCase()))
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Suggestion failed");
    } finally {
      setSuggestingScope(null);
    }
  };

  const acceptSuggestion = async (item: GlossaryEntry) => {
    setError(null);
    try {
      const updated = await upsertGlossary(bookId, item);
      setEntries(updated);
      setSuggestions((prev) =>
        prev.filter(
          (s) => s.source_term.trim().toLowerCase() !== item.source_term.trim().toLowerCase()
        )
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add suggestion");
    }
  };

  const acceptAllSuggestions = async () => {
    if (visibleSuggestions.length === 0) return;
    setAcceptingAll(true);
    setError(null);
    try {
      let latestEntries = entries;
      const acceptedKeys = new Set<string>();
      for (const item of visibleSuggestions) {
        latestEntries = await upsertGlossary(bookId, item);
        acceptedKeys.add(item.source_term.trim().toLowerCase());
      }
      setEntries(latestEntries);
      setSuggestions((prev) =>
        prev.filter((s) => !acceptedKeys.has(s.source_term.trim().toLowerCase()))
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add all suggestions");
    } finally {
      setAcceptingAll(false);
    }
  };

  const isSuggesting = suggestingScope !== null;

  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-black/50">
      <aside className="flex h-full w-full max-w-md flex-col border-l border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-xl">
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-4">
          <div>
            <h2 className="text-base font-semibold text-[var(--text-primary)]">Book Glossary</h2>
            <p className="text-xs text-[var(--text-muted)]">
              Enforced across translations for this book
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5">
          <form onSubmit={handleAdd} className="space-y-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5">
            <input
              type="text"
              placeholder="English term (e.g. neural network)"
              value={sourceTerm}
              onChange={(e) => setSourceTerm(e.target.value)}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-sm text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
            />
            <input
              type="text"
              dir="rtl"
              placeholder="معادل فارسی (مثلاً شبکه عصبی)"
              value={targetTerm}
              onChange={(e) => setTargetTerm(e.target.value)}
              className="persian-text w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-sm text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
            />
            <input
              type="text"
              placeholder="Note (optional)"
              value={note}
              onChange={(e) => setNote(e.target.value)}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
            />
            <button
              type="submit"
              className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--accent-solid)] px-3 py-1.5 text-xs font-medium text-white hover:opacity-95"
            >
              <Plus className="h-3.5 w-3.5" />
              Add Term
            </button>

            <div className="grid grid-cols-2 gap-2 pt-0.5">
              <button
                type="button"
                onClick={() => handleSuggest("book")}
                disabled={isSuggesting}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-elevated)] disabled:opacity-50"
              >
                {suggestingScope === "book" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <BookOpen className="h-3.5 w-3.5 text-[var(--accent)]" />
                )}
                Scan Whole Book
              </button>
              <button
                type="button"
                onClick={() => handleSuggest("chapter")}
                disabled={isSuggesting}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] disabled:opacity-50"
              >
                {suggestingScope === "chapter" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <FileText className="h-3.5 w-3.5 text-[var(--accent)]" />
                )}
                This Chapter
              </button>
            </div>
          </form>

          {error && (
            <p className="mt-3 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-400">
              {error}
            </p>
          )}

          {visibleSuggestions.length > 0 && (
            <div className="mt-5">
              <div className="mb-2 flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-[var(--accent)]">
                  {suggestScope === "book"
                    ? `Suggested from Whole Book (${visibleSuggestions.length})`
                    : `Suggested from Chapter (${visibleSuggestions.length})`}
                </h3>
                <button
                  type="button"
                  onClick={acceptAllSuggestions}
                  disabled={acceptingAll}
                  className="inline-flex items-center gap-1 rounded-md bg-[var(--accent-solid)] px-2.5 py-1 text-[11px] font-medium text-white hover:opacity-95 disabled:opacity-50"
                >
                  {acceptingAll ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <CheckCheck className="h-3 w-3" />
                  )}
                  Accept All
                </button>
              </div>
              <div className="space-y-2">
                {visibleSuggestions.map((s) => (
                  <div
                    key={s.source_term}
                    className="flex items-start justify-between gap-2 rounded-lg border border-[var(--accent)]/30 bg-[var(--accent-soft)] px-3 py-2"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="truncate text-xs font-medium text-[var(--text-primary)]">
                          {s.source_term}
                        </span>
                        {s.note && (
                          <span className="rounded-full border border-[var(--accent)]/30 bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)]">
                            {s.note}
                          </span>
                        )}
                      </div>
                      <div className="persian-text mt-0.5 truncate text-xs text-[var(--text-secondary)]">
                        {s.target_term}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => acceptSuggestion(s)}
                      disabled={acceptingAll}
                      className="shrink-0 rounded-md bg-[var(--accent-solid)] px-2.5 py-1 text-xs font-medium text-white disabled:opacity-50"
                    >
                      Add
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="mt-6">
            <h3 className="mb-2 text-xs font-semibold text-[var(--text-secondary)]">
              Saved Terms ({entries.length})
            </h3>
            {loading ? (
              <div className="flex items-center gap-2 py-4 text-xs text-[var(--text-muted)]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Loading terms...
              </div>
            ) : entries.length === 0 ? (
              <p className="py-4 text-xs text-[var(--text-muted)]">
                No glossary terms saved for this book yet.
              </p>
            ) : (
              <div className="space-y-2">
                {entries.map((item) => (
                  <div
                    key={item.source_term}
                    className="flex items-start justify-between gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2.5"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-semibold text-[var(--text-primary)]">
                        {item.source_term}
                      </div>
                      <div className="persian-text mt-0.5 text-sm text-[var(--accent)]">
                        {item.target_term}
                      </div>
                      {item.note && (
                        <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                          {item.note}
                        </div>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDelete(item.source_term)}
                      className="rounded p-1 text-[var(--text-muted)] hover:bg-red-500/10 hover:text-red-400"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
};
