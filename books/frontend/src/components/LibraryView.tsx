import React, { useRef, useState } from "react";
import { BookOpen, FileText, Loader2, Trash2, Upload } from "lucide-react";
import type { BookMeta } from "../types";

interface LibraryViewProps {
  books: BookMeta[];
  loading: boolean;
  onUpload: (file: File) => Promise<void>;
  onOpenBook: (book: BookMeta) => void;
  onDeleteBook: (bookId: string) => Promise<void>;
}

export const LibraryView: React.FC<LibraryViewProps> = ({
  books,
  loading,
  onUpload,
  onOpenBook,
  onDeleteBook,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".epub") && !lower.endsWith(".pdf")) {
      setError("Please choose an .epub or .pdf file.");
      return;
    }
    setError(null);
    setUploading(true);
    try {
      await onUpload(file);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  return (
    <main className="mx-auto max-w-5xl px-6 py-10">
      <section className="mb-10">
        <h1 className="text-2xl font-semibold tracking-tight text-[var(--text-primary)]">
          Bilingual Library
        </h1>
        <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
          Upload an English EPUB or layout-preserved PDF to read and translate alongside natural Persian.
        </p>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFile(e.dataTransfer.files?.[0]);
          }}
          onClick={() => !uploading && fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          className={`mt-6 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 transition-colors ${
            dragging
              ? "border-[var(--accent)] bg-[var(--accent-soft)]"
              : "border-[var(--border-strong)] bg-[var(--bg-surface)] hover:border-[var(--accent)]"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".epub,.pdf"
            className="hidden"
            onChange={(e) => {
              handleFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          {uploading ? (
            <>
              <Loader2 className="h-8 w-8 animate-spin text-[var(--accent)]" />
              <p className="mt-3 text-sm font-medium text-[var(--text-primary)]">
                Parsing book structure and extracting chapters...
              </p>
            </>
          ) : (
            <>
              <Upload className="h-7 w-7 text-[var(--accent)]" />
              <p className="mt-3 text-sm font-medium text-[var(--text-primary)]">
                Drop an EPUB or PDF here, or click to select a file
              </p>
              <p className="mt-1 text-xs text-[var(--text-muted)]">
                Code blocks, math formulas, tables, and illustrations remain preserved untranslated.
              </p>
            </>
          )}
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-sm text-red-400">
            {error}
          </div>
        )}
      </section>

      <section>
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-base font-medium text-[var(--text-primary)]">
            Your Books ({books.length})
          </h2>
        </div>

        {loading && books.length === 0 ? (
          <div className="flex items-center gap-2 py-12 text-sm text-[var(--text-muted)]">
            <Loader2 className="h-4 w-4 animate-spin" />
            Loading library...
          </div>
        ) : books.length === 0 ? (
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-6 py-12 text-center">
            <BookOpen className="mx-auto h-8 w-8 text-[var(--text-muted)]" />
            <p className="mt-3 text-sm text-[var(--text-secondary)]">
              No books yet. Upload an EPUB or PDF above to begin reading.
            </p>
          </div>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {books.map((book) => {
              const pct =
                book.translatable_count > 0
                  ? Math.round((book.translated_count / book.translatable_count) * 100)
                  : 0;
              return (
                <article
                  key={book.id}
                  className="flex flex-col justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 transition-colors hover:border-[var(--border-strong)]"
                >
                  <div>
                    <div className="flex items-start justify-between gap-3">
                      <span className="inline-flex items-center gap-1 rounded-md bg-[var(--bg-elevated)] px-2 py-0.5 text-xs font-medium text-[var(--text-secondary)]">
                        <FileText className="h-3 w-3" />
                        {book.format.toUpperCase()}
                      </span>
                      <button
                        type="button"
                        onClick={() => onDeleteBook(book.id)}
                        title="Delete book"
                        className="rounded p-1 text-[var(--text-muted)] hover:bg-red-500/10 hover:text-red-400"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                    <h3 className="mt-3 line-clamp-2 text-base font-semibold text-[var(--text-primary)]">
                      {book.title}
                    </h3>
                    {book.author && (
                      <p className="mt-1 line-clamp-1 text-xs text-[var(--text-secondary)]">
                        {book.author}
                      </p>
                    )}
                    <p className="mt-2 text-xs text-[var(--text-muted)]">
                      {book.chapter_count} chapters · {book.translated_count}/{book.translatable_count} blocks
                    </p>
                  </div>

                  <div className="mt-5">
                    <div className="mb-1.5 flex items-center justify-between text-xs text-[var(--text-secondary)]">
                      <span>{pct}% translated</span>
                      {book.batch_status === "running" && (
                        <span className="text-[var(--accent)]">Batch running</span>
                      )}
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
                      <div
                        className="h-full rounded-full bg-[var(--accent-solid)] transition-all"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <button
                      type="button"
                      onClick={() => onOpenBook(book)}
                      className="mt-4 flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--accent-solid)] px-3 py-2 text-sm font-medium text-white hover:opacity-95"
                    >
                      <BookOpen className="h-4 w-4" />
                      Open Reader
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </main>
  );
};
