import React, { useState } from "react";
import { Download, X } from "lucide-react";
import { getExportUrl } from "../api";
import type { BookMeta } from "../types";

interface ExportModalProps {
  book: BookMeta;
  open: boolean;
  onClose: () => void;
}

export const ExportModal: React.FC<ExportModalProps> = ({ book, open, onClose }) => {
  const [format, setFormat] = useState<"epub" | "pdf" | "html">(
    book.format === "epub" ? "epub" : "pdf"
  );
  const [mode, setMode] = useState<"bilingual" | "persian">("bilingual");

  if (!open) return null;

  const handleDownload = () => {
    const url = getExportUrl(book.id, format, mode);
    const link = document.createElement("a");
    link.href = url;
    link.download = "";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 px-4">
      <div className="w-full max-w-md rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 shadow-2xl">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">Export Book</h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-[var(--text-muted)] hover:bg-[var(--bg-elevated)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <p className="mt-1 text-xs text-[var(--text-secondary)]">
          Preserves code blocks, equations, tables, and embedded images with RTL Persian typography.
        </p>

        <div className="mt-5 space-y-4">
          <div>
            <label className="block text-xs font-medium text-[var(--text-secondary)]">
              Output Format
            </label>
            <div className="mt-2 grid grid-cols-3 gap-2">
              {(["epub", "pdf", "html"] as const).map((fmt) => {
                const disabled = fmt === "epub" && book.format !== "epub";
                return (
                  <button
                    key={fmt}
                    type="button"
                    disabled={disabled}
                    onClick={() => setFormat(fmt)}
                    className={`rounded-lg border px-3 py-2 text-xs font-medium uppercase transition-colors ${
                      format === fmt
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-secondary)] hover:border-[var(--border-strong)]"
                    } disabled:cursor-not-allowed disabled:opacity-40`}
                  >
                    {fmt}
                  </button>
                );
              })}
            </div>
            {book.format !== "epub" && (
              <p className="mt-1.5 text-[11px] text-[var(--text-muted)]">
                EPUB export is available for EPUB source books. PDF books export to PDF or RTL HTML.
              </p>
            )}
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--text-secondary)]">
              Translation Layout
            </label>
            <div className="mt-2 grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setMode("bilingual")}
                className={`rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                  mode === "bilingual"
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-secondary)]"
                }`}
              >
                Bilingual (EN + FA)
              </button>
              <button
                type="button"
                onClick={() => setMode("persian")}
                className={`rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                  mode === "persian"
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-secondary)]"
                }`}
              >
                Persian Only (RTL)
              </button>
            </div>
          </div>
        </div>

        <div className="mt-6 flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-[var(--border-subtle)] px-4 py-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={handleDownload}
            className="flex items-center gap-1.5 rounded-lg bg-[var(--accent-solid)] px-4 py-2 text-xs font-medium text-white hover:opacity-95"
          >
            <Download className="h-3.5 w-3.5" />
            Download {format.toUpperCase()}
          </button>
        </div>
      </div>
    </div>
  );
};
