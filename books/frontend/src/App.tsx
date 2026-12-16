import React, { useCallback, useEffect, useState } from "react";
import { BookOpen, Settings } from "lucide-react";
import { deleteBook, listBooks, uploadBook } from "./api";
import { LibraryView } from "./components/LibraryView";
import { ReaderView } from "./components/ReaderView";
import { SettingsModal } from "./components/SettingsModal";
import type { BookMeta, ThemeMode } from "./types";

const THEMES: ThemeMode[] = ["dark", "sepia", "light"];

export const App: React.FC = () => {
  const [books, setBooks] = useState<BookMeta[]>([]);
  const [loadingBooks, setLoadingBooks] = useState<boolean>(true);
  const [activeBook, setActiveBook] = useState<BookMeta | null>(null);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem("kaghaz_theme") as ThemeMode | null;
    return saved && THEMES.includes(saved) ? saved : "dark";
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("kaghaz_theme", theme);
  }, [theme]);

  const refreshBooks = useCallback(async () => {
    setLoadingBooks(true);
    try {
      const data = await listBooks();
      setBooks(data);
    } finally {
      setLoadingBooks(false);
    }
  }, []);

  useEffect(() => {
    refreshBooks();
  }, [refreshBooks]);

  const cycleTheme = () => {
    const idx = THEMES.indexOf(theme);
    setTheme(THEMES[(idx + 1) % THEMES.length]);
  };

  const handleUpload = async (file: File) => {
    const res = await uploadBook(file);
    setBooks((prev) => [res.book, ...prev]);
    setActiveBook(res.book);
  };

  const handleDelete = async (bookId: string) => {
    await deleteBook(bookId);
    setBooks((prev) => prev.filter((b) => b.id !== bookId));
    if (activeBook?.id === bookId) {
      setActiveBook(null);
    }
  };

  const handleBookUpdated = useCallback((updated: BookMeta) => {
    setBooks((prev) => prev.map((b) => (b.id === updated.id ? updated : b)));
  }, []);

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {!activeBook ? (
        <>
          <header className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
            <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-3.5">
              <div className="flex items-center gap-2.5">
                <BookOpen className="h-5 w-5 text-[var(--accent)]" />
                <span className="text-base font-semibold tracking-tight">Kaghaz</span>
                <span className="persian-text text-xs text-[var(--text-muted)]">کاغذ</span>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={cycleTheme}
                  className="rounded-lg border border-[var(--border-subtle)] px-3 py-1.5 capitalize text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  Theme: {theme}
                </button>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-3 py-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <Settings className="h-3.5 w-3.5" />
                  Settings
                </button>
              </div>
            </div>
          </header>

          <LibraryView
            books={books}
            loading={loadingBooks}
            onUpload={handleUpload}
            onOpenBook={(book) => setActiveBook(book)}
            onDeleteBook={handleDelete}
          />
        </>
      ) : (
        <ReaderView
          initialBook={activeBook}
          theme={theme}
          onCycleTheme={cycleTheme}
          onOpenSettings={() => setSettingsOpen(true)}
          onBackToLibrary={() => {
            setActiveBook(null);
            refreshBooks();
          }}
          onBookUpdated={handleBookUpdated}
        />
      )}

      <SettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
    </div>
  );
};

export default App;
