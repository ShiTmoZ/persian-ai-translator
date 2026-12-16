import React, { useEffect, useState } from "react";
import { CheckCircle2, Loader2, Save, ShieldCheck, Sparkles, X } from "lucide-react";
import { fetchModels, fetchRuntimeStatus, getSettings, saveSettings } from "../api";
import type {
  GenreProfile,
  ProviderType,
  Register,
  RuntimeModelStatus,
  TranslationConfig,
} from "../types";

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  onSaved?: (cfg: TranslationConfig) => void;
}

const OPENAI_PRESETS = [
  {
    label: "OpenRouter (Gemma 4 31B Free)",
    api_base_url: "https://openrouter.ai/api/v1",
    api_model: "google/gemma-4-31b-it:free",
  },
  {
    label: "OpenRouter (GLM 5.3 Free)",
    api_base_url: "https://openrouter.ai/api/v1",
    api_model: "z-ai/glm-5.3:free",
  },
  {
    label: "Groq (Llama 3.3 70B Free)",
    api_base_url: "https://api.groq.com/openai/v1",
    api_model: "llama-3.3-70b-versatile",
  },
  {
    label: "DeepSeek",
    api_base_url: "https://api.deepseek.com/v1",
    api_model: "deepseek-chat",
  },
] as const;

const GEMINI_PRESETS = [
  { label: "gemini-3.5-flash-lite (Fast Free Tier)", model: "gemini-3.5-flash-lite" },
  { label: "gemini-3.5-flash (Best Literary Free Tier)", model: "gemini-3.5-flash" },
  { label: "gemini-3-flash-preview (Free Tier)", model: "gemini-3-flash-preview" },
  { label: "gemini-3.8-flash", model: "gemini-3.8-flash" },
  { label: "gemma-4-31b-it (Open Weights Free)", model: "gemma-4-31b-it" },
] as const;

const DEEPL_ENDPOINTS = [
  { label: "Free API", url: "https://api-free.deepl.com" },
  { label: "Pro API", url: "https://api.deepl.com" },
] as const;

function normalizeConfig(settings: TranslationConfig): TranslationConfig {
  return {
    ...settings,
    genre_profile: settings.genre_profile ?? "general",
    custom_prompt_note: settings.custom_prompt_note ?? "",
    analysis_model: settings.analysis_model ?? "",
    enable_post_qa: settings.enable_post_qa ?? true,
    libretranslate_url: settings.libretranslate_url ?? "https://libretranslate.com",
    libretranslate_api_key: settings.libretranslate_api_key ?? "",
    deepl_api_key: settings.deepl_api_key ?? "",
    deepl_base_url: settings.deepl_base_url ?? "https://api-free.deepl.com",
  };
}

export const SettingsModal: React.FC<SettingsModalProps> = ({ open, onClose, onSaved }) => {
  const [cfg, setCfg] = useState<TranslationConfig | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [runningModels, setRunningModels] = useState<RuntimeModelStatus[]>([]);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setLoading(true);
    setError(null);
    Promise.all([
      getSettings(),
      fetchModels().catch(() => ({ models: [] })),
      fetchRuntimeStatus().catch(() => ({ running_models: [] })),
    ])
      .then(([settings, modelData, runtimeData]) => {
        setCfg(normalizeConfig(settings));
        setModels(modelData.models || []);
        setRunningModels(runtimeData.running_models || []);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load settings"))
      .finally(() => setLoading(false));
  }, [open]);

  if (!open) return null;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cfg) return;
    setSaving(true);
    setError(null);
    try {
      const updated = await saveSettings(cfg);
      onSaved?.(updated);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save settings");
    } finally {
      setSaving(false);
    }
  };

  const modelOptions = Array.from(
    new Set(
      [
        ...models,
        ...(cfg
          ? [
              cfg.primary_model,
              cfg.draft_model,
              cfg.fast_model,
              cfg.uncensored_model,
              cfg.analysis_model,
            ]
          : []),
      ].filter(Boolean)
    )
  );

  const isMtProvider =
    cfg?.provider === "google_translate" ||
    cfg?.provider === "libretranslate" ||
    cfg?.provider === "deepl";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 px-4">
      <div className="max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 shadow-2xl">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">Translation Settings</h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-[var(--text-muted)] hover:bg-[var(--bg-elevated)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {loading || !cfg ? (
          <div className="flex items-center gap-2 py-10 text-sm text-[var(--text-muted)]">
            <Loader2 className="h-4 w-4 animate-spin" />
            Loading configuration...
          </div>
        ) : (
          <form onSubmit={handleSave} className="mt-5 space-y-4 text-sm">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-[var(--text-secondary)]">
                  Provider
                </label>
                <select
                  value={cfg.provider}
                  onChange={(e) => setCfg({ ...cfg, provider: e.target.value as ProviderType })}
                  className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--text-primary)]"
                >
                  <option value="ollama">Ollama (Local)</option>
                  <option value="google_translate">Google Translate (Free — No Key)</option>
                  <option value="gemini">Google Gemini API (Free Tier / Pro)</option>
                  <option value="openai_compat">OpenAI-Compatible / OpenRouter / DeepSeek / Groq</option>
                  <option value="libretranslate">LibreTranslate / SimplyTranslate</option>
                  <option value="deepl">DeepL API</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-[var(--text-secondary)]">
                  Default Register
                </label>
                <select
                  value={cfg.register}
                  onChange={(e) => setCfg({ ...cfg, register: e.target.value as Register })}
                  className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--text-primary)]"
                >
                  <option value="auto">Auto Detect</option>
                  <option value="literary">Literary (ادبی)</option>
                  <option value="colloquial">Colloquial (محاوره‌ای)</option>
                  <option value="technical">Technical (فنی)</option>
                  <option value="formal">Formal (رسمی)</option>
                </select>
              </div>
            </div>

            <div className="space-y-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5">
              <div>
                <label className="block text-xs font-medium text-[var(--text-secondary)]">
                  Genre / Prompt Profile
                </label>
                <select
                  value={cfg.genre_profile}
                  onChange={(e) =>
                    setCfg({ ...cfg, genre_profile: e.target.value as GenreProfile })
                  }
                  className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                >
                  <option value="general">General (عمومی)</option>
                  <option value="literary_novel">Literary Novel (رمان ادبی)</option>
                  <option value="academic_paper">Academic Paper (مقاله علمی)</option>
                  <option value="technical_book">Technical Book (کتاب فنی/برنامه‌نویسی)</option>
                  <option value="nonfiction">Non-Fiction (غیرداستانی/تاریخی)</option>
                  <option value="subtitle_dialogue">Subtitle Dialogue (زیرنویس محاوره‌ای)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-[var(--text-secondary)]">
                  Custom Prompt / Style Note
                </label>
                <textarea
                  rows={2}
                  placeholder="Optional tone or terminology rule (e.g. Use formal Persian prose, keep proper names in Latin on first mention)..."
                  value={cfg.custom_prompt_note}
                  onChange={(e) => setCfg({ ...cfg, custom_prompt_note: e.target.value })}
                  className="mt-1 w-full resize-y rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
                />
              </div>
            </div>

            {cfg.provider === "ollama" && (
              <div className="space-y-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label className="block text-xs font-medium text-[var(--text-secondary)]">
                      Primary / Polish Model
                    </label>
                    <select
                      value={cfg.primary_model}
                      onChange={(e) => setCfg({ ...cfg, primary_model: e.target.value })}
                      className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                    >
                      {modelOptions.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-[var(--text-secondary)]">
                      Analysis / Glossary Model
                    </label>
                    <select
                      value={cfg.analysis_model}
                      onChange={(e) => setCfg({ ...cfg, analysis_model: e.target.value })}
                      className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                    >
                      <option value="">Auto (Best Chat Model — skips TranslateGemma)</option>
                      {modelOptions.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-medium text-[var(--text-secondary)]">
                      Draft Model (2-Pass)
                    </label>
                    <select
                      value={cfg.draft_model}
                      onChange={(e) => setCfg({ ...cfg, draft_model: e.target.value })}
                      className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                    >
                      {modelOptions.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-[var(--text-secondary)]">
                      Ollama URL
                    </label>
                    <input
                      type="text"
                      value={cfg.ollama_base_url}
                      onChange={(e) => setCfg({ ...cfg, ollama_base_url: e.target.value })}
                      className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                    />
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-medium text-[var(--text-secondary)]">
                      Context Size (num_ctx)
                    </label>
                    <select
                      value={cfg.ollama_num_ctx ?? 4096}
                      onChange={(e) => setCfg({ ...cfg, ollama_num_ctx: Number(e.target.value) })}
                      className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                    >
                      <option value={2048}>2048 (Fast / Low VRAM)</option>
                      <option value={4096}>4096 (Balanced — Recommended)</option>
                      <option value={8192}>8192 (Long Context)</option>
                    </select>
                  </div>
                  <div className="flex flex-col justify-end">
                    {runningModels.length > 0 ? (
                      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11px]">
                        <div className="font-medium text-[var(--text-secondary)]">Live GPU / VRAM</div>
                        {runningModels.map((rm) => (
                          <div
                            key={rm.name}
                            className={`mt-0.5 truncate ${
                              rm.gpu_percent >= 95 ? "text-emerald-400" : "text-amber-400"
                            }`}
                          >
                            {rm.name}: {rm.gpu_percent}% GPU
                            {rm.gpu_percent < 95 ? ` / ${100 - rm.gpu_percent}% CPU` : ""}
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11px] text-[var(--text-muted)]">
                        No model currently loaded in VRAM
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {cfg.provider === "openai_compat" && (
              <div className="space-y-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5">
                <div>
                  <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-[var(--text-secondary)]">
                    <Sparkles className="h-3 w-3 text-[var(--accent)]" />
                    Quick Presets
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {OPENAI_PRESETS.map((preset) => {
                      const active =
                        cfg.api_base_url === preset.api_base_url &&
                        cfg.api_model === preset.api_model;
                      return (
                        <button
                          key={preset.label}
                          type="button"
                          onClick={() =>
                            setCfg({
                              ...cfg,
                              api_base_url: preset.api_base_url,
                              api_model: preset.api_model,
                            })
                          }
                          className={`rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
                <div>
                  <label className="block text-xs font-medium text-[var(--text-secondary)]">
                    API Base URL
                  </label>
                  <input
                    type="text"
                    placeholder="https://api.openai.com/v1"
                    value={cfg.api_base_url}
                    onChange={(e) => setCfg({ ...cfg, api_base_url: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                  />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-medium text-[var(--text-secondary)]">
                      API Key
                    </label>
                    <input
                      type="password"
                      value={cfg.api_key}
                      onChange={(e) => setCfg({ ...cfg, api_key: e.target.value })}
                      className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-[var(--text-secondary)]">
                      Model Name
                    </label>
                    <input
                      type="text"
                      placeholder="gpt-4o-mini"
                      value={cfg.api_model}
                      onChange={(e) => setCfg({ ...cfg, api_model: e.target.value })}
                      className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                    />
                  </div>
                </div>
              </div>
            )}

            {cfg.provider === "gemini" && (
              <div className="space-y-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5">
                <div>
                  <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-[var(--text-secondary)]">
                    <Sparkles className="h-3 w-3 text-[var(--accent)]" />
                    Quick Select Model
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {GEMINI_PRESETS.map((preset) => {
                      const active = cfg.gemini_model === preset.model;
                      return (
                        <button
                          key={preset.model}
                          type="button"
                          onClick={() => setCfg({ ...cfg, gemini_model: preset.model })}
                          className={`rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
                <div>
                  <label className="block text-xs font-medium text-[var(--text-secondary)]">
                    Gemini API Key
                  </label>
                  <input
                    type="password"
                    value={cfg.gemini_api_key}
                    onChange={(e) => setCfg({ ...cfg, gemini_api_key: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-[var(--text-secondary)]">
                    Gemini Model
                  </label>
                  <input
                    type="text"
                    value={cfg.gemini_model}
                    onChange={(e) => setCfg({ ...cfg, gemini_model: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                  />
                </div>
              </div>
            )}

            {cfg.provider === "google_translate" && (
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3.5">
                <div className="flex items-start gap-2.5">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                  <div>
                    <div className="inline-flex items-center gap-2 text-xs font-semibold text-emerald-300">
                      Zero-Config Free Translation
                      <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-medium">
                        No API Key Required
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                      Fast direct English-to-Persian translation via Google Translate with zero setup.
                      Glossary checks still validate saved terms after translation.
                    </p>
                  </div>
                </div>
              </div>
            )}

            {cfg.provider === "libretranslate" && (
              <div className="space-y-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5">
                <div>
                  <label className="block text-xs font-medium text-[var(--text-secondary)]">
                    LibreTranslate / SimplyTranslate Base URL
                  </label>
                  <input
                    type="text"
                    placeholder="https://libretranslate.com"
                    value={cfg.libretranslate_url}
                    onChange={(e) => setCfg({ ...cfg, libretranslate_url: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-[var(--text-secondary)]">
                    API Key (Optional)
                  </label>
                  <input
                    type="password"
                    placeholder="Leave blank if your instance does not require a key"
                    value={cfg.libretranslate_api_key}
                    onChange={(e) => setCfg({ ...cfg, libretranslate_api_key: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                  />
                </div>
                <p className="rounded-lg bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11px] text-[var(--text-muted)]">
                  Tip: Public <code className="text-[var(--text-secondary)]">libretranslate.com</code> requires an API key; self-hosted Docker LibreTranslate or public SimplyTranslate/LibreTranslate community mirrors work without a key.
                </p>
              </div>
            )}

            {cfg.provider === "deepl" && (
              <div className="space-y-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5">
                <div>
                  <label className="block text-xs font-medium text-[var(--text-secondary)]">
                    DeepL API Key
                  </label>
                  <input
                    type="password"
                    value={cfg.deepl_api_key}
                    onChange={(e) => setCfg({ ...cfg, deepl_api_key: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                  />
                </div>
                <div>
                  <div className="flex items-center justify-between">
                    <label className="block text-xs font-medium text-[var(--text-secondary)]">
                      DeepL Base URL
                    </label>
                    <div className="flex gap-1.5">
                      {DEEPL_ENDPOINTS.map((ep) => {
                        const active = cfg.deepl_base_url === ep.url;
                        return (
                          <button
                            key={ep.url}
                            type="button"
                            onClick={() => setCfg({ ...cfg, deepl_base_url: ep.url })}
                            className={`rounded-full border px-2 py-0.5 text-[10px] font-medium transition ${
                              active
                                ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                                : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                            }`}
                          >
                            {ep.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                  <input
                    type="text"
                    placeholder="https://api-free.deepl.com"
                    value={cfg.deepl_base_url}
                    onChange={(e) => setCfg({ ...cfg, deepl_base_url: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]"
                  />
                </div>
                <p className="rounded-lg bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-300">
                  Note on Persian support: DeepL target language <code className="font-mono">FA</code> is only available on supported plans/regions. If DeepL rejects <code className="font-mono">FA</code>, the error will be shown cleanly—switch to Google Translate, Gemini, or Ollama.
                </p>
              </div>
            )}

            <div className="space-y-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3.5 py-2.5">
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-xs font-medium text-[var(--text-primary)]">
                    Two-Pass Translation (Draft → Polish)
                  </div>
                  <div className="text-[11px] text-[var(--text-muted)]">
                    Uses draft model then refines Persian fluency with primary model
                    {isMtProvider ? " (applies to LLM providers)" : ""}
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={cfg.two_pass}
                  onChange={(e) => setCfg({ ...cfg, two_pass: e.target.checked })}
                  className="h-4 w-4 accent-[var(--accent-solid)]"
                />
              </div>
              {cfg.two_pass && cfg.provider === "ollama" && cfg.draft_model !== cfg.primary_model && (
                <p className="rounded-md bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-300">
                  Two different models ({cfg.draft_model} → {cfg.primary_model}) run in chunked batches to minimize VRAM reloads; on 8GB GPUs, Single-Pass is much faster.
                </p>
              )}
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3.5 py-2.5">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-start gap-2">
                  <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />
                  <div>
                    <div className="text-xs font-medium text-[var(--text-primary)]">
                      Post-Translation QA Auto-Repair
                    </div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      Auto-detects foreign script leakage and glossary violations and repairs flagged paragraphs
                    </div>
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={cfg.enable_post_qa}
                  onChange={(e) => setCfg({ ...cfg, enable_post_qa: e.target.checked })}
                  className="h-4 w-4 shrink-0 accent-[var(--accent-solid)]"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-[var(--text-secondary)]">
                  Context Window ({cfg.context_window} blocks)
                </label>
                <input
                  type="range"
                  min={0}
                  max={12}
                  value={cfg.context_window}
                  onChange={(e) => setCfg({ ...cfg, context_window: Number(e.target.value) })}
                  className="mt-2 w-full accent-[var(--accent-solid)]"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-[var(--text-secondary)]">
                  Temperature ({cfg.temperature.toFixed(2)})
                </label>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={cfg.temperature}
                  onChange={(e) => setCfg({ ...cfg, temperature: Number(e.target.value) })}
                  className="mt-2 w-full accent-[var(--accent-solid)]"
                />
              </div>
            </div>

            {error && (
              <p className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-400">
                {error}
              </p>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg border border-[var(--border-subtle)] px-4 py-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={saving}
                className="flex items-center gap-1.5 rounded-lg bg-[var(--accent-solid)] px-4 py-2 text-xs font-medium text-white hover:opacity-95 disabled:opacity-50"
              >
                {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
                Save Settings
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
};
