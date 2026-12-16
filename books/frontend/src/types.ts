export type BlockType =
  | "heading"
  | "paragraph"
  | "code"
  | "math"
  | "table"
  | "image"
  | "footnote"
  | "header_footer";

export type Register = "auto" | "colloquial" | "literary" | "technical" | "formal";
export type GenreProfile =
  | "general"
  | "literary_novel"
  | "academic_paper"
  | "technical_book"
  | "nonfiction"
  | "subtitle_dialogue";
export type ProviderType =
  | "ollama"
  | "openai_compat"
  | "gemini"
  | "google_translate"
  | "libretranslate"
  | "deepl";
export type ThemeMode = "dark" | "sepia" | "light";
export type ReaderMode = "interleaved" | "side-by-side" | "persian";

export interface BookBlock {
  id: string;
  book_id: string;
  chapter_index: number;
  order_index: number;
  block_type: BlockType;
  source_text: string;
  translated_text: string;
  html_fragment: string;
  asset_path: string;
  level: number;
  translatable: boolean;
  model_used: string;
  register_used: string;
  is_edited: boolean;
  meta_json: string;
}

export interface ChapterMeta {
  book_id: string;
  index: number;
  title: string;
  href: string;
  block_count: number;
  translatable_count: number;
  translated_count: number;
}

export interface BookMeta {
  id: string;
  title: string;
  author: string;
  format: "epub" | "pdf";
  file_path: string;
  assets_dir: string;
  chapter_count: number;
  block_count: number;
  translatable_count: number;
  translated_count: number;
  created_at: string;
  updated_at: string;
  batch_status: "idle" | "running" | "completed" | "stopped" | "error";
  batch_total: number;
  batch_completed: number;
  batch_error: string;
}

export interface ChapterContentResponse {
  book: BookMeta;
  chapter: ChapterMeta;
  chapters: ChapterMeta[];
  blocks: BookBlock[];
}

export interface LineExplanation {
  source_text: string;
  natural_translation: string;
  literal_translation: string;
  register_note: string;
  idioms_and_slang: Array<{
    expression?: string;
    meaning?: string;
    persian_equivalent?: string;
    [key: string]: string | undefined;
  }>;
  model_used: string;
}

export interface GlossaryEntry {
  source_term: string;
  target_term: string;
  note: string;
  project_id: string;
}

export interface TranslationConfig {
  provider: ProviderType;
  ollama_base_url: string;
  primary_model: string;
  draft_model: string;
  fast_model: string;
  uncensored_model: string;
  api_base_url: string;
  api_key: string;
  api_model: string;
  gemini_api_key: string;
  gemini_model: string;
  register: Register;
  genre_profile: GenreProfile;
  custom_prompt_note: string;
  analysis_model: string;
  two_pass: boolean;
  enable_uncensored_fallback: boolean;
  enable_post_qa: boolean;
  context_window: number;
  temperature: number;
  timeout_seconds: number;
  ollama_num_ctx: number;
  ollama_keep_alive: string;
  libretranslate_url: string;
  libretranslate_api_key: string;
  deepl_api_key: string;
  deepl_base_url: string;
  db_path: string;
}

export interface RuntimeModelStatus {
  name: string;
  size_bytes: number;
  vram_bytes: number;
  cpu_bytes: number;
  gpu_percent: number;
}

export interface ModelsResponse {
  models: string[];
  primary_model: string;
  draft_model: string;
  fast_model: string;
  uncensored_model: string;
  analysis_model?: string;
}
