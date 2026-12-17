export interface LanguageItem {
  code: string;
  name: string;
  native_name: string;
  plamo2_name: string;
}

export interface HealthStatus {
  status: string;
  backend: string;
  model_id: string;
  model_loaded: boolean;
  adapter_path?: string | null;
}

export interface TranslateRequest {
  text: string;
  source_lang: string;
  target_lang: string;
  max_tokens?: number;
}

export type StreamEvent =
  | { type: "token"; text: string }
  | { type: "done" }
  | { type: "error"; message: string };
