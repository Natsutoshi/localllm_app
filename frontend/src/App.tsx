import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { fetchHealth, fetchLanguages, streamTranslate } from "./api/translate";
import { LanguageBar } from "./components/LanguageBar";
import { TranslationPane } from "./components/TranslationPane";
import type { HealthStatus, LanguageItem } from "./types/translate";

const FALLBACK_LANGUAGES: LanguageItem[] = [
  { code: "ja", name: "Japanese", native_name: "日本語", plamo2_name: "Japanese" },
  { code: "en", name: "English", native_name: "English", plamo2_name: "English" },
  { code: "zh", name: "Chinese", native_name: "中文", plamo2_name: "Chinese" },
  { code: "ko", name: "Korean", native_name: "한국어", plamo2_name: "Korean" },
];

export function App() {
  const [languages, setLanguages] = useState<LanguageItem[]>(FALLBACK_LANGUAGES);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [sourceLang, setSourceLang] = useState("auto");
  const [targetLang, setTargetLang] = useState("ja");
  const [sourceText, setSourceText] = useState("");
  const [translatedText, setTranslatedText] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    void fetchLanguages()
      .then(setLanguages)
      .catch(() => {
        // Keep fallback language list if backend is not yet started.
      });

    void fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const handleTranslate = async () => {
    const trimmed = sourceText.trim();
    if (!trimmed || isStreaming) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsStreaming(true);
    setError(null);
    setTranslatedText("");
    setCopied(false);

    try {
      await streamTranslate(
        {
          text: trimmed,
          source_lang: sourceLang,
          target_lang: targetLang,
        },
        (token) => {
          setTranslatedText((prev) => prev + token);
        },
        controller.signal,
      );
      void fetchHealth().then(setHealth).catch(() => {});
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setError(err instanceof Error ? err.message : "翻訳中にエラーが発生しました");
    } finally {
      setIsStreaming(false);
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
  };

  const handleSwap = () => {
    if (sourceLang === "auto") return;
    setSourceLang(targetLang);
    setTargetLang(sourceLang);
    if (translatedText) {
      setSourceText(translatedText);
      setTranslatedText("");
    }
  };

  const handleCopy = async () => {
    if (!translatedText) return;
    await navigator.clipboard.writeText(translatedText);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      void handleTranslate();
    }
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>PLaMo Local Translate</h1>
          <p className="subtitle">Apple Silicon MLX で完全ローカル動作する翻訳 Web アプリ</p>
        </div>
        <div className="status-badge" data-online={health !== null}>
          <span className="status-dot" />
          {health ? (
            <span>
              {health.backend.toUpperCase()} · {health.model_id}
              {health.adapter_path ? " · +LoRA" : ""}
            </span>
          ) : (
            <span>Backend 未接続 (port 8000)</span>
          )}
        </div>
      </header>

      <main className="translator-card">
        <LanguageBar
          languages={languages}
          sourceLang={sourceLang}
          targetLang={targetLang}
          onSourceChange={setSourceLang}
          onTargetChange={setTargetLang}
          onSwap={handleSwap}
          disabled={isStreaming}
        />

        <div className="panes-grid">
          <TranslationPane
            title="原文"
            value={sourceText}
            placeholder="翻訳したいテキストを入力してください（⌘ + Enter / Ctrl + Enter で翻訳）"
            onChange={setSourceText}
            onKeyDown={handleKeyDown}
            footerLeft={
              <button
                type="button"
                className="ghost-button"
                onClick={() => {
                  setSourceText("");
                  setTranslatedText("");
                  setError(null);
                }}
                disabled={!sourceText && !translatedText}
              >
                クリア
              </button>
            }
            footerRight={
              isStreaming ? (
                <button type="button" className="danger-button" onClick={handleCancel}>
                  停止
                </button>
              ) : (
                <button
                  type="button"
                  className="primary-button"
                  onClick={() => void handleTranslate()}
                  disabled={!sourceText.trim()}
                >
                  翻訳する
                </button>
              )
            }
          />

          <TranslationPane
            title="翻訳結果"
            value={translatedText}
            placeholder={isStreaming ? "翻訳を生成しています..." : "ここに翻訳結果が表示されます"}
            readOnly
            footerLeft={
              isStreaming ? <span className="streaming-indicator">生成中...</span> : null
            }
            footerRight={
              <button
                type="button"
                className="ghost-button"
                onClick={() => void handleCopy()}
                disabled={!translatedText}
              >
                {copied ? "コピーしました" : "コピー"}
              </button>
            }
          />
        </div>

        {error && (
          <div className="error-banner" role="alert">
            {error}
          </div>
        )}
      </main>
    </div>
  );
}
