import type { LanguageItem } from "../types/translate";

interface LanguageBarProps {
  languages: LanguageItem[];
  sourceLang: string;
  targetLang: string;
  onSourceChange: (lang: string) => void;
  onTargetChange: (lang: string) => void;
  onSwap: () => void;
  disabled?: boolean;
}

export function LanguageBar({
  languages,
  sourceLang,
  targetLang,
  onSourceChange,
  onTargetChange,
  onSwap,
  disabled = false,
}: LanguageBarProps) {
  return (
    <div className="language-bar">
      <div className="language-select-group">
        <label htmlFor="source-lang" className="sr-only">
          翻訳元の言語
        </label>
        <select
          id="source-lang"
          value={sourceLang}
          onChange={(e) => onSourceChange(e.target.value)}
          disabled={disabled}
        >
          <option value="auto">言語を自動検出</option>
          {languages.map((lang) => (
            <option key={lang.code} value={lang.code}>
              {lang.native_name} ({lang.name})
            </option>
          ))}
        </select>
      </div>

      <button
        type="button"
        className="swap-button"
        onClick={onSwap}
        disabled={disabled || sourceLang === "auto"}
        title={
          sourceLang === "auto"
            ? "自動検出時は入れ替えできません"
            : "翻訳元と翻訳先を入れ替える"
        }
        aria-label="言語を入れ替える"
      >
        ⇄
      </button>

      <div className="language-select-group">
        <label htmlFor="target-lang" className="sr-only">
          翻訳先の言語
        </label>
        <select
          id="target-lang"
          value={targetLang}
          onChange={(e) => onTargetChange(e.target.value)}
          disabled={disabled}
        >
          {languages.map((lang) => (
            <option key={lang.code} value={lang.code}>
              {lang.native_name} ({lang.name})
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}
