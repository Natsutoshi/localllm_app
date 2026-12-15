import type { KeyboardEvent, ReactNode } from "react";

interface TranslationPaneProps {
  title: string;
  value: string;
  placeholder: string;
  readOnly?: boolean;
  onChange?: (value: string) => void;
  onKeyDown?: (event: KeyboardEvent<HTMLTextAreaElement>) => void;
  footerLeft?: ReactNode;
  footerRight?: ReactNode;
}

export function TranslationPane({
  title,
  value,
  placeholder,
  readOnly = false,
  onChange,
  onKeyDown,
  footerLeft,
  footerRight,
}: TranslationPaneProps) {
  return (
    <section className="pane">
      <div className="pane-header">
        <span className="pane-title">{title}</span>
        <span className="char-count">{value.length.toLocaleString()} 文字</span>
      </div>
      <textarea
        className="pane-textarea"
        value={value}
        placeholder={placeholder}
        readOnly={readOnly}
        onChange={(e) => onChange?.(e.target.value)}
        onKeyDown={onKeyDown}
        spellCheck={false}
      />
      <div className="pane-footer">
        <div className="pane-footer-slot">{footerLeft}</div>
        <div className="pane-footer-slot">{footerRight}</div>
      </div>
    </section>
  );
}
