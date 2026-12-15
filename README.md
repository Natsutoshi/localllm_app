# PLaMo Local Translate

Apple Silicon (MLX) と Preferred Networks の **PLaMo 翻訳モデル** を使った、完全ローカル動作の翻訳 Web アプリです。

- **Backend**: FastAPI + `mlx-lm`（SSE ストリーミング対応・長文チャンク分割・モックモード付き）
- **Frontend**: React + TypeScript (Vite)

---

## ディレクトリ構成

```text
.
├── backend/
│   ├── pyproject.toml
│   ├── .env.example
│   ├── app/
│   │   ├── main.py              # FastAPI エントリーポイント
│   │   ├── config.py            # 環境変数・モデル設定
│   │   ├── api/translate.py     # /api/health, /api/languages, /api/translate, /api/translate/stream
│   │   ├── schemas/translate.py # Pydantic スキーマ
│   │   ├── core/
│   │   │   ├── languages.py     # 対応言語定義
│   │   │   ├── prompt.py        # PLaMo 3 (PFML3) / PLaMo 2 プロンプト生成
│   │   │   └── chunker.py       # 長文の段落ベース分割
│   │   ├── backends/
│   │   │   ├── base.py          # 推論バックエンド共通インターフェース
│   │   │   ├── mlx_backend.py   # Apple Silicon MLX (mlx-lm) 実装
│   │   │   └── mock_backend.py  # モデル未ダウンロードでも UI 開発できるモック実装
│   │   └── services/translator.py
│   └── tests/                   # プロンプト・チャンク分割・API テスト
├── frontend/
│   ├── package.json
│   ├── vite.config.ts           # /api を localhost:8000 にプロキシ
│   └── src/
│       ├── App.tsx
│       ├── api/translate.ts     # SSE ストリーミングクライアント
│       ├── components/          # LanguageBar, TranslationPane
│       └── types/translate.ts
└── models/                      # ローカル配置モデル用（重みファイルは .gitignore 対象）
```

---

## セットアップ & 起動手順

### 1. バックエンド（FastAPI + MLX）

```bash
cd backend
python3.13 -m venv .venv
.venv/bin/pip install -e ".[mlx,dev]"
cp .env.example .env
```

> Python 3.10 以上に対応しています（Mac に Python 3.13 がある場合は `python3.13` 推奨）。

#### 本番（MLX で PLaMo 翻訳モデルを動かす）

```bash
cd backend
.venv/bin/uvicorn app.main:app --reload --port 8000
```

初回翻訳リクエスト時に Hugging Face からモデル（デフォルト: `pfnet/plamo-3-translate-2b-MLX-4bit`）が自動ダウンロードされます。  
モデルサイズを変更したい場合は `backend/.env` の `PLAMO_MODEL_ID` を書き換えてください。

- 軽量: `pfnet/plamo-3-translate-0.8b-MLX-4bit`
- バランス（デフォルト）: `pfnet/plamo-3-translate-2b-MLX-4bit`
- 高精度: `pfnet/plamo-3-translate-8b-MLX-4bit`

#### モデル未ダウンロードで UI・ストリーミングだけ先に確認する（Mock モード）

```bash
cd backend
PLAMO_BACKEND=mock .venv/bin/uvicorn app.main:app --reload --port 8000
```

---

### 2. フロントエンド（React + Vite）

別ターミナルで起動します。

```bash
cd frontend
npm install
npm run dev
```

ブラウザで `http://localhost:5173` を開くと翻訳画面が表示されます。

---

## テスト実行

```bash
cd backend
.venv/bin/pytest
```

## API エンドポイント

| Method | Path | 説明 |
| --- | --- | --- |
| `GET` | `/api/health` | バックエンド種別・モデルロード状態を確認 |
| `GET` | `/api/languages` | 対応言語一覧を取得 |
| `POST` | `/api/translate` | 一括翻訳（JSON レスポンス） |
| `POST` | `/api/translate/stream` | ストリーミング翻訳（Server-Sent Events） |