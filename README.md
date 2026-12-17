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
| `GET` | `/api/health` | バックエンド種別・モデルロード状態・LoRA アダプターを確認 |
| `GET` | `/api/languages` | 対応言語一覧を取得 |
| `POST` | `/api/translate` | 一括翻訳（JSON レスポンス） |
| `POST` | `/api/translate/stream` | ストリーミング翻訳（Server-Sent Events） |

---

## LoRA ファインチューニング（`context.yaml` ・ Mac / Linux 両対応バッチ）

対訳データ・用語集・単一言語の生文書をまとめて取り込み、同じ `context.yaml` と同じコマンドでローカル LoRA 学習をバッチ実行できます。

- **macOS (Apple Silicon)**: `mlx_lm lora`（MLX 4bit + LoRA）を自動選択
- **Linux / Windows WSL2 (Ubuntu + NVIDIA GPU)**: `PyTorch + Transformers + PEFT + bitsandbytes`（4bit QLoRA）を自動選択

### 1. 初回セットアップ（OS 自動判別）

```bash
# Mac なら .[mlx,dev]、Linux / WSL2 なら .[cuda,dev] を自動インストールします
./scripts/run_finetune.sh --setup
```

### 2. 設定とバケットの準備

ルートにある `context.yaml` を必要に応じて編集し、データ置き場を確認します：

```bash
./scripts/run_finetune.sh --config context.yaml --init-dirs
```

以下のディレクトリにデータを配置します（`.gitignore` 対象のため Git にはコミットされません）：

- `data/context_docs/parallel/` — 対訳データ（`.csv` / `.tsv` / `.jsonl`、列/キー: `source`, `target` または `en`, `ja`）
- `data/context_docs/glossary/` — 用語集（`.csv` / `.tsv` / `.yaml`、`example_source` / `example_target` も取り込み可）
- `data/context_docs/documents/` — 単一言語の生文書（`.md` / `.txt` / `.pdf`、ベースモデルで逆翻訳して擬似対訳をキャッシュ生成）

> PDF を取り込む場合は `backend/.venv/bin/pip install pypdf` を追加してください。

### 3. 前処理の確認（ドライラン）とバッチ学習の実行

```bash
# 1. 件数・フィルタ結果・生成予定の LoRA 設定を事前確認（書き込み・学習は行わない）
./scripts/run_finetune.sh --config context.yaml --step all --dry-run

# 2. 前処理（逆翻訳キャッシュ + train/valid.jsonl 生成）のみ実行
./scripts/run_finetune.sh --config context.yaml --step prepare

# 3. 前処理〜LoRA 学習まで一括実行（OS に合わせて MLX または CUDA を自動実行）
./scripts/run_finetune.sh --config context.yaml --step all

# ランタイムを明示指定したい場合（例: Linux 側設定の確認など）
./scripts/run_finetune.sh --config context.yaml --runtime cuda --step all --dry-run
```

### 4. 学習済み LoRA アダプターを Web アプリに反映

`backend/.env` にアダプターのパスを指定してバックエンドを再起動すると、推論時に自動適用されます：

```dotenv
PLAMO_BACKEND=auto
PLAMO_ADAPTER_PATH=../models/adapters/domain_ja_en
```
> Linux / WSL2 (CUDA) で Web アプリを動かす場合は `PLAMO_MODEL_ID=pfnet/plamo-3-translate-2b` を指定してください。

---

## スリープ復帰による夜間・定時バッチ実行

`scripts/run_finetune.sh` には無人実行向けの安全機能が組み込まれています：
- **変更検知 (`--if-changed`)**: `context.yaml` や `data/context_docs/` に変更がなければ学習をスキップ
- **二重起動防止ロック**: `logs/.finetune.lock` で重複実行を防止（異常終了した古いロックは自動回収）
- **ログ保存 (`--log`)**: `logs/finetune_YYYYMMDD_HHMMSS.log` に保存し、`logs/latest.log` を最新に更新
- **Mac スリープ抑止**: macOS では学習中だけ `caffeinate -ims` を自動適用し、終了後に省電力設定へ戻す

### Mac（`launchd` + `pmset`）

電源アダプタ接続＋スリープ状態で、毎日指定時刻（例：03:00）に自動起床して学習を実行します：

```bash
# まず生成される plist と pmset コマンドをプレビュー
./scripts/schedule_mac.sh install --hour 3 --minute 0 --dry-run

# LaunchAgent 登録 ＋ 2分前 (02:58) にスリープ解除する pmset まで一括設定
./scripts/schedule_mac.sh install --hour 3 --minute 0 --apply-pmset

# 状態確認 / 解除
./scripts/schedule_mac.sh status
./scripts/schedule_mac.sh uninstall
```

### Windows（タスクスケジューラ → WSL2 Ubuntu）

PowerShell で以下を実行すると、スリープ解除（`-WakeToRun`）有効のタスクを登録できます：

```powershell
# プレビュー確認
.\scripts\schedule_windows.ps1 -Action Install -Time "03:00" -Distro "Ubuntu" -WslRepoPath "~/localllm" -DryRun

# タスクスケジューラに登録
.\scripts\schedule_windows.ps1 -Action Install -Time "03:00" -Distro "Ubuntu" -WslRepoPath "~/localllm"

# 状態確認 / 解除
.\scripts\schedule_windows.ps1 -Action Status
.\scripts\schedule_windows.ps1 -Action Uninstall
```

> Windows の電源プランで「スリープ解除タイマー」が無効な場合は、管理者 PowerShell で `powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_SLEEP RTCWAKE 1` と `powercfg /SETACTIVE SCHEME_CURRENT` を実行してください。