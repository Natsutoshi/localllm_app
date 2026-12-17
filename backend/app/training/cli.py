"""CLI entrypoint for Mac (MLX) / Linux (CUDA) context-bucket batch fine-tuning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from app.training.config import ContextConfig, load_context_config
from app.training.dataset_builder import DatasetBuildReport, build_datasets
from app.training.fingerprint import has_inputs_changed, save_fingerprint_state
from app.training.trainer import build_training_config, run_training


def _print_report(report: DatasetBuildReport, dry_run: bool) -> None:
    mode = " [DRY RUN]" if dry_run else ""
    print(f"\n=== Dataset Preparation Summary{mode} ===")
    print(
        f"  parallel   : files={report.parallel_stats.files_scanned}, "
        f"loaded={report.parallel_stats.records_loaded}, "
        f"skipped={report.parallel_stats.records_skipped}"
    )
    print(
        f"  glossary   : files={report.glossary_stats.files_scanned}, "
        f"loaded={report.glossary_stats.records_loaded}, "
        f"skipped={report.glossary_stats.records_skipped}"
    )
    print(
        f"  documents  : files={report.documents_stats.files_scanned}, "
        f"segments={report.documents_stats.records_loaded}, "
        f"skipped={report.documents_stats.records_skipped}"
    )
    if report.backtranslate_stats.total_segments > 0:
        bt = report.backtranslate_stats
        print(
            f"  backtrans  : cache_hits={bt.cache_hits}, "
            f"newly_translated={bt.newly_translated}, "
            f"filtered_out={bt.filtered_out}, "
            f"emitted={bt.pairs_emitted}"
        )
    print(
        f"  filtering  : dropped_too_long={report.dropped_too_long}, "
        f"dropped_duplicates={report.dropped_duplicates}"
    )
    print(f"  output     : train={report.train_count}, valid={report.valid_count}")
    print(f"  output_dir : {report.output_dir}")

    if report.sample_records:
        print("\n--- Sample Record (first entry) ---")
        print(json.dumps(report.sample_records[0], ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PLaMo Translate — Mac (MLX) / Linux (CUDA) 対応バッチ学習ツール"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("context.yaml"),
        help="context.yaml のパス（デフォルト: context.yaml）",
    )
    parser.add_argument(
        "--runtime",
        choices=["auto", "mlx", "cuda"],
        default=None,
        help="学習・逆翻訳ランタイムの上書き（未指定時は context.yaml の model.runtime を使用）",
    )
    parser.add_argument(
        "--init-dirs",
        action="store_true",
        help="context.yaml に記載されたバケットディレクトリを作成して終了する",
    )
    parser.add_argument(
        "--step",
        choices=["all", "prepare", "train"],
        default="all",
        help="実行ステップ: prepare (前処理・逆翻訳・JSONL出力) / train (LoRA学習) / all",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="実ファイル出力や学習実行は行わず、集計結果と生成予定の設定のみ表示する",
    )
    parser.add_argument(
        "--if-changed",
        action="store_true",
        help="前回成功時から context.yaml やバケット文書に変更がない場合は学習をスキップする",
    )
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config: ContextConfig = load_context_config(args.config)
    runtime = config.resolve_runtime(override=args.runtime)
    base_model = config.resolve_base_model(runtime)

    if args.init_dirs:
        created = config.ensure_bucket_dirs()
        print("以下のバケットディレクトリを用意しました:")
        for path in created:
            print(f"  - {path}")
        return 0

    print(f"[Runtime] {runtime.upper()} | Base Model: {base_model}")

    current_fingerprint: str | None = None
    if args.if_changed:
        changed, current_fingerprint = has_inputs_changed(
            config_path=args.config,
            config=config,
            runtime=runtime,
            require_adapter_exists=(args.step in {"all", "train"}),
        )
        if not changed:
            print(
                f"[Skip] 前回の実行から context.yaml およびバケット内容に変更がないためスキップします "
                f"(fingerprint={current_fingerprint[:12]})."
            )
            return 0
        print(f"[Change Detected] 変更を検知したため実行します (fingerprint={current_fingerprint[:12]}).")

    if args.step in {"all", "prepare"}:
        report = build_datasets(config=config, dry_run=args.dry_run, runtime=runtime)
        _print_report(report, dry_run=args.dry_run)
        if report.train_count == 0:
            print(
                "\n[ERROR] 学習対象データが 0 件です。"
                f" {config.bucket_root_path} 配下の parallel / glossary / documents にデータを配置してください。",
                file=sys.stderr,
            )
            return 1

    if args.step in {"all", "train"}:
        if args.dry_run:
            print(f"\n=== Generated {runtime.upper()} LoRA Config [DRY RUN] ===")
            cfg_dict = build_training_config(config=config, runtime=runtime)
            print(yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True))
            cmd = run_training(config=config, runtime=runtime, dry_run=True)
            print("Command:", " ".join(cmd))
        else:
            print(
                f"\n=== Starting {runtime.upper()} Fine-Tuning ({config.training.fine_tune_type}) ==="
            )
            cmd = run_training(config=config, runtime=runtime, dry_run=False)
            print(f"\n学習が完了しました。アダプター保存先: {config.adapter_output_path}")
            print("Web アプリへ反映するには backend/.env に以下を設定してください:")
            print(f"  PLAMO_BACKEND={runtime}")
            print(f"  PLAMO_MODEL_ID={base_model}")
            print(f"  PLAMO_ADAPTER_PATH={config.adapter_output_path}")
            print(f"Executed: {' '.join(cmd)}")

    if not args.dry_run and args.step in {"all", "train"}:
        if current_fingerprint is None:
            _, current_fingerprint = has_inputs_changed(
                config_path=args.config,
                config=config,
                runtime=runtime,
                require_adapter_exists=False,
            )
        save_fingerprint_state(config=config, fingerprint=current_fingerprint, runtime=runtime)

    return 0


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
