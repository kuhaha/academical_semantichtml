from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_upsert
from sqlalchemy.orm import sessionmaker

from academical_pipeline.config import Settings, get_settings
from academical_pipeline.db.engine import create_sqlite_engine
from academical_pipeline.db.models import (
    AcademicEvent,
    CanonicalEventType,
    EventTitleMapping,
    RawDocument,
)
from academical_pipeline.pipelines.extract_runner import CalendarBatchRunner, CalendarTask
from academical_pipeline.pipelines.normalize_runner import NormalizationRunner
from academical_pipeline.ingestion.staging import write_staging_markdown

logger = logging.getLogger("academical_pipeline")


def _build_session_factory(settings: Settings):
    engine = create_sqlite_engine(settings.db_url)
    return sessionmaker(bind=engine, expire_on_commit=False)


# ---------------------------------------------------------
# サブコマンド 1: DB初期化 & 初期マスタ投入 (init)
# ---------------------------------------------------------
def cmd_init(args: argparse.Namespace, settings: Settings) -> int:
    session_factory = _build_session_factory(settings)
    seed_file = Path(args.seed_file) if args.seed_file else settings.seeds_dir / "canonical_types.json"

    if not seed_file.exists():
        logger.warning("初期シードファイルが見つかりません（テーブル作成のみ完了）: %s", seed_file)
        return 0

    seed_items = json.loads(seed_file.read_text(encoding="utf-8"))
    with session_factory() as session:
        with session.begin():
            stmt = sqlite_upsert(CanonicalEventType).values(seed_items)
            stmt = stmt.on_conflict_do_nothing(index_elements=["code"])
            session.execute(stmt)

    logger.info("DB初期化および標準行事マスタ（%d件）の投入が完了しました。", len(seed_items))
    return 0

# ---------------------------------------------------------
# サブコマンド 2: HTML/PDFを中間 Markdownに変換するバッチ (prepare)
# ---------------------------------------------------------
def cmd_prepare(args: argparse.Namespace, settings: Settings) -> int:
    if args.manifest:
        tasks = _load_tasks_from_manifest(Path(args.manifest), args.year)
    else:
        tasks = _discover_tasks_from_dir(settings.raw_dir, args.year)

    if not tasks:
        logger.warning("変換対象のファイルが見つかりませんでした。")
        return 0

    written = 0
    failed = 0
    for task in tasks:
        try:
            md_path = write_staging_markdown(
                raw_file_path=task.local_file_path,
                staging_dir=settings.staging_dir,
                university_code=task.university_code,
                university_name=task.university_name,
                academic_year=task.academic_year,
                source_url=task.source_url,
                overwrite=args.overwrite,
            )
            logger.info("[STAGED] %s(%d) -> %s", task.university_code, task.academic_year, md_path)
            written += 1
        except Exception as exc:
            logger.error("[PREPARE-ERROR] %s(%d): %s", task.university_code, task.academic_year, exc)
            failed += 1

    print(f"\n[前処理結果] 対象={len(tasks)} | 出力/スキップ={written} | 失敗={failed}")
    return 1 if failed > 0 else 0

# ---------------------------------------------------------
# サブコマンド 3: 学年暦の構造化抽出バッチ (extract)
# ---------------------------------------------------------
def _discover_tasks_from_dir(raw_dir: Path, target_year: int | None) -> list[CalendarTask]:
    """data/raw/{university_code}/{year}/{file} 構造からタスクを自動検出"""
    tasks: list[CalendarTask] = []
    for file_path in sorted(raw_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in {".pdf", ".html", ".htm"}:
            continue
        # 親ディレクトリ名から year と university_code を推定
        try:
            year = int(file_path.parent.name)
            univ_code = file_path.parent.parent.name
        except ValueError:
            logger.warning("ディレクトリ命名規則外のためスキップ: %s", file_path)
            continue

        if target_year is not None and year != target_year:
            continue

        tasks.append(
            CalendarTask(
                university_code=univ_code,
                university_name=univ_code,  # マニフェストCSV未使用時はコードを仮名称に使用
                academic_year=year,
                source_url=f"file://{file_path.resolve().as_posix()}",
                local_file_path=file_path,
            )
        )
    return tasks


def _load_tasks_from_manifest(manifest_path: Path, target_year: int | None) -> list[CalendarTask]:
    """CSV (university_code,university_name,academic_year,source_url,local_file_path) から読込"""
    tasks: list[CalendarTask] = []
    with manifest_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            year = int(row["academic_year"])
            if target_year is not None and year != target_year:
                continue
            tasks.append(
                CalendarTask(
                    university_code=row["university_code"].strip(),
                    university_name=row["university_name"].strip(),
                    academic_year=year,
                    source_url=row["source_url"].strip(),
                    local_file_path=Path(row["local_file_path"].strip()),
                )
            )
    return tasks


def cmd_extract(args: argparse.Namespace, settings: Settings) -> int:
    session_factory = _build_session_factory(settings)

    if args.manifest:
        tasks = _load_tasks_from_manifest(Path(args.manifest), args.year)
    else:
        tasks = _discover_tasks_from_dir(settings.raw_dir, args.year)

    if not tasks:
        logger.warning("抽出対象のファイルが見つかりませんでした。")
        return 0

    runner = CalendarBatchRunner(
        session_factory=session_factory,
        max_concurrency=args.concurrency or settings.max_concurrency,
        force_reextract=args.force,
        model_name=args.model or settings.extract_model,
    )
    summary = asyncio.run(runner.run_batch(tasks))

    print(
        f"\n[抽出結果] 対象={summary.total} | 成功={summary.succeeded} | "
        f"スキップ={summary.skipped_unchanged} | 失敗={summary.failed}"
    )
    for label, err in summary.errors:
        print(f"  - ERROR {label}: {err}", file=sys.stderr)

    return 1 if summary.failed > 0 else 0


# ---------------------------------------------------------
# サブコマンド 4: 表記ゆれ正規化・名寄せバッチ (normalize)
# ---------------------------------------------------------
def cmd_normalize(args: argparse.Namespace, settings: Settings) -> int:
    session_factory = _build_session_factory(settings)
    runner = NormalizationRunner(
        session_factory=session_factory,
        model_name=args.model or settings.normalize_model,
        embedding_model=settings.embedding_model,
        batch_size=settings.clustering_batch_size,
        min_universities_for_new_type=settings.min_universities_for_new_type,
        dry_run=args.dry_run,
    )
    stats = asyncio.run(runner.run())
    print(
        f"\n[名寄せ結果] 処理語彙数={stats.processed_terms} | "
        f"新規マスタ追加={stats.created_types} | 更新イベント数={stats.updated_events}"
    )
    return 0


# ---------------------------------------------------------
# サブコマンド 5: DB格納状況・品質監査サマリ (status)
# ---------------------------------------------------------
def cmd_status(_args: argparse.Namespace, settings: Settings) -> int:
    session_factory = _build_session_factory(settings)
    with session_factory() as session:
        doc_count = session.scalar(select(func.count(RawDocument.id))) or 0
        univ_count = session.scalar(select(func.count(func.distinct(RawDocument.university_code)))) or 0
        total_events = session.scalar(select(func.count(AcademicEvent.id))) or 0
        unmapped_events = (
            session.scalar(
                select(func.count(AcademicEvent.id)).where(AcademicEvent.canonical_type_id.is_(None))
            )
            or 0
        )
        type_count = session.scalar(select(func.count(CanonicalEventType.id))) or 0
        low_conf_mappings = (
            session.scalar(
                select(func.count(EventTitleMapping.id)).where(
                    EventTitleMapping.confidence < 0.8,
                    EventTitleMapping.is_human_verified.is_(False),
                )
            )
            or 0
        )

    mapped_ratio = ((total_events - unmapped_events) / total_events * 100) if total_events else 0.0
    print("=== 学年暦データベース 稼働状況 ===")
    print(f"DBパス             : {settings.db_url}")
    print(f"登録大学数         : {univ_count} 大学 (ドキュメント総数: {doc_count} 件)")
    print(f"抽出イベント総数   : {total_events} 件")
    print(f"標準行事マスタ数   : {type_count} 種")
    print(f"正規化済み率       : {mapped_ratio:.1f}% (未分類残り: {unmapped_events} 件)")
    print(f"要確認マッピング   : {low_conf_mappings} 件 (confidence < 0.8 かつ未検証)")
    return 0


# ---------------------------------------------------------
# CLI 引数パーサー定義
# ---------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="academical_cli",
        description="大学学年暦データの収集・構造化抽出・名寄せ管理CLI",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="詳細ログを表示")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = subparsers.add_parser("init", help="SQLiteテーブルの初期化と初期マスタ投入")
    p_init.add_argument("--seed-file", type=str, default=None, help="初期マスタJSONのパス")
    p_init.set_defaults(func=cmd_init)

    # prepare
    p_prep = subparsers.add_parser("prepare", help="HTML/PDFをレビュー用の中間Markdownへ変換")
    p_prep.add_argument("--manifest", type=str, default=None, help="対象リストCSVのパス")
    p_prep.add_argument("--year", type=int, default=None, help="特定年度のみ処理（例: 2026）")
    p_prep.add_argument("--overwrite", action="store_true", help="レビュー済みMarkdownも強制上書き")
    p_prep.set_defaults(func=cmd_prepare)

    # extract
    p_ext = subparsers.add_parser("extract", help="HTML/PDFから学年暦イベントを抽出してDB保存")
    p_ext.add_argument("--manifest", type=str, default=None, help="対象リストCSVのパス")
    p_ext.add_argument("--year", type=int, default=None, help="特定年度のみ処理（例: 2026）")
    p_ext.add_argument("--concurrency", type=int, default=None, help="LLM並列リクエスト数")
    p_ext.add_argument("--model", type=str, default=None, help="使用モデルのオーバーライド")
    p_ext.add_argument("--force", action="store_true", help="ハッシュ一致ファイルも強制再抽出")
    p_ext.set_defaults(func=cmd_extract)

    # normalize
    p_norm = subparsers.add_parser("normalize", help="未分類イベントの表現正規化・マッピング実行")
    p_norm.add_argument("--model", type=str, default=None, help="クラスタリング用モデル名")
    p_norm.add_argument("--dry-run", action="store_true", help="DB更新せず推論結果のみ確認")
    p_norm.set_defaults(func=cmd_normalize)

    # status
    p_stat = subparsers.add_parser("status", help="DBの抽出件数・正規化率・要確認件数を表示")
    p_stat.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = get_settings()
    return args.func(args, settings)


if __name__ == "__main__":
    raise SystemExit(main())