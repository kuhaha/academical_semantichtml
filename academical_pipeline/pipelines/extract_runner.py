from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pydantic_ai import UsageLimits
from sqlalchemy import delete, select
from sqlalchemy.dialects.sqlite import insert as sqlite_upsert
from sqlalchemy.orm import Session, sessionmaker

from academical_pipeline.agents.extractor import ExtractionDeps, calendar_agent
from academical_pipeline.agents.normalizer import normalize_title
from academical_pipeline.db.models import AcademicEvent, EventTitleMapping, RawDocument
from academical_pipeline.ingestion.preprocessor import PreprocessedDocument
from academical_pipeline.ingestion.staging import load_for_extraction
from academical_pipeline.schemas.extraction import AcademicCalendarExtraction

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CalendarTask:
    university_code: str
    university_name: str
    academic_year: int
    source_url: str
    local_file_path: Path
    staging_html_path: Path | None = None


@dataclass(slots=True)
class BatchSummary:
    total: int = 0
    succeeded: int = 0
    skipped_unchanged: int = 0
    skipped_unreviewed: int = 0
    failed: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)


class CalendarBatchRunner:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        staging_dir: Path | None = None,
        max_concurrency: int = 5,
        force_reextract: bool = False,
        require_reviewed: bool = False,
        model_name: str = "openai:gpt-4o",
    ) -> None:
        self.session_factory = session_factory
        self.staging_dir = staging_dir
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.db_write_lock = asyncio.Lock()
        self.force_reextract = force_reextract
        self.require_reviewed = require_reviewed
        self.model_name = model_name

    async def run_batch(self, tasks: list[CalendarTask]) -> BatchSummary:
        summary = BatchSummary(total=len(tasks))
        await asyncio.gather(*(self._process_single_task(t, summary) for t in tasks))
        return summary

    def _resolve_staging_path(self, task: CalendarTask) -> Path | None:
        if task.staging_html_path is not None:
            return task.staging_html_path
        if self.staging_dir is not None:
            return (
                self.staging_dir
                / task.university_code
                / str(task.academic_year)
                / f"{task.local_file_path.stem}.html"
            )
        return None

    async def _process_single_task(self, task: CalendarTask, summary: BatchSummary) -> None:
        task_label = f"{task.university_code}({task.academic_year})"
        try:
            staging_path = self._resolve_staging_path(task)

            # Step 1: staging/*.html（優先）または raw ファイルから LLM 入力を構築
            prep: PreprocessedDocument | None = await load_for_extraction(
                raw_file_path=task.local_file_path,
                staging_html_path=staging_path,
                university_name=task.university_name,
                academic_year=task.academic_year,
                require_reviewed=self.require_reviewed,
            )

            if prep is None:
                logger.info("[SKIP-UNREVIEWED] 未レビューのためスキップ: %s", task_label)
                summary.skipped_unreviewed += 1
                return

            # Step 2: ハッシュ重複チェック（staging/*.html の手動修正もハッシュ変化で検知）
            if not self.force_reextract and self._is_already_processed(prep.content_hash):
                logger.info("[SKIP-UNCHANGED] 変更なしのためスキップ: %s", task_label)
                summary.skipped_unchanged += 1
                return

            # Step 3: Pydantic AI による並列構造化抽出
            async with self.semaphore:
                logger.info("[EXTRACT] 抽出開始 (%s): %s", prep.source_type, task_label)
                deps = ExtractionDeps(
                    university_name=task.university_name,
                    academic_year=task.academic_year,
                )
                result = await calendar_agent.run(
                    prep.prompt_parts,
                    deps=deps,
                    model=self.model_name,
                    usage_limits=UsageLimits(request_limit=5),
                )
                extraction: AcademicCalendarExtraction = result.output

            # Step 4: SQLite への排他的 Upsert 永続化
            async with self.db_write_lock:
                event_count = self._upsert_extraction(task, prep, extraction)

            logger.info("[DONE] %s -> %d 件の行事を保存", task_label, event_count)
            summary.succeeded += 1

        except Exception as exc:
            logger.exception("[ERROR] %s の処理に失敗: %s", task_label, exc)
            summary.failed += 1
            summary.errors.append((task_label, str(exc)))

    def _is_already_processed(self, content_hash: str) -> bool:
        with self.session_factory() as session:
            stmt = select(RawDocument.id).where(RawDocument.content_hash == content_hash)
            return session.scalar(stmt) is not None

    def _upsert_extraction(
        self,
        task: CalendarTask,
        prep: PreprocessedDocument,
        extraction: AcademicCalendarExtraction,
    ) -> int:
        with self.session_factory() as session:
            with session.begin():
                doc = session.scalar(
                    select(RawDocument).where(
                        (RawDocument.content_hash == prep.content_hash)
                        | (
                            (RawDocument.university_code == task.university_code)
                            & (RawDocument.academic_year == task.academic_year)
                        )
                    )
                )

                now_utc = datetime.now(timezone.utc)
                if doc is None:
                    doc = RawDocument(
                        university_code=task.university_code,
                        academic_year=task.academic_year,
                        source_url=task.source_url,
                        source_type=prep.source_type,
                        content_hash=prep.content_hash,
                        local_file_path=str(task.local_file_path),
                        extracted_markdown=prep.extracted_html,
                        fetched_at=now_utc,
                    )
                    session.add(doc)
                    session.flush()
                else:
                    doc.source_url = task.source_url
                    doc.source_type = prep.source_type
                    doc.content_hash = prep.content_hash
                    doc.local_file_path = str(task.local_file_path)
                    doc.extracted_markdown = prep.extracted_html
                    doc.fetched_at = now_utc
                    session.execute(
                        delete(AcademicEvent).where(AcademicEvent.document_id == doc.id)
                    )

                if not extraction.events:
                    return 0

                mapping_rows = session.execute(
                    select(
                        EventTitleMapping.normalized_raw_title,
                        EventTitleMapping.start_month,
                        EventTitleMapping.canonical_type_id,
                    )
                ).all()
                known_mappings = {
                    (r.normalized_raw_title, r.start_month): r.canonical_type_id
                    for r in mapping_rows
                }

                deduped_rows: dict[tuple[int, str, object, object], dict] = {}
                for ev in extraction.events:
                    norm_title = normalize_title(ev.raw_title)
                    canonical_id = known_mappings.get((norm_title, ev.start_date.month))

                    key = (doc.id, ev.raw_title, ev.start_date, ev.end_date)
                    deduped_rows[key] = {
                        "document_id": doc.id,
                        "canonical_type_id": canonical_id,
                        "raw_title": ev.raw_title,
                        "raw_date_text": ev.raw_date_text,
                        "start_date": ev.start_date,
                        "end_date": ev.end_date,
                        "date_precision": ev.date_precision,
                        "extracted_category": ev.event_category,
                        "target_audience": ev.target_audience,
                        "notes": ev.notes,
                        "extractor_model": self.model_name,
                    }

                rows = list(deduped_rows.values())
                stmt = sqlite_upsert(AcademicEvent).values(rows)
                stmt = stmt.on_conflict_do_update(
                    index_elements=["document_id", "raw_title", "start_date", "end_date"],
                    set_={
                        "canonical_type_id": stmt.excluded.canonical_type_id,
                        "raw_date_text": stmt.excluded.raw_date_text,
                        "date_precision": stmt.excluded.date_precision,
                        "extracted_category": stmt.excluded.extracted_category,
                        "target_audience": stmt.excluded.target_audience,
                        "notes": stmt.excluded.notes,
                        "extractor_model": stmt.excluded.extractor_model,
                    },
                )
                session.execute(stmt)
                return len(rows)