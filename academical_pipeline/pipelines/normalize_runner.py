from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from pydantic_ai import Embedder
from sqlalchemy import extract, select
from sqlalchemy.dialects.sqlite import insert as sqlite_upsert
from sqlalchemy.orm import Session, sessionmaker

from academical_pipeline.agents.normalizer import (
    ClusteringDeps,
    build_embedding_prompt,
    clustering_agent,
    group_terms_by_embedding,
    normalize_title,
)
from academical_pipeline.db.models import (
    AcademicEvent,
    CanonicalEventType,
    EventTitleMapping,
    RawDocument,
)
from academical_pipeline.schemas.clustering import UnmappedTermInput

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class NormalizationStats:
    processed_terms: int = 0
    created_types: int = 0
    updated_events: int = 0


class NormalizationRunner:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        model_name: str = "openai:gpt-4o-mini",
        embedding_model: str = "openai:text-embedding-3-small",
        batch_size: int = 60,
        min_universities_for_new_type: int = 2,
        dry_run: bool = False,
    ) -> None:
        self.session_factory = session_factory
        self.model_name = model_name
        self.embedder = Embedder(embedding_model)
        self.batch_size = batch_size
        self.min_universities_for_new_type = min_universities_for_new_type
        self.dry_run = dry_run

    async def run(self) -> NormalizationStats:
        stats = NormalizationStats()
        terms = self._collect_unmapped_terms()
        if not terms:
            logger.info("未分類の行事イベントはありません。")
            return stats

        stats.processed_terms = len(terms)
        prompts = [build_embedding_prompt(t.normalized_raw_title, t.start_month) for t in terms]
        embed_res = await self.embedder.embed_documents(prompts)
        embeddings = np.asarray(embed_res.embeddings, dtype=np.float32)

        batches = group_terms_by_embedding(terms, embeddings, max_batch_size=self.batch_size)
        logger.info("未分類語彙 %d 件を %d バッチに分割して名寄せを実行します。", len(terms), len(batches))

        for idx, batch in enumerate(batches, start=1):
            existing_types = self._load_existing_types()
            deps = ClusteringDeps(
                existing_types=existing_types,
                input_term_ids={t.term_id for t in batch},
            )
            payload = json.dumps([t.model_dump() for t in batch], ensure_ascii=False, indent=2)
            user_prompt = (
                f"【既存の標準行事マスタ】\n{json.dumps(existing_types, ensure_ascii=False)}\n\n"
                f"【未分類の行事リスト（バッチ {idx}/{len(batches)}）】\n{payload}"
            )
            result = await clustering_agent.run(user_prompt, deps=deps, model=self.model_name)

            if self.dry_run:
                for d in result.output.decisions:
                    logger.info("[DRY-RUN] %s", d.model_dump_json())
                continue

            created, updated = self._apply_decisions(batch, result.output.decisions)
            stats.created_types += created
            stats.updated_events += updated

        return stats

    def _collect_unmapped_terms(self) -> list[UnmappedTermInput]:
        with self.session_factory() as session:
            rows = session.execute(
                select(
                    AcademicEvent.raw_title,
                    extract("month", AcademicEvent.start_date).label("start_month"),
                    AcademicEvent.notes,
                    RawDocument.university_code,
                )
                .join(RawDocument, AcademicEvent.document_id == RawDocument.id)
                .where(AcademicEvent.canonical_type_id.is_(None))
            ).all()

        grouped: dict[tuple[str, int], dict] = {}
        for r in rows:
            norm = normalize_title(r.raw_title)
            month = int(r.start_month)
            bucket = grouped.setdefault(
                (norm, month), {"univs": set(), "notes": set()}
            )
            bucket["univs"].add(r.university_code)
            if r.notes:
                bucket["notes"].add(r.notes)

        return [
            UnmappedTermInput(
                term_id=i,
                normalized_raw_title=norm,
                start_month=month,
                sample_notes=sorted(info["notes"])[:3],
                university_count=len(info["univs"]),
            )
            for i, ((norm, month), info) in enumerate(sorted(grouped.items()), start=1)
        ]

    def _load_existing_types(self) -> dict[str, str]:
        with self.session_factory() as session:
            rows = session.execute(
                select(CanonicalEventType.code, CanonicalEventType.standard_name)
            ).all()
            return {r.code: r.standard_name for r in rows}

    def _apply_decisions(self, batch: list[UnmappedTermInput], decisions) -> tuple[int, int]:
        term_map = {t.term_id: t for t in batch}
        created_count = 0

        with self.session_factory() as session:
            with session.begin():
                code_to_id = {
                    r.code: r.id
                    for r in session.execute(
                        select(CanonicalEventType.code, CanonicalEventType.id)
                    ).all()
                }

                # 1. 条件を満たす新規標準行事タイプを登録
                for d in decisions:
                    term = term_map[d.term_id]
                    if (
                        d.action == "create_new"
                        and d.new_type
                        and d.new_type.code not in code_to_id
                        and term.university_count >= self.min_universities_for_new_type
                    ):
                        new_obj = CanonicalEventType(
                            code=d.new_type.code,
                            standard_name=d.new_type.standard_name,
                            major_category=d.new_type.major_category,
                        )
                        session.add(new_obj)
                        session.flush()
                        code_to_id[new_obj.code] = new_obj.id
                        created_count += 1

                # 2. EventTitleMapping へ学習済み辞書を登録
                now_utc = datetime.now(timezone.utc)
                for d in decisions:
                    term = term_map[d.term_id]
                    target_code = (
                        d.existing_code
                        if d.action == "map_existing"
                        else (d.new_type.code if d.new_type else None)
                    )
                    canonical_id = code_to_id.get(target_code) if target_code else None
                    if canonical_id is None:
                        continue

                    stmt = sqlite_upsert(EventTitleMapping).values(
                        normalized_raw_title=term.normalized_raw_title,
                        start_month=term.start_month,
                        canonical_type_id=canonical_id,
                        confidence=d.confidence,
                        reasoning=d.reasoning,
                        updated_at=now_utc,
                    )
                    stmt = stmt.on_conflict_do_update(
                        index_elements=["normalized_raw_title", "start_month"],
                        set_={
                            "canonical_type_id": stmt.excluded.canonical_type_id,
                            "confidence": stmt.excluded.confidence,
                            "reasoning": stmt.excluded.reasoning,
                            "updated_at": stmt.excluded.updated_at,
                        },
                        where=EventTitleMapping.is_human_verified.is_(False),
                    )
                    session.execute(stmt)

                # 3. 未分類の AcademicEvent へ一括反映
                mapping_lookup = {
                    (r.normalized_raw_title, r.start_month): r.canonical_type_id
                    for r in session.execute(
                        select(
                            EventTitleMapping.normalized_raw_title,
                            EventTitleMapping.start_month,
                            EventTitleMapping.canonical_type_id,
                        )
                    ).all()
                }
                unmapped_events = session.scalars(
                    select(AcademicEvent).where(AcademicEvent.canonical_type_id.is_(None))
                ).all()

                updated_count = 0
                for ev in unmapped_events:
                    cid = mapping_lookup.get(
                        (normalize_title(ev.raw_title), ev.start_date.month)
                    )
                    if cid is not None:
                        ev.canonical_type_id = cid
                        updated_count += 1

        return created_count, updated_count