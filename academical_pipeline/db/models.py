from __future__ import annotations

from datetime import date, datetime, timezone
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class RawDocument(Base):
    __tablename__ = "raw_documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    university_code: Mapped[str] = mapped_column(String(32), index=True)
    academic_year: Mapped[int] = mapped_column(Integer, index=True)
    source_url: Mapped[str] = mapped_column(Text)
    source_type: Mapped[str] = mapped_column(String(16))  # "html" | "pdf_text" | "pdf_image"
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)
    local_file_path: Mapped[str] = mapped_column(Text)
    extracted_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    events: Mapped[list[AcademicEvent]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class CanonicalEventType(Base):
    __tablename__ = "canonical_event_types"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(64), unique=True)
    standard_name: Mapped[str] = mapped_column(String(128))
    major_category: Mapped[str] = mapped_column(String(64))


class EventTitleMapping(Base):
    __tablename__ = "event_title_mappings"

    id: Mapped[int] = mapped_column(primary_key=True)
    normalized_raw_title: Mapped[str] = mapped_column(Text, index=True)
    start_month: Mapped[int] = mapped_column(Integer, index=True)
    canonical_type_id: Mapped[int] = mapped_column(
        ForeignKey("canonical_event_types.id"), index=True
    )

    confidence: Mapped[float] = mapped_column(Float)
    reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_human_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    canonical_type: Mapped[CanonicalEventType] = relationship()

    __table_args__ = (
        UniqueConstraint(
            "normalized_raw_title", "start_month", name="uq_title_month_mapping"
        ),
    )


class AcademicEvent(Base):
    __tablename__ = "academic_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("raw_documents.id"), index=True)
    canonical_type_id: Mapped[int | None] = mapped_column(
        ForeignKey("canonical_event_types.id"), nullable=True, index=True
    )

    raw_title: Mapped[str] = mapped_column(Text)
    raw_date_text: Mapped[str] = mapped_column(Text)
    start_date: Mapped[date] = mapped_column(Date, index=True)
    end_date: Mapped[date] = mapped_column(Date, index=True)
    date_precision: Mapped[str] = mapped_column(String(16))
    extracted_category: Mapped[str] = mapped_column(String(64))
    target_audience: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    extractor_model: Mapped[str] = mapped_column(String(64))

    document: Mapped[RawDocument] = relationship(back_populates="events")
    canonical_type: Mapped[CanonicalEventType | None] = relationship()

    __table_args__ = (
        UniqueConstraint(
            "document_id", "raw_title", "start_date", "end_date", name="uq_doc_event"
        ),
    )