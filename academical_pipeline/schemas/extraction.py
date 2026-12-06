from __future__ import annotations

from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class ExtractedEvent(BaseModel):
    raw_title: str = Field(description="学年暦に記載された行事名の原文")
    raw_date_text: str = Field(
        description="日付・期間に関する記載の原文（例: 4月8日(水)〜7月28日(火)）"
    )
    start_date: date = Field(description="開始日（単日行事の場合は開催日）")
    end_date: date = Field(description="終了日（単日行事の場合はstart_dateと同じ日付）")
    date_precision: Literal["exact", "month_only", "tentative"] = Field(
        default="exact", description="日付の確定度（月のみ記載・予定表記の区別）"
    )
    event_category: str = Field(
        description="標準カテゴリ候補（授業開始, 授業終了, 試験期間, 休業期間, 入学・卒業式, 履修登録, 祝日授業日, その他）"
    )
    target_audience: str | None = Field(
        default=None, description="学部・研究科・学年などの対象限定があれば記載（全学共通ならNone）"
    )
    notes: str | None = Field(
        default=None, description="振替曜日（例: 月曜授業日）や補足条件"
    )

    @model_validator(mode="after")
    def validate_date_order(self) -> ExtractedEvent:
        if self.end_date < self.start_date:
            raise ValueError(
                f"end_date ({self.end_date}) は start_date ({self.start_date}) 以降である必要があります。"
            )
        return self


class AcademicCalendarExtraction(BaseModel):
    academic_year: int = Field(description="西暦の年度（例: 2026）")
    events: list[ExtractedEvent]