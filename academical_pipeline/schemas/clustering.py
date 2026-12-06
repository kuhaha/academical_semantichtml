from __future__ import annotations

import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator


class UnmappedTermInput(BaseModel):
    term_id: int
    normalized_raw_title: str
    start_month: int
    sample_notes: list[str] = Field(default_factory=list)
    university_count: int


class ProposedCanonicalType(BaseModel):
    code: str = Field(
        description="UPPER_SNAKE_CASEの識別子（例: QUARTER_1_START, MAKEUP_CLASS_DAY）"
    )
    standard_name: str = Field(description="標準行事名（例: 第1クォーター授業開始, 補講日）")
    major_category: Literal[
        "学期・授業", "試験・成績", "履修・手続き", "休業・祝日", "式典・行事", "入試・その他"
    ]

    @field_validator("code")
    @classmethod
    def validate_code_format(cls, v: str) -> str:
        if not re.match(r"^[A-Z0-9_]+$", v):
            raise ValueError("code は大文字英数字とアンダースコアのみ使用してください。")
        return v


class TermMappingDecision(BaseModel):
    term_id: int
    action: Literal["map_existing", "create_new"]
    existing_code: str | None = Field(
        default=None, description="action='map_existing' の場合、既存マスタの code"
    )
    new_type: ProposedCanonicalType | None = Field(
        default=None, description="action='create_new' の場合、新規提案する標準行事定義"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(description="開始月と表現から判断した簡潔な根拠")


class BatchClusteringResult(BaseModel):
    decisions: list[TermMappingDecision]