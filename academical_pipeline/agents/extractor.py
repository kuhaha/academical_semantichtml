from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pydantic_ai import Agent, ModelRetry, RunContext

from academical_pipeline.schemas.extraction import AcademicCalendarExtraction


@dataclass
class ExtractionDeps:
    university_name: str
    academic_year: int


calendar_agent = Agent(
    "openai:gpt-4o",
    deps_type=ExtractionDeps,
    output_type=AcademicCalendarExtraction,
    retries=2,
    system_prompt=(
        "あなたは日本の大学の学年暦データ抽出の専門家です。"
        "与えられたテキスト・表・またはカレンダー画像から、すべての年間行事を漏れなく抽出してください。"
        "日本の大学年度は4月1日に始まり翌年3月31日に終わります。"
        "1月〜3月の行事は、対象年度の翌年（academic_year + 1）の日付として解決してください。"
        "1つの行に複数の日程が並記されている場合は、日程ごとにレコードを分割してください。"
        "入力がHTMLの場合、<section data-audience=...>の値を各イベントの target_audience に反映"
        "し、table の rowspan / colspan による日付や部署の共有関係を正確に展開して抽出してください。"
    ),
)


@calendar_agent.output_validator
def validate_academic_year_bounds(
    ctx: RunContext[ExtractionDeps], result: AcademicCalendarExtraction
) -> AcademicCalendarExtraction:
    fy_start = date(ctx.deps.academic_year, 4, 1)
    fy_end = date(ctx.deps.academic_year + 1, 3, 31)
    for ev in result.events:
        if not (fy_start <= ev.start_date <= fy_end):
            raise ModelRetry(
                f"行事「{ev.raw_title}」の日付 {ev.start_date} が {ctx.deps.academic_year}年度"
                f"（{fy_start}〜{fy_end}）の範囲外です。1〜3月の年表記を見直してください。"
            )
    return result