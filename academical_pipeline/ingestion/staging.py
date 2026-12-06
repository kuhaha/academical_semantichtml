from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup

from academical_pipeline.ingestion.preprocessor import (
    PreprocessedDocument,
    compute_sha256,
    convert_file_to_semantic_html,
    strip_html_for_llm,
)


@dataclass(slots=True)
class StagedHtmlDocument:
    path: Path
    meta: dict[str, str]
    full_html: str

    @property
    def is_reviewed(self) -> bool:
        return self.meta.get("review-status", "").lower() == "reviewed"


_SINGLE_FILE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="university-code" content="{university_code}">
  <meta name="university-name" content="{university_name}">
  <meta name="academic-year" content="{academic_year}">
  <meta name="source-url" content="{source_url}">
  <meta name="source-type" content="{source_type}">
  <meta name="raw-hash" content="{raw_hash}">
  <meta name="review-status" content="draft">
  <title>{university_name} {academic_year}年度 学年暦（レビュー用）</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; line-height: 1.5; margin: 24px; color: #1a202c; }}
    .meta-banner {{ background: #edf2f7; border-left: 4px solid #3182ce; padding: 10px 16px; margin-bottom: 24px; font-size: 0.9rem; }}
    section[data-audience] {{ border: 1px solid #cbd5e0; border-radius: 6px; padding: 16px; margin-bottom: 28px; position: relative; }}
    section[data-audience]::before {{ content: "対象部署: " attr(data-audience); display: inline-block; background: #2b6cb0; color: #fff; font-size: 0.8rem; font-weight: bold; padding: 2px 10px; border-radius: 4px; margin-bottom: 8px; }}
    h2 {{ margin-top: 4px; font-size: 1.15rem; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0 20px; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #a0aec0; padding: 6px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f7fafc; font-weight: 600; }}
    tr:nth-child(even) td {{ background: #fafafa; }}
    hr {{ border: none; border-top: 2px dashed #cbd5e0; margin: 28px 0; }}
  </style>
</head>
<body>
  <div class="meta-banner">
    <strong>{university_name}</strong>（{academic_year}年度） / 変換方式: <code>{source_type}</code> /
    レビュー完了時は <code>&lt;meta name="review-status" content="reviewed"&gt;</code> に変更してください。
  </div>
{body_html}
</body>
</html>
"""


async def write_staging_html(
    raw_file_path: Path,
    staging_dir: Path,
    university_code: str,
    university_name: str,
    academic_year: int,
    source_url: str,
    overwrite: bool = False,
    force_vlm: bool = False,
    dpi: int = 200,
    max_pages: int = 12,
) -> Path:
    """原本HTML/PDFをセマンティックHTMLへ変換し、data/staging/{univ}/{year}/{stem}.html に保存"""
    out_dir = staging_dir / university_code / str(academic_year)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"{raw_file_path.stem}.html"

    # 人間レビュー済みファイルの誤上書きを防止
    if html_path.exists() and not overwrite:
        existing = read_staging_html(html_path)
        if existing.is_reviewed:
            return html_path

    source_type, raw_hash, semantic_body = await convert_file_to_semantic_html(
        file_path=raw_file_path,
        university_name=university_name,
        academic_year=academic_year,
        force_vlm=force_vlm,
        dpi=dpi,
        max_pages=max_pages,
    )

    rendered = _SINGLE_FILE_HTML_TEMPLATE.format(
        university_code=html.escape(university_code),
        university_name=html.escape(university_name),
        academic_year=academic_year,
        source_url=html.escape(source_url),
        source_type=source_type,
        raw_hash=raw_hash,
        body_html=semantic_body,
    )
    html_path.write_text(rendered, encoding="utf-8")
    return html_path


def read_staging_html(html_path: Path) -> StagedHtmlDocument:
    """staging のシングルファイルHTMLから <meta> 属性と全文を読み込む"""
    text = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(text, "html.parser")

    meta: dict[str, str] = {}
    for tag in soup.find_all("meta"):
        name = tag.get("name")
        content = tag.get("content")
        if isinstance(name, str) and isinstance(content, str):
            meta[name.strip()] = content.strip()

    return StagedHtmlDocument(path=html_path, meta=meta, full_html=text)


async def load_for_extraction(
    raw_file_path: Path,
    staging_html_path: Path | None,
    university_name: str,
    academic_year: int,
    require_reviewed: bool = False,
) -> PreprocessedDocument | None:
    """
    staging/*.html が存在する場合はそちらを優先して読み込み、
    <style> やバナーを除去した純粋なセマンティックHTMLを Pydantic AI へ渡す。
    """
    if staging_html_path and staging_html_path.exists():
        staged = read_staging_html(staging_html_path)
        if require_reviewed and not staged.is_reviewed:
            return None

        # レビュー用バナー div.meta-banner を除外して LLM 用の骨格 HTML を生成
        soup = BeautifulSoup(staged.full_html, "html.parser")
        for banner in soup.select(".meta-banner"):
            banner.decompose()
        llm_html = strip_html_for_llm(str(soup))

        header = (
            f"大学名: {university_name} / 対象年度: {academic_year}年度\n"
            "形式: レビュー済みセマンティックHTML（section[data-audience] および table の rowspan/colspan を解釈すること）\n\n"
        )
        return PreprocessedDocument(
            source_type="html_staged",
            content_hash=compute_sha256(staged.full_html.encode("utf-8")),
            extracted_html=llm_html,
            prompt_parts=[header + llm_html],
        )

    if require_reviewed:
        return None

    # staging 未生成時は原本から直接変換
    source_type, content_hash, semantic_body = await convert_file_to_semantic_html(
        file_path=raw_file_path,
        university_name=university_name,
        academic_year=academic_year,
    )
    header = f"大学名: {university_name} / 対象年度: {academic_year}年度\n形式: セマンティックHTML\n\n"
    return PreprocessedDocument(
        source_type=source_type,
        content_hash=content_hash,
        extracted_html=semantic_body,
        prompt_parts=[header + semantic_body],
    )