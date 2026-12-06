from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf as fitz
import pymupdf4llm
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from pydantic_ai import BinaryContent

SourceType = Literal["html", "pdf_text", "pdf_image"]


@dataclass(slots=True)
class PreprocessedDocument:
    source_type: SourceType
    content_hash: str
    extracted_markdown: str | None
    prompt_parts: list[str | BinaryContent]


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode_html_bytes(raw_bytes: bytes) -> str:
    soup_probe = BeautifulSoup(raw_bytes, "html.parser")
    encoding = soup_probe.original_encoding or "utf-8"
    return raw_bytes.decode(encoding, errors="replace")


def preprocess_html(
    raw_bytes: bytes, university_name: str, academic_year: int
) -> PreprocessedDocument:
    html_text = _decode_html_bytes(raw_bytes)
    soup = BeautifulSoup(html_text, "html.parser")

    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
        tag.decompose()

    main_node = (
        soup.find("main")
        or soup.find(id=re.compile(r"(main|content)", re.I))
        or soup.body
        or soup
    )

    markdown_text = md(str(main_node), heading_style="ATX", strip=["a", "img"])
    markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text).strip()

    header = (
        f"大学名: {university_name} / 対象年度: {academic_year}年度\n"
        "形式: HTML変換Markdown\n\n"
    )
    return PreprocessedDocument(
        source_type="html",
        content_hash=compute_sha256(raw_bytes),
        extracted_markdown=markdown_text,
        prompt_parts=[header + markdown_text],
    )


_WEEKDAY_ROW_PATTERN = re.compile(
    r"(日\s*月\s*火\s*水\s*木\s*金\s*土|月\s*火\s*水\s*木\s*金\s*土\s*日|Sun\s*Mon\s*Tue)",
    re.I,
)
_STANDALONE_DAY_NUM = re.compile(r"^(?:[1-9]|[12][0-9]|3[01])$")


def _is_calendar_grid_or_scanned(doc: fitz.Document) -> bool:
    total_chars = 0
    calendar_like_pages = 0

    for page in doc:
        text = page.get_text("text")
        stripped = text.strip()
        total_chars += len(stripped)

        blocks = page.get_text("blocks")
        day_number_blocks = sum(
            1 for b in blocks if _STANDALONE_DAY_NUM.match(b[4].strip())
        )
        has_weekday_header = bool(_WEEKDAY_ROW_PATTERN.search(stripped))

        if has_weekday_header and day_number_blocks >= 15:
            calendar_like_pages += 1

    avg_chars_per_page = total_chars / max(len(doc), 1)
    if avg_chars_per_page < 80:
        return True

    return calendar_like_pages > 0


def _render_pdf_pages_to_png(
    doc: fitz.Document, dpi: int = 200, max_pages: int = 12
) -> list[BinaryContent]:
    images: list[BinaryContent] = []
    for page_idx in range(min(len(doc), max_pages)):
        page = doc[page_idx]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        images.append(BinaryContent(data=pix.tobytes("png"), media_type="image/png"))
    return images


def preprocess_pdf(
    raw_bytes: bytes,
    university_name: str,
    academic_year: int,
    dpi: int = 200,
    max_pages: int = 12,
) -> PreprocessedDocument:
    content_hash = compute_sha256(raw_bytes)
    doc = fitz.open(stream=raw_bytes, filetype="pdf")

    try:
        if _is_calendar_grid_or_scanned(doc):
            images = _render_pdf_pages_to_png(doc, dpi=dpi, max_pages=max_pages)
            instruction = (
                f"大学名: {university_name} / 対象年度: {academic_year}年度\n"
                "以下の画像は大学の学年暦PDF（カレンダー形式またはスキャン文書）です。"
                "月・曜日・マス目の位置関係と色分け・凡例を正確に読み取り、すべての年間行事を抽出してください。"
            )
            return PreprocessedDocument(
                source_type="pdf_image",
                content_hash=content_hash,
                extracted_markdown=None,
                prompt_parts=[instruction, *images],
            )

        markdown_text = pymupdf4llm.to_markdown(doc)
        markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text).strip()

        header = (
            f"大学名: {university_name} / 対象年度: {academic_year}年度\n"
            "形式: PDF抽出Markdown\n\n"
        )
        return PreprocessedDocument(
            source_type="pdf_text",
            content_hash=content_hash,
            extracted_markdown=markdown_text,
            prompt_parts=[header + markdown_text],
        )
    finally:
        doc.close()


def preprocess_calendar_file(
    file_path: Path,
    university_name: str,
    academic_year: int,
    dpi: int = 200,
    max_pages: int = 12,
) -> PreprocessedDocument:
    raw_bytes = file_path.read_bytes()
    suffix = file_path.suffix.lower()

    if suffix == ".pdf" or raw_bytes.startswith(b"%PDF"):
        return preprocess_pdf(raw_bytes, university_name, academic_year, dpi=dpi, max_pages=max_pages)
    if suffix in {".html", ".htm"} or b"<html" in raw_bytes[:1024].lower():
        return preprocess_html(raw_bytes, university_name, academic_year)

    raise ValueError(f"未対応のファイル形式です: {file_path}")