from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf as fitz
from bs4 import BeautifulSoup, Comment, Tag
from pydantic_ai import Agent, BinaryContent

# from academical_pipeline.config import Settings

SourceType = Literal["html_semantic", "pdf_html_hybrid", "pdf_vlm_html", "html_staged"]


@dataclass(slots=True)
class PreprocessedDocument:
    source_type: SourceType
    content_hash: str
    extracted_html: str | None
    prompt_parts: list[str | BinaryContent]


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------
# 1. HTML サニタイズ（セマンティックタグと結合属性のみ保持）
# ---------------------------------------------------------
_ALLOWED_TAGS = {
    "section", "article", "h1", "h2", "h3", "h4", "p", "br",
    "ul", "ol", "li", "dl", "dt", "dd",
    "table", "caption", "thead", "tbody", "tfoot", "tr", "th", "td",
}
_ALLOWED_ATTRS = {"rowspan", "colspan", "scope", "data-audience"}


def _decode_html_bytes(raw_bytes: bytes) -> str:
    soup_probe = BeautifulSoup(raw_bytes, "html.parser")
    encoding = soup_probe.original_encoding or "utf-8"
    return raw_bytes.decode(encoding, errors="replace")


def sanitize_to_semantic_html(raw_html: str) -> str:
    """装飾属性やスクリプトを除去し、表構造（rowspan/colspan）と意味タグのみ残す"""
    soup = BeautifulSoup(raw_html, "html.parser")

    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "iframe", "img", "svg"]):
        tag.decompose()

    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    main_node = (
        soup.find("main")
        or soup.find(id=re.compile(r"(main|content)", re.I))
        or soup.body
        or soup
    )

    for tag in list(main_node.find_all(True)):
        if not isinstance(tag, Tag):
            continue
        if tag.name not in _ALLOWED_TAGS:
            # div / span / font / a などは中身を残してタグだけ剥がす
            tag.unwrap()
            continue

        # 許可された属性（rowspan, colspan, scope, data-audience）以外を削除
        clean_attrs = {
            k: v for k, v in tag.attrs.items() if k in _ALLOWED_ATTRS and v not in ("", "1")
        }
        tag.attrs = clean_attrs

    cleaned = main_node.decode_contents() if isinstance(main_node, Tag) else str(main_node)
    # 連続空白・空行を圧縮
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n+", "\n", cleaned).strip()
    return cleaned


def strip_html_for_llm(staged_full_html: str) -> str:
    """レビュー用シングルファイルHTMLから、<head>/<style>を除いた軽量HTMLだけを抽出する"""
    soup = BeautifulSoup(staged_full_html, "html.parser")
    body = soup.body or soup
    return sanitize_to_semantic_html(str(body))


# ---------------------------------------------------------
# 2. PDF レイアウト複雑度判定 & VLM セマンティックHTML変換
# ---------------------------------------------------------
_DEPT_KEYWORDS = re.compile(r"(学部|大学院|研究科|短期大学|短大|専攻科|別科)")
_WEEKDAY_ROW_PATTERN = re.compile(
    r"(日\s*月\s*火\s*水\s*木\s*金\s*土|月\s*火\s*水\s*木\s*金\s*土\s*日|Sun\s*Mon\s*Tue)",
    re.I,
)
_STANDALONE_DAY_NUM = re.compile(r"^(?:[1-9]|[12][0-9]|3[01])$")


def is_complex_layout_page(page: fitz.Page) -> bool:
    """カレンダー格子・複数部署の横並び表・スキャンページかを判定する"""
    text = page.get_text("text").strip()
    if len(text) < 80:
        return True

    blocks = page.get_text("blocks")
    day_number_blocks = sum(1 for b in blocks if _STANDALONE_DAY_NUM.match(b[4].strip()))
    has_weekday = bool(_WEEKDAY_ROW_PATTERN.search(text))

    if has_weekday and day_number_blocks >= 12:
        return True

    if len(set(_DEPT_KEYWORDS.findall(text))) >= 2:
        return True

    if len(page.get_drawings()) > 120:
        return True

    return False


layout_html_agent = Agent(
    "openai:gpt-4o",
    output_type=str,
    defer_model_check=True,
    system_prompt=(
        "あなたは日本の大学学年暦のレイアウト解析・HTML構造化の専門家です。\n"
        "入力された学年暦ページ画像を読み取り、最小限のセマンティックHTMLフラグメントへ変換してください。\n\n"
        "【厳守ルール】\n"
        "1. <html>, <head>, <body>, <style>, class属性, style属性は一切出力しないこと。\n"
        "2. 学部・大学院・短期大学など部署が分かれている場合は、<section data-audience=\"学部\"> のように"
        "data-audience属性付き<section>で囲み、直下に <h2>対象部署: 学部</h2> を置くこと（全学共通は data-audience=\"全学共通\"）。\n"
        "3. 表は <table>, <thead>, <tbody>, <tr>, <th>, <td> のみを使い、縦結合・横結合が必要な箇所は"
        "正確に rowspan / colspan 属性を付与すること。\n"
        "4. 月間カレンダーと行事一覧表が併用されている場合は、重複行事を統合した上で、"
        "カレンダー欄にのみ記載された『祝日授業日』『補講日』『休講日』等も漏れなく表に含めること。\n"
        "5. マークダウンのコードフェンス（```html）は付けず、HTMLタグのみを直接出力すること。"
    ),
)


def _extract_simple_pdf_page_to_html(page: fitz.Page) -> str:
    """単純なテキスト表ページを PyMuPDF で HTML テーブル化する"""
    tables = page.find_tables()
    if tables and tables.tables:
        html_parts: list[str] = []
        for tbl in tables.tables:
            rows = tbl.extract()
            if not rows:
                continue
            lines = ["<table>", "  <tbody>"]
            for r_idx, row in enumerate(rows):
                tag = "th" if r_idx == 0 else "td"
                cells = "".join(
                    f"<{tag}>{html.escape((cell or '').strip()).replace(chr(10), '<br>')}</{tag}>"
                    for cell in row
                )
                lines.append(f"    <tr>{cells}</tr>")
            lines.extend(["  </tbody>", "</table>"])
            html_parts.append("\n".join(lines))
        return "\n".join(html_parts)

    # 表が検出されないテキストページは段落化
    paragraphs = [
        f"<p>{html.escape(line.strip())}</p>"
        for line in page.get_text("text").splitlines()
        if line.strip()
    ]
    return "\n".join(paragraphs)


# ---------------------------------------------------------
# 3. 統合変換エントリポイント（HTML / PDF -> セマンティックHTML）
# ---------------------------------------------------------
async def convert_file_to_semantic_html(
    file_path: Path,
    university_name: str,
    academic_year: int,
    force_vlm: bool = False,
    dpi: int = 200,
    max_pages: int = 12,
) -> tuple[SourceType, str, str]:
    """
    HTMLまたはPDFをセマンティックHTMLボディへ変換する。
    戻り値: (source_type, raw_content_hash, semantic_html_body)
    """
    raw_bytes = file_path.read_bytes()
    content_hash = compute_sha256(raw_bytes)
    suffix = file_path.suffix.lower()

    # HTML ソース
    if suffix in {".html", ".htm"} or b"<html" in raw_bytes[:1024].lower():
        decoded = _decode_html_bytes(raw_bytes)
        semantic_body = sanitize_to_semantic_html(decoded)
        return "html_semantic", content_hash, semantic_body

    # PDF ソース（ページ単位ハイブリッド）
    if suffix == ".pdf" or raw_bytes.startswith(b"%PDF"):
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        try:
            sections: list[str] = []
            used_vlm = False

            for idx in range(min(len(doc), max_pages)):
                page = doc[idx]
                if force_vlm or is_complex_layout_page(page):
                    used_vlm = True
                    pix = page.get_pixmap(dpi=dpi, alpha=False)
                    img = BinaryContent(data=pix.tobytes("png"), media_type="image/png")
                    prompt = (
                        f"大学名: {university_name} / 対象年度: {academic_year}年度（{idx + 1}ページ目）\n"
                        "このページの学年暦をルールに従ってセマンティックHTMLへ変換してください。"
                    )
                    res = await layout_html_agent.run([prompt, img])
                    raw_out = re.sub(r"^```html\s*|\s*```$", "", res.output.strip())
                    cleaned_page_html = sanitize_to_semantic_html(raw_out)
                    sections.append(
                        f"<!-- Page {idx + 1}: VLM Semantic HTML -->\n{cleaned_page_html}"
                    )
                else:
                    simple_html = _extract_simple_pdf_page_to_html(page)
                    sections.append(
                        f"<!-- Page {idx + 1}: Rule-based Table HTML -->\n{simple_html}"
                    )

            source_type: SourceType = "pdf_vlm_html" if used_vlm else "pdf_html_hybrid"
            return source_type, content_hash, "\n\n<hr>\n\n".join(sections)
        finally:
            doc.close()

    raise ValueError(f"未対応のファイル形式です: {file_path}")