from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from academical_pipeline.ingestion.preprocessor import (
    PreprocessedDocument,
    compute_sha256,
    preprocess_calendar_file,
)


@dataclass(slots=True)
class StagedMarkdown:
    path: Path
    meta: dict[str, str]
    body: str

    @property
    def is_reviewed(self) -> bool:
        return self.meta.get("review_status", "").lower() == "reviewed"


def write_staging_markdown(
    raw_file_path: Path,
    staging_dir: Path,
    university_code: str,
    university_name: str,
    academic_year: int,
    source_url: str,
    overwrite: bool = False,
) -> Path:
    """原本を変換し、data/staging/{univ}/{year}/{stem}.md へ書き出す"""
    out_dir = staging_dir / university_code / str(academic_year)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{raw_file_path.stem}.md"

    # すでに人間がレビュー済みのファイルがある場合は上書きを防止
    if md_path.exists() and not overwrite:
        existing = read_staging_markdown(md_path)
        if existing.is_reviewed:
            return md_path

    prep = preprocess_calendar_file(raw_file_path, university_name, academic_year)

    # カレンダー画像型(pdf_image)でMarkdownが生成されない場合はプレースホルダを出力
    body = prep.extracted_markdown or (
        "<!-- TODO: カレンダー画像型PDFのため自動Markdown化をスキップしました。\n"
        "     手動で書き起こす場合はここにMarkdown表を記述し、review_status を reviewed に変更してください。\n"
        "     そのままの場合は extract 時に画像から直接抽出されます。 -->\n"
    )

    frontmatter = (
        "---\n"
        f"university_code: {university_code}\n"
        f"university_name: {university_name}\n"
        f"academic_year: {academic_year}\n"
        f"source_url: {source_url}\n"
        f"source_type: {prep.source_type}\n"
        f"raw_hash: {prep.content_hash}\n"
        "review_status: draft\n"
        "---\n\n"
    )
    md_path.write_text(frontmatter + body, encoding="utf-8")
    return md_path


def read_staging_markdown(md_path: Path) -> StagedMarkdown:
    """フロントマター付きMarkdownを読み込む"""
    text = md_path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = text

    if text.startswith("---\n"):
        parts = text.split("\n---\n", maxsplit=1)
        if len(parts) == 2:
            raw_meta, body = parts
            for line in raw_meta.splitlines()[1:]:
                if ":" in line:
                    k, v = line.split(":", maxsplit=1)
                    meta[k.strip()] = v.strip()

    return StagedMarkdown(path=md_path, meta=meta, body=body.strip())


def load_for_extraction(
    raw_file_path: Path,
    staging_md_path: Path | None,
    university_name: str,
    academic_year: int,
    require_reviewed: bool = False,
) -> PreprocessedDocument | None:
    """
    staging に有効な Markdown があればそちらを優先して読み込み、
    なければ原本（raw_file_path）から直接変換する。
    """
    if staging_md_path and staging_md_path.exists():
        staged = read_staging_markdown(staging_md_path)
        if require_reviewed and not staged.is_reviewed:
            return None  # 未レビューはスキップ

        # TODOコメントのみ（画像PDFの未編集プレースホルダ）でなければMarkdownを採用
        cleaned_body = "\n".join(
            line for line in staged.body.splitlines() if not line.strip().startswith("<!--")
        ).strip()
        if cleaned_body:
            md_bytes = staged.body.encode("utf-8")
            header = (
                f"大学名: {university_name} / 対象年度: {academic_year}年度\n"
                "形式: レビュー済みMarkdown\n\n"
            )
            return PreprocessedDocument(
                source_type="markdown_staged",  # Literal に追加
                content_hash=compute_sha256(md_bytes),
                extracted_markdown=staged.body,
                prompt_parts=[header + staged.body],
            )

    if require_reviewed:
        return None

    return preprocess_calendar_file(raw_file_path, university_name, academic_year)