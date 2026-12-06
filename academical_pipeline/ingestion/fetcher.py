from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

from academical_pipeline.ingestion.preprocessor import compute_sha256
from academical_pipeline.pipelines.extract_runner import CalendarTask

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FetchTarget:
    """収集対象となる大学学年暦のURL定義"""
    university_code: str
    university_name: str
    academic_year: int
    url: str
    filename_stem: str = "calendar"  # 複数ファイルがある場合は "calendar_spring" 等を指定


@dataclass(slots=True)
class FetchSummary:
    total: int = 0
    downloaded: int = 0
    failed: int = 0
    tasks: list[CalendarTask] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)


class CalendarFetcher:
    """
    大学サイトから学年暦（HTML / PDF）を非同期でダウンロードし、
    data/raw/{university_code}/{academic_year}/ 配下へ保存するダウンローダ。
    """

    def __init__(
        self,
        raw_dir: Path,
        max_concurrency: int = 5,
        per_domain_interval: float = 1.5,
        timeout_seconds: float = 30.0,
        user_agent: str = "AcademicCalendarResearchBot/0.1 (+https://example.ac.jp)",
    ) -> None:
        self.raw_dir = raw_dir
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.per_domain_interval = per_domain_interval
        self.timeout = httpx.Timeout(timeout_seconds)
        self.headers = {
            "User-Agent": user_agent,
            "Accept": "application/pdf,text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ja,en;q=0.8",
        }
        self._domain_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._domain_last_access: dict[str, float] = {}

    async def fetch_all(self, targets: list[FetchTarget]) -> FetchSummary:
        summary = FetchSummary(total=len(targets))
        async with httpx.AsyncClient(
            headers=self.headers,
            timeout=self.timeout,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        ) as client:
            await asyncio.gather(
                *(self._fetch_single(client, target, summary) for target in targets)
            )
        return summary

    async def _throttle_domain(self, url: str) -> None:
        """同一大学のサーバに連続負荷をかけないようドメイン単位で間隔を空ける"""
        domain = urlparse(url).netloc.lower()
        async with self._domain_locks[domain]:
            now = time.monotonic()
            last = self._domain_last_access.get(domain, 0.0)
            wait_sec = self.per_domain_interval - (now - last)
            if wait_sec > 0:
                await asyncio.sleep(wait_sec)
            self._domain_last_access[domain] = time.monotonic()

    @staticmethod
    def _detect_extension(url: str, content_type: str, raw_bytes: bytes) -> str:
        """Content-Type・マジックバイト・URL拡張子から保存拡張子を決定"""
        ct = content_type.lower()
        if "application/pdf" in ct or raw_bytes.startswith(b"%PDF"):
            return ".pdf"
        if "text/html" in ct or "application/xhtml" in ct:
            return ".html"

        path_suffix = Path(urlparse(url).path).suffix.lower()
        if path_suffix in {".pdf", ".html", ".htm"}:
            return ".html" if path_suffix == ".htm" else path_suffix

        if b"<html" in raw_bytes[:1024].lower() or b"<!doctype html" in raw_bytes[:1024].lower():
            return ".html"

        raise ValueError(f"未対応のコンテンツ形式です (Content-Type: {content_type})")

    async def _fetch_single(
        self,
        client: httpx.AsyncClient,
        target: FetchTarget,
        summary: FetchSummary,
    ) -> None:
        label = f"{target.university_code}({target.academic_year})"
        try:
            async with self.semaphore:
                await self._throttle_domain(target.url)
                logger.info("[FETCH] ダウンロード開始: %s -> %s", label, target.url)
                response = await client.get(target.url)
                response.raise_for_status()

            raw_bytes = response.content
            if not raw_bytes:
                raise ValueError("レスポンスボディが空です。")

            content_type = response.headers.get("content-type", "")
            ext = self._detect_extension(str(response.url), content_type, raw_bytes)

            # data/raw/{university_code}/{academic_year}/{filename_stem}.{ext}
            target_dir = self.raw_dir / target.university_code / str(target.academic_year)
            target_dir.mkdir(parents=True, exist_ok=True)
            save_path = target_dir / f"{target.filename_stem}{ext}"

            # 既存ファイルと内容が完全一致する場合は不要なディスク書き込みを回避
            new_hash = compute_sha256(raw_bytes)
            if save_path.exists() and compute_sha256(save_path.read_bytes()) == new_hash:
                logger.info("[FETCH-SAME] 既存ファイルと内容一致: %s", save_path)
            else:
                await asyncio.to_thread(save_path.write_bytes, raw_bytes)
                logger.info("[FETCH-SAVED] 保存完了 (%d bytes): %s", len(raw_bytes), save_path)

            summary.downloaded += 1
            summary.tasks.append(
                CalendarTask(
                    university_code=target.university_code,
                    university_name=target.university_name,
                    academic_year=target.academic_year,
                    source_url=str(response.url),
                    local_file_path=save_path,
                )
            )

        except Exception as exc:
            logger.error("[FETCH-ERROR] %s (%s): %s", label, target.url, exc)
            summary.failed += 1
            summary.errors.append((label, str(exc)))