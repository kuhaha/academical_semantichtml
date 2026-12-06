from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CALENDAR_",  # 例: CALENDAR_EXTRACT_MODEL="openai:gpt-4o"
        extra="ignore",
    )

    # ディレクトリ・DBパス設定
    base_dir: Path = Field(default_factory=lambda: Path.cwd())
    data_dir: Path = Field(default=Path("data"))
    db_filename: str = Field(default="academic_calendars.db")

    # LLM・埋め込みモデル設定（抽出用と名寄せ用でモデルを分けられるように分離）
    extract_model: str = Field(
        default="openai:gpt-4o",
        description="学年暦の構造化抽出・VLM画像認識に使うモデル",
    )
    normalize_model: str = Field(
        default="openai:gpt-4o-mini",
        description="表記ゆれクラスタリング・名寄せに使うモデル",
    )
    layouthtml_model: str = Field(
        default="openai:gpt-4o",
        description="学年暦のレイアウト解析・HTML構造化に使うモデル",        
    )
    embedding_model: str = Field(
        default="openai:text-embedding-3-small",
        description="類似表現バッチ分割用の埋め込みモデル",
    )

    # バッチ実行・抽出パラメータ
    max_concurrency: int = Field(default=5, ge=1, le=20)
    pdf_render_dpi: int = Field(default=200, ge=100, le=300)
    pdf_max_pages: int = Field(default=12, ge=1, le=50)
    clustering_batch_size: int = Field(default=20, ge=5, le=80)
    min_universities_for_new_type: int = Field(
        default=2,
        ge=1,
        description="新規標準行事マスタへ自動昇格させる最小出現大学数",
    )

    @computed_field
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @computed_field
    @property
    def staging_dir(self) -> Path:
        return self.data_dir / "staging"

    @computed_field
    @property
    def db_dir(self) -> Path:
        return self.data_dir / "db"

    @computed_field
    @property
    def seeds_dir(self) -> Path:
        return self.data_dir / "seeds"

    @computed_field
    @property
    def db_url(self) -> str:
        db_path = (self.db_dir / self.db_filename).resolve()
        return f"sqlite:///{db_path.as_posix()}"

    def ensure_directories(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.seeds_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings