```shell
# install dependencies and `academical` cli
(.venv-academical) pip install -e ".[dev]" 

# SQLiteテーブルの初期化と初期マスタ投入
(.venv-academical) academical_cli init

# HTML/PDFから学年暦イベントを抽出してDB保存
(.venv-academical) academical_cli extact --manifest data/universities_2026.csv --year 2026 --concurrency 3

# 未分類イベントの表現正規化・マッピング実行
(.venv-academical) academical_cli academical_cli normalize --dry-run
(.venv-academical) academical_cli academical_cli normalize

# 1. 通常変換（複雑レイアウトページのみ自動VLM、単純表はルールベース変換）
(.venv-academical) academical_cli prepare --manifest data/universities_2026.csv --year 2026

# 2. レイアウト崩れが起きた特定大学だけ全ページ VLM 清書で再生成
(.venv-academical) academical_cli prepare --manifest data/universities_2026.csv --univ example-u --use-vlm --overwrite

# 3. ブラウザで data/staging/ を確認・修正し review-status="reviewed" にした後、レビュー済みのみ抽出
(.venv-academical) academical_cli extract --manifest data/universities_2026.csv --year 2026 --reviewed-only

# 4. レビュー進捗とDB正規化率を確認
(.venv-academical) academical_cli status
```

```shell
academical2026/
├── pyproject.toml               # 依存関係（pydantic-ai, sqlalchemy, pymupdf4llm 等）と設定
├── .env.example                 # OPENAI_API_KEY / GEMINI_API_KEY / DB_URL 等の環境変数テンプレート
├── data/                        # 実行時データ（Git管理外、.gitkeep のみ配置）
│   ├── raw/                     # 取得した原本ファイル（{university_code}/{year}/calendar.pdf 等）
│   ├── db/                      # SQLite データベース本体（academic_calendars.db, -wal, -shm）
│   └── seeds/                   # 初期マスタデータ
│       └── canonical_types.json # 最低限の標準行事マスタ初期値（授業開始・試験期間など）
├── academical_pipeline/
│   ├── __init__.py
│   ├── config.py                # pydantic-settings によるパス・モデル名・並列数の集中管理
│   ├── cli.py                   # 抽出・名寄せ・統計確認を実行するCLIエントリポイント
│   ├── db/                      # 【永続化層】SQLAlchemy モデルと SQLite 操作
│   │    ├── __init__.py
│   │    ├── engine.py           # WALモード・busy_timeout・外部キー有効化と Session 生成
│   │    ├── models.py           # RawDocument, AcademicEvent, CanonicalEventType, EventTitleMapping
│   │    └── repository.py       # 冪等な Upsert 処理・未分類イベント集計クエリ
│   ├── schemas/                 # 【スキーマ層】LLM構造化出力・バリデーション用 Pydantic モデル
│   │    ├── __init__.py
│   │    ├── extraction.py       # ExtractedEvent, AcademicCalendarExtraction（日付順序検証含む）
│   │    └── clustering.py       # UnmappedTermInput, BatchClusteringResult, ProposedCanonicalType
│   ├── ingestion/               # 【取得・前処理層】フォーマット吸収と入力正規化
│   │    ├── __init__.py
│   │    ├── fetcher.py          # Webページ/PDFのダウンロードとSHA-256ハッシュ算出
│   │    └── preprocessor.py     # HTML/テキストPDF/カレンダー画像PDFの自動判別と変換
│   ├── agents/                  # 【AI推論層】Pydantic AI エージェントと出力バリデータ
│   │    ├── __init__.py
│   │    ├── extractor.py        # 学年暦抽出エージェント（年度範囲外 ModelRetry 検証）
│   │    └── normalizer.py       # 表記ゆれ名寄せエージェント＆埋め込みバッチ分割ロジック
│   └── pipelines/               # 【オーケストレーション層】非同期バッチ制御
│        ├── __init__.py
│        ├── extract_runner.py   # Semaphore並列抽出＋DB排他Upsertランナー
│        └── normalize_runner.py # 未分類行事の抽出〜クラスタリング〜DB反映ランナー
└── tests/
    ├── fixtures/                # テスト用のサンプルHTML・表型PDF・カレンダー格子型PDF
    ├── test_preprocessor.py     # PDF種別判定（テキスト型 vs カレンダー画像型）の単体テスト
    ├── test_validators.py       # 1〜3月の年跨ぎ日付解決・Pydanticバリデータのテスト
    └── test_repository.py       # SQLite Upsert と重複排除のテスト

```