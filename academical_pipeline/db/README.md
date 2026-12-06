```sql
-- 1. 取得原本ドキュメント管理テーブル
CREATE TABLE raw_documents (
    id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    university_code VARCHAR(32) NOT NULL,
    academic_year INTEGER NOT NULL,
    source_url TEXT NOT NULL,
    source_type VARCHAR(16) NOT NULL,       -- 'html' | 'pdf_text' | 'pdf_image'
    content_hash VARCHAR(64) NOT NULL UNIQUE,
    local_file_path TEXT NOT NULL,
    extracted_markdown TEXT,                -- 画像型PDFの場合は NULL
    fetched_at DATETIME NOT NULL
);
CREATE INDEX ix_raw_documents_university_code ON raw_documents (university_code);
CREATE INDEX ix_raw_documents_academic_year ON raw_documents (academic_year);


-- 2. 標準行事マスタテーブル
CREATE TABLE canonical_event_types (
    id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    code VARCHAR(64) NOT NULL UNIQUE,       -- 例: 'SPRING_SEMESTER_START'
    standard_name VARCHAR(128) NOT NULL,    -- 例: '前期（春学期）授業開始'
    major_category VARCHAR(64) NOT NULL     -- 例: '学期・授業', '試験・成績' 等
);


-- 3. 表記ゆれ名寄せ辞書テーブル（ボトムアップ学習用）
CREATE TABLE event_title_mappings (
    id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    normalized_raw_title TEXT NOT NULL,     -- NFKC正規化・空白統一済みの行事名
    start_month INTEGER NOT NULL,           -- 1〜12（春期・秋期の識別用）
    canonical_type_id INTEGER NOT NULL REFERENCES canonical_event_types (id),
    confidence FLOAT NOT NULL,              -- LLMの分類確信度 (0.0〜1.0)
    reasoning TEXT,                         -- 分類・新規作成の根拠
    is_human_verified BOOLEAN NOT NULL DEFAULT 0,
    updated_at DATETIME NOT NULL,
    CONSTRAINT uq_title_month_mapping UNIQUE (normalized_raw_title, start_month)
);
CREATE INDEX ix_event_title_mappings_normalized_raw_title ON event_title_mappings (normalized_raw_title);
CREATE INDEX ix_event_title_mappings_start_month ON event_title_mappings (start_month);
CREATE INDEX ix_event_title_mappings_canonical_type_id ON event_title_mappings (canonical_type_id);


-- 4. 抽出年間行事テーブル（メインデータ）
CREATE TABLE academic_events (
    id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES raw_documents (id) ON DELETE CASCADE,
    canonical_type_id INTEGER REFERENCES canonical_event_types (id), -- 未分類時は NULL
    raw_title TEXT NOT NULL,                -- 学年暦に記載された原文タイトル
    raw_date_text TEXT NOT NULL,            -- 日付記載の原文
    start_date DATE NOT NULL,               -- YYYY-MM-DD
    end_date DATE NOT NULL,                 -- YYYY-MM-DD（単日行事は start_date と同値）
    date_precision VARCHAR(16) NOT NULL,    -- 'exact' | 'month_only' | 'tentative'
    extracted_category VARCHAR(64) NOT NULL,-- 抽出時の暫定カテゴリ
    target_audience TEXT,                   -- 学部・学年限定など（全学共通は NULL）
    notes TEXT,                             -- 曜日振替や補足条件
    extractor_model VARCHAR(64) NOT NULL,   -- 抽出に使用したLLMモデル名
    CONSTRAINT uq_doc_event UNIQUE (document_id, raw_title, start_date, end_date)
);
CREATE INDEX ix_academic_events_document_id ON academic_events (document_id);
CREATE INDEX ix_academic_events_canonical_type_id ON academic_events (canonical_type_id);
CREATE INDEX ix_academic_events_start_date ON academic_events (start_date);
CREATE INDEX ix_academic_events_end_date ON academic_events (end_date);
```