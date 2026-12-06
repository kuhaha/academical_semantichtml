from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from pydantic_ai import Agent, ModelRetry, RunContext
from scipy.cluster.hierarchy import fcluster, linkage

from academical_pipeline.schemas.clustering import BatchClusteringResult, UnmappedTermInput


def normalize_title(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def build_embedding_prompt(title: str, start_month: int) -> str:
    season = "春期(4-8月)" if 4 <= start_month <= 8 else "秋期(9-3月)"
    return f"[{start_month}月・{season}] {title}"


def group_terms_by_embedding(
    terms: list[UnmappedTermInput], embeddings: np.ndarray, max_batch_size: int = 60
) -> list[list[UnmappedTermInput]]:
    if len(terms) <= max_batch_size:
        return [terms]

    Z = linkage(embeddings, method="ward")
    n_clusters = max(1, (len(terms) + max_batch_size - 1) // max_batch_size)
    labels = fcluster(Z, t=n_clusters, criterion="maxclust")

    batches: dict[int, list[UnmappedTermInput]] = {}
    for term, label in zip(terms, labels):
        batches.setdefault(int(label), []).append(term)
    return list(batches.values())


@dataclass
class ClusteringDeps:
    existing_types: dict[str, str]
    input_term_ids: set[int]


clustering_agent = Agent(
    "openai:gpt-4o-mini",
    deps_type=ClusteringDeps,
    output_type=BatchClusteringResult,
    retries=2,
    system_prompt=(
        "あなたは日本の大学学年暦のオントロジー構築・名寄せの専門家です。\n"
        "入力された未分類の行事名リスト（開催月・大学数付き）を分析し、既存の標準行事マスタへマッピングするか、"
        "既存マスタに適切な概念がない場合は新しい標準行事タイプ（new_type）を提案してください。\n\n"
        "【重要ルール】\n"
        "1. 開催月（start_month）を必ず考慮すること。4〜5月の「履修登録」と9〜10月の「履修登録」は別イベントとして扱う。\n"
        "2. 2学期制（前期/春学期）と4学期制（第1Q〜第4Q）は混同せず、クォーター制特有の表記は専用コードに分ける。\n"
        "3. 新規コード（create_new）を作る場合は、特定の1大学だけの固有名称ではなく、他大学にも横展開できる汎用的な標準名にすること。\n"
        "4. 入力されたすべての term_id に対して漏れなく1件ずつ判定を返すこと。"
    ),
)


@clustering_agent.output_validator
def validate_clustering_decisions(
    ctx: RunContext[ClusteringDeps], result: BatchClusteringResult
) -> BatchClusteringResult:
    returned_ids = {d.term_id for d in result.decisions}
    missing_ids = ctx.deps.input_term_ids - returned_ids
    if missing_ids:
        raise ModelRetry(f"未処理の term_id があります: {sorted(missing_ids)}")

    newly_created_codes = {
        d.new_type.code for d in result.decisions if d.action == "create_new" and d.new_type
    }
    valid_codes = set(ctx.deps.existing_types.keys()) | newly_created_codes

    for d in result.decisions:
        if d.action == "map_existing":
            if not d.existing_code or d.existing_code not in valid_codes:
                raise ModelRetry(
                    f"term_id={d.term_id} で存在しない existing_code '{d.existing_code}' が指定されました。"
                )
        elif d.action == "create_new" and not d.new_type:
            raise ModelRetry(
                f"term_id={d.term_id} で action='create_new' ですが new_type が空です。"
            )

    return result