from __future__ import annotations

import asyncio
import importlib.util
import math
import sys
import types
from typing import Iterable, Mapping, Sequence

# ragas 0.4.3（PyPI 最新版）在 ragas/llms/base.py 硬编码导入
# langchain_community.chat_models.vertexai / llms.VertexAI，
# 而 langchain-community 0.4+ 已移除 vertexai 模块（迁至 langchain-google-vertexai），
# 导致 import ragas 直接报 ModuleNotFoundError。本评测只用 ID 指标、不调用 LLM，
# ragas 引入这两个类仅为 isinstance 检查，注入占位类即可，无需安装 google 依赖。
from langchain_core.language_models import BaseLanguageModel

for _mod_name, _cls_name in [
    ("langchain_community.chat_models.vertexai", "ChatVertexAI"),
    ("langchain_community.llms.vertexai", "VertexAI"),
]:
    if importlib.util.find_spec(_mod_name) is None:
        _mod = types.ModuleType(_mod_name)
        setattr(_mod, _cls_name, type(_cls_name, (BaseLanguageModel,), {}))
        sys.modules[_mod_name] = _mod

try:
    # Public top-level import in Ragas 0.4.x documentation.
    from ragas import SingleTurnSample
except ImportError:
    # Compatibility fallback for versions exposing it from dataset_schema.
    from ragas.dataset_schema import SingleTurnSample

try:
    from ragas.metrics.collections import IDBasedContextPrecision, IDBasedContextRecall
except ImportError:
    # ragas 0.4.x 的 metrics.collections（v1 新布局）尚未导出 ID 指标，
    # 旧路径 ragas.metrics 可用但会发弃用告警，故直接从定义模块导入。
    from ragas.metrics._context_precision import IDBasedContextPrecision
    from ragas.metrics._context_recall import IDBasedContextRecall


def unique_in_order(items: Iterable[str]) -> list[str]:
    """Deduplicate IDs without changing their retrieval order."""
    return list(dict.fromkeys(str(item) for item in items))


def _as_optional_float(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


async def ragas_id_metrics(
    retrieved_ids: Sequence[str],
    reference_ids: Sequence[str],
) -> dict[str, float | None]:
    """
    Calculate ID-based context precision and recall with Ragas.

    Important:
    - IDs are deduplicated before scoring.
    - Ragas IDBasedContextPrecision divides by the number of unique
      retrieved IDs. If fewer than K results are returned, its denominator
      is the actual retrieved count, not the requested K.
    - Empty reference IDs make recall AND precision undefined (None)：
      无答案用例（reference 为空）没有“相关”可言，precision 同样无定义。
    - Empty retrieved IDs make precision undefined (None).
    """
    retrieved = unique_in_order(retrieved_ids)
    reference = unique_in_order(reference_ids)

    if not retrieved or not reference:
        precision = None
    else:
        precision_metric = IDBasedContextPrecision()
        sample = SingleTurnSample(
            retrieved_context_ids=retrieved,
            reference_context_ids=reference,
        )
        precision = _as_optional_float(
            await precision_metric.single_turn_ascore(sample)
        )

    if not reference:
        recall = None
    else:
        recall_metric = IDBasedContextRecall()
        sample = SingleTurnSample(
            retrieved_context_ids=retrieved,
            reference_context_ids=reference,
        )
        recall = _as_optional_float(
            await recall_metric.single_turn_ascore(sample)
        )

    return {
        "id_based_context_precision": precision,
        "id_based_context_recall": recall,
    }


def hit_rate_at_k(
    relevant_ids: Iterable[str],
    retrieved_ids: Sequence[str],
    k: int,
) -> int | None:
    """Hit Rate@K: whether at least one relevant ID appears in top K."""
    relevant = set(str(x) for x in relevant_ids)
    if not relevant:
        return None
    retrieved = unique_in_order(retrieved_ids)[:k]
    return int(bool(relevant.intersection(retrieved)))


def reciprocal_rank_at_k(
    relevant_ids: Iterable[str],
    retrieved_ids: Sequence[str],
    k: int,
) -> float | None:
    """Reciprocal rank for one query, truncated at K."""
    relevant = set(str(x) for x in relevant_ids)
    if not relevant:
        return None

    for rank, item in enumerate(unique_in_order(retrieved_ids)[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(relevance_scores: Sequence[int], k: int) -> float:
    return sum(
        (2 ** int(rel) - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(relevance_scores[:k], start=1)
    )


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_judgments: Mapping[str, int],
    k: int,
) -> float | None:
    """nDCG@K using the test set's graded relevance labels."""
    ranked_ids = unique_in_order(retrieved_ids)[:k]
    actual = [
        int(relevance_judgments.get(item, 0))
        for item in ranked_ids
    ]
    ideal = sorted(
        (int(score) for score in relevance_judgments.values()),
        reverse=True,
    )[:k]

    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0:
        return None

    return dcg_at_k(actual, k) / ideal_dcg


def chunk_ids_from_results(results) -> list[str]:
    """Extract chunk_ids from LangChain Document metadata."""
    ids = []
    for doc in results:
        chunk_ids = doc.metadata.get("chunk_ids")
        if chunk_ids is None:
            raise KeyError(
                "检索结果缺少 metadata['chunk_ids']。"
                "请确认向量召回和标题召回两路结果都携带 chunk_ids。"
            )
        ids.append(str(chunk_ids))
    return unique_in_order(ids)


def document_ids_from_results(results) -> list[str]:
    """Extract document_id from LangChain Document metadata."""
    ids = []
    for doc in results:
        document_id = doc.metadata.get("document_id")
        if document_id is None:
            raise KeyError(
                "检索结果缺少 metadata['document_id']，"
                "无法进行 Document-level 评测。"
            )
        ids.append(str(document_id))
    return unique_in_order(ids)


def recall_contribution(
    ground_truth: Iterable[str],
    vector_ids: Sequence[str],
    title_ids: Sequence[str],
) -> dict:
    """Measure unique contribution from vector and title retrieval channels."""
    gt = set(str(x) for x in ground_truth)
    vector = set(unique_in_order(vector_ids))
    title = set(unique_in_order(title_ids))

    if not gt:
        union_recall = None
    else:
        union_recall = len(gt.intersection(vector | title)) / len(gt)

    return {
        "vector_only_hits": len(gt.intersection(vector - title)),
        "title_only_hits": len(gt.intersection(title - vector)),
        "overlap_hits": len(gt.intersection(vector & title)),
        "candidate_union_recall": union_recall,
    }


def mean_metric(rows: Sequence[dict], path: str) -> float | None:
    """Macro-average a nested numeric field, ignoring None values."""
    values = []
    for row in rows:
        value = row
        for key in path.split("."):
            value = value[key]
        if value is not None:
            values.append(float(value))
    return sum(values) / len(values) if values else None
