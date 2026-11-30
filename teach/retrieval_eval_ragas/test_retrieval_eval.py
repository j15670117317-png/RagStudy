from __future__ import annotations

import json
from pathlib import Path

import pytest

# TODO: 修改为你项目中 RetrialService 的真实导入路径。
# 例如：
# from services.retrieval.retrieval_service import RetrialService
from YOUR_PROJECT_MODULE import RetrialService

from evaluators.retrieval_metrics import (
    chunk_ids_from_results,
    document_ids_from_results,
    hit_rate_at_k,
    mean_metric,
    ndcg_at_k,
    ragas_id_metrics,
    reciprocal_rank_at_k,
    recall_contribution,
    unique_in_order,
)

HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "datasets" / "retrieval_cases.json"
REPORT_DIR = HERE / "reports"
REPORT_PATH = REPORT_DIR / "retrieval_report.json"

CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def retrieval_service():
    """
    RetrialService 是同步检索服务，因此在模块级 fixture 中创建一次。
    如果你的服务内部有需要绑定事件循环的异步客户端，不要复用该实例；
    应按该客户端的生命周期调整 fixture scope。
    """
    return RetrialService()


@pytest.fixture(scope="module")
def report_collector(request):
    rows = []

    def finalize():
        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        summary = {
            "total_executed_cases": len(rows),

            # Ragas ID-based metrics
            "vector_id_recall@10": mean_metric(
                rows, "vector.id_based_context_recall"
            ),
            "vector_id_precision@10": mean_metric(
                rows, "vector.id_based_context_precision"
            ),
            "title_id_recall@5": mean_metric(
                rows, "title.id_based_context_recall"
            ),
            "title_id_precision@5": mean_metric(
                rows, "title.id_based_context_precision"
            ),
            "merged_candidate_id_recall": mean_metric(
                rows, "fusion.id_based_context_recall"
            ),
            "final_id_recall@3": mean_metric(
                rows, "final.id_based_context_recall"
            ),
            "final_id_precision@3": mean_metric(
                rows, "final.id_based_context_precision"
            ),
            "document_id_recall@3": mean_metric(
                rows, "document.id_based_context_recall"
            ),

            # Custom ranking / multi-channel diagnostics
            "final_hit_rate@3": mean_metric(
                rows, "final.hit_rate@3"
            ),
            "final_mrr@3": mean_metric(
                rows, "final.mrr@3"
            ),
            "final_ndcg@3": mean_metric(
                rows, "final.ndcg@3"
            ),
            "vector_only_hits_total": sum(
                row["fusion"]["vector_only_hits"] for row in rows
            ),
            "title_only_hits_total": sum(
                row["fusion"]["title_only_hits"] for row in rows
            ),
            "overlap_hits_total": sum(
                row["fusion"]["overlap_hits"] for row in rows
            ),
        }

        report = {
            "experiment_id": "retrieval_ragas_baseline_v1",
            "ragas_version_target": "0.4.3",
            "ranking_strategy": "similarity_score_desc",
            "final_top_k": 3,
            "summary": summary,
            "cases": rows,
        }

        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n评测报告已写入：{REPORT_PATH}")

    request.addfinalizer(finalize)
    return rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    CASES,
    ids=[case["query_id"] for case in CASES],
)
async def test_retrieval_case(case, retrieval_service, report_collector):
    """
    使用真实 RetrialService 检索，并使用 Ragas 的 ID-based
    Context Precision / Recall 计算检索指标。

    retrial_with_trace() 必须返回：
    {
        "vector_results": [...],
        "title_results": [...],
        "merged_results": [...],  # 完整候选集合，不是 Top 3
        "final_results": [...]    # 当前 similarity_score 排序后的 Top 3
    }
    """
    # 1. 执行真实检索。当前 RetrialService 是同步方法，不使用 await。
    trace = retrieval_service.retrial_with_trace(case["query"])

    required_keys = {
        "vector_results",
        "title_results",
        "merged_results",
        "final_results",
    }
    missing = required_keys - set(trace)
    assert not missing, f"retrial_with_trace 缺少字段：{missing}"

    # 2. 提取各阶段结果的 chunk_id / document_id
    vector_results = trace["vector_results"]
    title_results = trace["title_results"]
    merged_results = trace["merged_results"]
    final_results = trace["final_results"]

    vector_ids = chunk_ids_from_results(vector_results)
    title_ids = chunk_ids_from_results(title_results)
    merged_ids = chunk_ids_from_results(merged_results)
    final_ids = chunk_ids_from_results(final_results)

    relevant_chunks = case["relevant_chunk_ids"]
    relevant_docs = case["relevant_document_ids"]
    judgments = case.get("relevance_judgments", {})

    # 3. Ragas：向量召回 Top 10
    vector_metrics = await ragas_id_metrics(
        retrieved_ids=vector_ids[:10],
        reference_ids=relevant_chunks,
    )

    # 4. Ragas：标题召回 Top 5
    title_metrics = await ragas_id_metrics(
        retrieved_ids=title_ids[:5],
        reference_ids=relevant_chunks,
    )

    # 5. Ragas：多路合并候选集（完整候选，不截断 Top 3）
    fusion_metrics = await ragas_id_metrics(
        retrieved_ids=merged_ids,
        reference_ids=relevant_chunks,
    )
    fusion_metrics.update(
        recall_contribution(
            relevant_chunks,
            vector_ids,
            title_ids,
        )
    )

    # 6. Ragas：最终 Top 3
    final_metrics = await ragas_id_metrics(
        retrieved_ids=final_ids[:3],
        reference_ids=relevant_chunks,
    )

    # 7. 自定义排序指标：Ragas ID-based Precision/Recall 不衡量排序位置
    final_metrics.update({
        "hit_rate@3": hit_rate_at_k(
            relevant_chunks, final_ids, 3
        ),
        "mrr@3": reciprocal_rank_at_k(
            relevant_chunks, final_ids, 3
        ),
        "ndcg@3": ndcg_at_k(
            final_ids, judgments, 3
        ),
    })

    # 8. Document-level：直接读取每个 Document 的 document_id
    final_document_ids = document_ids_from_results(final_results)
    document_metrics = await ragas_id_metrics(
        retrieved_ids=final_document_ids[:3],
        reference_ids=relevant_docs,
    )
    document_metrics["retrieved_document_ids"] = final_document_ids

    # 9. 保存单条用例报告
    row = {
        "query_id": case["query_id"],
        "category": case.get("category"),
        "query": case["query"],
        "annotation_status": case.get("annotation_status"),
        "vector": vector_metrics,
        "title": title_metrics,
        "fusion": fusion_metrics,
        "final": final_metrics,
        "document": document_metrics,
        "retrieved": {
            "vector_chunk_ids": vector_ids,
            "title_chunk_ids": title_ids,
            "merged_chunk_ids": merged_ids,
            "final_chunk_ids": final_ids,
        },
        "missed_relevant_chunk_ids": sorted(
            set(relevant_chunks) - set(final_ids[:3])
        ),
    }
    report_collector.append(row)

    # 10. 不预设 Recall 阈值，只验证检索结果结构。
    assert isinstance(final_results, list)
