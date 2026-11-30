from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from openai import AsyncOpenAI

# 必须先于任何 ragas.* 导入：vertexai 占位补丁在 evaluators.retrieval_metrics 顶部执行
from evaluators.retrieval_metrics import (
    chunk_ids_from_results,
    document_ids_from_results,
    hit_rate_at_k,
    mean_metric,
    ndcg_at_k,
    ragas_id_metrics,
    reciprocal_rank_at_k,
    recall_contribution,
)

from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory

from config.settings import settings
from services.query_service import QueryService
# TODO: 修改为你项目中 RetrialService 的真实导入路径。
# 例如：
# from services.retrieval.retrieval_service import RetrialService
from services.retrial_service import RetrialService

from ragas.metrics.collections import AnswerRelevancy, ContextRelevance, Faithfulness

HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "datasets" / "retrieval_cases_150.json"
REPORT_DIR = HERE / "reports"

# 实验开关（环境变量）：精排 / 文档级多样性 / LLM-as-a-Judge / 报告文件名
USE_RERANK = os.environ.get("EVAL_USE_RERANK", "1") == "1"
USE_DIVERSITY = os.environ.get("EVAL_USE_DIVERSITY", "1") == "1"
USE_LLM_JUDGE = os.environ.get("EVAL_USE_LLM_JUDGE", "0") == "1"
REPORT_NAME = os.environ.get("EVAL_REPORT_NAME", "retrieval_report")
REPORT_PATH = REPORT_DIR / f"{REPORT_NAME}.json"

# 无答案过滤阈值（cosine similarity）：top-1 相似度超过该值视为“误召回”。
# 需根据真实分数分布校准，这里先取经验值。
REJECTION_SIMILARITY_THRESHOLD = 0.5

CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
_case_ids = os.environ.get("EVAL_CASE_IDS", "").strip()
if _case_ids:
    _wanted = {x.strip() for x in _case_ids.split(",") if x.strip()}
    CASES = [c for c in CASES if c["query_id"] in _wanted]
client = AsyncOpenAI(
    api_key=settings.API_KEY,
    base_url=settings.BASE_URL,

)
LLM = llm_factory(
    settings.EVAL_MODEL,
    client=client,
    temperature=0.0,   # 显式确定性输出（默认即 0.01）
    max_tokens=4096,   # 解决 faithfulness 逐条判定输出被截断（IncompleteOutputException）
)
EMBEDDING = OpenAIEmbeddings(
    client = client,
    model = settings.EMBEDDING_MODEL
)

@pytest.fixture(scope="module")
def retrieval_service():
    """
    RetrialService 是同步检索服务，因此在模块级 fixture 中创建一次。
    如果你的服务内部有需要绑定事件循环的异步客户端，不要复用该实例；
    应按该客户端的生命周期调整 fixture scope。
    """
    return RetrialService(use_diversity=USE_DIVERSITY)
@pytest.fixture(scope="module")
def query_service():
    return QueryService()

@pytest.fixture(scope="module")
def report_collector(request):
    rows = []

    def finalize():
        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        summary = {
            "total_executed_cases": len(rows),
            "rerank_applied_cases": sum(1 for r in rows if r.get("rerank_applied")),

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
            "context_relevance_mean": mean_metric(rows, "context_relevance_score"),
            "answer_relevancy_score": mean_metric(rows, "answer_relevancy_score"),
            "faithfulness_score": mean_metric(rows, "faithfulness_score"),
        }

        # 检索延迟（毫秒）：per-case 端到端 retrial_with_trace 耗时
        latencies = sorted(r["latency_ms"] for r in rows)
        if latencies:
            def _percentile(p: float) -> float:
                k = (len(latencies) - 1) * p
                lo, hi = int(k), min(int(k) + 1, len(latencies) - 1)
                return latencies[lo] + (latencies[hi] - latencies[lo]) * (k - lo)

            summary["latency_ms_mean"] = sum(latencies) / len(latencies)
            summary["latency_ms_p50"] = _percentile(0.50)
            summary["latency_ms_p95"] = _percentile(0.95)
            summary["latency_ms_max"] = latencies[-1]

        # 无答案用例：衡量“无关知识过滤”能力（top-1 相似度越低越好）
        no_answer_rows = [r for r in rows if r.get("category") == "no_answer"]
        if no_answer_rows:
            scores = [r["final_top_similarity_score"] for r in no_answer_rows]
            summary["no_answer_top1_similarity_mean"] = sum(scores) / len(scores)
            summary["no_answer_top1_similarity_max"] = max(scores)
            summary["no_answer_misretrieval_ratio"] = (
                sum(1 for s in scores if s >= REJECTION_SIMILARITY_THRESHOLD)
                / len(scores)
            )

        report = {
            "experiment_id": f"rerank={int(USE_RERANK)}_diversity={int(USE_DIVERSITY)}_judge={int(USE_LLM_JUDGE)}",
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
async def test_retrieval_case(case, retrieval_service,query_service, report_collector):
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
    t0 = time.perf_counter()
    trace = retrieval_service.retrial_with_trace(case["query"], USE_RERANK)
    latency_ms = (time.perf_counter() - t0) * 1000
    llm_response = (
        query_service.generate_answer(case["query"], trace["final_results"])
        if USE_LLM_JUDGE else None
    )

    required_keys = {
        "vector_results",
        "title_results",
        "merged_results",
        "final_results",
    }
    missing = required_keys - set(trace)
    assert not missing, f"retrial_with_trace 缺少字段：{missing}"

    # 2. 提取各阶段结果的 chunk_ids / document_id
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

    # 8.5 无答案用例：记录 top-1 相似度，用于衡量“无关知识过滤”能力
    final_scores = [
        float(doc.metadata.get("similarity_score", 0.0)) for doc in final_results
    ]
    top_similarity = max(final_scores) if final_scores else 0.0
    rerank_applied = any("pre_rerank_score" in doc.metadata for doc in final_results)

    # 8.6~8.8 LLM-as-a-Judge（EVAL_USE_LLM_JUDGE=1 时启用）
    retrieved_contexts = [doc.page_content for doc in final_results]
    if USE_LLM_JUDGE and llm_response is not None:
        context_relevance_score = (
            await ContextRelevance(llm=LLM).ascore(
                user_input=case["query"],
                retrieved_contexts=retrieved_contexts,
            )
        ).value if retrieved_contexts else None
        faithfulness_score = (
            await Faithfulness(llm=LLM).ascore(
                user_input=case["query"],
                response=llm_response,
                retrieved_contexts=retrieved_contexts,
            )
        ).value if retrieved_contexts else None
        answer_relevancy_score = (
            await AnswerRelevancy(llm=LLM, embeddings=EMBEDDING).ascore(
                user_input=case["query"],
                response=llm_response,
            )
        ).value
    else:
        context_relevance_score = None
        faithfulness_score = None
        answer_relevancy_score = None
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
        "final_top_similarity_score": top_similarity,
        "latency_ms": latency_ms,
        "rerank_applied": rerank_applied,
        "context_relevance_score": context_relevance_score,
        "faithfulness_score": faithfulness_score,
        "answer_relevancy_score": answer_relevancy_score,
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
