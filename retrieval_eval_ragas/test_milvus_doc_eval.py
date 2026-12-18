from __future__ import annotations
import json
import os
import time
import uuid
import pytest

from pathlib import Path
from process.retrial.main_graph import retrial_graph_app
from process.retrial.state import init_retrial_state

def unique_in_order(items):
    return list(dict.fromkeys(str(x) for x in items))


def id_precision_recall(retrieved_ids, reference_ids):
    retrieved = unique_in_order(retrieved_ids)
    reference = unique_in_order(reference_ids)
    overlap = len(set(retrieved) & set(reference))
    return {
        "id_based_context_precision": overlap / len(retrieved) if retrieved and reference else None,
        "id_based_context_recall": overlap / len(reference) if reference else None,
    }


def hit_rate_at_k(relevant_ids, retrieved_ids, k):
    relevant = set(str(x) for x in relevant_ids)
    if not relevant:
        return None
    return int(bool(relevant.intersection(unique_in_order(retrieved_ids)[:k])))


def reciprocal_rank_at_k(relevant_ids, retrieved_ids, k):
    relevant = set(str(x) for x in relevant_ids)
    if not relevant:
        return None
    for rank, item in enumerate(unique_in_order(retrieved_ids)[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def mean_metric(rows, path):
    values = []
    for row in rows:
        value = row
        for key in path.split("."):
            value = value[key]
        if value is not None:
            values.append(float(value))
    return sum(values) / len(values) if values else None

HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "datasets" / "retrieval_cases_150.json"
REPORT_DIR = HERE / "reports"

REPORT_NAME = os.environ.get("EVAL_REPORT_NAME", "milvus_doc_level")
REPORT_PATH = REPORT_DIR / f"{REPORT_NAME}.json"
RUN_ID = uuid.uuid4().hex[:8]
TOP_K = 3

CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
_case_ids = os.environ.get("EVAL_CASE_IDS", "").strip()
if _case_ids:
    _wanted = {x.strip() for x in _case_ids.split(",") if x.strip()}
    CASES = [c for c in CASES if c["query_id"] in _wanted]


def doc_ids_from_chunks(chunks: list[dict]) -> list[str]:
    doc_ids = []
    for chunk in chunks:
        file_title = chunk.get("file_title")
        if not file_title:
            continue
        doc_ids.append(file_title.split("-", 1)[0])
    return doc_ids


def run_new_pipeline(case: dict) -> dict:
    state = init_retrial_state(
        user_query=case["query"],
        session_id=f"eval_{RUN_ID}_{case['query_id']}",
    )
    t0 = time.perf_counter()
    try:
        final_state = retrial_graph_app.invoke(state)
        error = None
    except Exception as e:  # 单条失败不拖垮整轮，记入报告
        final_state = state
        error = f"{type(e).__name__}: {e}"
    latency_ms = (time.perf_counter() - t0) * 1000

    reranked = final_state.get("reranked_docs") or []
    merged = final_state.get("rrf_fusion_result") or []
    # 拒答路径：rewrite 节点预置 answer，检索未执行
    rejected = bool(final_state.get("answer")) and not reranked
    return {
        "final_doc_ids": doc_ids_from_chunks(reranked),
        "merged_doc_ids": doc_ids_from_chunks(merged),
        "final_top_score": max((c.get("score", 0.0) for c in reranked), default=None),
        "rejected": rejected,
        "latency_ms": latency_ms,
        "error": error,
    }


@pytest.fixture(scope="module")
def report_collector(request):
    rows = []

    def finalize():
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        ok_rows = [r for r in rows if not r.get("error")]
        summary = {
            "total_executed_cases": len(rows),
            "error_cases": sum(1 for r in rows if r.get("error")),
            "document_id_recall@3": mean_metric(rows, "document.id_based_context_recall"),
            "document_id_precision@3": mean_metric(rows, "document.id_based_context_precision"),
            "document_hit_rate@3": mean_metric(rows, "document.hit_rate@3"),
            "document_mrr@3": mean_metric(rows, "document.mrr@3"),
            "merged_document_id_recall": mean_metric(rows, "merged.id_based_context_recall"),
        }
        latencies = sorted(r["latency_ms"] for r in ok_rows)
        if latencies:
            def _percentile(p):
                k = (len(latencies) - 1) * p
                lo, hi = int(k), min(int(k) + 1, len(latencies) - 1)
                return latencies[lo] + (latencies[hi] - latencies[lo]) * (k - lo)
            summary["latency_ms_mean"] = sum(latencies) / len(latencies)
            summary["latency_ms_p50"] = _percentile(0.50)
            summary["latency_ms_p95"] = _percentile(0.95)

        no_answer_rows = [r for r in ok_rows if r.get("category") == "no_answer"]
        if no_answer_rows:
            # 新口径：主体未确认而拒答 = 正确；仍召回了文档 = 误召回
            summary["no_answer_rejection_ratio"] = (
                sum(1 for r in no_answer_rows if r["rejected"]) / len(no_answer_rows)
            )
            summary["no_answer_misretrieval_ratio"] = (
                sum(1 for r in no_answer_rows if r["retrieved_document_ids"]) / len(no_answer_rows)
            )

        report = {
            "experiment_id": f"milvus_doc_level_{RUN_ID}",
            "pipeline": "retrial_graph_app (Milvus, document-level)",
            "final_top_k": TOP_K,
            "metric_caveat": "文档级口径；no_answer 用拒答判定而非 cosine 阈值；chunk 级指标不可与旧报告直接比",
            "summary": summary,
            "cases": rows,
        }
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n评测报告已写入：{REPORT_PATH}")

    request.addfinalizer(finalize)
    return rows


@pytest.mark.parametrize("case", CASES, ids=[c["query_id"] for c in CASES])
def test_doc_level_case(case, report_collector):
    trace = run_new_pipeline(case)

    relevant_docs = case["relevant_document_ids"]
    final_docs = trace["final_doc_ids"][:TOP_K]

    doc_metrics = id_precision_recall(final_docs, relevant_docs)
    doc_metrics["hit_rate@3"] = hit_rate_at_k(relevant_docs, final_docs, TOP_K)
    doc_metrics["mrr@3"] = reciprocal_rank_at_k(relevant_docs, final_docs, TOP_K)

    merged_metrics = id_precision_recall(trace["merged_doc_ids"], relevant_docs)

    report_collector.append({
        "query_id": case["query_id"],
        "category": case.get("category"),
        "query": case["query"],
        "document": doc_metrics,
        "merged": merged_metrics,
        "rejected": trace["rejected"],
        "final_top_score": trace["final_top_score"],
        "latency_ms": trace["latency_ms"],
        "error": trace["error"],
        "retrieved_document_ids": trace["final_doc_ids"],
        "missed_relevant_document_ids": sorted(set(relevant_docs) - set(final_docs)),
    })