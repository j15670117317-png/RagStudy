"""单轮文档检索评测，不调用最终回答节点。

新建一批时指定 EVAL_REPORT_NAME 和逗号分隔的 EVAL_CASE_IDS。
续跑时用实际报告文件名（去掉 .json）和 EVAL_MODE=resume，自动恢复题目范围。
EVAL_MODE=retry 只重试已执行但出错的题目。不要同时写入同一报告。
分批合并用 python -m retrieval_eval_ragas.milvus_reports a.json b.json -o merged.json。
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from process.retrial.state import init_retrial_state
from retrieval_eval_ragas.milvus_metrics import evaluate_case
from retrieval_eval_ragas.milvus_reports import (
    DATASET_PATH, REPORT_DIR, Progress, fingerprint, load_report,
)

REPORT_NAME = os.environ.get("EVAL_REPORT_NAME", "milvus_doc_level")


def select_cases(cases, case_ids):
    ids = {c["query_id"] for c in cases}
    if not cases or len(ids) != len(cases):
        raise ValueError("评测集为空或 query_id 重复")
    wanted = {x.strip() for x in case_ids.split(",") if x.strip()}
    if case_ids and not wanted:
        raise ValueError("EVAL_CASE_IDS 未包含有效题号")
    if wanted - ids:
        raise ValueError(f"未知 EVAL_CASE_IDS: {sorted(wanted - ids)}")
    return [c for c in cases if not wanted or c["query_id"] in wanted]


MODE = os.environ.get("EVAL_MODE", "new")
if not REPORT_NAME or Path(REPORT_NAME).name != REPORT_NAME:
    raise ValueError("EVAL_REPORT_NAME 必须为文件名，不能包含目录")
REPORT_PATH = REPORT_DIR / f"{REPORT_NAME}.json"
ALL_CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
case_ids = os.environ.get("EVAL_CASE_IDS", "")
if MODE in {"resume", "retry"} and not case_ids.strip():
    case_ids = ",".join(load_report(REPORT_PATH)["selected_ids"])
CASES = select_cases(ALL_CASES, case_ids)


def isolate_history(patch, rewrite_module):
    # 替换当前节点实际引用的单例，避免影响其他模块或评测外的用户会话。
    patch.setattr(rewrite_module, "mongoDB", SimpleNamespace(
        get_recent_chat_message=lambda *args, **kwargs: [],
        save_chat_message=lambda *args, **kwargs: None,
    ))


@pytest.fixture(scope="module")
def evaluation():
    if os.getenv("PYTEST_XDIST_WORKER"):
        pytest.fail("逐题报告只支持单进程，请移除 -n 或使用 -n 0")
    from config.settings import settings
    from process.retrial.main_graph import retrial_graph_app
    from services.retrial import query_rewrite_service

    progress = Progress(REPORT_PATH, CASES, settings.MILVUS_CHUNK_COLLECTION,
                        fingerprint(settings, ALL_CASES), MODE)
    print(f"\n本次报告及续跑文件 {progress.path}")
    with pytest.MonkeyPatch.context() as patch:
        isolate_history(patch, query_rewrite_service)
        yield retrial_graph_app, progress


@pytest.mark.parametrize("case", CASES, ids=[c["query_id"] for c in CASES])
def test_doc_level_case(case, evaluation):
    graph, progress = evaluation
    key = case["query_id"]
    if not progress.should_run(key):
        pytest.skip("本题无需重复执行")
    state = init_retrial_state(
        user_query=case["query"], session_id=f"eval_{progress.meta['experiment_id']}_{key}"
    )
    row = evaluate_case(case, graph, state)
    progress.record(row)
    if row["error"]:
        pytest.fail(f"{key} {row['error']}", pytrace=False)
