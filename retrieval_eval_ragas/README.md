# Ragas 检索评测脚手架（针对当前项目）

本版本保留原来的 40 条 `retrieval_cases.json` 和 RetrialService，
把 ID-based Precision / Recall 改为 Ragas 计算。

## 目录

```text
retrieval_eval_ragas/
├── datasets/
│   └── retrieval_cases.json
├── evaluators/
│   ├── __init__.py
│   └── retrieval_metrics.py
├── reports/
├── requirements-eval.txt
├── test_retrieval_eval.py
└── README.md
```

## 1. 安装评测依赖

建议先在项目当前虚拟环境中查看 Python 版本和已有依赖，再安装：

```bash
pip install -r backend/app/test/requirements-eval.txt
```

其中 Ragas 固定为 `0.4.3`。当前版本的 ID-based Precision / Recall 使用
`SingleTurnSample` 和 `ragas.metrics` 中的 `IDBasedContextPrecision`、
`IDBasedContextRecall`。这两个指标只比较 ID，不调用 LLM，也不需要评测模型 API Key。

注意：Ragas 文档将这套 `SingleTurnMetric` API 标记为旧版 API；
但 0.4.3 中 ID-based 指标仍通过该接口提供。固定版本可避免依赖升级造成接口漂移。
升级 Ragas 时，需要先验证 ID-based 指标的导入路径和调用方式。

## 2. 把文件放入项目

把本目录下的以下内容复制到 `backend/app/test/`：

- `datasets/`
- `evaluators/`
- `reports/`
- `test_retrieval_eval.py`
- `requirements-eval.txt`

确保 `evaluators/__init__.py` 存在。

## 3. 修改 RetrialService 导入路径

打开 `test_retrieval_eval.py`，修改：

```python
from YOUR_PROJECT_MODULE import RetrialService
```

例如（仅示例，按你项目真实路径修改）：

```python
from services.retrieval.retrieval_service import RetrialService
```

## 4. 给 RetrialService 增加 retrial_with_trace()

测试脚本要求它返回四个阶段的结果。

当前排序策略继续使用你确认的 `similarity_score` 降序，不使用 `final_score`：

```python
def retrial_with_trace(self, user_query: str):

    # A. 向量召回
    vector_results = self._search_from_vector(user_query)

    # B. 标题召回
    title_results = self._search_from_title(user_query)

    # C. 合并去重，保留完整候选集合
    merged_results = self._union_vector_title(
        vector_results + title_results
    )

    # D. 按当前正式策略排序
    ranked_results = sorted(
        merged_results,
        key=lambda doc: doc.metadata["similarity_score"],
        reverse=True
    )

    return {
        "vector_results": vector_results,
        "title_results": title_results,
        "merged_results": merged_results,
        "final_results": ranked_results[:3]
    }
```

这里不要把 `merged_results` 截断成 Top 3，否则无法评估完整候选集合的 Candidate Recall。

如果你已经有 `retrial_with_trace()`，只需确认返回字段和含义一致。

## 5. Metadata 要求

测试脚本会从每个 LangChain Document 读取：

```python
doc.metadata["chunk_ids"]
doc.metadata["document_id"]
```

两路召回结果都必须带这两个字段。标题召回如果重新构造 Document，
要确保重新构造后的 metadata 也保留正确的 ID。

## 6. 运行测试

从项目根目录运行，按你的实际目录调整路径：

```bash
pytest -s backend/app/test/test_retrieval_eval.py
```

报告生成位置：

```text
backend/app/test/reports/retrieval_report.json
```

## 7. 本版本的指标定义

### Ragas 计算

- 向量召回：ID-based Context Recall / Precision，截取 Top 10
- 标题召回：ID-based Context Recall / Precision，截取 Top 5
- 多路融合：完整合并候选集的 ID-based Context Recall / Precision
- 最终结果：ID-based Context Recall / Precision，截取 Top 3
- Document-level：从结果 metadata 提取 document_id 后计算 ID-based Recall / Precision

### 自定义计算

- Hit Rate@3
- MRR@3
- nDCG@3
- Vector Only Hits
- Title Only Hits
- Overlap Hits

为什么仍有自定义指标：
Ragas 的 ID-based Precision / Recall 是集合匹配，不衡量相关结果的具体排名；
因此 MRR、nDCG 和 Hit Rate 仍由本项目计算。

### Precision 的口径

Ragas 的 IDBasedContextPrecision 使用去重后的 retrieved IDs 数量作为分母。
如果实际返回数量少于 K，它的分母是实际返回数量，不是固定 K。
因此报告字段使用 `id_based_context_precision`，避免误称为严格的标准 Precision@K。

## 8. 当前测试集状态

当前数据集保留之前的 40 条用例。`annotation_status` 为“待人工复核”，
因此本轮结果适合建立检索基线，不应直接作为正式性能验收结论。

## 9. 注意事项

- 当前测试函数是 async pytest；RetrialService 的检索调用仍是同步调用。
- 本测试不连接 MCP，也不调用 Orchestrator Agent。
- ID-based Ragas 指标不需要 LLM，因此不会产生 LLM Judge 调用费用。
- 空 reference IDs 的 Recall 会记为 None；空 retrieved IDs 的 Precision 会记为 None。
- 如果某条测试失败，先检查是否缺少 chunk_ids/document_id，再检查检索逻辑。
