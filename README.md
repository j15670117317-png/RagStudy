# RagStudy · 设备手册与 FAQ 问答系统

用户先问「H3C LA2608 怎么恢复出厂设置？」，再问「那它怎么改密码？」。系统结合 MongoDB 中的近期对话补全设备型号。型号有歧义时先请求确认，确认后再检索手册。

## 文档入库

[LangGraph 入库流程](process/import_/main_graph.py)将 PDF 经 MinerU 转为 Markdown，再统一处理图片、按标题切块并识别设备。BGE-M3 生成稠密和稀疏向量，Milvus 分别存储设备名称和文档切片。导入缺少设备名称的旧 FAQ 时，建议先补齐型号，以免影响按设备检索。

## 检索与回答

```mermaid
flowchart TD
    A["结合历史改写问题"] --> B{"设备型号明确？"}
    B -->|否| C["请用户补充或确认"]
    B -->|是| D["改写问题检索"]
    B -->|是| E["HyDE 假设文档检索"]
    B -->|是| F["Web 搜索"]
    D --> G["RRF 融合库内候选"]
    E --> G
    G --> H["库内精排与动态截断"]
    F --> I["网页单独评分，最多补充一条"]
    H --> J["结合证据生成回答"]
    I --> J
```

[查询流程](process/retrial/main_graph.py)并行执行三路检索。[RRF](services/retrial/rrf_service.py)对两路库内结果等权融合，按切片 ID 去重，保留前 5 个候选。[精排服务](services/retrial/rerank_service.py)根据相邻分数落差选择库内片段。网页结果单独评分，仅当最高分超过 `0.7` 时追加该条，避免网页挤掉手册中的操作步骤。

## 快速开始

在仓库根目录安装依赖，准备 Milvus、MongoDB 和 MinIO。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install langgraph 'pymilvus[model]' FlagEmbedding pymongo minio aiofiles openai-agents faiss-cpu jinja2
cp -n .env.example .env
```

按 [配置模板](.env.example) 填写本地 `.env`，核对模型路径、向量维度和外部服务凭据。将有权使用的 PDF 或 Markdown 放入 `data/`，预览后导入一份文档并启动服务。

```bash
python -m cli.import_cli --dry-run
python -m cli.import_cli --limit 1
python -m api.app
```

另开终端，将示例型号替换为已导入的设备。

```bash
curl -X POST http://localhost:8001/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"H3C LA2608 怎么恢复出厂设置？"}'
```

[HTTP 接口](api/router.py)还支持通过 `POST /upload` 的 `file` 字段上传文件。当前查询使用固定会话 ID，适合单人调试。上传响应的 `chunks_added` 固定为 1，实际切片数请在 Milvus 中核对。

## 检索评测

[150 题评测集](retrieval_eval_ragas/datasets/retrieval_cases_150.json)包含 120 道有答案问题和 30 道无答案问题。下表来自[旧版 Chroma 实验](retrieval_eval_ragas/reports/div_off.json)，开启精排、关闭文档多样性约束，固定返回 Top 3。当前 Milvus 工作流尚无同口径结果。

| 片段 Recall@3 | Precision@3 | MRR@3 | nDCG@3 |
| ---: | ---: | ---: | ---: |
| 0.9189 | 0.4556 | 0.9153 | 0.8909 |

原始 FAQ 和设备手册版权归原站点或厂商所有，仓库不分发原文。请将密钥和私有文档保留在本地。
