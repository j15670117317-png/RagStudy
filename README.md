<div align="center">

# RagStudy

**基于 LangGraph 的设备手册与 FAQ 问答系统**

从 PDF、Markdown 提取图文知识，结合对话上下文、设备型号和多路检索回答技术问题。

![Python](https://img.shields.io/badge/Python-3.12-315D89?style=flat-square)
![LangGraph](https://img.shields.io/badge/LangGraph-双工作流-11685F?style=flat-square)
![Milvus](https://img.shields.io/badge/Milvus-混合检索-12699A?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-HTTP_API-087F70?style=flat-square)

[工作流](#工作流) · [快速开始](#快速开始) · [代码导航](#代码导航) · [检索评测](#检索评测) · [重构记录](#重构记录)

</div>

> **“H3C LA2608 怎么恢复出厂设置？”**
>
> 用户接着问“那它怎么改密码？”时，系统会读取近期对话，尝试补全“它”指代的设备。型号仍有歧义时，先请用户确认，再检索对应手册。
## 完善工作

- [x] “对问题的复述,但没有解决方案(如百度经验)”网络搜索chunk会压过知识库中chunk
  - [x] 解决方案：将web结果取最高分作为补充，不再与知识库chunk竞争
- [x] 旧版测试集中多数主体名称不明确，导致新链路召回效果差，为了公平比对，同时需要考虑用户问题主体不够具体的情况，是否可以正确召回
  - [x] 解决方案：将旧版标题检索策略改写之后加入当前检索链路，救回一些主体不具体的召回
    - 具体例子：
    - 0001-如何使用U盘安装Windows.md 
    - 0395-Windows操作系统安装、改.md
    - windows可以识别为主体，但是windows有很多操作，在旧链路测试中，评测过标题召回可以召回大部分
- [x] 完成 [PDF 手册 50 题对照实验](#检索评测)。开启标题召回后，命中题目不变，文档精确率下降 6.98 个百分点。

## 工作流

### 文档入库

PDF 经 MinerU 解析后，与 Markdown 共用同一条处理路径。入库时分别建立**设备名称索引**和**文档切片索引**，供查询时确认型号、检索内容。

```mermaid
flowchart TD
    A{识别文件类型} -->|PDF| B["MinerU · 转为 Markdown"]
    A -->|Markdown| C["图片摘要与链接替换"]
    A -->|其他| X([结束])
    B --> C
    C --> D["按标题切块 · 拆分长段 · 合并短段"]
    D --> E["识别文档所属设备"]
    E --> F["BGE-M3 · 稠密向量与稀疏向量"]
    F --> G[("Milvus · 文档切片")]
    E -.-> H[("Milvus · 设备名称")]
    classDef store fill:#DDF5EE,stroke:#278670,color:#114F43
    classDef step fill:#EAF2FF,stroke:#658DC7,color:#183965
    class G,H store
    class B,C,D,E,F step
```

[入库图](process/import_/main_graph.py) · [ImportState](process/import_/state.py) · [节点实现](services/import_/) · [批量导入](cli/import_cli.py)

### 检索与回答

查询图先判断主体是否明确。确认后，**改写问题检索、HyDE 检索、Markdown 标题召回和 Web 搜索**并行执行。

```mermaid
flowchart TD
    Q([用户提问]) --> R["改写问题 · 识别设备"]
    M[("MongoDB · 近期对话")] -.-> R
    R --> D{设备已确认？}
    D -->|否| C["提示补充或选择型号"]
    D -->|是| P[并行召回]
    P --> V["改写问题检索"]
    P --> H["HyDE 假设文档检索"]
    P --> T["Markdown 标题召回"]
    P --> W["Web 搜索"]
    V --> F["RRF · 融合库内候选"]
    H --> F
    T --> F
    F --> K["统一精排 · 动态选取 Top-K"]
    W --> K
    K --> G["结合证据生成回答"]
    G --> O([保存对话并返回])
    C --> O
    classDef local fill:#EAF2FF,stroke:#658DC7,color:#183965
    classDef external fill:#FFF2D9,stroke:#BD8427,color:#74480D
    classDef result fill:#DDF5EE,stroke:#278670,color:#114F43
    class V,H,T,F local
    class W,C external
    class K,G,O result
```

| 阶段 | 实现细节 |
| --- | --- |
| [混合检索](services/retrial/embedding_query_service.py) | 用 BGE-M3 同时表示语义和词项特征，在 Milvus 中检索相关切片。 |
| [HyDE](services/retrial/hyde_query_service.py) | 先生成一段假设性回答，用它检索真实文档，补充与用户措辞不同的段落。 |
| [标题召回](services/retrial/title_recall_service.py) | 按字符和分词的 Jaccard 相似度筛选 50 篇 Markdown 文章，再按文件名限定 Milvus 混合检索范围。 |
| [RRF 融合](services/retrial/rrf_service.py) | 三路库内结果等权融合，按切片 ID 合并排名分数，取前 5 条。 |
| [动态精排](services/retrial/rerank_service.py) | 加入 Web 候选，问题与候选合计超过 512 tokens 时先压缩候选，再根据相邻分数的落差选择返回数量。 |

[查询图](process/retrial/main_graph.py) · [QueryState](process/retrial/state.py) · [答案生成](services/retrial/answer_service.py) · [提示词模板](prompt/)

## 快速开始

在仓库根目录执行以下命令。建议使用 Python 3.12，并准备可访问的 Milvus、MongoDB 和 MinIO 服务。

### 1. 准备环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install langgraph 'pymilvus[model]' FlagEmbedding pymongo minio aiofiles openai-agents faiss-cpu jinja2
cp -n .env.example .env
```

已有的 `.env` 会保留。请对照[环境变量模板](.env.example)和 [Settings](config/settings.py) 核对模型、服务地址与阈值。仅在本地 `.env` 中填写密钥和百炼 MCP 服务地址。

<details>
<summary><strong>展开查看配置清单</strong></summary>

| 模块 | 环境变量 |
| --- | --- |
| 生成与视觉模型 | `API_KEY`、`BASE_URL`、`MODEL`、`VISION_MODEL` |
| 向量与精排模型 | `EMBEDDING_MODEL`、`EMBEDDING_DIM`、`RERANK_MODEL`、`RERANK_MODEL_DEVICES`、`RERANK_MODEL_USE_FP16` |
| Milvus | `MILVUS_URL`、`MILVUS_SUBJECT_NAME_COLLECTION`、`MILVUS_CHUNK_COLLECTION` |
| MongoDB | `MONGODB_URL`、`MONGO_DB_NAME`、`MONGO_CHAT_COLLECTION` |
| PDF 与图片 | `MINERU_API_KEY`、`MINERU_BASE_URL`、`MINIO_ENDPOINT`、`MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY`、`MINIO_BUCKET_NAME`、`MINIO_SECURE` |
| Web 与模型服务 | `AL_BAILIAN_API_KEY`、`AL_BAILIAN_BASE_URL`、`DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL`、`DASHSCOPE_MODEL` |
| 动态截断 | `MIN_TRUNCATE_LENGTH`、`MAX_TRUNCATE_LENGTH`、`TRUNCATE_RATIO`、`TRUNCATE_ABS` |
| 爬虫与评测 | `KNOWLEDGE_BASE_URL`、`EVAL_MODEL` |

当前向量化使用 BGE-M3，精排使用 FlagReranker。请使用对应加载器支持的模型名或本地路径，并核对 Milvus 集合维度。

</details>

### 2. 导入文档

将有权使用的 Markdown 或 PDF 放入 `data/`。先预览文件清单，再选一份文档验证入库。

```bash
python -m cli.import_cli --dry-run
python -m cli.import_cli --limit 1
```

批量导入默认按 `file_title` 跳过已识别的同名文档。使用 `--dir` 指定目录，使用 `--type md` 或 `--type pdf` 限定格式。失败清单写入 `output/`。

### 3. 启动与提问

```bash
python -m api.app
```

打开 [FastAPI 交互文档](http://localhost:8001/docs)，或在另一个终端调用接口。请把示例型号换成已导入的设备。

```bash
curl -X POST http://localhost:8001/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"H3C LA2608 怎么恢复出厂设置？"}'
```

| 接口 | 请求 | 返回 |
| --- | --- | --- |
| `POST /upload` | 表单文件字段 `file` | 上传状态、文件名、切片计数字段 |
| `POST /query` | JSON 字段 `question` | 一次性返回 `question` 和 `answer` |

当前 [HTTP 路由](api/router.py) 使用固定会话 ID，适合单人调试。多人使用前需隔离会话。上传接口的 `chunks_added` 目前固定为 1，实际切片数请以入库结果为准。

## 代码导航

| 想了解什么 | 从这里开始 |
| --- | --- |
| 请求如何进入工作流 | [FastAPI 路由](api/router.py) → [请求与响应结构](schemas/schemas.py) |
| 节点如何流转 | [入库编排](process/import_/main_graph.py) · [查询编排](process/retrial/main_graph.py) |
| 各节点如何处理数据 | [入库服务](services/import_/) · [检索服务](services/retrial/) |
| 模型如何调用 | [模型入口](model/model_provider.py) · [向量化](utils/embedding_utils.py) · [精排](utils/rerank_utils.py) |
| 数据如何存取 | [Milvus](utils/milvus_utils.py) · [MongoDB](repositories/mongdb_store_repository.py) · [文件](repositories/file_repository.py) |
| 如何追踪实验结果 | [评测集](retrieval_eval_ragas/datasets/retrieval_cases_150.json) · [指标实现](retrieval_eval_ragas/evaluators/retrieval_metrics.py) · [实验报告](retrieval_eval_ragas/reports/) |

## 检索评测

### LangGraph + Milvus · 标题召回对照

**开启标题召回后，Markdown FAQ 多命中 26 题，PDF 手册命中的题目保持不变。** 在 PDF 测试中，部分结果混入了操作相似、设备不同的 FAQ，Precision@3 下降了 6.98 个百分点。

| 测试集 | 标题召回 | 命中题数 | Hit@3 | Recall@3 | Precision@3 | MRR@3 | 无答案误召回 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Markdown FAQ · 150 题 | 关闭 | 45/120 | 37.50% | 33.06% | 40.92% | 36.53% | 1/30 |
| Markdown FAQ · 150 题 | 开启 | **71/120** | **59.17%** | **51.81%** | **51.91%** | **56.94%** | 1/30 |
| PDF 手册 · 50 题 | 关闭 | 40/45 | 88.89% | 85.56% | **93.02%** | 88.89% | 5/5 |
| PDF 手册 · 50 题 | 开启 | 40/45 | 88.89% | 85.56% | 86.05% | 88.89% | 5/5 |

**为什么 PDF 命中率不变，精确率却下降？** 以 `pdf01` 为例，用户问如何将 Aolynk CB304n 恢复出厂设置。两组都把正确手册排在第一位，开启标题召回后还返回了一篇联想 A298t 手机恢复出厂设置的文章。该题的 Hit@3 仍为 1，Precision@3 从 1 降到 0.5。

45 道有答案的 PDF 问题中，29 道在 RRF 候选里出现了 Markdown 文章，精排后仍有 7 道保留了这些文章，其中 6 道的精确率下降。剔除 Markdown 结果后，两组逐题返回的 PDF 文档及顺序完全一致。

<details>
<summary><strong>实验设置与指标口径</strong></summary>

- **对照设置**　两组均保留主体识别、Embedding、HyDE 和 Web 搜索。关闭标题召回时，RRF 等权融合两路库内结果，开启时等权融合三路。两组都取前 5 个切片进入精排。PDF 两组各完成 50 题，均无执行异常。
- **文档指标**　[评测脚本](retrieval_eval_ragas/milvus_metrics.py) 将精排后的本地结果按文档 ID 去重，取前 3 篇。Hit、Recall 和 MRR 统计所有有答案题。Precision 按实际返回篇数计算，仅纳入有本地结果的题目，FAQ 关闭和开启时分别为 101、96 题，PDF 两组各 43 题。命中手册不保证命中正确章节。
- **无答案问题**　PDF 的 5 道负例涉及设备实时状态或个人记录。两组都召回了相关资料。评测在生成回答前结束，无法据此判断模型最终是否拒答。
- **延迟**　PDF 关闭和开启标题召回时的平均检索耗时分别为 56.23 秒和 54.27 秒，包含改写、召回与精排，不含回答生成。单轮差异不足以证明加速。
- **可比性**　FAQ 两次评测期间知识库有更新，无法将全部增益归因于标题召回。PDF 题集由 AI 辅助标注，已核对原文和入库证据，尚未逐题人工复核。
- **本地报告**　FAQ 使用 `milvus_doc_full_v1.json` 和 `milvus_doc_full_v2.json`，PDF 使用 `milvus_pdf_50_no_title_v1.json` 和 `milvus_pdf_50_v1.json`，均位于 `retrieval_eval_ragas/reports/`。

</details>

### Chroma · 重构前的历史基线

旧版主要按切片评分，与上表的文档级指标分开报告。

[原始结果](retrieval_eval_ragas/reports/div_off.json) · [实验总结（AI 辅助整理）](retrieval_eval_ragas/检索评测总结报告%28ai根据实验结果生成，提供参考%29.md)

评测集包含 **120 道有答案问题**和 **30 道无答案问题**，覆盖精确提问、同义改写、症状描述、细节查询、跨文档问题、困难问题和无答案问题。相关性采用三级标注。

| 旧版检索指标 | 实测值 | 衡量内容 |
| --- | ---: | --- |
| Hit@3 | **1.0000** | 前三条中至少命中一个相关切片的比例 |
| Recall@3 | **0.9189** | 标注的相关切片中有多少被找回 |
| Precision@3 | 0.4556 | 返回切片中有多少与问题相关 |
| MRR@3 | 0.9153 | 首条相关结果的位置 |
| nDCG@3 | 0.8909 | 高相关结果是否排在前面 |
| 文档 Recall@3 | 0.9653 | 按原始文档 ID 计算的召回率 |
| 合并候选池 Recall | 0.9903 | 精排前两路候选的覆盖率 |
| 无答案误召回率 | 0% | 旧版阈值 0.5 下的负例结果 |
| 平均延迟 / P95 | 4.67 s / 6.58 s | 单次检索耗时 |

旧版采用 Qwen3-Reranker-8B、固定 Top-3，关闭文档多样性约束。**Hit@3 为 1 只代表命中至少一条相关切片**，同一问题需要的其他切片仍可能遗漏。

<details>
<summary><strong>复现旧版评测</strong> · 命令、开关与指标</summary>

[旧版评测脚本](retrieval_eval_ragas/test_retrieval_eval.py) 调用 `RetrialService`。复现前需要匹配标注 ID 的 Markdown 原文、Chroma 索引和旧版模型配置。

```bash
python -m pip install -r retrieval_eval_ragas/requirements-eval.txt
PYTHONPATH=.:retrieval_eval_ragas EVAL_USE_DIVERSITY=0 EVAL_REPORT_NAME=baseline_local \
  python -m pytest retrieval_eval_ragas/test_retrieval_eval.py -q
```

| 变量 | 作用 | 默认 |
|---|---|---|
| `EVAL_USE_RERANK` | 是否开精排 | 1 |
| `EVAL_USE_DIVERSITY` | 是否开文档级多样性 | 1 |
| `EVAL_USE_LLM_JUDGE` | 是否跑 LLM-judge（慢、费 API） | 0 |
| `EVAL_CASE_IDS` | 只跑指定 case（逗号分隔） | 全量 |
| `EVAL_REPORT_NAME` | 报告文件名（防覆盖） | retrieval_report |

检索使用 Ragas 的 ID 精确率和召回率，排序使用 Hit、MRR 和 nDCG。开启 LLM 评估会额外调用模型，分别检查上下文相关性、回答忠实度和回答相关性。建议用不同模型家族的 `EVAL_MODEL` 复核生成结果。

</details>

<details>
<summary><strong>旧版消融实验</strong> · 哪些改动影响了检索质量？</summary>

| 实验 | 观察 |
| --- | --- |
| 开启精排 | Hit@3 持平，nDCG 提升约 0.94%，延迟增加约 26.6%。无关文档得分明显降低。 |
| 关闭文档多样性约束 | Hit@3 从 0.9833 升至 1.0000，召回率提高约 2.5 个百分点。 |
| Top-2 扩至 Top-3 | 召回率提高约 7.7 个百分点，命中率提高约 3.3 个百分点，精确率下降约 15 个百分点。 |
| 增加 BM25 | 150 题仅 1 题出现独有命中，最终指标未见增益。 |
| 跨模型评估 | 上下文相关性和回答相关性的平均绝对差小于 0.03，忠实度为 0.26，需交叉复核。 |

</details>

## 重构记录

| 设计 | 早期版本 | 当前版本 |
| --- | --- | --- |
| 流程 | 单个服务串行调用 | LangGraph 入库图 7 个节点，查询图 8 个节点 |
| 文档 | Markdown FAQ | PDF 与 Markdown、图片摘要、按标题切块 |
| 索引 | Chroma 稠密向量 | Milvus 设备名称与文档切片双集合 |
| 查询理解 | 单轮问题 | MongoDB 历史、指代消解、设备确认 |
| 召回 | 向量检索与标题 Jaccard 匹配 | BGE-M3 混合检索、HyDE、Markdown 标题召回、Web |
| 候选选择 | 按 ID 去重、固定 Top-3 | 库内 RRF、长文本压缩、动态 Top-K |
| 工程支持 | 单文件导入、两级检索缓存 | 批量导入、请求限速、中间产物备份、Jinja2 模板 |


---

**数据与使用说明**　项目用于学习与研究。FAQ 原文和设备手册版权归原站点或厂商所有，仓库不分发原文。请自行准备授权资料，并将密钥、原始数据、索引和解析产物保留在本地。
