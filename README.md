# RagStudy · 多智能体Rag管线

基于企业知识库 FAQ 的智能客服 RAG 项目：**两路混合召回 → 重排 → 拒答 → 流式生成**，并配套一套 **150 题多级标注评测体系**（ID 指标 + 排序指标 + 跨家族 LLM-as-Judge + 多组消融实验）。

> 关于评测结果，可以参考 [`retrieval_eval_ragas/检索评测总结报告.md`](retrieval_eval_ragas/检索评测总结报告(ai根据实验结果生成，提供参考).md)。

---

流程图:
```mermaid
flowchart TD
    START((START))
    ENTRY["文件入口与类型识别<br/>node_entry"]
    FILE_TYPE{"文件类型"}

    START --> ENTRY
    ENTRY --> FILE_TYPE

    FILE_TYPE -->|"Markdown"| MD_IMAGE["Markdown 图片处理<br/>node_md_img_parse"]
    FILE_TYPE -->|"PDF"| PDF_TO_MD["PDF 转 Markdown<br/>node_pdf_convert_md"]
    FILE_TYPE -->|"不支持的类型"| INVALID_END((END))

    PDF_TO_MD --> MD_IMAGE

    MD_IMAGE --> SPLIT["文档切块<br/>node_document_split"]
    SPLIT --> SUBJECT["主体名称识别<br/>node_subject_recognition"]
    SUBJECT --> EMBEDDING["生成文本向量<br/>node_embedding"]
    EMBEDDING --> MILVUS["写入 Milvus<br/>node_import_milvus"]
    MILVUS --> END_NODE((END))
```
## 0.目前工作：
- [x] 重构入库workflow编排(具体节点请查看5.重构方向)
  - [x] 入口节点：区分 PDF/MD/Other
  - [x] PDF 转 MD
  - [x] MD 图片处理
  - [x] 文档切割
  - [x] 主体识别
  - [x] 向量化
  - [x] 向量入库
  - [x] debug调试，完成收尾工作 
    - [x] rpm
    - [x] 批量入库
- [ ] 重构检索workflow编排
  - [x] 准备工作：构造mongoDB，存放最近聊天记录
  - [x] 意图识别节点
  - [x] 向量召回
  - [x] 重写召回
  - [x] web召回
  - [x] 召回rrf融合

## 1. 检索 / 生成架构

```
用户query
   │
   ├─① 向量召回  chroma similarity_search_by_vector(top10) + sklearn cosine 重打分
   ├─② 标题召回  Jaccard(字符+jieba词) 粗排 top50 → embedding 精排 top5
   │
   ▼
 chunk_ids union 去重（合并候选池）
   │
   ▼
 ③ 精排  Qwen3-Reranker-8B（覆盖 similarity_score，原 cosine 存 pre_rerank_score，失败默认降级）
   │
   ▼
 ④ 取 top3
   │
   ▼
 ⑤ 拒答判断  top1 的 pre_rerank_score < 0.55 → 返回空
   │
   ▼
 ⑥ 生成  Qwen3-32B 流式输出答案
```

**两级检索缓存**（降低延迟与 embedding 调用成本）：
- **L1** `EmbeddingLRU`：query 文本 → embedding 的 LRU 缓存，向量路与标题路共用，同 query 只调一次远程 embedding。
- **L2** `RetrievalCache`：query 向量 → 最终检索结果的 FAISS `IndexFlatIP` 语义缓存（归一化后内积=余弦，阈值 0.95）；淘汰用"重建索引+重编号"而非 `remove_ids`（因为后者会导致索引和doc文档索引不一致）。

---

## 2. 目录结构

```
knowledge/
├── api/                  FastAPI 接口层（检索/生成/流式）
├── cli/                  命令行入口
├── config/               配置加载（settings，读 .env）
├── repositories/         向量库仓储（Chroma）
├── schemas/              数据结构
├── services/
│   ├── retrial_service.py    检索主链路（召回/精排/拒答/缓存接入）
│   ├── query_service.py      生成（LLM 答案）
│   ├── crawler/              知识库爬虫
│   └── ingestion/            入库（切块 CHUNK_SPLITTER + 向量化）
├── utils/
│   ├── retrieval_cache.py    两级缓存（EmbeddingLRU + RetrievalCache）
│   └── markdown_utils.py     markdown 元数据收集
├── retrieval_eval_ragas/     评测体系
│   ├── datasets/             150 题多级标注评测集
│   ├── evaluators/           ID 指标 / 排序指标封装（ragas IDBased + 手写 hit/mrr/ndcg）
│   ├── reports/              各次实验报告（json）
│   ├── test_retrieval_eval.py  评测主脚本（pytest，env 开关）
│   └── 检索评测总结报告.md     指标时间线 + 实验对照 + 数据集分析
├── requirements.txt
├── setup.py
├── .env.example          环境变量模板
└── .gitignore
```

---

## 3. 快速开始

### 3.1 环境

- Python 3.11 / 3.12
- 安装依赖：
  ```bash
  pip install -r requirements.txt
  ```

### 3.2 配置

```bash
cp .env.example .env
# 编辑 .env 填入真实 API_KEY 等（.env 已被 .gitignore 排除，切勿提交）
```

关键配置项：`BASE_URL`（模型服务）、`MODEL`（生成）、`EVAL_MODEL`（LLM-judge 评估模型，**与生成模型分离以避免自评偏差**）、`EMBEDDING_MODEL`、`RERANK_MODEL`。

### 3.3 数据与向量库（不随仓库提供）

- `data/crawl/`：知识库 markdown 原文。**因版权原因不公开**，需自行爬取或自备同结构 markdown。
- `chroma_kb/`：Chroma 向量库，**可再生**——备好 markdown 后跑入库流程自动生成，体积大不入库。

### 3.4 跑一次检索

```python
from services.retrial_service import RetrialService
svc = RetrialService(use_diversity=False)   # 多样性已验证为负收益，默认关
docs = svc.retrial("电脑经常死机")           # 命中返回 top3 Document，无答案返回 []
```

---

## 4. 评测体系

### 4.1 数据集

`retrieval_eval_ragas/datasets/retrieval_cases_150.json`：**150 题**，7 类（precise/synonym/symptom/detail/cross_document/hard/no_answer），3 级相关性标注，含 30 条无答案负例；难度维度覆盖单 chunk / 多 chunk / 多文档。

### 4.2 跑评测

```bash
cd knowledge
set -a && . ./.env && set +a && unset NO_PROXY no_proxy
export PYTHONPATH=".:retrieval_eval_ragas"
python -m pytest retrieval_eval_ragas/test_retrieval_eval.py -q
```

环境变量开关：

| 变量 | 作用 | 默认 |
|---|---|---|
| `EVAL_USE_RERANK` | 是否开精排 | 1 |
| `EVAL_USE_DIVERSITY` | 是否开文档级多样性 | 1 |
| `EVAL_USE_LLM_JUDGE` | 是否跑 LLM-judge（慢、费 API） | 0 |
| `EVAL_CASE_IDS` | 只跑指定 case（逗号分隔） | 全量 |
| `EVAL_REPORT_NAME` | 报告文件名（防覆盖） | retrieval_report |

### 4.3 指标

- **检索（ID 级，无 LLM）**：ragas `IDBasedContextPrecision/Recall`，覆盖向量路/标题路/合并候选/最终 top3/文档级五层。
- **排序（手写）**：hit@3 / mrr@3 / ndcg@3（ragas ID 指标不衡量排序位置）。
- **生成（LLM-judge）**：ContextRelevance / Faithfulness / AnswerRelevancy，评估模型用 `EVAL_MODEL`（跨家族）与生成模型分离。


---

## 5. 重构方向： LangGraph 节点架构

> 下面是节点图，作为后续重构目标，**不是当前实现**。思路是把现有直线服务拆成职责单一的节点，用 `state` 在节点间传递数据。

```mermaid
flowchart TD
    subgraph IMP["导入流程"]
        direction TB
        I0([START]) --> I1["node_entry<br/>文件类型判断"]
        I1 -->|PDF| I2["node_pdf_to_md<br/>PDF → Markdown"]
        I1 -->|MD| I3["node_md_img<br/>图片处理"]
        I1 -->|其它| IE([END])
        I2 --> I3
        I3 --> I4["node_document_split<br/>文档切割"]
        I4 --> I5["node_item_name_recognition<br/>主体识别"]
        I5 --> I6["node_bge_embedding<br/>向量化"]
        I6 --> I7["node_import_milvus<br/>向量入库"]
        I7 --> IE
    end
```

---

## 6. 已知局限 / TODO

- **拒答硬负例缺失**：no_answer 均为零词汇重叠的易负例，阈值 0.55 未在硬负例上校准。
- **数据样本单调**：markdown由于结构清晰特点，检索难度无法覆盖多样性。(目前考虑追加pdf格式文档)
- **检索和生成结构不够清晰**：考虑引入langgraph，对检索和生成进行更清晰的结构化处理。

---

## 7. 声明

- `data/crawl/` 的知识库原文版权归原站点所有，本仓库不提供；仅用于个人学习研究。
- `.env` 含密钥，不入库。
