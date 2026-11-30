# 检索评测总结报告

> 最后更新 2026-11-26。知识库 734 篇文档 / 1068 个 chunk；评测集 150 题（120 有答案 + 30 无答案）。
> 当前管线：向量 top10 + 标题 top5 → chunk_ids 去重 union → Qwen3-Reranker-8B 精排 → 文档多样性（默认关）→ 拒答阈值 0.55。
> 生成模型 `Qwen/Qwen3-32B`；评估（LLM-judge）模型 `deepseek-ai/DeepSeek-V4-Pro`（跨家族，避免自评偏差），llm_factory 配 `temperature=0.0, max_tokens=4096`。

---

## 1. 测试集信息

### 1.1 类别分布

| 类别 | 数量 | 描述 |
|---|---|---|
| synonym | 30 | 同义词/口语化查询（如"开机就重启"vs"反复重启"） |
| no_answer | 30 | 知识库无答案负例（如"怎么做红烧肉"） |
| symptom | 25 | 故障现象描述（如"电脑蓝屏"） |
| precise | 20 | 精确术语查询（如"如何进入BIOS"） |
| detail | 20 | 需要具体步骤的查询（如"ADSL宽带掉线怎么解决"） |
| cross_document | 15 | 答案跨多篇文档（如"XP下U盘没盘符怎么解决"） |
| hard | 10 | 困难查询（错误码、特定版本、易混淆问题） |
| **总计** | **150** | |

### 1.2 难度维度（与 category 正交）

| 维度 | 数量 | 占比 |
|---|---|---|
| 单文档单 chunk | 63 | 52.5% |
| 单文档多 chunk | 18 | 15.0% |
| 多文档 | 39 | 32.5% |
| 无答案 | 30 | 20.0% |
| 有答案 | 120 | 80.0% |

### 1.3 标注信息

| 字段 | 值 |
|---|---|
| 标注状态 | 已复核 34 / 待人工复核 116（77% AI 标注，未经人工确认） |
| 相关性等级 | 等级 3（强相关）176 次 / 等级 2（中等）11 次 / 等级 1（弱相关）0 次 |
| 文档覆盖度 | 123/734 篇（16.8%），约 83% 的文档从未被评测触及 |

### 1.4 数据集文件

- `datasets/retrieval_cases_150.json`：当前 150 题
- `datasets/retrieval_cases_150_backup.json`：重配比前备份
- `datasets/retrieval_cases_100.json`：前 100 题（重归类后）
- `datasets/retrieval_cases.json`：初版

---

## 2. 当前管线状态

| 层 | 配置 | 关键参数 |
|---|---|---|
| 向量召回 | `chroma_collection.similarity_search_by_vector` + sklearn cosine 重打分 | k=10 |
| 标题召回 | Jaccard（字符 + jieba 词）粗排 top50 → embedding 精排 top5 | rough_weight=0.4, fine_weight=0.6 |
| BM25 | **已移除**（评测中 bm25_only_hits=0，零增量） | — |
| 合并去重 | `chunk_ids` union（保留先出现者），不移除重复 chunk 的任何来源 | |
| 精排 | Qwen3-Reranker-8B（读 `settings.RERANK_MODEL`） | SiliconFlow API |
| 文档多样性 | **默认关**（实验一证明负收益）；若开则 sibling_ratio=0.95 | use_diversity=False |
| 拒答 | top-1 的 `pre_rerank_score`（cosine）< 0.55 则返回空 | rejection_similarity_threshold=0.55 |
| 缓存 | L1 EmbeddingLRU query→embedding + L2 FAISS IndexFlatIP query→results | dim=1024, threshold=0.95 |

---

## 3. 指标变化全景（按改动时间线）

### 3.0 初始状态

- 精排：bge-reranker-v2-m3（硬编码，非 settings）
- 多样性：开（sibling_ratio=0.95）
- BM25：关（use_bm25=False，但代码还在）
- rephrase：开（查询改写步骤）
- 数据集：150 题重配比后（52.5% 单文档单 chunk）

### 3.1 移除 rephrase

| 改动 | 原因 |
|---|---|
| 删掉 query rephrase 步骤 | 引入额外延迟且对召回/精排无正面贡献 |

效果：延迟下降，ID 指标基本持平。

### 3.2 修 rerank 模型 bug（bge → Qwen3-Reranker-8B）

| 改动 | 原因 |
|---|---|
| `retrial_service.py:29` 硬编码 `"Pro/BAAI/bge-reranker-v2-m3"` → `settings.RERANK_MODEL` | 代码 bug：不读 `.env`，始终用 bge |

效果：后续所有实验的 rerank 模型切换到 Qwen3-Reranker-8B，精排行为（分数分布、排序）可能不同。

### 3.3 移除 BM25

| 改动 | 原因 |
|---|---|
| 删掉 `_search_from_bm25` 方法、所有调用点、构造参数、评测里的 bm25 指标列 | BM25 始终默认关闭，评测中 title_only_hits=0 零增量 |

效果：管线从三路变两路（向量+标题），召回和排序指标 **完全不变**。

### 3.4 注释 LLM-judge（按需启用）

| 改动 | 原因 |
|---|---|
| 注释 `generate_answer` + ContextRelevance/Faithfulness/AnswerRelevancy 三个 judge 调用 | 单条 judge ~218s（LLM API 费时费钱），ID 指标对比阶段不需要 |

效果：评测只跑 ID 指标 + 排序指标，不调 LLM。需 judge 时用 `EVAL_USE_LLM_JUDGE=1` 重新启用。

### 3.5 实验二——精排开/关对比（150 题全量，Qwen3-Reranker-8B，多样性开）

报告：`reports/rerank_off.json` → `reports/rerank_on.json`

| 指标 | 精排关 | 精排开 | 变化 | 原因 |
|---|---|---|---|---|
| **hit@3** | 0.9833 | 0.9833 | **不变** | 精排不改变召回集合，只重新排序；miss 的 d18/h10 根因是元数据块压过答案块 |
| **mrr@3** | 0.9167 | 0.9069 | ↓ 0.98% | 排序微调 |
| **ndcg@3** | 0.8692 | 0.8774 | ↑ 0.94% | 精排把高相关 chunk 排更靠前 |
| **final_id_recall@3** | 0.8967 | 0.8939 | ≈ | |
| **document_id_recall@3** | 0.9653 | 0.9653 | **不变** | |
| **延迟 mean** | 3905ms | 4946ms | **+1041ms (+26.6%)** | 精排 API 调用耗时 |
| **延迟 p95** | 5768ms | 7118ms | +1350ms | |
| **no_answer top1 均值** | 0.4124 | 0.00015 | ↓ 99.96% | 精排把不相关文档分数压到 ~0 |
| **no_answer 误召回率 (阈值 0.5)** | 6.67% | 0% | 归零 | 同上 |

> ⚠️ 口径提醒：上面的 no_answer 误召回用的是精排后的 `similarity_score`。生产 `retrial()` 拒答 (`retrial_service.py:67`) 读的是 `pre_rerank_score`（cosine），不受精排影响。"精排让拒答变安全"只对 rerank 后分数成立；生产路径的拒答用 cosine 做阈值，需单独测 `pre_rerank_score` 分布才能下结论。

**结论**：精排对检索命中几乎零增益，核心价值在看 rerank 后分数的拒答安全（把无关文档分压到 ~0）。代价 +1s（+26.6%）延迟。

### 3.6 实验一——多样性开/关对比

#### 3.6a 150 题全量（ID 指标，精排开）

报告：`reports/rerank_on.json`（多样性开）→ `reports/div_off.json`（多样性关）

| 指标 | 多样性开 | 多样性关 | 变化 | 原因 |
|---|---|---|---|---|
| **hit@3** | 0.9833 | **1.0000** | ↑ 1.67% | 多样性关后 f04/h10 相关兄弟 chunk 回到 top3 |
| **final_id_recall@3** | 0.8939 | **0.9189** | ↑ 2.5pp | 同上——两个 miss 救回 |
| **final_id_precision@3** | 0.4389 | 0.4556 | ↑ | |
| **mrr@3** | 0.9069 | 0.9153 | ↑ | |
| **ndcg@3** | 0.8774 | 0.8909 | ↑ 1.35pp | |
| **document_id_recall@3** | 0.9653 | 0.9653 | **不变** | 多样性只在 chunk 层面作用 |

根因：0.95 兄弟比例规则 + 元数据块 bug——当同文档内元数据块（`_000`）排第一时，真正答案块被阈值卡掉。

#### 3.6b 10 题子集（LLM-judge，精排开）

报告：`reports/judge_div_on.json`（9/10，f13 因 judge 输出超长失败）→ `reports/judge_div_off.json`（10/10）

9 条共同 case 汇总：

| 指标 | 多样性开 | 多样性关 | 变化 |
|---|---|---|---|
| **faithfulness** | 0.9180 | 0.9370 | ↓ 1.9% |
| **answer_relevancy** | 0.7487 | 0.7588 | ↓ 1.0% |
| **context_relevance** | 1.0000 | 1.0000 | 不变（粒度太粗，区分不了 chunk 级替换） |
| **hit@3** | 0.7778 | **1.0000** | ↑ 22% |
| **final_id_recall@3** | 0.7222 | **0.8333** | ↑ 11pp |

分 case 关键差异：
- **f04（电池不耐用）**：多样性开时 0420_001（相关块）被挤出，recall 0.5→0；关后恢复。但 judge 分反而升了（噪音）。
- **h10（XP 蓝屏 0x0000008e）**：多样性开时 0073_002（答案块）被 0073_000（元数据块）压掉，recall 0.5→0，judge answer_relevancy 大降 0.945→0.581。
- **d18（Win8 高级启动）**：多样性开后 judge 分升了，但混杂——div_off 那次 rerank 刚好失败降级，div_on 那次成功，不能归因于多样性。

**结论**：多样性在当前配置下为负收益，用户已决定从管线中关闭（`use_diversity=False`），并从简历中删除相关描述。

### 3.7 实验三——top_k 消融（top2 vs top3，多样性关 + 精排开）

报告：`reports/top2_full_judge20.json`（150 题 ID + 20 题 Qwen3.6 judge）、`reports/top2_judge20_deepseek.json`（20 题 DeepSeek judge）、`reports/judge_fix_check.json`（4 条截断修复验证）。

#### 3.7a 全量 150 题 ID 指标

| top_k | recall | precision | hit | mrr | ndcg |
|---|---|---|---|---|---|
| **2** | 0.8422 | **0.6042** | 0.9583 | 0.9083 | 0.8600 |
| **3**（当前） | **0.9189** | 0.4556 | **0.9917** | 0.9194 | 0.8938 |

top2→top3：recall **+7.7pp**、hit **+3.3pp**（top2 漏 5 条，top3 漏 1 条），代价 precision **−15pp**。top2 的高 precision 是拿 recall 换的。

#### 3.7b 20 题 LLM-judge（top2，覆盖全 7 类）

评估模型演进：先用 `Qwen3.6-27B`（与生成同 Qwen 家族，且 max_tokens=1024 默认值导致 s03/f13/c09/c12 四条 Faithfulness 输出截断失败）；后改 `deepseek-ai/DeepSeek-V4-Pro`（跨家族）+ `max_tokens=4096`，**20/20 全通过、零截断**。

DeepSeek-V4-Pro judge20（top2）均值：

| 分组 | CR | F | A |
|---|---|---|---|
| 全部 (n=20) | 0.800 | 0.644 | 0.686 |
| **有答案 (n=17)** | 0.941 | **0.699** | 0.807 |
| 无答案 (n=3) | 0.000 | 0.333 | 0.000 |

逐 case（DeepSeek CR / F / A）：

| case | 类别 | CR | F | A |
|---|---|---|---|---|
| p03 | precise | 1.00 | 1.00 | 0.82 |
| p07 | precise | 1.00 | 0.92 | 0.76 |
| p01 | precise | 1.00 | 0.77 | 0.71 |
| s01 | synonym | 0.50 | 0.70 | 0.71 |
| s03 | synonym | 0.50 | 0.72 | 0.88 |
| s17 | synonym | 1.00 | 1.00 | 0.92 |
| s18 | synonym | 1.00 | 0.29 | 0.99 |
| f04 | symptom | 1.00 | 0.18 | 0.61 |
| f13 | symptom | 1.00 | 0.64 | 0.75 |
| f05 | symptom | 1.00 | 0.67 | 0.79 |
| d02 | detail | 1.00 | 0.80 | 0.85 |
| d18 | detail | 1.00 | 0.50 | 0.85 |
| d17 | detail | 1.00 | 0.80 | 0.98 |
| c09 | cross_document | 1.00 | 0.96 | 0.82 |
| c12 | cross_document | 1.00 | 0.76 | 0.86 |
| h10 | hard | 1.00 | 0.78 | 0.50 |
| h08 | hard | 1.00 | 0.40 | 0.92 |
| n18 | no_answer | 0.00 | 1.00 | 0.00 |
| n26 | no_answer | 0.00 | 0.00 | 0.00 |
| n01 | no_answer | 0.00 | 0.00 | 0.00 |

#### 3.7c 跨 judge 稳健性（DeepSeek-V4-Pro vs Qwen3.6-27B，16 条共同 case）

| 指标 | 平均绝对差 MAD | 最大差 | \|差\|≤0.1 占比 | 结论 |
|---|---|---|---|---|
| context_relevance | 0.016 | 0.25 (s01) | 15/16 | 很稳 |
| **answer_relevancy** | **0.028** | 0.07 (f05) | **16/16** | 最稳，最可信 |
| **faithfulness** | **0.262** | 1.00 (n01) | 6/16 | judge 敏感、分歧大 |

**核心结论**：换一个完全不同家族的 judge，CR/A 几乎不变（MAD<0.03），但 F 平均差 0.26、只有 6/16 条对得上。**A/CR 可作主指标；F 单 judge 不可尽信，下结论需配第二 judge 或人工核。**

#### 3.7d 关键 case

- **d18**（元数据块/切块 bug）：DeepSeek F=0.50 vs Qwen F=1.00——DeepSeek 看出答案只有一半有据，Qwen 漏判。跨家族 judge 更准。
- **n01**（无答案）：DeepSeek F=0.00 vs Qwen F=1.00——DeepSeek 正确判"答案在无关上下文里无依据"，Qwen 被自洽编造骗给满分。
- **h10**（top2 ID recall=0）：A=0.50 两 judge 都抓到（答案不相关），但 F=0.78 仍偏高——judge 盲区：LLM 拿错误上下文编出自洽答案时 F 会虚高，**选 top_k 不能只看 judge、须结合 ID recall**。
- **f04**：F=0.18，top2 召回不全（recall 上限 0.5，0381_000 不在候选池）→ LLM 只能编。

#### 3.7e 结论

1. **生产维持 top3**：top2 precision 高（0.60）但 recall 低（0.84），有答案 F 仅 0.699（欠检索→幻觉）；top3 recall 0.919 更稳。
2. **自评偏差已消除**：同模型（32B 评 32B）F 虚高 0.92+；分离 judge 后降到 ~0.70，且两个分离 judge 的 F 均值接近（0.699 vs 0.716），说明家族间无系统性偏袒。
3. **top_k 只救"池里有但排得低"**（h10 靠 top5 救回），**救不了"池里根本没有"**（f04 的 0381_000）。

---

## 4. 评测报告存档

| 文件 | 实验 | 条数 | 日期 |
|---|---|---|---|
| `retrieval_report_baseline.json` | 初始基线（bge 精排+多样性开） | 150 | 11/13 |
| `retrieval_report_current.json` | 修 rerank bug 后（Qwen3 精排+多样性开） | 150 | 11/13 |
| `retrieval_report.json` | 中间跑 | 150 | 11/16 |
| `rerank_off.json` | 实验二：精排关 | 150 | 11/23 |
| `rerank_on.json` | 实验二：精排开（= 多样性开） | 150 | 11/23 |
| `div_off.json` | 实验一：多样性关 | 150 | 11/23 |
| `judge_div_off.json` | 实验一 judge：多样性关 | 10 | 11/23 |
| `judge_div_on.json` | 实验一 judge：多样性开（f13 失败） | 9 | 11/23 |
| `judge_smoke.json` | judge 冒烟测试 | 1 | 11/23 |
| `judge_speed_test.json` | judge 速度测试 | 1 | 11/23 |
| `llm_rerank_report.json` | LLM rerank 离线评测（实验性） | — | 11/13 |
| `topk_judge_5case.json` | top2/3/5 judge（5 条，**同模型自评，分数不可信，仅存档**） | 5 | 11/24 |
| `top2_full_judge20.json` | 实验三：150 题 top2/top3 ID + 20 题 judge（Qwen3.6-27B，4 条截断） | 150+20 | 11/26 |
| `top2_judge20_deepseek.json` | 实验三：20 题 top2 judge（DeepSeek-V4-Pro，跨家族，20/20） | 20 | 11/26 |
| `judge_fix_check.json` | max_tokens=4096 截断修复验证（s03/f13/c09/c12，DeepSeek，top3） | 4 | 11/26 |

---

## 5. 跑评测命令

```bash
cd /Users/jingcenzan/PycharmProjects/PythonProject2/backend/knowledge
set -a && . ./.env && set +a && unset NO_PROXY no_proxy
export PYTHONPATH=".:retrieval_eval_ragas"
PY=/Users/jingcenzan/.conda/envs/mutil_agent/bin/python

# 基础跑：150 题全量，精排开，多样性关，无 LLM judge
$PY -m pytest retrieval_eval_ragas/test_retrieval_eval.py -q

# 关精排
EVAL_USE_RERANK=0 $PY -m pytest retrieval_eval_ragas/test_retrieval_eval.py -q

# 开 LLM judge（慢，单条 ~218s）
EVAL_USE_LLM_JUDGE=1 $PY -m pytest retrieval_eval_ragas/test_retrieval_eval.py -q

# 只跑指定 case
EVAL_CASE_IDS=c09,c12,d02,d03,d17,d18,f04,f13,h10,p03 $PY -m pytest \
  retrieval_eval_ragas/test_retrieval_eval.py -q

# 指定报告文件名（默认 retrieval_report.json，小心覆盖）
EVAL_REPORT_NAME=my_experiment $PY -m pytest retrieval_eval_ragas/test_retrieval_eval.py -q

# 防休眠（长时间跑 judge 时会话可能被系统杀掉）
caffeinate -i $PY -m pytest retrieval_eval_ragas/test_retrieval_eval.py -q
```

报告输出到 `retrieval_eval_ragas/reports/<EVAL_REPORT_NAME>.json`，多次跑会覆盖，记得 `cp` 备份。

---

## 6. 数据集设计报告：现存缺陷

### 6.1 等级 1（弱相关）从未被使用 —— 3 级标注实际是 2 级
`relevance_judgments` 里只有等级 2（11 次）和等级 3（176 次），等级 1 出现 0 次。nDCG 的"弱相关"档从未被考验，等于 nDCG 只在"强相关/不相关"两档上有效。

### 6.2 标注 77% 仍是"待人工复核"
`annotation_status`：待人工复核 116 / 已复核 34。ground truth 大部分由 AI 生成、未经人工确认。历史上 a08/a15/h10 就错过，评测结论可信度依赖这套未核对的标注。

### 6.3 无答案题全是"完全跑题"型易负例，缺"硬负例"
30 条 no_answer 都是"怎么做红烧肉""考研报名流程"这类与知识库零词汇重叠的题。缺：
- 领域内不可答（问 Win11/新机型，库内只到 Win8/XP）
- 词汇重叠但答案不存在（query 与库内文档大量共词，但真实答案不在库中）

拒答阈值 0.55 只在易负例上校准过（no_answer top1 max=0.075），上线后可能被硬负例打穿。

### 6.4 文档覆盖度仅 123/734（16.8%）
约 83% 的文档从未被评测触及。若被覆盖的 123 篇恰好是"容易召回的 FAQ 型"文档，则整体指标系统性偏乐观。

### 6.5 多文档题多是"两个独立子问题拼接"，非真跨文档推理
39 条多文档题里大量是"X 和 Y 分别怎么解决/操作"这种并列双问（p02/p03/s01/s03...）。考的是"两次独立检索各自命中"，不是"综合两篇文档才能推出答案"的真推理。

### 6.6 category 与检索难度正交，标签已失真
category 描述的是"查询措辞"（precise/synonym/symptom），与"检索难度"（单chunk/多chunk/多文档）正交。重配比后 precise 类里混进了多文档题。建议新增 `difficulty` 字段单独切片。

### 6.7 单文档单 chunk 仍占 52.5%
半数以上是"一击命中"型。与知识库 FAQ 形态有关，但意味着当前 hit@3 里相当一部分是"送分题"，真实困难场景的代表性不足。

### 6.8 缺"理想答案文本"，无法做生成端评测
只有 `relevant_chunk_ids`，没有 gold answer 文本。只能测检索，测不了生成（faithfulness/正确性）。若后续要对 RAG 全链路评测，需补答案字段。

### 6.9 切块缺陷与检索缺陷耦合，难以归因
d18 这类 miss 的根因是 chunking（小节标题被切进上一块），但评测只反映"最终没召回"，无法区分"检索排序问题"还是"切块边界问题"。

---

## 7. 为什么不加 BM25

### 7.1 实测增量 ≈ 0
`bm25_only_hits = 1/150`（0.67%，唯一的一次独有命中），最终 hit@3/recall/mrr 全部与不开时逐项相等。

### 7.2 救不了真正的瓶颈
仅有的 2 条 miss（d18/h10）根因是元数据块压过答案块，BM25 反而给元数据块打更高分（h10 里 BM25 top-1 就是元数据块 0073_000），雪上加霜。

### 7.3 词面召回这条路已经到底
标题路 jaccard 的 title_only=2 次，BM25 的 bm25_only=1 次，两者加起来独有命中 3/184 ≈ 1.6%。多一路召回换不回真正的增量。

### 7.4 维护代价不划算
索引构建 1.17s、每查询多一次分词、BM25 分数无界（会污染生产拒答逻辑里 `pre_rerank_score` 的语义）。已从管线完全移除。

---

## 8. 为什么不采用 RRF（Reciprocal Rank Fusion）

### 8.1 已有更强融合器
Qwen3-Reranker-8B 是 cross-encoder，把 query 和每个候选拼接喂 transformer 重新打分——信息量远超 RRF 的"排名倒数求和"。RRF 是没 reranker 时的穷人版方案。

### 8.2 架构里没有 RRF 的插入点
多路合并用的是 `chunk_ids` 去重 union，不做多路分数相加，而是合并后交给精排统一打分。RRF 融合的是"分数"，这里没有要融合的分数。

### 8.3 三路召回重叠度极高
重叠 130~167，向量独有才 12~15。即使硬插 RRF 换不出新候选，最终 rerank 结果不变。
