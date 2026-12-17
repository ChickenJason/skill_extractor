# TRF 辅助技能跨度抽取（TRF Inference）

TRF 基线从已标注的示例语料中提取一组相关词（TRF）。对每个目标句，程序先找相似的示例句，再给每条示例匹配 TRF。模型据此推断目标句的相关词，最后用 `<skill>...</skill>` 标出原句中的技能。**只有第 3 阶段的回答决定最终跨度。**

- **查看抽取结果**时，按 `idx` 读取 `predictions.jsonl` 中的 `prediction`。先区分“没有技能”和“没有有效结果”。前者是 `{"has_skill":false,"spans":[]}`，后者是 `null`。
- **复核某一句**时，在 `statuses.jsonl` 查看状态，在 `process.jsonl` 查看入选示例、匹配的 TRF、三次回答和解析记录。对应的三段提示词保存在 `prompts.jsonl`。

[运行参数](#11-运行入口与全局参数) · [词表生成](#12-从自标注决策提取-trf-词表) · [示例排序](#15-检索近邻与重排示例) · [三阶段对话](#17-三阶段对话) · [离线预览](#21-离线预览) · [并发推理](#并发推理) · [断点恢复](#23-断点恢复) · [历史统计](#3-历史运行示例)

## 总体流程结构

```text
示例句子 + 自我标注器的 selected/decisions.jsonl
        │
        ├─ extract_trf.py → trf.json → embed_trfs.py       TRF 词表和词向量
        │
        └─ 示例句子、目标句子 → embed_sentences.py         句子向量
                    │
                    ▼
demo_retrieval/     直接检索或复用快照，默认 50 条近邻 → 16 条示例
        │
        ▼
trf_inference/core.py + TRF 向量 → 每条入选示例匹配前 5 个 TRF
        │
        ▼
prompts/records.json     固定目标句、示例、匹配结果和三段提示词
        │
        ├─ preview.py    离线预览到此结束
        ▼
AskQwen_trf.py           Stage 1 技能初判 → Stage 2 推断 TRF → Stage 3 标注原句
        │
        ▼
skill_spans.py           校验标签和原文，生成零基字符区间
        │
        ▼
attempts.jsonl           每句每次尝试追加一行，保留失败和重试
        │
        ▼
inference_outputs.py     按 idx 导出预测、提示词、状态、过程和汇总
```

下文命令在项目根目录执行。`skill-annotations` 是示例使用的自标注运行 ID，`trf-demo` 是另建的推理运行 ID。初次使用先按第 1.2～1.3 节准备输入，再按[第 2 节](#2-离线预览与在线运行)预览或运行。已有兼容的词表、向量和检索快照时，可直接从第 2 节开始。

## 1. TRF 推理主流程

### 1.1 运行入口与全局参数

**[scripts/trf_inference/run.ps1](../scripts/trf_inference/run.ps1)**、**[code/trf_inference/runner.py](../code/trf_inference/runner.py)**、**[code/common/inference_lifecycle.py](../code/common/inference_lifecycle.py)**

#### Input

| 用途 | PowerShell 参数 | Python 参数 | 要求或默认值 |
| --- | --- | --- | --- |
| 本次推理 | `-RunId` | `--run-id` | 必填。新运行使用未占用的名称 |
| 目标句子 | `-TestSet` | `--test-set` | 新建运行与预览必填，恢复时可省略 |
| TRF 词表与向量 | `-TrfInput`、`-TrfEmbeddings` | `--trf-input`、`--trf-embeddings` | 新建运行与预览必填，恢复时可省略 |
| 直接检索 | `-ExampleSet`、`-Decisions` | `--example-set`、`--decisions` | 显式提供示例句子和对应的完整自标注决策 |
| 复用快照 | `-RetrievalInput` | `--retrieval-input` | 指向已有的公共检索目录，与直接检索二选一 |
| 指定句子向量 | `-DemoEmbeddings`、`-QueryEmbeddings` | `--demo-embeddings`、`--query-embeddings` | 仅直接检索时可用，默认按 JSON 文件名查找 |
| 指定跨度审计 | `-UncertaintyAudit` | `--uncertainty-audit` | 仅直接检索且按跨度集合评分时可用 |
| 近邻数、示例数 | `-Neighbors`、`-Examples` | `--neighbors`、`--examples` | 直接检索默认 50、16。快照模式沿用保存值 |
| 示例排序 | `-RankingRule` | `--ranking-rule` | 默认 `exact_votes`，另可选 `span_f1`、`span_jaccard` |
| 每条示例的 TRF 数 | `-TrfTopK` | `--trf-top-k` | 默认 5，独立于公共检索参数 |
| 推理句数 | `-Limit` | `--limit` | 按 `idx` 升序取前 N 句，省略时处理全部 |
| 模型配置、模型名 | `-Config`、`-Model` | `--config`、`--model` | 默认使用 [self_annotator_qwen.json](../config/self_annotator_qwen.json)，可单独覆盖模型名 |
| 并发与恢复 | `-Workers`、`-Resume` | `--workers`、`--resume` | 默认串行，用原 Run ID 恢复时可以调整并发数 |
| 关闭进度 | `-NoProgress` | `--no-progress` | 隐藏标准错误流中的进度，标准输出保留 JSON 摘要 |

`-PythonExecutable` 可指定 PowerShell 脚本调用的解释器，默认为 `python`。在线运行的近邻数、示例数、每例 TRF 数、并发数和指定的句数限制均使用正整数。

#### Process

- PowerShell 将参数转发给 `runner.py`。公共流程读取配置，解析服务商，调用 TRF 分支加载数据、生成提示词，再按句调度模型请求。
- 基线复用自标注配置中的模型和部分生成参数。每句只执行一条三阶段对话，温度固定为 `0.0`，不使用自标注的五次采样或投票。默认配置展开后的主要参数如下。

```text
model.name=qwen3.7-plus-2026-05-26
model.enable_thinking=false
model.structured_output=true
response_format.type=json_object
generation.temperature=0.0
generation.max_tokens=1024
generation.timeout_seconds=120
generation.max_retries=5
```

- 每阶段的输出上限、超时与尝试次数来自 `generation`。默认每阶段最多尝试 5 次，含首次。基线使用 JSON 对象模式，选择 GPT 配置也不会套用自标注器的单字段严格 Schema。
- 服务商由配置决定。Qwen 读取 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。OpenAI 读取 `OPENAI_API_KEY`，可选的 `OPENAI_BASE_URL` 默认是 `https://api.openai.com/v1`。仅改 `-Model` 不会切换服务商。离线预览不读取模型凭据。

#### Output

正式运行写入 `output/trf_inference/<run-id>/`，预览单独写入 `output/trf_inference/.previews/<run-id>/`。已有目录不会被新运行覆盖。下文推理阶段使用的输出短路径均相对于对应运行目录。

### 1.2 从自标注决策提取 TRF 词表

**[code/extract_trf.py](../code/extract_trf.py)**、**[code/self_annotator/records.py](../code/self_annotator/records.py)**

#### Input

- 默认示例集为 [skill_sentences.json](../data/raw/skill_sentences.json)，共 326 句。换用其他示例集时，`--input` 必须指向自标注时使用的原文件。
- `--run-id skill-annotations` 对应 `output/self_annotator/skill-annotations/selected/decisions.jsonl`。需要[自我标注器](self_annotator.md)的完整决策和清单，`annotations.json` 缺少未入选记录及字符边界依据。
- 来源状态须为 `completed` 或 `completed_with_errors`。程序核对决策摘要、数据集标识、输入文件 SHA-256、`idx`、原句、状态和跨度。每个输入 `idx` 必须恰好有一条决策。只标了前 10 句的运行无法覆盖 326 句的完整示例集。

#### Process

1. **确定统计语料。** `accepted` 为正例，`negative` 为负例。`unsolved` 和 `abstained` 只计入排除数量，不参与词频、句频和互信息计算。
2. **收集候选词。** 按字面空格切分，保留原始字符区间。执行 Unicode `casefold` 并去掉词两端的 Unicode 标点，跳过空词。例如 `(SKILL?),` 规范化为 `skill`。只要某个词在正例中与已接受跨度有字符重叠，就可进入候选词表。
3. **统计整句中的出现情况。** 对已纳入的正负例和其中的正例分别计数。词频计算每次出现，句频按每句至多一次计算。候选词一旦确定，统计范围覆盖整句，包括技能标签以外的同名词。
4. **筛选正相关词。** 默认至少出现在 2 个正例句中（`--min-positive-documents 2`）。全部词频与正例词频的比值必须严格小于 `--rho 3.0`，提升度 `lift` 必须严格大于 1。
5. **排序。** 用“句中是否有该词”和“句子是否为正例”的 2×2 列联表计算互信息，取自然对数，忽略计数为零的格子。按互信息降序、词的字典序升序排列，最多保留 `--num-per-domain 40` 个词。

```text
frequency_ratio = 正负例中的总出现次数 / 正例中的出现次数
lift            = (含该词的正例句数 / 含该词的总句数) / (正例句数 / 正负例总句数)
MI              = Σ p(x,y) × ln[p(x,y) / (p(x) × p(y))]
```

以[归档实验](#3-历史运行示例)中的 `english` 为例。这个词在 15 个正例句中出现 17 次，负例中未出现。词频比为 `17/17 = 1`，提升度为 `(15/15) / (231/314) ≈ 1.3593`，互信息约为 `0.01509`，排名第 1。

```powershell
# 仅在缺少完整决策时执行下一行。它会在线标注全部 326 句
.\scripts\self_annotator\run.ps1 -RunId skill-annotations -InputPath .\data\raw\skill_sentences.json

# 已有完整决策时从这里开始，使用对应的运行 ID 离线提取词表
python .\code\extract_trf.py --run-id skill-annotations --input data/raw/skill_sentences.json
```

#### Output

默认生成 `output/TRF/skill-annotations/trf.json`。文件包含 `schema_version=5`、`mode=trf`、来源和摘要 `inputs`、提取参数 `parameters`、语料统计 `corpus` 以及有序词表 `trfs`。每个词保存 `rank`、`word`、词频、句频、词频比、提升度和互信息。目标文件已存在时需另选 `--output` 路径。

### 1.3 句子与 TRF 向量化

**[embed_sentences.py](../code/embedding/embed_sentences.py)**、**[embed_trfs.py](../code/embedding/embed_trfs.py)**、**[context_embedding.py](../code/embedding/context_embedding.py)**

#### Input

分别准备示例集、测试集及第 1.2 节的 TRF 词表。若示例集和测试集为同一份 `skill_sentences.json`，两边共用同一份句子向量。下文用这一设置复核检索过程。同集示例便于核对流程，评估泛化能力时应另选独立测试集。

#### Process

- 句子按唯一整数 `idx` 升序排列。TRF 按 `rank` 升序排列，排名从 1 开始且连续，`word` 必须非空、互不重复。
- 向量化脚本使用 `qwen3.7-text-embedding`，每批最多 20 条，每条返回 1,536 维向量。按响应中的索引还原顺序，检查数量、索引、维度和数值，全部成功后写入 PKL。
- 生成向量需要 DashScope 凭据。已有与输入内容一致的向量时可跳过对应命令。PKL 只保存键和向量，改过句子但沿用相同文件名与 `idx` 时，应重新生成。需要保留旧文件时用 `--output` 指定新路径。

```powershell
# 仅在缺少对应向量或输入发生变化时执行
python .\code\embedding\embed_sentences.py --input data/raw/skill_sentences.json
python .\code\embedding\embed_trfs.py --input output/TRF/skill-annotations/trf.json
```

#### Output

| 文件（位于 `output/context_embeddings/`） | 键 | 用途 |
| --- | --- | --- |
| `skill_sentences.pkl` | 整数 `idx` | 由句子 JSON 文件名确定，供句间检索和示例匹配 TRF 使用 |
| `skill-annotations_trf.pkl` | 字符串 `word` | 由词表所在目录名加 `_trf` 确定，用于匹配示例和词 |

换用 [synthetic_jd_sentences_100.json](../data/raw/synthetic_jd_sentences_100.json) 作为测试集时，还需为它生成 `synthetic_jd_sentences_100.pkl`。若快照已经生成，推理直接读取快照中的示例向量。

### 1.4 加载与对齐推理输入

**[trf_inference/runner.py](../code/trf_inference/runner.py)**、**[demo_retrieval/runtime.py](../code/demo_retrieval/runtime.py)**、**[demo_retrieval/core.py](../code/demo_retrieval/core.py)**、**[snapshot.py](../code/demo_retrieval/snapshot.py)**

#### Input

| 输入方式 | 必填数据参数 | 适用场景 |
| --- | --- | --- |
| 直接检索 | `--example-set`、`--test-set`、`--decisions`、`--trf-input`、`--trf-embeddings` | 从示例和向量重新检索，或比较不同排序规则 |
| 快照检索 | `--retrieval-input`、`--test-set`、`--trf-input`、`--trf-embeddings` | 与 Helpfulness 复用同一批示例，或固定示例后调整每例匹配的 TRF 数 |

TRF 直接检索要求明确指定决策文件。`--retrieval-input` 接受[公共检索快照](demo_retrieval.md)的目录，不能同时传 `--example-set`、`--decisions`、`--demo-embeddings`、`--query-embeddings` 或 `--uncertainty-audit`。

#### Process

- **共同检查。** 测试集按 `idx` 排序，只保留唯一整数 `idx` 与非空 `sentence`，丢弃人工标签等其他字段。原句中不能含预留的 `<skill>` 或 `</skill>`。词向量的键必须与 TRF 词表完全一致，维度与句向量一致。
- **直接检索。** 加载示例集和决策，逐句核对 `idx`、原句和接受的字符跨度。先检查两份句子向量是否覆盖各自的完整数据集，再把 `accepted` 与 `negative` 放入示例池。缺键、多键、非有限值、零向量或维度不一致都会报错。所有向量按 L2 范数归一化。
- **快照检索。** 从 `manifest.json`、`records.json`、`selected_vectors.json` 读取参数、近邻与入选示例、入选示例的单位向量。核对完整测试集的 `idx` 和原句、示例顺序、伪标注、向量覆盖和维度。省略的排序规则、近邻数和示例数沿用快照，显式冲突时报错。
- **查询范围。** `--limit N` 选取按 `idx` 排序的前 N 句。直接模式只为选中的查询计算近邻。快照模式先核对完整测试集，再选取要生成提示词的查询。

#### Output

两种方式都得到 `queries`、按目标 `idx` 索引的检索证据 `by_idx`、示例向量 `demo_vectors`、按排名排列的 `trf_words`、词向量 `trf_vectors` 及有效参数和路径。直接检索按下一节计算 `by_idx`，复用快照时直接进入[示例与 TRF 匹配](#16-为示例匹配-trf)。

### 1.5 检索近邻与重排示例

**[demo_retrieval/ranking.py](../code/demo_retrieval/ranking.py)**、**[demo_retrieval/cli.py](../code/demo_retrieval/cli.py)**

#### Input

直接检索使用目标句向量、合格示例的句向量和自标注决策。选择 `span_f1` 或 `span_jaccard` 时，还需同一自标注运行的 `aggregated/uncertainty_audit.jsonl`。程序从 `--decisions` 所在的运行目录自动定位，也可传入摘要相同的副本。`exact_votes` 不接受额外的审计文件。

#### Process

**第一轮按语义相似度取近邻。** 若两个数据集排序后的 `idx` 和原句完全相同，排除与目标句同 `idx` 的示例。不同数据集只排除 `idx` 和原句都相同的示例。对剩余示例计算单位向量点积，即余弦相似度。按相似度降序、`idx` 升序取前 `neighbors` 条，默认 50 条。

**第二轮按自标注一致性重排。** 只在上述近邻中排序，先比较一致性分数，再比较余弦相似度，最后按 `idx` 从小到大打破平局。取前 `examples` 条，默认 16 条。候选不足时保留实际数量。

| 排序规则 | 正例与负例怎样计分 |
| --- | --- |
| `exact_votes`（默认） | 正例取 `accepted_span_details` 中各保留跨度的 `exact_votes` 算术平均值。负例直接取 `no_skill_votes` |
| `span_f1` | 对每次有效回答的完整跨度集合和最终集合计算 F1，得分之和除以全部回答数 |
| `span_jaccard` | 对相同的两组跨度计算交并比，得分之和除以全部回答数 |

集合按包含字符位置的 `label_id` 比较。设 $A_i$ 是第 $i$ 次有效回答的跨度集合，$F$ 是最终保留集合，负例的 $F$ 为空集。$V$ 和 $I$ 分别为有效和无效回答数。

$$
f_{F1}(A_i,F)=\frac{2|A_i\cap F|}{|A_i|+|F|},\qquad
f_J(A_i,F)=\frac{|A_i\cap F|}{|A_i\cup F|},\qquad
S=\frac{\sum_{i=1}^{V} f(A_i,F)}{V+I}
$$

当两集合都为空时，两种单次得分均定义为 1。只有一个为空时得 0。无效回答按 0 分计入分母。这里逐次比较回答与最终决策，不能直接用审计文件里的回答间平均 Jaccard 代替。

**用同一批归档决策比较三种分数**

| 示例 | 五次自标注与最终决策的关系 | `exact_votes` | `span_f1` | `span_jaccard` |
| --- | --- | ---: | ---: | ---: |
| `idx=49`，正例 | 最终保留 `analyze them` 和 `actionable insights`。3 次两者都标出，2 次只标出后者 | `(3+5)/2 = 4` | `(3+2×2/3)/5 ≈ 0.8667` | `(3+2×1/2)/5 = 0.8` |
| `idx=150`，负例 | 4 次标为空集，1 次标出非空集合 | `4` | `4/5 = 0.8` | `4/5 = 0.8` |

#### Output

`nearest` 保存按相似度排序的近邻，`demonstrations` 保存重排后真正入选的示例。以[归档查询](#3-历史运行示例) `idx=1` 为例，排序规则为 `span_f1`。第 7 条近邻没有进入最终的 16 条示例。

| 示例 `idx` | 近邻排名 | 与目标句的余弦相似度 | 一致性分数 | 最终排名 |
| ---: | ---: | ---: | ---: | ---: |
| 103 | 1 | 0.579742 | 1.000000 | 1 |
| 100 | 7 | 0.453639 | 0.866667 | 未入选 |
| 198 | 8 | 0.453205 | 1.000000 | 7 |

### 1.6 为示例匹配 TRF

**[code/trf_inference/core.py](../code/trf_inference/core.py)**

#### Input

使用每条入选示例的**自身句向量**、全部 TRF 词向量、词表排名和 `trf_top_k`。目标句向量已经用于找近邻，这一步的比较对象换成了示例句和词。

#### Process

1. 对每条入选示例，逐词计算示例向量与 TRF 向量的余弦相似度。
2. 按相似度降序、原词表排名升序、词名升序排列，取前 `trf_top_k` 个，默认 5 个。词表不足时取全部可用词。
3. 从公共检索结果复制示例编号、原句、决策状态、相似度和一致性信息，去掉伪标注。只给 `demonstrations` 添加 `trfs`，不改写共享快照。

#### Output

每条入选示例在 `retrieval.demonstrations[].trfs` 中保存词名及相似度。归档查询 `idx=1` 的首个示例为 `idx=103`，它与目标句的相似度是 `0.579742`。下表则是**示例 103 与各个 TRF 词**的相似度。

| 排名 | 词 | 余弦相似度 |
| ---: | --- | ---: |
| 1 | responsibilities | 0.429823 |
| 2 | skills | 0.384012 |
| 3 | requirements | 0.368221 |
| 4 | leadership | 0.366542 |
| 5 | agile | 0.362555 |

### 1.7 三阶段对话

**[core.py](../code/trf_inference/core.py)**、**[AskQwen_trf.py](../code/trf_inference/AskQwen_trf.py)**、**[skill_prompts.py](../code/common/skill_prompts.py)**

#### Input

`build_prompts()` 用目标句和入选示例一次性生成三段用户提示词。每个目标句都有独立的对话历史。以下示例沿用 [自我标注器说明](self_annotator.md) 中的同一句话，三次模型回答来自 `TRF-f1-1215` 归档。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive ."
}
```

#### Process

| 阶段 | 本次请求中的消息 | 任务 |
| --- | --- | --- |
| Stage 1 | 1 条，当前用户提示词 | 初判技能词。没有技能时返回 `has_skill=false` 和空 `skills` |
| Stage 2 | 3 条，第 1 轮问答加当前提示词 | 根据示例原句与匹配的 TRF 词名，推断目标句可能相关的 TRF，可返回空列表 |
| Stage 3 | 5 条，前两轮问答加当前提示词 | 结合前文，在完整目标句中插入技能标签 |

Stage 2 不发送示例的伪标注、人工标签、相似度、票数或评分。没有示例时，提示词会明确写入 `No examples are available.`。前两次回答以原始正文加入对话，基线不单独校验这两次回答的 JSON 结构。任一阶段发生请求错误时，该句停止执行。

Stage 3 要求保留表达技能对象、领域、工具和方法所必需的限定词，排除只表达经验、熟练程度或任职要求的外围措辞。例如 `Experience in project planning is required.` 可标为 `Experience in <skill>project planning</skill> is required.`。

<details>
<summary>查看三段实际提示词（为阅读换行，Stage 2 只展示第一条例句）</summary>

**Stage 1**

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List
each possible skill term, or represent None with has_skill=false and skills=[]. Return only a
JSON object with boolean has_skill and string-list skills. If has_skill=true, skills must be
nonempty.
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

**Stage 2**

```text
TRFs are corpus-level terms related to Skill extraction. Based on the example sentences and
their vector-matched TRFs, infer relevant TRFs for the target sentence. These TRFs are
retrieval cues, not verified Skill spans or ground-truth annotations. Return only a JSON
object: {"trfs": ["term", ...]}. An empty list is allowed.
Target sentence: "Work in a way that is patient-centred and inclusive ."
Example 1: "You enjoy providing the best possible service demonstrating persistence patience and attentiveness ."
TRFs: ["responsibilities", "skills", "requirements", "leadership", "agile"]
```

**Stage 3**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience,
proficiency, and job requirements. Use these cues together with the sentence context to
distinguish peripheral wording from the skill concept itself. Retain words needed to specify
the skill's object, domain, tool, or method; exclude wording that only describes experience,
degree of proficiency, or requirements. For example, in experience in project planning, mark
project planning. TRFs are auxiliary cues, not verified skill boundaries.
Using the earlier Skill-term assessment and inferred TRFs, mark only Skill spans in the
target sentence. Copy the target sentence character for character and only insert <skill>
immediately before each Skill span and </skill> immediately after it. Preserve every space,
punctuation mark, letter case, and other character exactly; do not rewrite or infer text.
Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no
Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and
confirm the result is identical to the target sentence. Return only a JSON object with
exactly one field, annotated_sentence, and no explanation. Positive example:
{"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example:
{"annotated_sentence":"No explicit skill ."}.
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

</details>

#### Output

`prompts/records.json` 中每条记录包含 `idx`、`sentence`、`retrieval` 和 `prompts`。以下按阶段展示 `process.jsonl` 中三次响应的 `content` 解码结果，排版已压缩。

**Stage 1 返回候选技能词。**

```json
{"has_skill":true,"skills":["patient-centred","inclusive"]}
```

**Stage 2 返回目标句的 TRF 线索。**

```json
{"trfs":["skills","responsibilities","leadership","management","communication"]}
```

**Stage 3 返回带标签的完整原句。**

```json
{"annotated_sentence":"Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

本例中，Stage 2 给出的 `leadership` 等词没有出现在原句里。最终保留的是原句里的 `patient-centred` 和 `inclusive`。这也说明 TRF 可以帮助判断语境，但不能直接当作技能跨度。

### 1.8 校验技能标签与字符跨度

**[code/common/skill_spans.py](../code/common/skill_spans.py)**、**[code/self_annotator/parse_answers.py](../code/self_annotator/parse_answers.py)**

#### Input

解析器接收原始目标句和 Stage 3 的回答正文。`parsed.stage1`、`parsed.stage2` 保持 `null`，前两次回答保存在 `responses` 中，不进入最终预测。

#### Process

1. 直接解析完整 JSON。对象必须且只能有一个字符串字段 `annotated_sentence`。Markdown 代码块、附带解释或额外字段都会导致解析失败。
2. 扫描 `<skill>` 和 `</skill>`，拒绝空白跨度、标签嵌套、重叠、未配对或未闭合的标签。
3. 去掉标签后若与原句逐字符一致，记为 `exact`。每个跨度按 Python 字符串的零基半开区间 `[start, end)` 定位，满足 `sentence[start:end] == text`。
4. 若文本不一致，只允许代码列出的少数等长乱码替换，例如原句的 `\u0095` 被模型写成 `•`。差异必须位于标签外，标签内至少有一个技能，且整组技能能按顺序、无重叠地唯一映射回原句。通过后记为 `projected`，保存替换位置及前后字符。
5. 普通改写、增删字符、改动标签内的文字、歧义映射或改写无技能句都会触发 `format_error`。原句含两次同名技能时，只要能精确还原，两个位置都保留。例如 `SQL and SQL` 两处均标记时得到 `[0, 3)` 和 `[8, 11)`。将 `and` 改为 `&` 则失败。

#### Output

第 1.7 节的回答在 `predictions.jsonl` 中对应以下记录。文件实际每句占一行。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive .",
  "prediction": {
    "has_skill": true,
    "spans": [
      {"text": "patient-centred", "start": 22, "end": 37},
      {"text": "inclusive", "start": 42, "end": 51}
    ]
  }
}
```

本句 `process.jsonl` 中的 `parsed.stage3` 还包含 `"reconstruction":{"status":"exact","replacements":[]}`。若没有技能，Stage 3 应原样返回完整原句，输出 `has_skill=false` 和空列表。预测中的 `has_skill` 是布尔值。

### 1.9 导出逐句结果与汇总

**[inference_outputs.py](../code/common/inference_outputs.py)**、**[run_contract.py](../code/common/run_contract.py)**

#### Input

`prompts/records.json` 固定本次查询、检索证据和三段用户提示词。`attempts.jsonl` 按完成顺序保存每次整句尝试。导出时以每个 `idx` 的最新一条尝试为准。

#### Process

主线程在正常结束或安全中断时按 `idx` 升序生成四份对齐的 JSONL。每个选中的查询在四份文件中都各有一行。运行中这些文件可能尚未生成或仍是上一次的内容，应查看终端或 `attempts.jsonl`。

| `statuses.jsonl` 中的状态 | 含义 | `prediction` | 续跑行为 |
| --- | --- | --- | --- |
| `complete` | 三次请求成功，Stage 3 解析通过 | 含跨度的正例或空跨度的负例 | 校验后跳过 |
| `request_error` | 某阶段请求失败，保留此前已返回的响应 | `null` | 从 Stage 1 重试 |
| `format_error` | 已取得 Stage 3 回答，但 JSON、标签或原文校验失败 | `null` | 从 Stage 1 重试 |
| `pending` | 没有已提交的整句尝试 | `null` | 从 Stage 1 开始 |

若正常结束时所有查询均为 `complete`，清单状态为 `completed`。仍有失败时为 `completed_with_errors`，Python 入口返回非零退出码，PowerShell 随之报错。先查逐句状态与错误信息，再决定是否恢复。

#### Output

```text
output/trf_inference/<run-id>/
├── prompts/
│   └── records.json
├── attempts.jsonl
├── predictions.jsonl
├── prompts.jsonl
├── statuses.jsonl
├── process.jsonl
├── summary.json
└── manifest.json
```

| 文件 | 字段与用途 |
| --- | --- |
| `predictions.jsonl` | `idx`、`sentence`、`prediction`，用于读取最终技能跨度 |
| `prompts.jsonl` | `idx`、`prompts`，包含三段用户提示词 |
| `statuses.jsonl` | `idx`、`status`、`error`。错误记录含 `stage`、`type`、`message`，请求失败还记录 `attempts` |
| `process.jsonl` | `idx`、`retrieval`、`responses`、`parsed`、`created_at`。响应按阶段保存正文、结束原因、耗时、尝试次数、响应 ID、请求格式和用量 |
| `summary.json` | `expected_queries`、`statuses`、`attempt_records`、`successful_stage_calls` 和 `usage_all_attempts`。汇总保留全部已记录尝试中实际返回的响应与用量，包括后来重试过的句子 |
| `manifest.json` | 当前为 `schema_version=6`、`mode=inference`、`branch=trf`。记录输入路径、模型、生成与检索设置、提示词和配置摘要、断点进度、性能与结果摘要 |

下游读取逐句文件时按 `results_sha256` 核对实际使用的内容。要继续开展实验，可将当前格式的基线用作[证据交互、反思和多次采样](trf_interaction.md)、[双向交互](../code/bidirectional_interaction/README.md)或[双专家汇聚](fusion_agent.md)的输入。独立全量反思只需 TRF 基线，按分歧筛选或做证据交互还需要 Helpfulness 来源。[反思与采样流程](trf_reflection_sampling_flow.md)另列每轮的输入、输出和提示词。

## 2. 离线预览与在线运行

### 2.1 离线预览

**[code/trf_inference/preview.py](../code/trf_inference/preview.py)**、**[code/demo_retrieval/runner.py](../code/demo_retrieval/runner.py)**

#### Input

已有当前格式的自标注决策、TRF 词表和对应向量时，可用下面任一方式预览。两组命令都使用 `skill_sentences.json` 和 `span_f1`，只生成第一条查询的提示词。直接检索时需要决策旁的不确定性审计。

#### Process

**方式一，直接检索。** 句子向量按文件名自动查找。

```powershell
python .\code\trf_inference\preview.py --run-id trf-direct-preview `
  --example-set data/raw/skill_sentences.json `
  --test-set data/raw/skill_sentences.json `
  --decisions output/self_annotator/skill-annotations/selected/decisions.jsonl `
  --trf-input output/TRF/skill-annotations/trf.json `
  --trf-embeddings output/context_embeddings/skill-annotations_trf.pkl `
  --ranking-rule span_f1 --limit 1
```

**方式二，复用公共检索快照。** 第一条命令为完整测试集建立快照。如果已经有同一测试集与排序设置的快照，直接使用其目录运行第二条命令。

```powershell
python .\code\demo_retrieval\runner.py --retrieval-id skill-f1-demo `
  --example-set data/raw/skill_sentences.json `
  --test-set data/raw/skill_sentences.json `
  --decisions output/self_annotator/skill-annotations/selected/decisions.jsonl `
  --ranking-rule span_f1

python .\code\trf_inference\preview.py --run-id trf-snapshot-preview `
  --retrieval-input output/demo_retrieval/skill-f1-demo `
  --test-set data/raw/skill_sentences.json `
  --trf-input output/TRF/skill-annotations/trf.json `
  --trf-embeddings output/context_embeddings/skill-annotations_trf.pkl --limit 1
```

#### Output

在 `output/trf_inference/.previews/<run-id>/prompts/records.json` 检查 `retrieval.demonstrations` 和 `prompts.stage1` 至 `prompts.stage3`。预览不建线程池、不调用模型、不生成预测或在线断点，也不接受 `--resume`。重复预览使用新的预览 ID。

<a id="并发推理"></a>

### 2.2 并发推理

**[scripts/trf_inference/run.ps1](../scripts/trf_inference/run.ps1)**、**[concurrent_executor.py](../code/common/concurrent_executor.py)**

#### Input

以下 PowerShell 命令直接检索前 10 个目标句。确认在线凭据可用后执行。若要推理全部句子，在新建运行前去掉 `Limit`。使用已有快照时，删除 `ExampleSet` 和 `Decisions`，改用 `RetrievalInput = "output/demo_retrieval/skill-f1-demo"`。

#### Process

```powershell
$trfParams = @{
    RunId         = "trf-demo"
    ExampleSet    = "data/raw/skill_sentences.json"
    TestSet       = "data/raw/skill_sentences.json"
    Decisions     = "output/self_annotator/skill-annotations/selected/decisions.jsonl"
    TrfInput      = "output/TRF/skill-annotations/trf.json"
    TrfEmbeddings = "output/context_embeddings/skill-annotations_trf.pkl"
    RankingRule   = "span_f1"
    Limit         = 10
}
.\scripts\trf_inference\run.ps1 @trfParams -Workers 4
```

每个工作线程复用独立客户端。`-Workers 4` 允许最多 4 句并行，单句的三个阶段仍依次执行。若 10 句都一次成功，就会有 10 条整句尝试、30 次阶段调用。进度信息写入标准错误流，可用 `-NoProgress` 关闭。

#### Output

结果写入 `output/trf_inference/trf-demo/`。`manifest.json` 的 `performance` 只统计最近一次实际处理待办句子的在线执行。可查看 `workers`、`elapsed_seconds`、`completed_tasks`、`failed_tasks`、`tasks_per_minute`、`stage_latency_ms`、`retry_count`、`total_tokens` 及日志写入次数和耗时。跨次累计用量见 `summary.json` 的 `usage_all_attempts`。

### 2.3 断点恢复

**[inference_lifecycle.py](../code/common/inference_lifecycle.py)**、**[inference_outputs.py](../code/common/inference_outputs.py)**、**[checkpoint_log.py](../code/common/checkpoint_log.py)**

#### Input

保留原运行目录，尤其是 `manifest.json`、`prompts/records.json` 与 `attempts.jsonl`。恢复时只需指定原 `-RunId` 和 `-Resume`，无需重复传入数据与向量路径（显式传入时仍会做一致性校验）。

```powershell
.\scripts\trf_inference\run.ps1 -RunId trf-demo -Resume -Workers 2
```

#### Process

1. 每句尝试结束后主线程立即追加 `attempts.jsonl`，并执行 `flush` 和 `fsync`。并发运行时按 Ctrl+C 会停止分配新任务，等待在途请求结束，保存可提交的结果。若在同一句的三次请求之间强制退出，该句没有独立的阶段断点。
2. 恢复时直接读取冻结的 `manifest.json` 与 `prompts/records.json`，核对运行 ID、分支、服务商、模型、生成设置、检索参数、`limit`、解析器版本以及当前代码模板的 `template_sha256`、`prompts_sha256`，无需重新加载 `.pkl` 向量或重跑检索。显式传入的参数或输入文件若与冻结记录冲突会报错。
3. 逐行核对尝试归属、配置与记录摘要、查询编号及提示词摘要。成功记录还会重新解析 Stage 3 并核对预测和原文还原记录。已确认的日志进度不能倒退，同一句成功后不能再有新尝试。
4. 如果末行缺少换行但内容完整，校验通过后补上换行。若末尾只有尚未写完的 JSON 片段，校验通过后截去该片段。已换行的损坏记录或混入其他运行的记录会导致恢复失败。
5. 跳过 `complete`，其余句子从 Stage 1 开始。可以调整并发数。若要更换排序规则、模型、提示词内容或查询范围，应另建运行。

#### Output

恢复后重新按 `idx` 导出[逐句结果和汇总](#19-导出逐句结果与汇总)。如果所有成功尝试都已落盘，只是导出中断，`-Resume` 可在没有模型凭据的情况下重建结果，不会再次调用模型，原有 `performance` 统计也会保留。

## 3. 历史运行示例

正文的查询 `idx=1`、示例 `idx=103`、三阶段回答和统计来自 `output/trf_inference/TRF-f1-1215/`。该实验采用 `annotator-1215` 的自标注与词表、`skill-f1-1215` 的公共检索快照，示例集和测试集均为 `skill_sentences.json`。这些目录使用旧版文件格式，仅供复核示例。当前流程需使用新格式的决策、词表、快照和运行清单。

| 阶段 | 实际结果 |
| --- | --- |
| 词表 | 326 句中有 231 个正例、83 个负例，排除 12 句。594 个技能候选词中有 240 个通过筛选，取前 40 个 |
| 检索 | 314 条合格示例，1,536 维向量。每句先取 50 条近邻，按 `span_f1` 选 16 条，每条匹配 5 个 TRF |
| 推理 | 326 次整句尝试，共 978 次成功返回的阶段调用。325 句 `complete`，1 句 `format_error` |
| 用量 | 输入 849,689 个 token，输出 40,290 个，总计 889,979 个 |
| 清单 | `completed_with_errors`，异常句为 `idx=223` |

**为什么三次请求都成功，仍会出现格式错误？** `idx=223` 的原句以 `Ph.D .` 结尾，Stage 3 将它写成 `Ph.D.`，删掉了最后一个句点前的空格。去标签后不能逐字符还原原句，最终 `prediction=null`。这类记录应从 `statuses.jsonl` 和 `process.jsonl` 追查，不能计作无技能负例。
