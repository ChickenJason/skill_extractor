# extractor-1030 的 TRF 处理流程

## 总体流程

```text
code/trf_inference/runner.py → ranking.py + core.py + AskQwen_trf.py
        │ 按 idx 校验并对齐；仅保留 accepted、negative 示例
        │ 查询句子 → 余弦相似度前 50 → 指定排序规则前 16
        │ 每条示例向量 → 与全部 TRF 比较 → 前 5 个 TRF
        │ Stage 1 技能词判断 → Stage 2 目标 TRF 推断 → Stage 3 技能跨度抽取
        ▼
output/trf_inference/<run-id>/
        ├─ predictions.jsonl：idx、原句、最终预测
        ├─ prompts.jsonl：idx、三轮提示词
        ├─ statuses.jsonl：idx、状态与错误
        └─ process.jsonl：idx、检索/TRF 证据、三轮响应与解析
```

## 1. 生成 TRF 词表

**代码：** `code/extract_trf.py`。

**输入文件**

- 示例句子 JSON 文件：`data/raw/skill_sentences.json`
- 对应的自我标注器的输出结果 `selected/decisions.jsonl`。

**怎么处理**

1. 切分token并且标准化：按字面空格切分token，同时保留每个词在原句中的字符位置；对词执行 Unicode `casefold`，并去掉词两端的标点。例如 `"(SKILL?),"` 规范化为 `"skill"`。
2. 标注token是否为技能词：在 `positive` 句子中，在属于技能词的token位置标注是技能词；在 `negative` 句子中，标注所有token为非技能词。
3. 在**全部句子**中及**其中的正例句子**中，分别统计词的出现次数和“含这个词的句子数”。**统计词频时使用整个句子**；
4. 对每个候选词计算词频比例 $\frac{C_{all}(w)}{C_{positive}(w)}$，要求严格小于 `rho`（默认为 3.0）；再计算 $lift = \frac{P(正例 | 词出现)}{P(正例)}$，仅保留 `lift > 1` 的正相关词。
5. 根据“词是否在句中出现”与“句子是否为正例”的 2×2 列联表计算互信息 `I(词出现; 正例)`（自然对数）。按互信息降序、字母顺序升序排列，取前 40 个。

**输出**

- 本项目现有文件：`output/TRF/trf.json`。

**路径说明：** 直接运行 `python code/extract_trf.py` 时，脚本默认写入 `output/TRF/self-annotator-0921/trf.json`；本页示例命令显式指定已有词表 `output/TRF/trf.json`。推理入口不设置词表默认路径。若要重新生成这个已有词表文件，须显式指定 `--output`；操作前应另存现有产物。

## 2. 将句子和 TRF 向量化

**代码：** `code/embedding/context_embedding.py`、`embed_sentences.py`、`embed_trfs.py`。

**输入**

- 示例句子：`data/raw/skill_sentences.json`
- 查询句子：`data/raw/synthetic_jd_sentences_100.json`
- TRF 词：`output/TRF/trf.json`

**输出**

- output\context_embeddings中的三个pkl文件，记录了每个句子的1536维度的embedding向量

## 3. 加载、对齐与过滤推理输入

**代码：** `code/trf_inference/runner.py` 的 `_paths()` 和 `core.py` 的 `load_inputs()`。

**输入**

运行时必须显式传入

- 示例集 `--example-set`
- 测试集 `--test-set`、
- 实例集的自我标注结果 `--decisions`
- TRF 词表 `--trf-input`
- TRF 向量 `--trf-embeddings`；
- 使用 `span_f1` 或 `span_jaccard` 时，还需同一自标注运行的 `aggregated/uncertainty_audit.jsonl`；程序从 `--decisions` 路径自动定位，也可用 `--uncertainty-audit` 覆盖。

**处理过程**

- 句子按 idx 排序，只保留 `idx` 和 `sentence`；
- 自我标注的示例按 idx 与示例句子连接，只把 `accepted`、`negative` 放入可检索池。随后将向量归一化以便计算余弦相似度。

**输出**

一个字典变量，记录了：
- demos：示例句子，
- quaries：测试句子，
- demo_vextors：示例句子向量，
- query_vectors：测试句子向量，
- trf_vectors：TRF 向量，
- trf_words：按 TRF 排名排列的词


## 4. 为每条查询检索示例：先 50 条，再 16 条

**代码：** `ranking.py` 的 `score_decision()`、`score_span_sets()`、`rank_examples()`；`core.py` 的 `load_inputs()` 准备示例池，`retrieve()` 使用检索结果。

**输入**

- 当前查询的测试句 `idx`、句子和向量；
- 示例集的句子、向量与自标注结果。

**第一层：按句子相似度取近邻**

对于每个测试句，若查询集与示例集相同，排除同 `idx` 的示例；若来自不同数据集，仅排除 `idx` 和句子都相同的示例。随后计算余弦相似度：
$
\operatorname{sim}(q,d)=\frac{\mathbf v_q\cdot\mathbf v_d}{\|\mathbf v_q\|\,\|\mathbf v_d\|}。
$

每个句子取相似度最高的前50个句子作为第一层筛选的结果

**第二层：按自标注一致性取示例**

如何为每条示例计算一致性分数。设 $V$ 为有效自标注回答数（`valid_votes`），$I$ 为无效回答数（`invalid_votes`）；$F$ 为决策最终保留的 Skill 跨度 `label_id` 集合，负例的 $F=\varnothing$。对第 $i$ 次有效回答，$A_i$ 是该次回答识别出的完整跨度 `label_id` 集合。`label_id` 表示同一个候选跨度的身份，不是技能词的文本。

- **`exact_votes`（默认）：看最终保留跨度获得多少精确票。** 若示例是 `accepted`，逐个读取最终保留跨度的 `exact_votes`，取平均值；若示例是 `negative`，直接使用投“无 Skill”的票数 `no_skill_votes`：

  - 例如两个保留跨度分别获得 5 票和 3 票，分数是 $(5+3)/2=4$；一个负例有 4 张无 Skill 票，分数也是 4。

- **`span_f1`：计算每次有效回答的完整跨度集合与最终集合的 F1。** 单次分数与示例总分分别为：

  $$
  f_{\mathrm{F1}}(A_i,F)=
  \begin{cases}
  1, & A_i=F=\varnothing,\\
  \dfrac{2|A_i\cap F|}{|A_i|+|F|}, & \text{其他情况}
  \end{cases}
  $$

  $$
  S_{\mathrm{F1}}(d)=
  \dfrac{\sum_{i=1}^{V} f_{\mathrm{F1}}(A_i,F)}{V+I}
  $$

- **`span_jaccard`：计算相同集合的交并比。** 单次分数与示例总分分别为：

  $$
  f_{\mathrm{J}}(A_i,F)=
  \begin{cases}
  1, & A_i=F=\varnothing,\\
  \dfrac{|A_i\cap F|}{|A_i\cup F|}, & \text{其他情况}
  \end{cases}
  $$

  $$
  S_{\mathrm{J}}(d)=
  \dfrac{\sum_{i=1}^{V} f_{\mathrm{J}}(A_i,F)}{V+I}
  $$

若只有一个集合为空，两种单次分数都是 0。无效回答不产生跨度集合，但仍计入分母 `V + I`，等效于本次记 0 分。

**正例**：
| 次数 | 本次标出的完整跨度集合 |
| --- | --- |
| 1 | `{actionable insights}` |
| 2 | `{analyze them, actionable insights}` |
| 3 | `{actionable insights}` |
| 4 | `{analyze them, actionable insights}` |
| 5 | `{analyze them, actionable insights}` |

因此，同一条正例在三种方法下得到：

- exact_votes = (3 + 5) / 2 = 4
- span_f1 = (2 × 2/3 + 3 × 1) / 5 = 13/15 ≈ 0.867
- span_jaccard = (2 × 1/2 + 3 × 1) / 5 = 0.8

**负例**：
| 次数 | 本次标出的完整跨度集合 
| --- | --- |
| 1 | `{administrative responsibilities}` |
| 2 | `{}` |
| 3 | `{}` |
| 4 | `{}` |
| 5 | `{}` |

因此，同一条负例在三种方法下得到：
- exact_votes = 4
- span_f1 = (1 × 0 + 4 × 1) / 5 = 0.8
- span_jaccard = (1 × 0 + 4 × 1) / 5 = 0.8

**最终排序与输出**


## 5. 为每条入选示例匹配 top-5 TRF

**代码：** `core.py` 的 `retrieve()` 后半部分。

**输入**

第 4 步选出的每条示例的**自身句子向量**、全部 40 个 TRF 的向量，以及 `--trf-top-k=5`。

**处理过程**

对一条示例，计算其向量与每个 TRF 向量的余弦相似度；按相似度降序选前 5 个。

**输出**

每条 `retrieval.demonstrations[]` 增加 `trfs: [{"word": "...", "similarity": ...}, ...]`；

## 6. 为查询构造并执行三阶段对话

**代码：** `core.py` 的 `build_prompts()`、`parse_response()`，`AskQwen_trf.py` 的凭据检查、客户端创建与 `run_conversation()`，以及现有 `code/common/qwen_client.py`。`runner.py` 调用该模块并负责进度与结果落盘。

**输入**

- 当前的目标句
- 和当前目标句最相似的16个例句以及对应的5个TRF词。

### Stage 1：初步找出可能的 Skill 词

**Prompt 包含：**

- 任务限定为 Skill 一类、要求列出每个可能的技能词、无技能时使用 `has_skill=false` 与空 `skills` 列表
- 要求严格返回 JSON 形式字符串，以及目标原句。

示例 prompt：

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List each possible skill term, or represent None with has_skill=false and skills=[]. 

Return only a JSON object with boolean has_skill and string-list skills. If has_skill=true, skills must be nonempty.

Target sentence: "On weeks when the numbers disagree, you'll use SQL to trace the gap between orders and invoices before the review meeting."
```

### Stage 2：利用示例及其 TRF 推断目标 TRF

**Prompt 包含：**

- 说明TRF意思：TRF 是与 Skill 抽取相关的语料级词汇
- 要求预测目标句子的TRF，并且给定16个示例句子的TRF
- 要求输出：推断的目标句子的相关 TRF、`{"trfs": [...]}` 的 JSON 格式、目标原句，以及每条入选示例的句子和 TRF 词名。

完整 prompt：

```text
TRFs are corpus-level terms related to Skill extraction. Based on the example sentences and their vector-matched TRFs, infer relevant TRFs for the target sentence. These TRFs are retrieval cues, not verified Skill spans or ground-truth annotations. 

Return only a JSON object: {"trfs": ["term", ...]}. An empty list is allowed.

Target sentence: "On weeks when the numbers disagree, you'll use SQL to trace the gap between orders and invoices before the review meeting."
Example 1: "Recognise and recommend improvements to existing processes to improve revenue performance ."
TRFs: ["process", "sales", "analytics", "management", "analysis"]
......
```

返回值例如 `{"trfs": ["analytics", "analysis"]}`，也允许空列表。

### Stage 3：在原句中插入 Skill 标记

**Prompt 包含：**

- stage1的提示词和模型回答+stage2的提示词和模型回答
- 要求结合前两轮的技能判断和 TRF 推断，只标记 Skill；逐字符复制目标原句
- 仅在跨度前后插入 `<skill>`、`</skill>`；保留空格、标点、大小写和其他字符；禁止空、嵌套、重叠或多余标记；无技能时原样返回整句；
- 回答只能是含 `annotated_sentence` 单一字段的 JSON 对象。Prompt 自带正例和负例。完整示例：

```text
Using the earlier Skill-term assessment and inferred TRFs, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. 

Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. 

If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. 

Return only a JSON object with exactly one field, annotated_sentence, and no explanation. 
Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. 
Negative example: {"annotated_sentence":"No explicit skill ."}.

Target sentence: "On weeks when the numbers disagree, you'll use SQL to trace the gap between orders and invoices before the review meeting."
```

符合格式的回答例如 `{"annotated_sentence": "On weeks when the numbers disagree, you'll use <skill>SQL</skill> to trace the gap between orders and invoices before the review meeting."}`。无技能时 `annotated_sentence` 必须等于未加标记的完整原句。

**输出**

- 每条查询的 `prompts.stage1`、`stage2`、`stage3` 写入 `prompts.jsonl`；
- 每轮原始 QwenClient 响应保存 `content`、`finish_reason`、`latency_ms`、`attempts`、`response_id`、`usage`。

## 7. 校验最终 Skill 跨度与记录错误

**代码：** `core.py` 的 `parse_response()`、`AskQwen_trf.py` 的 `run_conversation()`。

**输入**

三轮原始响应与目标原句。Stage 1、2 的 JSON 格式也会被校验，但**最终预测只取 Stage 3**。

**怎么处理**

对模型回答进行格式校验和处理：生成最终预测。将每处标签转换成原句中的 文本、开始和结束的句子索引；没有标签则输出 has_skill: false, spans: []。
记录结果或错误。全部通过记为 complete；响应格式不合格记为 format_error，模型请求失败记为 request_error，并记录失败阶段、类型和原因。结果分别写入 predictions.jsonl、`statuses.jsonl` 和 process.jsonl。

**例子：**

对句子 `"SQL and SQL"`，返回 `{"annotated_sentence":"<skill>SQL</skill> and <skill>SQL</skill>"}` 会生成 `[0, 3)` 和 `[8, 11)` 两个合法跨度。若返回 `"<skill>SQL</skill> & <skill>SQL</skill>"`，去掉标记后仍与原句不同，整条预测标为格式错误。

无技能时返回原句本身，生成 `has_skill=false` 与空跨度列表。

**输出**

| 文件                  | 每条记录的字段                                                                        | 用途                                                                                                                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `predictions.jsonl` | `idx`、`sentence`、`prediction`                                                 | 最终结果。有技能时例如 `{"has_skill": true, "spans": [{"text": "SQL", "start": 0, "end": 3}]}`；偏移为从 0 开始、右端不包含的字符区间。无技能时为 `{"has_skill": false, "spans": []}`。 |
| `prompts.jsonl`     | `idx`、`prompts`                                                                  | `prompts` 含 `stage1`、`stage2`、`stage3` 三段实际生成的提示词。                                                                                                                    |
| `statuses.jsonl`    | `idx`、`status`、`error`                                                        | 成功为 `complete` 且 `error=null`；格式校验失败为 `format_error`，请求失败为 `request_error`，错误对象记录失败阶段、类型和原因；未调用模型的查询为 `dry_run`。                    |
| `process.jsonl`     | `idx`、`prompt_version`、`retrieval`、`responses`、`parsed`、`created_at` | 保存检索证据、三轮原始模型响应和各轮解析结果；`responses` 与 `parsed` 均按 `stage1`、`stage2`、`stage3` 分组。                                                                    |

例如，对上文的查询 `idx=1`，若 Stage 3 返回含 `<skill>SQL</skill>` 的完整原句，`predictions.jsonl` 的预测为 `{"has_skill": true, "spans": [{"text": "SQL", "start": 47, "end": 50}]}`。只有 Stage 3 的解析结果会进入 `prediction`；Stage 1 和 Stage 2 的解析结果只保存在 `process.jsonl`。

同一目录还包含 `summary.json`（查询数、各状态数量、尝试次数、成功阶段调用次数及所有尝试累计的 token 用量）、`manifest.json`（运行配置、输入路径及 SHA-256、模型、提示词哈希和运行状态），以及内部提示词快照 `prompts/records.json`。新运行不生成综合 `results.jsonl`。
