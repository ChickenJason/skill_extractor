# Helpfulness 辅助技能跨度抽取
## 总体流程结构

```text
示例集 + 自标注决策 + 测试集 + 句子向量       公共检索快照 + 测试集
                  │                                   │
                  └────────────── 二选一 ──────────────┘
                                   │
                                   ▼
demo_retrieval/          默认取 50 条近邻，按自标注一致性重排，选 16 条
        │
        ▼
core.py                  按入选顺序编号，提取示例中的技能词数组
        │
        ▼
prompts/records.json     固定检索结果、编号映射和三段提示词
        │
        ├─ preview.py    离线预览到此结束
        ▼
AskQwen_helpfulness.py   每个目标句独立开启一段对话
        ├─ Stage 1       复用目标句自标注，只裁决未决句，跳过弃权句
        ├─ Stage 2       逐例给出 1～5 分及理由，校验失败则停止该句
        └─ Stage 3       结合对话中的初判、示例和评分标注目标句
        │
        ▼
skill_spans.py           去标签核对原句，生成零基字符跨度
        │
        ▼
attempts.jsonl           每次整句尝试追加一行，保留失败和重试记录
        │
        ▼
inference_outputs.py     按 idx 导出预测、实际提示词、状态、过程和汇总
```

## 1. Helpfulness 推理主流程

### 1.1 运行入口与全局参数

**[scripts/helpfulness_inference/run.ps1](../scripts/helpfulness_inference/run.ps1)**、**[code/helpfulness_inference/runner.py](../code/helpfulness_inference/runner.py)**、**[code/common/inference_lifecycle.py](../code/common/inference_lifecycle.py)**

#### Input

- `config/self_annotator_qwen.json`
- `config/annotation_defaults.json`
- `data/raw/skill_sentences.json`
- `output/self_annotator/skill-annotations/selected/decisions.jsonl`
- `output/self_annotator/skill-annotations/manifest.json`
- `output/self_annotator/skill-annotations/aggregated/uncertainty_audit.jsonl`
- `output/context_embeddings/skill_sentences.pkl`
- `output/demo_retrieval/skill-f1-demo/manifest.json`
- `output/demo_retrieval/skill-f1-demo/records.json`
- `output/demo_retrieval/skill-f1-demo/selected_vectors.json`

#### Process

- PowerShell 把参数转发给 `runner.py`。公共运行流程加载配置和检索结果，生成每句的提示词记录。目标句初判来自已有自标注或共享裁决。弃权句整句跳过。其余句子的评分和最终标注各请求一次，温度固定为 `0.0`。
- [共享配置](../config/annotation_defaults.json)中的 `max_tokens` 为 1024。Helpfulness 需要在一次回答中列出所有示例的评分和理由，默认将上限提高到 4096。显式传入 `-MaxTokens 2048` 时，Stage 2 和 3 的上限都变成 2048。两路共享的裁决沿用配置文件中的上限。
- 默认配置展开后的主要参数如下。每阶段最多尝试 5 次，含首次请求。客户端仅对可重试的请求错误重试，收到回答后的格式校验由各阶段处理。

```text
model.name=qwen3.7-plus
model.enable_thinking=false
model.structured_output=true
response_format.type=json_object
generation.temperature=0.0
generation.max_tokens=4096
generation.timeout_seconds=120
generation.max_retries=5
```

- [服务商配置](../code/common/qwen_runtime.py)决定凭据来源。Qwen 使用 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。OpenAI 使用 `OPENAI_API_KEY`，`OPENAI_BASE_URL` 默认是 `https://api.openai.com/v1`。单独修改 `-Model` 不会切换服务商。离线预览无需模型凭据。

#### Output

- `output/helpfulness_inference/helpfulness-demo/prompts/records.json`
- `output/helpfulness_inference/helpfulness-demo/attempts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/predictions.jsonl`
- `output/helpfulness_inference/helpfulness-demo/prompts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/statuses.jsonl`
- `output/helpfulness_inference/helpfulness-demo/process.jsonl`
- `output/helpfulness_inference/helpfulness-demo/summary.json`
- `output/helpfulness_inference/helpfulness-demo/manifest.json`
- `output/helpfulness_inference/.previews/helpfulness-direct-preview/prompts/records.json`
- `output/helpfulness_inference/.previews/helpfulness-snapshot-preview/prompts/records.json`

### 1.2 准备示例集、测试集与自标注决策

**[code/demo_retrieval/cli.py](../code/demo_retrieval/cli.py)**、**[code/self_annotator/records.py](../code/self_annotator/records.py)**、**[code/embedding/embed_sentences.py](../code/embedding/embed_sentences.py)**

#### Input

- `data/raw/skill_sentences.json`

#### Process

**直接检索必须指定示例集、测试集和自标注决策文件。** 示例决策未覆盖目标句时，直接检索和快照检索均需额外指定测试集自标注的 `-QueryDecisions`（Python 用 `--query-decisions`）。 句子向量默认按文件名查找。缺少自标注结果或向量时，按需执行下面的在线命令。

```powershell
# 缺少完整决策时，先在线标注全部示例。不要用 -Limit 截断示例集
.\scripts\self_annotator\run.ps1 -RunId skill-annotations -InputPath .\data\raw\skill_sentences.json

# 缺少匹配的句子向量时执行。同一文件用作示例集和测试集时只需生成一次
python .\code\embedding\embed_sentences.py --input data/raw/skill_sentences.json
```

- **自标注决策。** [自我标注器](self_annotator.md)为示例集的每个 `idx` 提供对应原句和完整决策。检查 `mode="self_annotation"` 的发布清单、配置与输入身份、选中范围、决策文件及实际使用的审计文件摘要。正式标注集不能替代 `selected/decisions.jsonl`。直接检索和快照检索保留相同的自标注来源字段，基线将其写入 `settings.upstream`。新建、预览和续跑均检查来源，续跑复用冻结提示词。当前模板的文字变动仅影响新运行。
- **句子向量。** [向量化脚本](../code/embedding/context_embedding.py)使用 `qwen3.7-text-embedding`，每批最多 20 条，每条 1,536 维，需要 DashScope 凭据。默认按 JSON 文件名查找同名 PKL。使用独立测试集时，还需为它生成对应的句向量。
- **内容变更。** PKL 只保存 `idx` 到向量的映射。即使句子内容改变，只要文件名和编号不变，键检查仍可能通过。此时应重新生成向量，需保留旧文件时用 `--output` 指定新路径。

#### Output

- `output/self_annotator/skill-annotations/selected/decisions.jsonl`
- `output/self_annotator/skill-annotations/manifest.json`
- `output/self_annotator/skill-annotations/aggregated/uncertainty_audit.jsonl`
- `output/context_embeddings/skill_sentences.pkl`

### 1.3 加载与对齐推理输入

**[demo_retrieval/runtime.py](../code/demo_retrieval/runtime.py)**、**[core.py](../code/demo_retrieval/core.py)**、**[snapshot.py](../code/demo_retrieval/snapshot.py)**

#### Input

- `data/raw/skill_sentences.json`
- `output/self_annotator/skill-annotations/selected/decisions.jsonl`
- `output/self_annotator/skill-annotations/manifest.json`
- `output/self_annotator/skill-annotations/aggregated/uncertainty_audit.jsonl`
- `output/context_embeddings/skill_sentences.pkl`
- `output/demo_retrieval/skill-f1-demo/manifest.json`
- `output/demo_retrieval/skill-f1-demo/records.json`
- `output/demo_retrieval/skill-f1-demo/selected_vectors.json`

#### Process

1. **读取目标句。** 只保留 `idx` 和 `sentence`，按 `idx` 升序排列，丢弃人工标签等其他字段。
2. **直接检索时指定自标注结果。** 必须用 `-Decisions`（Python 用 `--decisions`）指定本次使用的 `selected/decisions.jsonl`，省略时程序报错。对应运行的 `manifest.json` 中，`status` 须为 `completed` 或 `completed_with_errors`。决策须与示例集的 `idx` 一一对应，原句逐字符一致。
3. **直接检索时核对示例与向量。** `accepted` 和 `negative` 进入示例池。`unsolved`、`abstained` 不参与检索，但决策和向量仍须覆盖完整示例集。检查跨度的原文、字符位置及重叠情况。两份向量的键须分别与各自数据集完全一致，向量须同维、有限、非零，按 L2 范数归一化。
4. **限定查询范围。** `--limit N` 取排序后的前 N 句。直接模式只为选中的查询计算近邻。快照模式先核对完整测试集，再取前 N 句生成提示词。

#### Output

- `output/helpfulness_inference/helpfulness-demo/manifest.json`
- `output/helpfulness_inference/helpfulness-demo/prompts/records.json`
- `output/helpfulness_inference/.previews/helpfulness-direct-preview/prompts/records.json`
- `output/helpfulness_inference/.previews/helpfulness-snapshot-preview/prompts/records.json`

### 1.4 检索近邻与重排示例

**[demo_retrieval/ranking.py](../code/demo_retrieval/ranking.py)**、**[helpfulness_inference/core.py](../code/helpfulness_inference/core.py)**

#### Input

- `data/raw/skill_sentences.json`
- `output/self_annotator/skill-annotations/selected/decisions.jsonl`
- `output/self_annotator/skill-annotations/manifest.json`
- `output/self_annotator/skill-annotations/aggregated/uncertainty_audit.jsonl`
- `output/context_embeddings/skill_sentences.pkl`

#### Process

1. **筛选示例。** 只使用 `accepted` 和 `negative`。两种跨度集合规则还要求至少有 3 次有效回答。两个数据集排序后的 `idx` 和原句完全一致时，排除与目标句同 `idx` 的示例。跨数据集时，只有 `idx` 和原句都相同才排除。
2. **按相似度找近邻。** 单位向量的点积就是余弦相似度。按相似度降序、`idx` 升序取前 `neighbors` 条，默认 50 条。
3. **在近邻中重排。** 按一致性分数降序。`span_f1` 和 `span_jaccard` 同分时，先比较有效回答数，多者优先。仍同分时按余弦相似度降序、`idx` 升序排列。`exact_votes` 同分时直接比较相似度和 `idx`。取前 `examples` 条，默认 16 条。候选不足时按实际数量取用。
4. **给入选示例编号。** 按最终顺序从 1 开始分配 `example_id`，用 `example_id_map` 保存它与原始 `demo_idx` 的对应关系。每个目标句独立编号。

| 排序规则 | 一致性分数的计算方式 |
| --- | --- |
| `exact_votes`（默认） | 正例取所有保留跨度的 `exact_votes` 算术平均值，负例取 `no_skill_votes` |
| `span_f1` | 逐次比较有效回答的跨度集合和最终集合，累加 F1 后除以 $V$ |
| `span_jaccard` | 对相同的两组跨度计算交并比，累加后除以 $V$ |

两种集合规则都按含位置的 `label_id` 匹配。设 $A$ 是一次有效回答的集合，$F$ 是最终保留集合。两者都为空时记 1，只有一方为空时记 0。通过校验的无技能回答计入 $V$，即使与最终决策不同。请求失败或未通过解析、跨度校验的回答不参与平均。

$$
f_{F1}(A,F)=\frac{2|A\cap F|}{|A|+|F|},\qquad
f_J(A,F)=\frac{|A\cap F|}{|A\cup F|}
$$

例如，5 次自标注中有 3 次与最终集合完全一致、2 次请求失败，两项均分都是 1。若另一条示例有 4 次有效回答且均分也为 1，它会排在前面。复用通过字段与摘要校验的检索快照会保留当时的示例顺序。要应用新规则，请直接检索或新建快照。

以归档查询 `idx=1` 的第 7 条近邻 `idx=100` 为例。它的 5 次自标注全部有效，3 次 F1 为 1，2 次为 2/3，所以 `span_f1 = (3 + 2 × 2/3) / 5 ≈ 0.8667`。第 8 条近邻的相似度略低，但每次自标注都与最终集合一致，重排后进入了前 16 条。

#### Output

- `output/helpfulness_inference/helpfulness-demo/prompts/records.json`
- `output/helpfulness_inference/helpfulness-demo/process.jsonl`
- `output/helpfulness_inference/.previews/helpfulness-direct-preview/prompts/records.json`

### 1.5 Stage 1 初判目标句的技能词

**[initial_assessment.py](../code/common/initial_assessment.py)**、**[core.py](../code/helpfulness_inference/core.py)**、**[AskQwen_helpfulness.py](../code/helpfulness_inference/AskQwen_helpfulness.py)**

#### Input

- `output/helpfulness_inference/helpfulness-demo/prompts/records.json`

#### Process

[初判模块](../code/common/initial_assessment.py)按编号和原句核对目标句的 `query_decision`。正例按原文顺序保留每个已接受的技能词，负例使用空列表。程序把初步标注和评分任务合并成第一条用户消息。以下是初标部分的示例。

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "Work in a way that is patient-centred and inclusive ."
Preliminary annotation: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
Use it as a reference. It may omit Skills or contain incorrect spans.
```

仅 `unsolved` 使用[五次采样裁决提示词](../code/common/prompt_template/adjudicate_stage1.txt)。两路共用有效裁决，失败时保留错误并停止本句。`abstained` 跳过整句，补齐五次有效回答后可[续跑](../README.md#trf-和-helpfulness-基线断点恢复)。

#### Output

- `output/helpfulness_inference/helpfulness-demo/attempts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/prompts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/process.jsonl`

### 1.6 Stage 2 逐条评估示例帮助度

**[core.py](../code/helpfulness_inference/core.py)**、**[AskQwen_helpfulness.py](../code/helpfulness_inference/AskQwen_helpfulness.py)**

#### Input

- `output/helpfulness_inference/helpfulness-demo/prompts/records.json`

#### Process

- **整理伪标注。** 先按原文起止位置排序，再从 `pseudo_annotation.spans` 依次取 `text`。同名技能出现多次就保留多次，例如 `SQL and SQL` 中两处都被接受时，数组为 `["SQL","SQL"]`。负例为 `[]`。
- **逐例评分。** 依据当前目标句及初步标注，每例给出 1～5 的整数分，并用不超过 16 个英文单词的一句话说明理由。1 表示最少帮助，5 表示最多帮助。示例答案来自模型自标注，模型也可以在理由中指出它认为的漏标或误标。
- **校验并对齐。** `parse_stage2()` 按 `example_id_map` 检查编号，收到乱序评分后会恢复到入选顺序。编号漏报、重复、越界或字段不合规都会触发 `format_error`，保留原始回答，停止该句，不调用 Stage 3。

<details>
<summary>查看 Stage 2 实际提示词节选（保留示例 1 和 4，用 [...] 标出省略部分）</summary>

```text
Assess how helpful each example is for extracting Skill spans from the target sentence. Consider the preliminary Skill
annotation, including possible omissions and incorrect boundaries. Check the entire target even if the list is empty. The example answers below are model pseudo-labels and
may be wrong. Score each example exactly once from 1 (least helpful) to 5 (most helpful), and
give a short reason. Do not treat retrieval consistency as a helpfulness score.
Example 1:
Sentence: "You enjoy providing the best possible service demonstrating persistence patience and attentiveness ."
Pseudo-label: ["persistence", "patience", "attentiveness"]
[...]
Example 4:
Sentence: "Service-minded ."
Pseudo-label: []
[...]
Output check: Return only a JSON object with exactly one key, helpfulness. Rate example IDs 1
through 16 exactly once. Every item must have exactly these three keys in this order:
{"example_id":1,"score":4,"reason":"One short sentence."}. score must be an integer from 1 to 5;
reason must be one short sentence of at most 16 words. Put all explanation text inside reason,
never in a key. Check the keys and IDs silently before sending.
```

</details>

| 检查项 | 提示词要求与解析器行为 |
| --- | --- |
| 外层对象 | 仅允许 `helpfulness` 一个键，值为数组 |
| 单条评分 | 必须且只能有 `example_id`、`score`、`reason`。提示词指定键的顺序，解析器按键集合检查 |
| `example_id` | 整数，从 1 到实际示例数，每个编号恰好出现一次 |
| `score` | 整数 1～5。字符串 `"5"`、浮点数 `5.0` 和布尔值均不通过 |
| `reason` | 须为非空字符串，每条理由按 `len(reason.split())` 计 1～16 词。提示词要求一句话，程序不另做断句或语言识别 |
| 没有示例 | 返回 `{"helpfulness":[]}`，继续执行 Stage 3 |

**计词与失败处理。** 连续空格、制表符和换行均作分隔，`problem-solving` 计 1 词。恰好 16 词通过。任一条达到 17 词，整份评分记为 `format_error`，不进入 Stage 3。错误信息包含 `example_id`、上限和实际词数。`attempts.jsonl` 保留原始回答，程序不截断理由。基线续跑沿用初判，从该句的 Stage 2 重试。

**冻结结构。** [core.py](../code/helpfulness_inference/core.py) 要求 `max_reason_words=16`，核对示例映射和 Stage 2 的输出要求。只检查任务区域，示例内容中出现类似字样不影响判断。

#### Output

- `output/helpfulness_inference/helpfulness-demo/attempts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/prompts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/process.jsonl`

### 1.7 Stage 3 结合评分标注目标原句

**[core.py](../code/helpfulness_inference/core.py)**、**[AskQwen_helpfulness.py](../code/helpfulness_inference/AskQwen_helpfulness.py)**

#### Input

- `output/helpfulness_inference/helpfulness-demo/prompts/records.json`

#### Process

1. **沿用对话历史。** 已有共识时，Stage 3 请求包含三条消息 `[初标与 U2, A2, U3]`。未决句还带上共享裁决问答，共五条消息 `[U1, A1, U2, A2, U3]`。U2 列出示例和伪标注，A2 是通过校验的原始评分和理由。即使评分顺序不同，模型也可按 `example_id` 对应示例。
2. **追加固定任务。** U3 只包含标注要求、输出格式和目标原句。检索示例及其伪标注、评分与理由只在 Stage 2 的问答中出现。所有示例都可参考，帮助度没有硬性分数门槛。模型可以修改初判。
3. **保存实际提示词。** 新运行在 `prompts/records.json` 中保存完整的 U3，预览与执行使用同一段文字。若 Stage 2 校验失败，程序不发送 U3，导出的 `prompts.jsonl` 中 `prompts.stage3` 为 `null`。

<details>
<summary>查看 Stage 3 新增的用户消息（长行已换行）</summary>

```text
Use the earlier Skill-term assessment and the Stage 2 helpfulness scores and reasons to mark
Skill spans in the target sentence. Match each rating to its example by example_id. Revise
the initial assessment as needed, including adding missed skills to an empty list. Pseudo-labels may be wrong. Use helpfulness as guidance
without a hard score cutoff.
Copy the target sentence character for character. Only insert <skill> and </skill> around
exact, contiguous Skill spans. In slash or coordinated phrases, never repeat a shared word to
complete an implied skill. Tags must be balanced and cannot be empty, nested, overlapping, or
redundant. If there is no Skill, copy the entire sentence unchanged. Verify that removing the
tags restores the original text, including spaces before punctuation.
Return only a JSON object with exactly one field, annotated_sentence, and no explanation.
Positive format: {"annotated_sentence":"<skill>Planning</skill> / <skill>Project Management</skill> skills ."}
Negative format: {"annotated_sentence":"No skill here ."}
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

</details>

**恢复。** 基线清单以 `mode="inference"`、`branch="helpfulness"` 标识分支。`settings` 仅含 `config_path`、`model`、`generation`、`stage1_max_tokens`、`limit`、`upstream`、`inputs`、`retrieval`。`upstream` 必含 `annotation`、`query_annotation`。`retrieval` 在通用排序参数外还须提供 `source`。使用检索快照时，`upstream` 另存 `snapshot` 身份摘要，`inputs` 改用相应的快照路径集合。

新建运行以 `config_sha256` 绑定检查点身份，以 `input_sha256` 绑定冻结输入。发布的 `results_sha256` 用于核验结果文件，不含 `prompts.jsonl`。

基线与多次采样共用结构校验，反思也使用同一个[评分解析器](../code/helpfulness_inference/core.py)。程序按照 `retrieval.demonstrations` 重建并核对 `example_id_map`，`max_reason_words` 必须是整数 16。Stage 2 换行后的 `Output check: ` 须在有示例时要求理由为至多 16 词的一句话，无示例时要求返回 `{"helpfulness":[]}`。Stage 3 必须在换行后的 `Target sentence: ` 之前给出 `annotated_sentence`。还原会话时还要能识别[初判来源](../README.md#基线共用目标句初判)。模板更新后仍使用符合上述条件的冻结任务。

#### Output

- `output/helpfulness_inference/helpfulness-demo/attempts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/prompts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/process.jsonl`

### 1.8 校验技能标签与字符跨度

**[code/common/skill_spans.py](../code/common/skill_spans.py)**、**[code/self_annotator/parse_answers.py](../code/self_annotator/parse_answers.py)**

#### Input

- `output/helpfulness_inference/helpfulness-demo/prompts/records.json`
- `output/helpfulness_inference/helpfulness-demo/attempts.jsonl`

#### Process

1. 解析整段 JSON，要求对象只有 `annotated_sentence` 一个字符串字段。额外字段、Markdown 代码围栏或附带的解释都会导致失败。
2. 扫描 `<skill>` 和 `</skill>`。拒绝空白跨度、标签嵌套、重叠、未配对或未闭合的标签。
3. 去掉标签后与原句逐字符比较。完全一致时记为 `exact`。跨度采用从 0 开始、右端不包含的 `[start, end)`，满足 `sentence[start:end] == text`。
4. 仅当差异属于代码允许的等长乱码替换、发生在标签外，且存在至少一个技能、每个技能都与原句同坐标的切片一致时，才允许记为 `projected`。保存每处替换的位置和前后字符。
5. 普通改写、增删字符、改动标签内的文字、坐标不符或改写无技能句都会触发 `format_error`。例如把 `Ph.D .` 写成 `Ph.D.` 就删掉了原句中的一个空格。

#### Output

- `output/helpfulness_inference/helpfulness-demo/predictions.jsonl`
- `output/helpfulness_inference/helpfulness-demo/process.jsonl`
- `output/helpfulness_inference/helpfulness-demo/statuses.jsonl`

### 1.9 导出逐句结果与汇总

**[inference_outputs.py](../code/common/inference_outputs.py)**、**[run_contract.py](../code/common/run_contract.py)**

#### Input

- `output/helpfulness_inference/helpfulness-demo/prompts/records.json`
- `output/helpfulness_inference/helpfulness-demo/attempts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/manifest.json`

#### Process

正常结束或安全中断时，程序按 `idx` 升序导出四份逐句文件。每个选中的查询在每份文件中各占一行。运行期间这些文件可能尚未生成或保留着上一次的内容，应查看终端或 `attempts.jsonl`。

| `statuses.jsonl` 中的状态 | 含义 | `prediction` | 续跑行为 |
| --- | --- | --- | --- |
| `complete` | 初判可用，Stage 2 和 Stage 3 校验通过 | 含技能的预测或有效的空跨度列表 | 校验后跳过 |
| `request_error` | 任一阶段请求失败，保留已收到的响应 | `null` | 复用有效初判，缺失时裁决，再从 Stage 2 重试 |
| `format_error` | 裁决或评分无效，或 Stage 3 回答无法解析或还原 | `null` | 复用有效初判，缺失时裁决，再从 Stage 2 重试 |
| `skipped_abstained` | 弃权，整句未调用模型 | `null` | 补齐五次有效回答后按新决策执行 |
| `pending` | 当前没有已提交的整句尝试 | `null` | 读取目标句决策，按需裁决 |

#### Output

- `output/helpfulness_inference/helpfulness-demo/predictions.jsonl`
- `output/helpfulness_inference/helpfulness-demo/prompts.jsonl`
- `output/helpfulness_inference/helpfulness-demo/statuses.jsonl`
- `output/helpfulness_inference/helpfulness-demo/process.jsonl`
- `output/helpfulness_inference/helpfulness-demo/summary.json`
- `output/helpfulness_inference/helpfulness-demo/manifest.json`
