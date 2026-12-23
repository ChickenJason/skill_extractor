# Helpfulness 自我反思与多次独立采样

两种模式都复用 [Helpfulness 基线](helpfulness_inference.md)选出的示例和技能伪标注。

## 总体流程结构

```text
Helpfulness 基线目录 → 读取目标句、基线预测和状态
    │
    ├─ self_reflection  自我反思
    │    ├─ 筛选已完成的句子，固定示例及伪标注
    │    ├─ 用基线三次回复初始化工作区
    │    ├─ 每轮复核技能词 → 重评所有示例 → 结合工作区重新标注
    │    ├─ 每阶段提交一次，依次执行 R 轮
    │    └─ 取末轮 Stage 3 预测，R = 0 时沿用基线
    │
    └─ multi_sample     多次独立采样
         ├─ 读取三段用户提示词、示例与编号映射
         ├─ 每次从空对话开始，初判技能词 → 重新评分
         ├─ Stage 3 依据本次对话历史中的初判和评分标注原句
         ├─ 每次完整采样提交一次，独立执行 N 次
         └─ 先求跨度共识，再按需投票，全部失败时检查基线

各组分别写入 checkpoints.jsonl、predictions.jsonl 和 statuses.jsonl
```

下文命令均在项目根目录执行，使用[基线运行示例](helpfulness_inference.md#11-运行入口与全局参数)中的 `output/helpfulness_inference/helpfulness-demo/`。如使用其他基线，请替换该路径。第 2、3 节用同一条[归档查询](#6-历史运行示例) `idx=1` 对照两个流程，第 4、5 节提供新运行的命令。

## 1. 运行入口与输入准备

### 1.1 运行入口与全局参数

**[scripts/helpfulness_interaction/run.ps1](../scripts/helpfulness_interaction/run.ps1)**、**[code/helpfulness_interaction/runner.py](../code/helpfulness_interaction/runner.py)**、**[code/common/qwen_runtime.py](../code/common/qwen_runtime.py)**

#### Input

| 用途 | PowerShell 参数 | Python 参数 | 要求或默认值 |
| --- | --- | --- | --- |
| 运行名称 | `-RunId` | `--run-id` | 必填。新运行、预览和离线重聚合均使用各自未占用的名称 |
| Helpfulness 基线 | `-HelpfulnessRun` | `--helpfulness-run` | 新建反思或采样时必填，指向整个基线目录 |
| 模式 | `-Variant` | `--variant` | 默认 `multi_sample`，多轮反思用 `self_reflection` |
| 运行范围 | `-Scope` | `--scope` | 两种模式都只支持 `all` |
| 额外反思轮数 | `-ReflectionRounds` | `--reflection-rounds` | `R` 默认为 1，允许 0，仅自我反思可用 |
| 采样数 | `-Samples` | `--samples` | `N` 默认为 5，任意正整数，仅独立采样可用 |
| 采样温度 | `-Temperature` | `--temperature` | 仅独立采样可指定，默认 0.7，允许有限非负数，包括 0 |
| 字符区间 IoU 门槛 | `-IouThreshold` | `--iou-threshold` | 仅独立采样可指定，默认 0.4，范围 `(0, 1]` |
| 查询数 | `-Limit` | `--limit` | 正整数。按 `idx` 升序取前若干句，反思再筛选已完成的句子。省略时使用全部查询 |
| 模型与每阶段输出上限 | `-Model`、`-MaxTokens` | `--model`、`--max-tokens` | 默认继承 Helpfulness 基线，输出上限须为正整数 |
| 并发数 | `-Workers` | `--workers` | 默认 1，正整数。用于独立反思或采样，恢复时可以调整 |
| 断点恢复 | `-Resume` | `--resume` | 配合原运行 ID，自动识别已保存的模式 |
| 离线重聚合 | `-ReaggregateFrom` | `--reaggregate-from` | 指向已尝试全部采样位置的运行目录，配合新的运行 ID |
| 关闭进度 | `-NoProgress` | `--no-progress` | 隐藏标准错误流中的进度，标准输出保留 JSON 结果 |

PowerShell 另可用 `-PythonExecutable` 指定解释器，默认为 `python`。

#### Process

- **选择模式。** 新建反思必须指定 `-Variant self_reflection`。仅传 `-ReflectionRounds` 会与默认采样模式冲突。两种模式都只使用 Helpfulness 来源，无需 TRF 基线。
- **确定请求参数。** 两种模式继承 Helpfulness 基线的服务商、模型、输出上限、超时和重试设置。反思还继承温度。
- **估算调用量。** 自我反思为每个入选的目标句安排 `3 × R` 次调用，独立采样为每句安排 `3 × N` 次调用。以上估算不含基线调用。某个阶段失败后，后续阶段可能不再执行。客户端内部重试另计。

#### Output

正式运行写入 `output/helpfulness_interaction/<run-id>/`，预览写入 `output/helpfulness_interaction/.previews/<run-id>/`。下文按运行目录给出相对路径。

| 模式 | 组目录 | 一次提交的单位 | 最终预测依据 |
| --- | --- | --- | --- |
| 自我反思 | `self_reflection_all/` | 某句某轮的一个阶段 | 最后一轮 Stage 3，零轮沿用基线 |
| 独立采样 | `multi_sample_all/` | 某句的一个 `sample_id` | 共识、完整答案投票或合法基线 |


### 1.2 读取基线与保存输入快照

**[reflection_runner.py](../code/helpfulness_interaction/reflection_runner.py)**、**[sources.py](../code/helpfulness_interaction/sources.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[run_contract.py](../code/common/run_contract.py)**

#### Input

基线清单须符合当前格式，包含 `schema_version=6`、`mode=inference`、`branch=helpfulness`。两种模式均无需重新检索示例、计算向量或调用基线模型。注意来源目录中的两份提示词文件用途不同。

| 来源文件 | 自我反思 | 多次独立采样 |
| --- | --- | --- |
| `manifest.json`、`predictions.jsonl`、`statuses.jsonl` | 读取模型配置、原句、基线预测和状态，判断反思资格 | 读取相同信息，保留可供回退的基线预测 |
| `prompts.jsonl` | 对需要反思的句子，读取基线实际发送的三段用户提示词 | 不读取 |
| `process.jsonl` | 读取三次原始回答、入选示例及其伪标注 | 不读取 |
| `prompts/records.json` | 不读取 | 读取三段用户提示词、示例、伪标注和编号映射 |

#### Process

1. 核对清单和 `results_sha256` 中实际使用的预测、状态及过程文件摘要。按 `idx` 升序应用 `-Limit`，再判断每句是否需要反思。采样为每句准备 `1…N` 的位置。
2. **反思**按原顺序交替保存基线的用户提示词与模型回答，共 6 条消息。示例从 1 开始编号，按原顺序提取每个技能跨度的 `text`。同名技能保留重复项，负例对应空数组。
3. **采样**检查基线查询与提示词记录的原句是否一致，核对 `example_id_map` 与示例排列。每个示例只保留 `idx`、`sentence` 和 `pseudo_annotation`。例如目标句 `idx=1` 的第 4 例对应原始示例 `demo_idx=260`，两种编号不能互换。
4. **保存快照。** 当前的 `input_sha256` 用于核对输入数据，不包含提示词正文。反思恢复沿用已保存的前缀和任务。采样复用保存的三段提示词。使用带评分占位符的旧基线新建采样时，程序为采样快照生成精简的第三段提示词，原基线保持不变。

**评分理由的词数上限。** 新建独立采样或反思时，程序在 `input_snapshot.json` 的每条记录中保存 `max_reason_words=16`。从旧基线新建采样时，只更新第二轮输出要求中的旧词数限制，保留示例原文。新建反思时，旧基线已接受的评分仍可进入工作区，新生成的评分按 16 词校验。续跑已有实验则沿用其快照，缺少该字段的历史记录只要求理由为非空字符串，不追溯检查词数。

#### Output

`manifest.json` 记录来源路径、运行设置、状态和摘要。`input_snapshot.json` 的 `records` 按句保存以下内容。

| 内容 | 自我反思 | 多次独立采样 |
| --- | --- | --- |
| 查询与基线 | `idx`、`sentence`、`eligible`、`baseline_prediction` | `idx`、`sentence`、`baseline_status`、`baseline_prediction` |
| 示例 | `examples`，每项含 `example_id`、`sentence`、`skills` | `retrieval.demonstrations` 和 `example_id_map` |
| 对话材料 | `history`、`reflection_prefix`、`reflection_prompts` | 三段完整提示词 `prompts.stage1`、`prompts.stage2` 和 `prompts.stage3` |

<a id="6-多轮自我反思"></a>

## 2. 自我反思流程

### 2.1 筛选目标句与确定轮数

**[reflection_runner.py](../code/helpfulness_interaction/reflection_runner.py)**、**[reflection_state.py](../code/common/reflection_state.py)**

#### Input

`self_reflection` 把基线视为第 0 轮。`R` 表示在此基础上追加的完整三阶段轮数。两种运行都只支持 `scope=all`，反思仍须检查每句的基线状态。

#### Process

| 基线状态与轮数 | 如何处理 | 初始逐句状态 |
| --- | --- | --- |
| `complete` 且 `R > 0` | 读取基线三次问答和固定示例，准备每轮任务 | `pending` |
| `complete` 且 `R = 0` | 沿用基线预测，不发出新请求 | `complete` |
| `pending`、`request_error` 或 `format_error` | 跳过该句，保留基线预测，通常为 `null` | `skipped_source_invalid` |

#### Output

合格的每句计划新增 `3 × R` 次调用。归档基线共 326 句。

### 2.2 固定前缀、工作区与当前任务

**[reflection.py](../code/helpfulness_interaction/reflection.py)**、**[reflection_state.py](../code/common/reflection_state.py)**、**[reflection_render.py](../code/common/reflection_render.py)**

#### Input

沿用[基线推理](helpfulness_inference.md)和 [TRF 反思](trf_interaction.md#2-自我反思流程)的 `idx=1`。本例有 16 条入选示例。基线初判与最终标注都包含 `patient-centred` 和 `inclusive`。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive ."
}
```

#### Process

每次反思请求固定发送 3 条消息。程序从 `history` 中的三次模型回复提取初始判断。每完成一个阶段，只更新工作区中对应的那一项。

| 顺序与角色 | 内容 | 更新方式 |
| --- | --- | --- |
| 1. `system`，固定前缀 P | 任务说明、示例编号、例句、技能伪标注和目标句 | 同一题跨阶段、跨轮次保持不变 |
| 2. `user`，工作区 W | `stage1` 候选技能、`stage2` 各例评分和理由、`stage3` 带标签原句 | 各阶段最多保留一份最新可解析结果 |
| 3. `user`，当前任务 T | 轮号、本阶段要复核的内容和回答格式 | 每轮的三段任务在创建运行时生成，发请求时选取当前一段 |

假设每个阶段均返回可解析的结果，工作区按下表更新。

| 即将发出的请求 | 候选技能 | 示例评分和理由 | 带标签原句 |
| --- | --- | --- | --- |
| 第 1 轮 Stage 1 | 基线 | 基线 | 基线 |
| 第 1 轮 Stage 2 | 第 1 轮 | 基线 | 基线 |
| 第 1 轮 Stage 3 | 第 1 轮 | 第 1 轮 | 基线 |
| 第 2 轮 Stage 1 | 第 1 轮 | 第 1 轮 | 第 1 轮 |
| 第 2 轮 Stage 2 | 第 2 轮 | 第 1 轮 | 第 1 轮 |
| 第 2 轮 Stage 3 | 第 2 轮 | 第 2 轮 | 第 1 轮 |

工作区只保留结构化字段，不追加历史提示词、整段对话或跨度偏移数组。程序在本地更新工作区，无需额外的模型调用。工作区最多三项，长度仍会随评分数量和理由变化，没有单独的 token 上限。

#### Output

以下为第 1 轮 Stage 3 的实际消息。此时模型能看到本轮初判、本轮全部评分，以及基线留下的带标签原句。第 4 例只有 1 分，仍保留在固定前缀中。

<details>
<summary>查看 idx=1 的三条消息（前缀仅展示示例 1 和 4，工作区保留全部 16 项评分，长行已换行）</summary>

**消息 1，固定前缀 P**

```text
Self-reflection. Update your judgments from the latest structured results in the workspace; do not
review a full preceding conversation. Skill is the only label. The example answers are model
pseudo-labels and may be wrong.
Example 1:
Sentence: "You enjoy providing the best possible service demonstrating persistence patience and attentiveness ."
Pseudo-label: ["persistence", "patience", "attentiveness"]
[...]
Example 4:
Sentence: "Service-minded ."
Pseudo-label: []
[...]
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

**消息 2，工作区 W**

```text
stage1: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
stage2: {"helpfulness": [
  {"example_id": 1, "reason": "Demonstrates extracting adjectival traits as standalone skills.", "score": 5},
  {"example_id": 2, "reason": "Shows exclusion of outcome-focused phrases rather than traits.", "score": 2},
  {"example_id": 3, "reason": "Illustrates capturing complex behavioral competencies.", "score": 4},
  {"example_id": 4, "reason": "Highlights inconsistency in labeling single-word traits.", "score": 1},
  {"example_id": 5, "reason": "Shows omission of work style descriptors like structured.", "score": 2},
  {"example_id": 6, "reason": "Demonstrates extracting explicit skill nouns from context.", "score": 3},
  {"example_id": 7, "reason": "Shows exclusion of environmental contribution expectations.", "score": 2},
  {"example_id": 8, "reason": "Exemplifies extracting a list of distinct professional mindsets.", "score": 5},
  {"example_id": 9, "reason": "Shows omission of approach-based interpersonal skills.", "score": 2},
  {"example_id": 10, "reason": "Clearly identifies core management domains as skills.", "score": 5},
  {"example_id": 11, "reason": "Incorrectly includes job titles which are not skills.", "score": 2},
  {"example_id": 12, "reason": "Accurately extracts specific communication mannerisms.", "score": 4},
  {"example_id": 13, "reason": "Shows exclusion of general cooperation requirements.", "score": 2},
  {"example_id": 14, "reason": "Shows exclusion of service quality standards.", "score": 2},
  {"example_id": 15, "reason": "Fails to label clear personality traits as skills.", "score": 1},
  {"example_id": 16, "reason": "Correctly identifies specific task management actions.", "score": 4}
]}
stage3: {"annotated_sentence": "Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

**消息 3，当前任务 T**

```text
Self-reflection round 1.
Using this round's Stage 1 assessment and the helpfulness scores in the workspace, recheck missing
skills, incorrect labels and span boundaries. Use helpfulness as guidance without a hard score
cutoff.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert
<skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and
nonoverlapping. Preserve every character, including spaces, punctuation and case; removing tags must
reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

</details>

### 2.3 逐阶段复核与发布最终预测

**[reflection.py](../code/helpfulness_interaction/reflection.py)**、**[helpfulness_inference/core.py](../code/helpfulness_inference/core.py)**、**[AskQwen_interaction.py](../code/trf_interaction/AskQwen_interaction.py)**、**[skill_spans.py](../code/common/skill_spans.py)**

#### Input

每轮依次执行技能初判、示例重评和最终标注。各轮使用相同的示例、伪标注与目标句，任务文字更新轮号。新一轮可以修改上轮的判断。

#### Process

**Stage 1 复核候选技能。** 要求只返回布尔值 `has_skill` 和字符串列表 `skills`，两者须一致，字符串不能全为空白。第一轮的实际回答如下。

```json
{"has_skill":true,"skills":["patient-centred","inclusive"]}
```

若成功收到文本但无法解析这两个字段，程序仍将该文本记入成功回复列表。工作区保留上次有效初判，若此前没有有效初判则省略该项。初判为无技能也继续执行。

**Stage 2 重新评估全部示例。** `parse_stage2()` 要求外层对象只有 `helpfulness` 数组。每个评分对象只能有三个字段。

| 字段 | 校验规则 |
| --- | --- |
| `example_id` | 从 1 到实际示例数的整数，每个编号恰好一次。返回顺序可以不同，解析后按示例顺序排列 |
| `score` | 1～5 的整数，拒绝布尔值、浮点数和字符串 |
| `reason` | 每条示例的理由须为非空字符串，按 `len(reason.split())` 计 1～16 词。连续空白按一个分隔处理，连字符词计 1 词 |

有示例时，须完整覆盖本题全部编号。没有示例时，固定前缀写入 `No examples are available.`，评分应为 `{"helpfulness":[]}`。以下节选第一轮 16 条评分中的两条。

```json
{
  "helpfulness": [
    {"example_id":1,"score":5,"reason":"Demonstrates extracting adjectival traits as standalone skills."},
    {"example_id":4,"score":1,"reason":"Highlights inconsistency in labeling single-word traits."}
  ]
}
```

校验成功后，程序用解析结果更新 W，并把 Stage 2 回复和本轮 Stage 3 任务一起写入断点。若漏评、重复、越界、理由超长或字段不合规，整份评分记为 `format_error`，不进入 Stage 3。程序把原始回答保存在 `failed_responses.jsonl`，不截断理由。恢复时从该轮 Stage 2 重试。

<details>
<summary>查看当前模板生成的第一轮 Stage 1 和 Stage 2 任务（Stage 3 见第 2.2 节）</summary>

**Stage 1**

```text
Self-reflection round 1.
Reassess possible Skill terms in the target; check for omissions and non-skill text previously
included.
Return only JSON with exactly has_skill (boolean) and skills (string array). has_skill must equal
whether skills is nonempty; no skills: {"has_skill":false,"skills":[]}. No explanation.
```

**Stage 2**

```text
Self-reflection round 1.
Using this round's Stage 1 assessment, reassess how helpful each example is for extracting Skill
spans from the target. Reconsider earlier scores and reasons.
Return only JSON with exactly helpfulness. Rate example IDs 1 through 16 exactly once, with items
containing exactly example_id (integer), score (integer 1 to 5), and reason (one short sentence
of at most 16 words), e.g. {"helpfulness":[{"example_id":1,"score":4,"reason":"Relevant skill usage."}]}.
No explanation outside reason.
```

</details>

**Stage 3 复核技能边界。** 模型结合固定示例、当前初判、评分和上次标注重新判断。评分只作参考，没有硬性筛选门槛。回复只能包含 `annotated_sentence`，去掉技能标签后须能还原目标句。第一轮的回答如下。

```json
{"annotated_sentence":"Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

#### Output

**以末轮 Stage 3 为准，不对各轮投票。** 下面对照 `idx=1` 的第 4 例 `Service-minded .`。这条例句的伪标注始终是 `[]`。

| 判断时点 | 第 4 例评分 | 第 4 例的理由原文 | 目标句的最终跨度 |
| --- | ---: | --- | --- |
| 基线 | 1 | Fails to identify service-minded as a valid skill. | `patient-centred`、`inclusive` |
| 第 1 轮 | 1 | Highlights inconsistency in labeling single-word traits. | `patient-centred`、`inclusive` |
| 第 2 轮 | 1 | Contradicts extraction of single-word traits like inclusive. | 空集合 |

两轮中，16 条示例各自的分数都没有变化，理由有所更新。第二轮初判仍列出两个候选技能，最终回答却返回了未加标签的完整原句。这是一次成功的无技能预测，不能仅凭某条示例的分数推断修改原因。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive .",
  "prediction": {"has_skill": false, "spans": []}
}
```

任一阶段的请求失败、Stage 2 评分无效或 Stage 3 格式错误都会中止该句，其他句子继续执行。入选句在指定轮次全部成功前，正式预测为 `null`，不会发布上一轮答案。

## 3. 多次独立采样流程

### 3.1 从空对话执行三阶段采样

**[sampling_runner.py](../code/helpfulness_interaction/sampling_runner.py)**、**[AskQwen_helpfulness.py](../code/helpfulness_inference/AskQwen_helpfulness.py)**、**[core.py](../code/helpfulness_inference/core.py)**

#### Input

- `manifest.json`
- `predictions.jsonl`
- `statuses.jsonl`
- `prompts/records.json`

#### Process

**一次采样就是一次新对话。** 如果把同一句话采样 5 次，模型就会分别做 5 次判断。每次都用相同的目标句和示例，但模型看不到基线的回答，也看不到其他采样的回答。

以 `idx=1` 的目标句为例。

> Work in a way that is patient-centred and inclusive .

假设这是**第 1 次采样**。模型在同一段对话里依次回答三个问题。

1. **哪些词可能是技能？** 模型先读目标句，列出候选词，例如 `patient-centred` 和 `inclusive`。这只是初步判断。即使模型一个词也没选，后面两步仍会继续。
2. **哪些示例能帮助判断？** 模型看到自己的初判和 16 条示例。每条示例都附有一份供参考的技能标注，这些标注也可能有错。模型给每条示例打 1～5 分，并用不超过 16 个英文单词的一句话说明理由。比如，第 4 条示例 `Service-minded .` 没有标出任何技能。如果模型认为它对判断目标句帮助很小，就可以给它 1 分。
3. **最终要在原句里标出哪些技能？** 模型从本次对话中读取初判、示例、伪标注、评分和理由。即使示例只得 1 分，也仍可参考。它可以修改初判，最后只在原句中加上 `<skill>` 标签。若没有技能，就原样返回整句。

例如，模型决定保留两个候选词时，第三步会给出这样的标注。

```text
Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> .
```

**第 2 次采样**从同一句原文重新开始。模型会重新找候选词，再给同样的 16 条示例逐一打分。它看不到上一次给第 4 条的分数，也看不到上一次的最终标注。两次结果可以相同，也可以不同。

等 5 次采样都尝试过，程序再按[第 3.2 节](#32-按跨度计算共识)汇总结果。示例的分数只帮助模型判断，每次有效采样最多投一票。

<details>
<summary>查看每一步发送的消息和校验规则</summary>

`U` 表示程序发给模型的提示词，`A` 表示模型在本次对话中的回答。数字对应阶段。同一目标句的三条提示词在各次采样中相同。每次采样只使用本次对话的回答。

| 阶段 | 发给模型的消息 | 程序如何处理回答 |
| --- | --- | --- |
| Stage 1 初判 | `[U1]` | 把 A1 加入本次对话，不单独校验初判字段 |
| Stage 2 评分 | `[U1, A1, U2]` | 按[示例评分规则](#23-逐阶段复核与发布最终预测)检查 A2。每个编号恰好出现一次，分数须为 1～5 的整数，每条理由须为 1～16 词 |
| Stage 3 标注 | `[U1, A1, U2, A2, U3]` | [技能跨度解析器](../code/common/skill_spans.py)检查 `annotated_sentence`。标签必须成对出现，不能空置、嵌套或重叠。去掉标签后逐字符核对原句，仅允许在标签外修复[限定的等长乱码替换](helpfulness_inference.md#18-校验技能标签与字符跨度) |

没有示例时仍执行三个阶段，Stage 2 应返回 `{"helpfulness":[]}`。任一请求失败记为 `request_error`，评分或最终标注未通过校验记为 `format_error`。理由超长时不调用 Stage 3，原始回答保存在 `failed_responses.jsonl`。失败只会结束当前这一次采样，其他采样继续。续跑时从该次采样的 Stage 1 重试。

</details>

<details>
<summary>查看第 4 条示例及其评分如何进入第三轮对话</summary>

自我反思把评分写进工作区。独立采样保留本次对话的原始问答。以下用第 4 条示例说明，U2 和 A2 只展示相关片段。

**U1，读取基线保存的技能初判提示词**

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List each
possible skill term, or represent None with has_skill=false and skills=[]. Return only a JSON object
with boolean has_skill and string-list skills. If has_skill=true, skills must be nonempty.
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

**U2，使用固定的示例与伪标注**

```text
Assess how helpful each example is for extracting Skill spans from the target sentence. Use the
earlier preliminary Skill-term assessment. The example answers below are model pseudo-labels and may
be wrong. Score each example exactly once from 1 (least helpful) to 5 (most helpful), and give a
short reason. Do not treat retrieval consistency as a helpfulness score.
[...]
Example 4:
Sentence: "Service-minded ."
Pseudo-label: []
[...]
Output check: Return only a JSON object with exactly one key, helpfulness. Rate example IDs 1
through 16 exactly once. Every item must have exactly these three keys in this order:
{"example_id":1,"score":4,"reason":"One short sentence."}. score must be an integer from 1 to 5;
reason must be one short sentence of at most 16 words. Put all explanation text inside reason, never
in a key. Check the keys and IDs silently before sending.
```

**A2，模型在本次采样中给出的评分（示意）**

```json
{"example_id":4,"score":1,"reason":"Highlights inconsistency in labeling single-word traits."}
```

**U3，沿用对话历史并标注目标原句**

模型通过 `example_id=4` 将 A2 中的评分和理由对应到 U2 中的 `Service-minded .`。U3 无需重复这些内容。

```text
Use the earlier Skill-term assessment and the Stage 2 helpfulness scores and reasons to mark
Skill spans in the target sentence. Match each rating to its example by example_id. The
initial assessment may be revised. Pseudo-labels may be wrong. Use helpfulness as guidance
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

#### Output

每次采样结束后，程序都会保存结果。运行结束后，可以在 `checkpoints.jsonl` 中按句子编号 `idx` 和采样编号 `sample_id` 查看。成功时保存本次预测，失败时记录错误并将 `prediction` 设为 `null`。如果失败阶段收到了模型回答，可在运行根目录的 `failed_responses.jsonl` 中按相同编号查看原文。

归档中，`idx=1` 的 5 次采样都标出了 `patient-centred` 和 `inclusive`。下面是汇总后的结果。`start` 和 `end` 表示技能在原句中的位置，从 0 开始计数，包含起点、不包含终点。例如 `sentence[22:37]` 取出的就是 `patient-centred`。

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

同一句话在[两轮自我反思](#23-逐阶段复核与发布最终预测)后得到的是无技能预测。反思看最后一轮的标注，独立采样则汇总多次判断。

### 3.2 按跨度计算共识

**[voting.py](../code/trf_interaction/voting.py)**、**[consensus.py](../code/self_annotator/consensus.py)**、**[hard_span_matcher.py](../code/self_annotator/hard_span_matcher.py)**

#### Input

**投票时，程序比较的是每次采样最终在原句里标出了哪些文字。** 圈出的一段连续文字叫作一个**跨度**。例如，`planning` 和 `project planning` 的起点不同，算作两个跨度。

[上一节](#31-从空对话执行三阶段采样)里，5 次采样都在相同位置标出了 `patient-centred` 和 `inclusive`，所以两处各得 5 张精确票。第二步给示例打的 1～5 分只帮助模型决定怎么标。即使某个示例得了 5 分，也不会让这次采样多投几票。

如果每次圈出的范围不一样呢？Helpfulness 和 [TRF](trf_interaction.md#32-按跨度计算共识) 共用投票代码。下面沿用同一组模拟结果，假设 5 次采样都成功。

> Strong project planning skills and SQL experience are required.

| 采样次序 | 在原句里圈出的文字 |
| --- | --- |
| 第 1 次 | `project planning` |
| 第 2 次 | `project planning` |
| 第 3 次 | `planning`、`SQL` |
| 第 4 次 | `planning`、`SQL` |
| 第 5 次 | `project planning skills`、`SQL` |

#### Process

**先看这句话有没有技能，再看每处技能应该从哪里标到哪里。**

1. **这句话里有技能吗？** 5 份有效回答里，至少 3 份标出了技能，程序就继续比较位置。至少 4 份明确回答无技能，就直接判为无技能。两边都没达标时，改用[完整答案投票](#33-完整答案投票与基线回退)。本例 5 份回答都标出了技能。
2. **哪些地方圈得完全一样？** 第 3、4、5 次都圈出了同一处 `SQL`，起点和终点完全相同。`SQL` 拿到 3 张**精确票**，可以直接保留。再看句子前半段，`project planning` 得了 2 票，`planning` 得了 2 票，`project planning skills` 得了 1 票，没有一种圈法达到 3 票。
3. **这三种圈法有什么共同点？** 它们都圈到了同一个 `planning`，分歧在于前面要不要带上 `project`，后面要不要带上 `skills`。程序把这些重叠的标注放在一组，称为一个**跨度家族**。本例至少要有 3 次采样标到同一处，程序才会比较边界。这里 5 次都标到了。
4. **哪种圈法得到的支持最多？** 程序把每种圈法和这组里的 5 次标注逐一比较。用两段标注重合的字符数除以它们合起来覆盖的字符数，就能算出重合比例。按默认规则，重合比例达到 40%，就给这种圈法记 1 张**边界支持票**。

以 `planning` 为例。它有 8 个字符，`project planning` 连空格有 16 个字符，两者重合了 8 个，比例是 50%。所以第 3、4 次虽然只圈了 `planning`，也能为 `project planning` 各贡献 1 张边界支持票。

| 候选范围 | 完全相同的标注 | 达到 40% 重合要求的采样 | 边界支持票 |
| --- | ---: | --- | ---: |
| `project planning` | 2 次 | 第 1、2、3、4、5 次 | **5** |
| `planning` | 2 次 | 第 1、2、3、4 次 | 4 |
| `project planning skills` | 1 次 | 第 1、2、5 次 | 3 |

本例至少需要 3 张边界支持票。`project planning` 得到了全部 5 次采样的支持，因此胜出。表中每一行单独计算，同一次采样可以支持多个候选范围，对同一个候选最多贡献 1 票。

**如果还是选不出边界呢？** 只要有一处获得足够支持却无法确定边界，程序就会改用[完整答案投票](#33-完整答案投票与基线回退)，从实际出现过的答案里选一份作为整句结果。之前暂时保留的 `SQL` 也要以那份答案为准。

<details>
<summary>采样失败、回答无技能或补跑时，票数怎么算？</summary>

同一句话（`idx`）计划采样 `N` 次。只要还有采样未完成（`pending`），该句的 `prediction` 就保持为 `null`。等所有采样都尝试过，程序按 `sample_id` 读取最新结果。同一编号即使补跑多次也只计一次。

- **有效回答**包括标出了技能的回答和明确判断无技能的回答，两者的状态都是 `complete`。
- **失败**包括 `request_error` 和 `format_error`。它们既不计入有效回答数 `V`，也不给无技能投票。

TRF、Helpfulness 和[自我标注器](self_annotator.md#16-存在性投票与跨度共识)共用共识规则。至少有 3 份有效回答才判断共识。按当前配置，有技能、精确跨度、家族支持和边界支持都需要有效回答的 60%，无技能需要 80%。票数向上取整，即 `M = ceil(0.6V)`、`K = ceil(0.8V)`。

| 有效回答数 V | 有技能、精确跨度、家族及边界支持门槛 M | 无技能门槛 K |
| ---: | ---: | ---: |
| 0 | 检查基线 | — |
| 1～2 | 直接对有效完整答案投票 | — |
| 3 | 2 | 3 |
| 4 | 3 | 4 |
| 5 | 3 | 4 |
| 6 | 4 | 5 |

例如，假设前两次都回答无技能，第 3、4 次只标出 `SQL`，第 5 次在第二步漏评了一条示例。

- **补跑前**，第 5 次因评分格式错误而失败。4 份有效回答里，有技能和无技能各 2 票，都没达标。按[完整答案投票规则](#33-完整答案投票与基线回退)，两种答案的票数和平均集合 Jaccard 也相同，最早出现的无技能答案胜出。
- **补跑后**，若第 5 次成功并标出 `SQL`，就有 5 份有效回答。`SQL` 获得 3 张精确票，直接入选。

</details>

<details>
<summary>40% 的重合要求怎样计算？边界支持票相同时怎么选？</summary>

重合比例用字符区间的交并比（IoU）计算。两个区间的交集长度除以并集长度，就是 IoU。位置从 0 开始，包含起点、不包含终点，区间内的空格计入长度。新建采样可用 `-IouThreshold` 调整默认门槛 0.4。

| 比较的两个范围 | 共同覆盖 / 合计覆盖 | 是否互相支持 |
| --- | ---: | --- |
| `planning` 与 `project planning` | 8 / 16 = 0.500 | 是 |
| `project planning` 与 `project planning skills` | 16 / 23 ≈ 0.696 | 是 |
| `planning` 与 `project planning skills` | 8 / 23 ≈ 0.348 | 否 |

先排除边界支持票不足有效回答数 60% 的候选。其余候选先比**边界支持票数**，并列时比**平均 IoU**，仍并列时比**精确票数**。第一名在三项上仍然并列或无人达标时，该处边界无法确定。程序不会根据文字长短或出现顺序决定边界。

| 候选范围 | 字符区间 | 边界支持票 | 平均 IoU | 精确票 |
| --- | --- | ---: | ---: | ---: |
| `project planning` | `[7, 23)` | 5 | 0.7391 | 2 |
| `planning` | `[15, 23)` | 4 | 0.6696 | 2 |
| `project planning skills` | `[7, 30)` | 3 | 0.6174 | 1 |

计算平均 IoU 时，只考虑标到了这一处的采样。相同边界按 1 计，低于门槛的比较也保留原值。例如 `planning` 的平均 IoU 为 `(0.5 + 0.5 + 1 + 1 + 8/23) ÷ 5 ≈ 0.6696`。本例第一项就分出了胜负，程序以 `family_hard_match` 接受 `project planning`。

</details>

<details>
<summary>同一段文字，有人拆成两个技能、有人合成一个，怎么处理？</summary>

程序先保留精确票达标的跨度，排除与它们重叠的低票标注。剩下的标注只要直接或间接重叠，就归入同一个家族。仅首尾相接不算重叠。同一次采样即使在同一个家族里圈出了两段，也只算一次支持。获得至少 60% 有效回答支持的家族，才进入[家族硬匹配](self_annotator.md#17-跨度家族硬匹配)。

以 `Experience with Python and SQL is required.` 为例，方括号表示圈出的范围。

| 采样次序 | 标注结果 |
| --- | --- |
| 第 1、2 次 | `[Python] and [SQL]` |
| 第 3、4 次 | `[Python and SQL]` |
| 第 5 次 | 无技能 |

`Python` 和 `SQL` 各自都和 `Python and SQL` 重叠，因此三种范围属于同一家族。这个家族有 4 次采样支持，达到 3 票门槛。但第 1、2 次采样都在这个家族内圈了两段，程序判为拆分与合并冲突（`family_split_merge_conflict`），不再计算这个家族的 IoU，整句转入完整答案投票。Helpfulness 的[归档示例 `idx=226`](#33-完整答案投票与基线回退)也遇到了这种情况。

</details>

<details>
<summary>查看从有效回答到最终预测的完整流程图</summary>

当句子被判为有技能时，至少要保留一个跨度，所有达到支持门槛的家族都要能选出边界，最终各跨度之间也不能重叠。任一条件不满足，整句转入完整答案投票。

```mermaid
flowchart TD
    A["读取同一句的 N 个采样位置"] --> B{"还有 pending？"}
    B -->|有| C["等待，prediction = null"]
    B -->|无| D{"有效回答数 V 为 0？"}
    D -->|是| E{"有已完成且合法的基线？"}
    E -->|有| F["沿用基线预测"]
    E -->|无| G["technical_error，prediction = null"]
    D -->|否| T{"有效回答数 V 至少为 3？"}
    T -->|否| W["对有效样本的完整答案投票"]
    T -->|是| H["按当前 V 计算门槛 M 和 K"]
    H --> I{"无技能票数达到 K？"}
    I -->|是| J["输出无技能"]
    I -->|否| L{"有技能票数达到 M？"}
    L -->|否| W
    L -->|是| O["接受精确跨度，再处理剩余重叠家族"]
    O --> Q{"有保留跨度、无冲突且无未解决家族？"}
    Q -->|是| R["输出共识跨度"]
    Q -->|否| W
```

</details>

#### Output

本例最后保留 **`project planning` 和 `SQL`**。`SQL` 靠 3 张精确票直接入选，`project planning` 靠 5 张边界支持票胜出。回看开头的表格，5 份回答里没有一份同时圈出了这两个准确范围。逐处计票后，程序把两处都有足够支持的标注合在了一起。

```text
Strong <skill>project planning</skill> skills and <skill>SQL</skill> experience are required.
```

`predictions.jsonl` 中对应的 `prediction` 如下。

```json
{
  "has_skill": true,
  "spans": [
    {"start": 7, "end": 23, "text": "project planning"},
    {"start": 35, "end": 38, "text": "SQL"}
  ]
}
```

<details>
<summary>归档示例 idx=55，为什么最后选了 packing，而没有选 packing orders？</summary>

下面按当前规则复算文档中记录的 5 份 Helpfulness 回答。

```text
As a warehouse worker you will primarily be picking and packing orders with a hand scanner
```

| `sample_id` | 本次预测包含的技能 |
| ---: | --- |
| 1 | `picking`、`packing`、`hand scanner` |
| 2 | `picking`、`packing`、`hand scanner` |
| 3 | `picking and packing orders`、`hand scanner` |
| 4 | `picking`、`packing orders`、`hand scanner` |
| 5 | `picking`、`packing orders`、`hand scanner` |

1. **先看确定的部分。** `picking` 有 4 张精确票，`hand scanner` 有 5 张，都达到 3 票门槛。第 3 次把 `picking and packing orders` 整段圈在一起，与已经保留的 `picking` 重叠。这段长标注退出边界比较。
2. **再看有分歧的部分。** 第 1、2 次圈了 `packing`，第 4、5 次圈了 `packing orders`。两种圈法各得 2 张精确票，合起来有 4 次采样标到了这一处。它们的字符区间分别是 `[56, 63)` 和 `[56, 70)`，重合比例为 `7/14 = 0.5`。两者各得 4 张边界支持票，平均 IoU 都是 0.75，精确票也相同，仍然分不出胜负。
3. **最后比较整句。** 第 1、2 次的完整答案相同，第 4、5 次的完整答案也相同，两种答案各得 2 票。第 3 次仍是一份有效的完整答案，也参与相似度计算。两种领先答案的平均集合 Jaccard 都是 0.65，按[第 3.3 节](#33-完整答案投票与基线回退)的规则，最早出现的第 1 份答案胜出，因此最终保留 `packing`。

```json
{
  "has_skill": true,
  "spans": [
    {"start": 44, "end": 51, "text": "picking"},
    {"start": 56, "end": 63, "text": "packing"},
    {"start": 78, "end": 90, "text": "hand scanner"}
  ]
}
```

</details>

### 3.3 完整答案投票与基线回退

**[voting.py](../code/trf_interaction/voting.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**

#### Input

共识为 `accepted` 或 `negative` 时直接使用结果。若共识为 `unsolved` 或 `abstained` 且至少有 1 份有效回答，转入完整答案投票。唯一的有效回答会直接胜出。仅当 `V=0` 时检查基线。

#### Process

1. **按完整答案计票。** 将每个预测的 `(start, end, text)` 排序。顺序不同但内容相同的跨度集合算同一答案。同名词在不同位置算不同跨度。合法的无技能答案是空集合。
2. **只在最高票并列时比较集合 Jaccard。** 每个并列候选与所有有效采样逐一计算 `J(A,B) = |A ∩ B| / |A ∪ B|`，求平均后取最高者。重复答案按实际出现次数计权，空集对空集为 1，空集对非空集为 0。这里比较完整跨度是否相同，部分重叠不会折算成半票。
3. **若平均值仍相同**，选择最早支持该答案的 `sample_id`。失败位置跳过，后续采样保留原编号。
4. **若没有任何有效采样**，仅当来源状态为 `complete` 且其预测通过跨度校验时沿用基线。否则返回 `prediction=null`，状态为 `technical_error`。

#### Output

| 归档句子 | 实际投票情况 | 最终结果 |
| --- | --- | --- |
| `idx=8` | 第 1、3、4 次为空集，第 2、5 次给出相同的两个跨度。无技能票未达 K=4，有技能票未达 M=3 | 空集以 3 比 2 获胜 |
| `idx=229` | 五份完整答案各 1 票，按采样编号计算的平均 Jaccard 约为 0.3900、0.3400、0.3667、0.4500、0.2667 | 第 4 次的完整答案获胜 |
| `idx=226` | 第 1 次评分格式错误，剩余两份完整答案各 2 票，平均 Jaccard 都为 0.625 | 取最早的有效答案，即第 2 次 |

**为什么 `idx=226` 要比较完整答案？** 第 1 次评分失败，因此 `V=4`、`M=3`。第 2、3 次都标出 `Research-based teaching supervision` 和 `examination`。第 4、5 次将前一个跨度拆成 `Research-based teaching` 和 `supervision`，同时保留 `examination`。长跨度与两个短跨度各得 2 张精确票，均未达到 M。它们组成一个家族，第 4、5 次各贡献两个成员，触发 `family_split_merge_conflict`，整句转入完整答案投票。

两种答案只共享一个精确跨度，并集有四个，集合 Jaccard 为 1/4。每种答案与两个相同答案、两个不同答案比较，平均值均为 `(1 + 1 + 0.25 + 0.25) / 4 = 0.625`。原编号最早的有效回答为第 2 次，因此保留长跨度和 `examination`。

上述票数和分数根据采样断点离线计算。程序不单独导出逐跨度票数、候选排名或两两 Jaccard 明细。

## 4. 离线预览与在线运行

### 4.1 离线预览

**[code/helpfulness_interaction/preview.py](../code/helpfulness_interaction/preview.py)**、**[runner.py](../code/helpfulness_interaction/runner.py)**

#### Input

使用当前格式的 `output/helpfulness_inference/helpfulness-demo/`。以下两条命令各取第一句，分别预览两轮反思和五次采样。

#### Process

```powershell
python -B .\code\helpfulness_interaction\preview.py --run-id helpfulness-reflect-preview `
  --helpfulness-run output/helpfulness_inference/helpfulness-demo `
  --variant self_reflection --reflection-rounds 2 --limit 1

python -B .\code\helpfulness_interaction\preview.py --run-id helpfulness-sample-preview `
  --helpfulness-run output/helpfulness_inference/helpfulness-demo `
  --variant multi_sample --samples 5 --temperature 0.7 --iou-threshold 0.4 --limit 1
```

#### Output

在 `output/helpfulness_interaction/.previews/<run-id>/` 查看 `manifest.json`、`input_snapshot.json` 和组内的初始断点、预测与状态文件。

- **反思预览**可检查 `reflection_prefix`、`reflection_prompts` 和 `history`。首句合格时，两轮共计划 6 次请求。后续工作区用运行时的回答更新，预览不能预知这些回答。
- **采样预览**可检查 `example_id_map`、三段完整提示词和编号 1～5 的待执行断点，计划 15 次请求。

预览不读取模型凭据、不启动线程池、不调用模型。要正式执行，请新建在线运行。预览不接受 `--resume` 或 `--reaggregate-from`。


<a id="独立反思并发"></a>

### 4.2 并发运行

**[scripts/helpfulness_interaction/run.ps1](../scripts/helpfulness_interaction/run.ps1)**、**[reflection_executor.py](../code/common/reflection_executor.py)**、**[concurrent_executor.py](../code/common/concurrent_executor.py)**

#### Input

以下两个独立实验都使用同一份 Helpfulness 基线，各取前 10 句。若要运行全量数据，使用覆盖全部目标句的基线并去掉 `-Limit 10`。在线请求所需的环境变量见[第 1.1 节](#11-运行入口与全局参数)。

#### Process

**两轮自我反思。** 如果 10 句都已完成基线推理，且后续阶段均成功，共发出 60 次阶段请求。

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-reflect-r2 `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -Variant self_reflection -ReflectionRounds 2 -Limit 10 -Workers 4
```

**五次独立采样。** 若每次都完成三个阶段，10 句共执行 50 个 sample，发出 150 次阶段请求。

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-sample-n5 `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -Variant multi_sample -Samples 5 -Temperature 0.7 -IouThreshold 0.4 -Limit 10 -Workers 4
```

`-Workers 4` 将单进程并发上限设为 4。反思按 `idx` 调度，不同句子可以并行，同一句须先提交当前阶段才能继续。采样按 `(idx, sample_id)` 调度，同一句的多个 sample 也可并行。每个工作线程复用独立客户端，主线程按原编号写入结果。

#### Output

运行目录分别为 `output/helpfulness_interaction/helpfulness-reflect-r2/` 和 `output/helpfulness_interaction/helpfulness-sample-n5/`。断点和预测按编号排列。采样完成顺序不影响平票时的选择。

## 5. 保存与恢复

### 5.1 逐句文件与运行统计

**[reflection_checkpoints.py](../code/common/reflection_checkpoints.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[checkpoint_log.py](../code/common/checkpoint_log.py)**、**[failed_responses.py](../code/common/failed_responses.py)**

#### Input

每次提交时，主线程将结果追加到运行根目录的 `checkpoint_updates.jsonl`，执行 `flush` 和 `fsync`。反思每个阶段提交一次，采样每个 sample 提交一次。执行中以终端和增量日志为准，组内导出文件可能尚未刷新。

自我反思和多次采样失败时，如果模型已返回文字，程序会在运行根目录的 `failed_responses.jsonl` 中追加一条记录。日志覆盖回答校验失败（`format_error`），也覆盖已收到回答但用量异常或模型拒答等请求错误（`request_error`）。拒答没有正文时保存拒答理由。

按 `idx`、`group`、`stage` 和反思轮次 `round` 或采样编号 `sample_id` 定位，比较原句 `sentence`、失败阶段的回答 `raw_response` 和错误信息 `error`。回答保留原始空格和换行，当前 API 密钥会被脱敏。

每次失败单独记录，补跑成功后仍保留历史。日志仅供排查，不参与断点恢复或投票。未收到正文的请求错误仍可在断点中查看。旧运行中未保存的回答无法补录。

#### Process

正常结束、可安全保存的中断或恢复时，程序合并增量记录，更新组内断点和逐句结果。已合并的日志会被清理。下图以两轮反思为例。独立采样的组目录名为 `multi_sample_all/`，其中也有相同的三种文件。

```text
output/helpfulness_interaction/helpfulness-reflect-r2/
├── manifest.json
├── input_snapshot.json
├── checkpoint_updates.jsonl        有未合并记录时保留
├── failed_responses.jsonl          首次有失败回答可记录时创建
└── self_reflection_all/
    ├── checkpoints.jsonl
    ├── predictions.jsonl
    └── statuses.jsonl
```

#### Output

| 文件 | 反思 | 采样 |
| --- | --- | --- |
| `checkpoints.jsonl` | 每句一行，含 `idx`、`responses`、`stage3_prompts`、`status`、`error`、`prediction`、`checkpoint_sha256` | 每个 `(idx, sample_id)` 一行，保存当前 `status`、`prediction`、`error` 和 `checkpoint_sha256` |
| `predictions.jsonl` | 每句的 `idx`、`sentence` 和最终 `prediction` | 同样的三个字段，内容为聚合后的预测 |
| `statuses.jsonl` | `idx`、`status`、`error`，可区分跳过、待处理、失败和完成 | `idx`、`status`、`has_errors`，单次错误详情见采样断点 |
| `manifest.json` | `usage_requests` 按提交顺序记录成功阶段，`usage_all_attempts` 跨次累计其用量 | `settings.voting` 保存投票参数，`performance` 记录最近一次有任务的在线执行 |

**如何看懂状态？**

- 反思的 `skipped_source_invalid` 表示本组没有发出该句的请求。`pending`、`request_error`、`format_error` 表示待执行或需恢复的任务。已完成的任务为 `complete`。
- 采样的逐句状态 `complete` 表示已得到合法预测。比如 `idx=226` 只成功了 4 次，仍可输出预测，此时 `has_errors=true`。没有可用答案时为 `technical_error`。仍有待执行任务时为 `pending`。
- 独立反思有任务失败，或采样有样本失败，即使已有部分有效预测，运行仍可标为 `completed_with_errors`。在这些情况下，Python 入口返回 1，PowerShell 脚本随之报错。查看组内状态确认失败范围后再恢复。

**如何核对用量？** 两种模式的 `performance` 都只统计最近一次有待办任务的在线执行，含 `workers`、`elapsed_seconds`、`completed_tasks`、`failed_tasks`、`tasks_per_minute`、`stage_latency_ms`、`retry_count`、`total_tokens`、`checkpoint_writes` 和 `checkpoint_seconds`。反思还记录 `completed_stages`、`failed_stages`、`skipped_stages` 和 `requests_per_minute`。详见[独立反思性能统计](trf_interaction.md#独立反思性能统计)。

独立反思的 `usage_all_attempts` 累计成功阶段的输入、输出、总计及缓存 token。用量明细按阶段提交顺序追加。采样的每个 sample 计作一个任务，断点不保存原始回复、评分、实际 Stage 3 提示词、逐次用量或历史尝试。


### 5.2 从中断或失败处续跑

**[reflection_state.py](../code/common/reflection_state.py)**、**[reflection_checkpoints.py](../code/common/reflection_checkpoints.py)**、**[sampling.py](../code/trf_interaction/sampling.py)**

#### Input

保留整个运行目录，特别是 `manifest.json`、`input_snapshot.json`、各组 `checkpoints.jsonl` 及尚未合并的 `checkpoint_updates.jsonl`。指定原运行 ID 和 `-Resume` 即可。恢复可以调整并发数，省略 `-Workers` 时使用 1。

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-reflect-r2 -Resume -Workers 2
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-sample-n5 -Resume -Workers 2
```

#### Process

1. **核对运行。** 按清单识别模式，检查分支、配置、输入数据和显式传入的参数。如果原始来源清单仍在，还会检查服务商。若需修改轮数、采样数、IoU 门槛、温度、模型或查询范围，应另建运行。
2. **重放日志。** 校验完整断点与增量记录的 `checkpoint_sha256`、分组、位置和进度。增量日志只重放以换行结束的完整记录，忽略末尾未换行的残片。已换行的损坏记录会报错。不同运行或不同分支的断点不能混用。
3. **恢复任务。** 反思仅为有待办阶段的句子重建工作区。逐阶段从后向前查找最近有效回复，缺少时回到基线。采样则保留成功位置，只补失败或未执行的位置。按 Ctrl+C 中断并发运行时，程序停止分派新任务，等待在途请求结束并保存可提交的结果。

| 中断位置 | 恢复动作 |
| --- | --- |
| 反思第 2 轮 Stage 2 已提交，第 3 阶段尚未成功 | 已有 5 条成功回复，使用当轮随 Stage 2 保存的 `stage3_prompts[1]`，只重试第 2 轮 Stage 3 |
| 反思 Stage 2 漏评一条例句 | 失败回复不进入 `responses`，恢复时从该轮 Stage 2 继续 |
| `idx=308` 的第 4 次采样在 Stage 2 失败，另外 4 次成功 | 只重做 `sample_id=4` 的完整三阶段对话，位置编号保持不变 |
| 所有任务都已成功提交，但导出中断 | 根据断点重建结果，无需重新请求模型 |

#### Output

反思直接读取保存的前缀和任务，按已提交的成功回复数确定轮次和下一阶段，校验末轮 Stage 3 与最终预测是否一致。采样在补跑期间将该句的预测暂置为 `null`，待本次重试全部返回后重新聚合。每个位置只计最新结果，成功样本不会重复投票。恢复时复用快照中的三段提示词。若旧采样快照的第三段仍含评分占位符，重试时仅在内存中换用当前精简提示词，保留原快照和已完成的样本。


### 5.3 对已有采样离线重新聚合

**[sampling.py](../code/trf_interaction/sampling.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[voting.py](../code/trf_interaction/voting.py)**

#### Input

以当前格式的 Helpfulness 采样运行目录为来源。所有位置均须至少尝试过一次，允许有失败。若仍有 `pending` 位置，先恢复原采样运行。TRF 采样、反思结果和预览目录不能作为聚合来源。

#### Process

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-sample-revote `
  -ReaggregateFrom output/helpfulness_interaction/helpfulness-sample-n5
```

读取来源的完整断点和未合并日志，逐句统计 `V` 并重新计算门槛，不调用模型、不改写源目录。使用新的 `-RunId`，不能同时指定 `-Resume`、`-Workers` 或修改采样数、IoU 门槛、温度、模型和查询范围。

恢复与离线重聚合均校验 `voting_version`。当前版本为 `skill-span-consensus-fallback-v6-iou`，`settings.voting.aggregation` 保存与自我标注器共用的配置。使用旧投票版本的采样运行不能直接续跑或重聚合。

#### Output

新目录 `output/helpfulness_interaction/helpfulness-sample-revote/` 包含清单、输入快照和 `multi_sample_all/` 下的三个文件。清单写入 `offline_reaggregation=true` 和 `reaggregation_source`。此目录不能用 `-Resume` 补采样。需要补跑时恢复原采样运行，再另建聚合目录。来源仍有失败位置时，重聚合也会保留相应的错误状态。


## 6. 历史运行示例

以下两个实验都以 `Helpfulness-f1-1215` 为基线，示例集与测试集均为 `skill_sentences.json`。反思归档为 `output/helpfulness_interaction/Helpfulness-reflection-r2-1215/`，采样归档为 `output/helpfulness_interaction/Helpfulness-sampling-n5-1215/`。**归档使用旧版格式，仅供复核，不可直接作为当前命令的恢复或重聚合来源。**

| 核对项 | 两轮自我反思 | 五次独立采样 |
| --- | --- | --- |
| 配置 | `R=2`，温度 0.0，并发 4 | `N=5`，温度 0.7，IoU 门槛 0.5，并发 4 |
| 查询与任务 | 326 句中 325 句入选，1 句因基线失败跳过 | 326 句全部采样，共 1,630 次 |
| 阶段或采样结果 | 1,934 个阶段成功，4 个格式错误，12 个后续阶段未执行 | 1,625 次采样成功，5 次评分格式错误 |
| 逐句状态 | 321 句 `complete`，4 句 `format_error`，1 句 `skipped_source_invalid` | 326 句 `complete`，其中 5 句 `has_errors=true` |
| 最终预测 | 277 句含技能，44 句无技能，5 句无有效预测 | 294 句含技能，32 句无技能 |
| 用量 | `usage_all_attempts.total_tokens` 为 3,152,827，成功阶段中缓存 1,329,408 个 token | `performance.total_tokens` 为 8,186,679，对应本次执行的 1,630 个任务 |
| 运行状态 | `completed_with_errors` | `completed_with_errors` |

**为什么计划反思 1,950 个阶段，只提交了 1,934 个成功阶段？** `idx=34`、`116`、`158`、`223` 都在第一轮 Stage 3 未通过原文校验。每句只提交了两个成功阶段，第二轮三个阶段均未执行。因此成功阶段数为 `321 × 6 + 4 × 2 = 1,934`。加上 4 次失败，增量日志共写入 1,938 次。失败响应也可能产生用量，所以本次 `performance.total_tokens` 为 3,158,899，高于只累计成功阶段的 `usage_all_attempts.total_tokens`。

**为什么有 5 次采样失败，326 句仍都有预测？** `idx=40`、`226`、`231`、`275`、`308` 各有一次 Stage 2 评分对象字段错误，其余 4 次均有效。按当前默认 IoU 门槛 0.4 复算，289 句通过正例跨度共识，30 句通过无技能共识，7 句转入完整答案投票，无需使用基线回退。

与归档预测相比，只有 `idx=188` 的结果发生变化。`high standards` 得 1 张精确票，`Set high standards for your work` 得 2 张。两者 IoU 为 `14/32 = 0.4375`，各得 3 张边界支持票。长跨度平均 IoU 为 0.8125，高于短跨度的 0.625，因此新结果增加了 `Set high standards for your work`。

**基线失败的 `idx=111` 如何处理？** 反思需要有效基线回答，因此跳过。采样只需完整的输入材料，5 次都成功标出了 `strategically lead`。其中 3 次标出 `product development process`，另外 2 次只标出 `product development`。最终保留以下跨度。

```json
{
  "idx": 111,
  "sentence": "Product manager needs to strategically lead the product development process .",
  "prediction": {
    "has_skill": true,
    "spans": [
      {"start": 25, "end": 43, "text": "strategically lead"},
      {"start": 48, "end": 75, "text": "product development process"}
    ]
  }
}
```

以上结果用于核对执行流程和计票规则。成功次数、标注数量和分支间的差异都不能直接衡量抽取准确率。

<details>
<summary>离线验证命令（使用临时运行目录和模拟客户端）</summary>

```powershell
python -B -m pytest -q -p no:cacheprovider `
  tests/test_helpfulness_sampling.py tests/test_helpfulness_concurrency.py `
  tests/test_helpfulness_reflection.py tests/test_trf_iou.py `
  tests/test_trf_consensus_voting.py tests/test_trf_stage3_boundaries.py `
  tests/common/test_interaction_checkpoints.py tests/common/test_reflection_executor.py `
  tests/common/test_reflection_render.py tests/common/test_concurrent_executor.py
```

覆盖独立对话、逐例评分、第三轮复用对话历史、反思工作区、解析错误、投票与回退、模板变化后的续跑、断点合并、并发调度和 PowerShell 参数传递。

</details>
