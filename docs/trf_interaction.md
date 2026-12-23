# TRF 自我反思与多次独立采样

两种模式都复用 [TRF 基线](trf_inference.md)的目标句、示例和匹配词。**自我反思**从基线回答出发，逐轮复核候选技能、目标 TRF 和技能边界。**多次独立采样**让模型从空对话重新抽取多次，再将多份预测聚合为一个结果。

| 要比较的内容 | [自我反思](#2-自我反思流程) | [多次独立采样](#3-多次独立采样流程) |
| --- | --- | --- |
| 适用问题 | 模型如何逐轮修正同一句的判断？ | 多份独立答案在哪些跨度上达成共识？ |
| 启动参数 | `-Variant self_reflection -ReflectionRounds R` | `-Variant multi_sample -Samples N` |
| 每个入选句子的调用量 | 每组 `3 × R` 次，默认追加 1 轮 | `3 × N` 次，默认采样 5 次 |
| 最终预测 | 取末轮 Stage 3，零轮沿用基线 | 先求跨度共识，必要时对完整答案投票，全部失败时检查基线 |
| 断点与续跑 | 可查看每轮回复，从首个未成功的阶段继续 | 可查看每次预测或错误，失败的采样从 Stage 1 重跑 |

**新建时请写明 `-Variant`。** 省略它会启动[证据交互与混合实验](#证据交互与混合实验)，需要两份基线，且不包含独立采样。

[运行参数](#11-运行入口与全局参数) · [自我反思](#2-自我反思流程) · [独立采样](#3-多次独立采样流程) · [跨度共识](#32-按跨度计算共识) · [完整答案投票](#33-完整答案投票与基线回退) · [离线预览](#41-离线预览) · [并发运行](#42-并发运行) · [保存与恢复](#5-保存与恢复) · [历史统计](#6-历史运行示例)

## 总体流程结构

```text
TRF 基线目录 → 读取目标句、基线预测和状态
    │
    ├─ self_reflection  自我反思
    │    ├─ 按范围筛选，用基线回答初始化工作区
    │    ├─ 每轮复核候选技能 → 目标 TRF → 技能边界
    │    ├─ 每阶段提交一次，更新对应判断，依次执行 R 轮
    │    └─ 取末轮 Stage 3 预测，R = 0 时沿用基线
    │
    └─ multi_sample     多次独立采样
         ├─ 复制基线三段用户提示词，每次从空对话开始
         ├─ 每次初判候选技能 → 推断目标 TRF → 标注原句
         ├─ 每次完整采样提交一次，独立执行 N 次
         └─ 先求跨度共识，再按需投票，全部失败时检查基线

各组分别写入 checkpoints.jsonl、predictions.jsonl 和 statuses.jsonl
```

下文命令均在项目根目录执行。示例使用 [TRF 基线](trf_inference.md#11-运行入口与全局参数) `output/trf_inference/trf-demo/` 和 [Helpfulness 基线](helpfulness_inference.md#11-运行入口与全局参数) `output/helpfulness_inference/helpfulness-demo/`。请按实际运行 ID 替换路径。第 2、3 节用同一条[归档查询](#6-历史运行示例) `idx=1` 对照两个流程，第 4、5 节提供新运行的命令。

<a id="1-模式次数和样本范围"></a>

## 1. 运行入口与输入准备

### 1.1 运行入口与全局参数

**[scripts/trf_interaction/run.ps1](../scripts/trf_interaction/run.ps1)**、**[code/trf_interaction/runner.py](../code/trf_interaction/runner.py)**、**[code/common/qwen_runtime.py](../code/common/qwen_runtime.py)**

#### Input

| 用途 | PowerShell 参数 | Python 参数 | 要求或默认值 |
| --- | --- | --- | --- |
| 运行名称 | `-RunId` | `--run-id` | 必填。新运行、预览和离线重聚合均使用各自未占用的名称 |
| TRF 基线 | `-TrfRun` | `--trf-run` | 新建反思或采样时必填，指向整个基线目录 |
| 模式 | `-Variant` | `--variant` | 明确指定 `self_reflection` 或 `multi_sample` |
| 反思范围 | `-Scope` | `--scope` | 独立反思默认 `all`，另可选 `disagree`、`both`。采样仅支持 `all` |
| Helpfulness 基线 | `-HelpfulnessRun` | `--helpfulness-run` | 反思选 `disagree` 或 `both` 时必填，独立采样不接受 |
| 额外反思轮数 | `-ReflectionRounds` | `--reflection-rounds` | `R` 默认为 1，允许 0，仅适用于包含反思的运行 |
| 采样数 | `-Samples` | `--samples` | `N` 默认为 5，任意正整数，仅独立采样可用 |
| 采样温度 | `-Temperature` | `--temperature` | 仅独立采样可指定，默认 0.7，允许有限非负数，包括 0 |
| 字符区间 IoU 门槛 | `-IouThreshold` | `--iou-threshold` | 仅独立采样可指定，默认 0.4，范围 `(0, 1]` |
| 查询数 | `-Limit` | `--limit` | 正整数。按 `idx` 升序取前若干句，再按组筛选。省略时使用全部查询 |
| 模型与每阶段输出上限 | `-Model`、`-MaxTokens` | `--model`、`--max-tokens` | 默认继承 TRF 基线，输出上限须为正整数 |
| 并发数 | `-Workers` | `--workers` | 默认 1，正整数。用于独立反思或采样，恢复时可以调整 |
| 断点恢复 | `-Resume` | `--resume` | 配合原运行 ID，自动识别已保存的模式 |
| 离线重聚合 | `-ReaggregateFrom` | `--reaggregate-from` | 指向已尝试全部采样位置的运行目录，配合新的运行 ID |
| 关闭进度 | `-NoProgress` | `--no-progress` | 隐藏标准错误流中的进度，标准输出保留 JSON 结果 |

PowerShell 另可用 `-PythonExecutable` 指定解释器，默认为 `python`。

#### Process

- **选择模式和范围。** 独立全量反思和采样只需 TRF 基线。反思要筛选分歧句时，另传 `-HelpfulnessRun`。`-Scope all` 表示处理全量范围，`-Variant all` 则选择[混合实验](#证据交互与混合实验)。
- **确定请求参数。** 两种模式继承 TRF 基线的服务商、模型、输出上限、超时和重试设置。反思还继承温度。`-Model` 只覆盖模型名。Qwen 在线请求读取 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`，OpenAI 读取 `OPENAI_API_KEY`，可选 `OPENAI_BASE_URL`。
- **估算调用量。** 反思按每个入选的 `(group, idx)` 计划 `3 × R` 次调用，采样按每句计划 `3 × N` 次。以上计划不计入已执行的基线调用。失败可能使后续阶段停下，客户端内部重试另计。

#### Output

正式运行写入 `output/trf_interaction/<run-id>/`，预览写入 `output/trf_interaction/.previews/<run-id>/`。下文按运行目录给出相对路径。

| 模式 | 组目录 | 一次提交的单位 | 最终预测依据 |
| --- | --- | --- | --- |
| 全量反思 | `self_reflection_all/` | 某句某轮的一个阶段 | 入选句取最后一轮 Stage 3，零轮或跳过时沿用基线 |
| 分歧反思 | `self_reflection_disagree/` | 某句某轮的一个阶段 | 入选句取最后一轮 Stage 3，跳过句沿用 TRF 基线 |
| 独立采样 | `multi_sample_all/` | 某句的一个 `sample_id` | 共识、完整答案投票或合法基线 |

<a id="2-来源与冻结输入"></a>

### 1.2 读取基线与保存输入快照

**[reflection_runner.py](../code/trf_interaction/reflection_runner.py)**、**[sampling_runner.py](../code/trf_interaction/sampling_runner.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[run_contract.py](../code/common/run_contract.py)**

#### Input

使用与当前代码兼容的基线目录。清单须有 `schema_version=6`、`mode=inference`，TRF 来源为 `branch=trf`，分歧筛选的另一份来源为 `branch=helpfulness`。预览目录不能作为来源。两种模式都复用已有检索结果，无需重新计算句子向量、匹配 TRF 或请求基线模型。

| 来源文件 | 独立反思 | 独立采样 |
| --- | --- | --- |
| TRF 的 `manifest.json`、`predictions.jsonl`、`statuses.jsonl` | 读取配置、原句、基线预测和状态，确定反思资格 | 读取配置、原句、基线预测和状态，保留必要的回退信息 |
| TRF 的 `prompts/records.json` | 有入选句且 `R > 0` 时读取三段用户提示词 | 逐字复制三段用户提示词，并提取示例句及其 TRF |
| TRF 的 `process.jsonl` | 有入选句且 `R > 0` 时读取三次模型回答、示例句和匹配词 | 不读取。新对话从空历史开始 |
| Helpfulness 的清单、预测和状态 | 仅在 `disagree`、`both` 时读取，用于对齐目标句和比较初始跨度 | 不使用 |

#### Process

1. 按 `results_sha256` 核对本模式实际读取的逐句结果。若清单含 `input_sha256`，读取基线提示词记录时还要校验查询、检索证据等输入数据。提示词正文不参与这项摘要。
2. 按 `idx` 升序应用 `-Limit`。反思再按组筛选，采样为每句建立 `1…N` 的采样位置。两种模式分别冻结模型参数和运行计划。
3. 保存本次实际使用的文本与数据。恢复时直接读取本次快照，不用当前代码模板重新生成提示词。修改模板后若要验证新文案，需使用含新文案的输入另建运行。

#### Output

`manifest.json` 保存来源路径、参数、状态及摘要。`input_snapshot.json` 的 `records` 按句保存输入。

| 字段 | 自我反思 | 多次独立采样 |
| --- | --- | --- |
| 目标与基线 | `idx`、`sentence`、`trf.prediction`、资格和分歧标记 | `idx`、`sentence`、`baseline_status`、`baseline_prediction` |
| 示例与匹配词 | 需要反思的句子保存 `trf.demonstrations` | `retrieval.demonstrations` |
| 对话材料 | `trf_history`、`reflection_prefix`、`reflection_prompts` | `prompts.stage1`、`prompts.stage2`、`prompts.stage3` |

## 2. 自我反思流程

### 2.1 筛选目标句与确定轮数

**[core.py](../code/trf_interaction/core.py)**、**[reflection_runner.py](../code/trf_interaction/reflection_runner.py)**

#### Input

`self_reflection` 以 TRF 基线为第 0 轮，`R` 表示在其后增加的完整三阶段轮数。`-Scope` 决定哪些句子进入各组。

#### Process

| 范围 | 进入反思的条件 | 对其他句子的处理 |
| --- | --- | --- |
| `all` | TRF 逐句状态为 `complete` | 未完成的来源标为 `skipped_source_invalid` |
| `disagree` | TRF 和 Helpfulness 均为 `complete`，且双方初始跨度不同 | 来源无效时标为 `skipped_source_invalid`，双方一致时标为 `skipped_agreement` |
| `both` | 分别建立上述两个组 | 同一 `idx` 可以执行两遍，各自维护工作区和断点 |

分歧按排序后的 `(start, end, text)` 列表比较。同名词位置不同也算分歧。程序要求所选编号在对方来源中存在且原句相同。分组在运行开始时确定，后续回答改变也不会重新分组。Helpfulness 的预测只用于筛选，其评分、理由和候选答案不会进入 TRF 反思提示词。

#### Output

- 跳过的句子保留 TRF 基线预测，基线没有有效预测时为 `null`。`R=0` 时，入选句直接标为 `complete` 并沿用基线。没有待执行阶段时不需要模型凭据。
- 以[历史基线](#6-历史运行示例)的前 10 句为例，10 句的 TRF 均已完成，其中 `idx=2`、`5`、`8`、`10` 与 Helpfulness 有分歧。若设 `-Scope both -ReflectionRounds 2 -Limit 10`，两个组分别执行 10 和 4 个任务，计划新增 `(10 + 4) × 2 × 3 = 84` 次调用。

<a id="3-多轮反思的三条消息"></a>

### 2.2 固定前缀、工作区与当前任务

**[core.py](../code/trf_interaction/core.py)**、**[reflection.py](../code/trf_interaction/reflection.py)**、**[reflection_state.py](../code/common/reflection_state.py)**、**[reflection_render.py](../code/common/reflection_render.py)**

#### Input

以 `idx=1` 为例。初始 `trf_history` 按原顺序保存基线三个阶段的问答，共 6 条消息。程序从其中 3 条 `assistant` 回复提取可解析字段，初始化工作区。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive ."
}
```

#### Process

**每次请求固定发送 3 条消息。** 轮数增加时，每阶段只保留最新可用判断。模型不会收到整段历史、无效分析文字或字符偏移数组。

| 顺序与角色 | 内容 | 更新方式 |
| --- | --- | --- |
| 1. `system`，固定前缀 P | 任务规则、入选示例句及各自的 TRF、目标原句 | 同一句的所有阶段和轮次复用 |
| 2. `user`，工作区 W | `stage1` 初判、`stage2` 目标 TRF、`stage3` 带标签原句，最多三行 | 每次只更新当前阶段有可用结果的那一行 |
| 3. `user`，当前任务 T | 轮号、当前阶段指令和输出格式 | 新建运行时保存每轮的三段任务，调用时选用其中一段 |

工作区只保存在内存中。固定前缀可复用服务端缓存，实际命中量以服务返回的 `cached_tokens` 为准。各阶段均能解析时，工作区按下表更新。

| 即将发出的请求 | `stage1` 来源 | `stage2` 来源 | `stage3` 来源 |
| --- | --- | --- | --- |
| 第 1 轮 Stage 1 | 基线 | 基线 | 基线 |
| 第 1 轮 Stage 2 | 第 1 轮 | 基线 | 基线 |
| 第 1 轮 Stage 3 | 第 1 轮 | 第 1 轮 | 基线 |
| 第 2 轮 Stage 1 | 第 1 轮 | 第 1 轮 | 第 1 轮 |

#### Output

以下是 `idx=1` 在第 1 轮 Stage 1 前的工作区。示例自带的 TRF 固定在前缀中，工作区的 `stage2` 存放模型针对**目标句**推断的词，两处内容可以不同。

```text
stage1: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
stage2: {"trfs": ["skills", "responsibilities", "leadership", "management", "communication"]}
stage3: {"annotated_sentence": "Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

<details>
<summary>查看第 1 轮 Stage 3 的三条实际消息（前缀仅保留第 1 个示例，长行已换行）</summary>

**消息 1，固定前缀 P**

```text
Self-reflection. Update your judgments from the latest structured results in the workspace; do not
review a full preceding conversation. Skill is the only label. The examples contain vector-matched
TRFs. Treat them as fallible retrieval cues for Skill extraction.
Example 1: "You enjoy providing the best possible service demonstrating persistence patience and attentiveness ."
TRFs: ["responsibilities", "skills", "requirements", "leadership", "agile"]
[...]
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

**消息 2，工作区 W**

```text
stage1: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
stage2: {"trfs": ["skills", "responsibilities"]}
stage3: {"annotated_sentence": "Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

**消息 3，当前任务 T**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience, proficiency,
and job requirements. Use these cues together with the sentence context to distinguish peripheral
wording from the skill concept itself. Retain words needed to specify the skill's object, domain,
tool, or method; exclude wording that only describes experience, degree of proficiency, or
requirements. For example, in experience in project planning, mark project planning. TRFs are
auxiliary cues, not verified skill boundaries.
Self-reflection round 1.
Using this round's Stage 1 assessment and the target TRFs in the workspace, recheck missing skills,
incorrect labels and span boundaries.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert
<skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and
nonoverlapping. Preserve every character, including spaces, punctuation and case; removing tags
must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

</details>

### 2.3 逐阶段复核与发布最终预测

**[AskQwen_interaction.py](../code/trf_interaction/AskQwen_interaction.py)**、**[reflection.py](../code/trf_interaction/reflection.py)**、**[reflection_checkpoints.py](../code/common/reflection_checkpoints.py)**

#### Input

每次请求从上节的 P、W、T 取值。示例为空时，前缀写入 `No examples are available.`，模型仍按三个阶段复核目标句。

#### Process

**Stage 1 复核候选技能。** 检查遗漏的技能和误收的外围措辞。回复须仅含布尔值 `has_skill` 和列表 `skills`，两者须一致，列表中的字符串不能全为空白。无技能时为 `{"has_skill":false,"skills":[]}`。

```json
{"has_skill":true,"skills":["patient-centred","inclusive"]}
```

若请求成功但初判文本无法按该结构解析，程序仍把文本记为本阶段的成功回复，保留工作区上次有效的初判。若此前没有有效初判，工作区省略这一行，继续 Stage 2。

**Stage 2 复核目标 TRF。** 参考当前初判和固定示例，删除无关的词并检查遗漏。回复只能有一个 `trfs` 字段，内容为非空白字符串组成的数组，允许 `[]`。本例将基线的 5 个词缩减到 2 个。

```json
{"trfs":["skills","responsibilities"]}
```

校验通过后，提交本轮 Stage 2 回复和对应的 Stage 3 任务，更新工作区。校验失败则记录 `format_error`，停止该句。恢复时从该轮 Stage 2 重新推断目标 TRF，不能沿用过期结果进入 Stage 3。

<details>
<summary>查看第 1 轮 Stage 1 和 Stage 2 的任务原文（Stage 3 见上节）</summary>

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
Using this round's Stage 1 assessment and the fixed examples, reassess relevant TRFs for the target
sentence. Reconsider earlier cues, remove irrelevant ones and check for omissions.
Return only JSON with exactly trfs (array of nonblank strings), e.g. {"trfs":["term"]}; use
{"trfs":[]} if none. No explanation.
```

</details>

**Stage 3 复核技能边界。** 参考工作区里的最新判断和上一份标注，检查漏标、误标和跨度边界。保留限定技能对象、领域、工具或方法所必需的文字，排除只表达经验、熟练程度或任职要求的措辞。只允许在原句插入标签。

```json
{"annotated_sentence":"Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

[公共跨度解析器](../code/common/skill_spans.py)核对单字段 JSON、标签和原文。成功后工作区更新为新的带标签句子。即使答案未变或没有技能，也继续到指定轮数。任何阶段的请求错误、Stage 2 或 Stage 3 的格式错误都会中止当前任务，其他任务继续。

#### Output

**只有最后一轮 Stage 3 成功后才发布本次反思预测。** 入选句在执行中或失败时为 `null`，不会提前发布前一轮的结果。`idx=1` 两轮的技能跨度相同，最终结果见[第 3.1 节](#31-从空对话执行三阶段采样)。

`idx=303` 则展示了为什么要区分中间答案和最终结果。下面截取了两轮回答中同一段原文。

| 轮次 | `annotated_sentence` 节选 | 结果 |
| --- | --- | --- |
| 第 1 轮 | `<skill>getting things to move forward</skill> in an <skill>optimized way</skill>` | 两个跨度，保存在第 3 条回复 |
| 第 2 轮 | `<skill>getting things to move forward in an optimized way</skill>` | 一个跨度，保存在第 6 条回复，并作为最终预测 |

<a id="与-helpfulness-的对照"></a>

<details>
<summary>与 Helpfulness 自我反思的对照</summary>

| 项目 | Helpfulness | TRF |
| --- | --- | --- |
| 固定示例 | 原句与技能伪标注 | 原句与向量匹配的 TRF |
| 第二阶段 | 每个示例恰好一项评分，含编号、1–5 分和理由 | 为目标句生成一个 TRF 列表，条数与示例数无关 |
| 最终标注 | 评分只作参考，不按分数筛选 | 线索只作参考，另有 TRF 边界说明 |
| 反思范围 | `all` | `all`、`disagree`、`both` |

可对照 [Helpfulness 同一句的三阶段复核](helpfulness_interaction.md#23-逐阶段复核与发布最终预测)，查看示例评分如何进入工作区。

</details>

<a id="9-多次独立采样与答案投票"></a>

## 3. 多次独立采样流程

### 3.1 从空对话执行三阶段采样

**[sampling_runner.py](../code/trf_interaction/sampling_runner.py)**、**[sampling.py](../code/trf_interaction/sampling.py)**、**[AskQwen_trf.py](../code/trf_inference/AskQwen_trf.py)**

#### Input

- `manifest.json`
- `predictions.jsonl`
- `statuses.jsonl`
- `prompts/records.json`

#### Process

**一次采样就是一次新对话。** 如果对同一句话采样 5 次，模型会独立做 5 次判断。每次都用相同的目标句、示例和三段提示词。模型能看到自己在这次对话里刚刚说过的话，但看不到基线或其他采样的回答。

以 `idx=1` 的目标句为例。

> Work in a way that is patient-centred and inclusive .

假设这是**第 1 次采样**。模型在同一段对话里依次回答三个问题。

1. **哪些词可能是技能？** 模型先读目标句，列出候选词，例如 `patient-centred`（以患者为中心）和 `inclusive`（包容的）。这只是初判，即使一个词也没选，后面两步仍会继续。
2. **示例能提供哪些线索？** 模型看到自己的初判和一组例句。在这个例子里，程序事先为每条例句匹配了一些参考词，称为 TRF。第 1 条例句的参考词包括 `skills`（技能）和 `responsibilities`（职责）。模型参考这些例句，为目标句推断一组 TRF。假设这次也选了这两个词，接下来就要区分哪些词在描述技能，哪些只是在说明工作职责。
3. **最终要在原句里标出哪些技能？** 模型结合前两步的回答再读原句。`skills` 和 `responsibilities` 只用来辅助判断，原句里没有这两个词，就不能把它们写进去。模型可以修改初判，只给原句中表达技能的部分加上 `<skill>` 标签。若没有技能，就原样返回整句。

例如，模型决定保留两个候选词时，第三步会给出这样的标注。

```text
Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> .
```

**第 2 次采样**从同一句原文重新开始。例句和旁边的匹配词保持不变，模型会重新找候选词、推断目标句的 TRF，再标注原句。它看不到上一次选了哪些线索、标了哪些词。两次结果可以相同，也可以不同。

等 5 次采样都尝试过，程序再按[第 3.2 节](#32-按跨度计算共识)汇总结果。只有第三步通过校验的标注参与投票，每次有效采样最多投一票。前两步的候选词和 TRF 都不单独计票。

<details>
<summary>查看每一步发送的消息和校验规则</summary>

`U` 表示程序发给模型的提示词，`A` 表示模型在本次对话中的回答。数字对应阶段。程序逐字复用基线保存的三段提示词，模型通过对话历史看到自己前两步的回答。

| 阶段 | 发给模型的消息 | 程序如何处理回答 |
| --- | --- | --- |
| Stage 1 初判 | `[U1]` | 把 A1 加入本次对话，不单独校验 `has_skill` 和 `skills` |
| Stage 2 推断目标 TRF | `[U1, A1, U2]` | 把 A2 加入本次对话，供第三步参考。没有合适的线索时可以返回 `{"trfs":[]}` |
| Stage 3 标注 | `[U1, A1, U2, A2, U3]` | [技能跨度解析器](../code/common/skill_spans.py)检查 `annotated_sentence`。标签必须成对出现，标签内须有文字，各处标注不能嵌套或重叠。去掉标签后逐字符核对原句，仅允许在标签外修复[限定的等长乱码替换](trf_inference.md#18-校验技能标签与字符跨度) |

独立采样不单独校验 Stage 2 的 `trfs`，[自我反思](#23-逐阶段复核与发布最终预测)会校验。任一请求失败记为 `request_error`，Stage 3 标注未通过校验记为 `format_error`。失败只会结束当前这一次采样，其他采样继续。

没有技能时，模型返回未加标签的完整原句，程序解析为 `{"has_skill":false,"spans":[]}`。这是一次有效采样。独立采样和自我反思都不另存 `reconstruction` 审计记录。

</details>

<details>
<summary>查看 idx=1 每次采样都使用的三段提示词（第二步只展示第 1 条例句，长行已换行）</summary>

**U1，候选技能初判**

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List each
possible skill term, or represent None with has_skill=false and skills=[]. Return only a JSON
object with boolean has_skill and string-list skills. If has_skill=true, skills must be nonempty.
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

**U2，从示例推断目标 TRF**

```text
TRFs are corpus-level terms related to Skill extraction. Based on the example sentences and their
vector-matched TRFs, infer relevant TRFs for the target sentence. These TRFs are retrieval cues,
not verified Skill spans or ground-truth annotations. Return only a JSON object: {"trfs": ["term",
...]}. An empty list is allowed.
Target sentence: "Work in a way that is patient-centred and inclusive ."
Example 1: "You enjoy providing the best possible service demonstrating persistence patience and attentiveness ."
TRFs: ["responsibilities", "skills", "requirements", "leadership", "agile"]
[...]
```

**U3，在完整原句中标出技能**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience, proficiency,
and job requirements. Use these cues together with the sentence context to distinguish peripheral
wording from the skill concept itself. Retain words needed to specify the skill's object, domain,
tool, or method; exclude wording that only describes experience, degree of proficiency, or
requirements. For example, in experience in project planning, mark project planning. TRFs are
auxiliary cues, not verified skill boundaries.
Using the earlier Skill-term assessment and inferred TRFs, mark only Skill spans in the target
sentence. Copy the target sentence character for character and only insert <skill> immediately
before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark,
letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and
cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence
unchanged. Before answering, remove the tags mentally and confirm the result is identical to the
target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no
explanation.
Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}.
Negative example: {"annotated_sentence":"No explicit skill ."}.
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

</details>

#### Output

每次采样结束后，程序都会保存结果。运行结束后，可以在 `checkpoints.jsonl` 中按句子编号 `idx` 和采样编号 `sample_id` 查看。成功时保存本次预测，失败时记录错误并将 `prediction` 设为 `null`。如果失败阶段收到了模型回答，可在运行根目录的 `failed_responses.jsonl` 中按相同编号查看原文。上面的初判和 TRF 仅用于演示。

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

这句话在[两轮自我反思](#23-逐阶段复核与发布最终预测)后也得到了相同的两个技能。反思取最后一轮的标注，独立采样则汇总多次判断。

<a id="采样与聚合"></a>

### 3.2 按跨度计算共识

**[voting.py](../code/trf_interaction/voting.py)**、**[consensus.py](../code/self_annotator/consensus.py)**、**[hard_span_matcher.py](../code/self_annotator/hard_span_matcher.py)**

#### Input

程序把同一句话的多次标注放在一起比较。每次标注在原句里圈出的一段连续文字，就是一个**跨度**。例如，`planning` 和 `project planning` 都包含 `planning`，但起点不同，算作两个跨度。

[上一节](#31-从空对话执行三阶段采样)的例子里，5 次采样都在相同位置标出了 `patient-centred` 和 `inclusive`，所以两处各得 5 票。要是大家圈出的范围不一样，程序会怎么选？

换一句话，看看边界有分歧的情况。下面是为演示计票规则构造的 5 份有效回答。

> Strong project planning skills and SQL experience are required.

| 采样次序 | 在原句里圈出的文字 |
| --- | --- |
| 第 1 次 | `project planning` |
| 第 2 次 | `project planning` |
| 第 3 次 | `planning`、`SQL` |
| 第 4 次 | `planning`、`SQL` |
| 第 5 次 | `project planning skills`、`SQL` |

#### Process

**程序先判断句子里有没有技能，再逐处比较大家圈出的文字。** 一句话里可以有多个技能，每一处都单独计票。

1. **这句话里有技能吗？** 5 份有效回答中，至少 3 份标出技能，就继续比较具体位置。至少 4 份明确回答无技能，就直接判为无技能。两边都没达标时，改用[完整答案投票](#33-完整答案投票与基线回退)。本例 5 份回答都标出了技能。
2. **哪些地方圈得完全一样？** 第 3、4、5 次都圈出了同一个位置的 `SQL`。它拿到 3 张**精确票**，可以直接保留。再看句子前半段，三种圈法分别得了 2 票、2 票和 1 票，谁都没拿到 3 票。
3. **大家圈的是同一处吗？** `planning`、`project planning` 和 `project planning skills` 都覆盖了原句里的 `planning`。程序把这些互相重叠的标注放在一组，称为一个**跨度家族**。本例至少要有 3 次采样标到同一处，程序才会比较边界。这里 5 次都标到了，分歧在于要不要把前面的 `project` 和后面的 `skills` 一起圈进来。
4. **哪种圈法得到的支持最多？** 程序把每种圈法与这一组里的 5 次标注逐一比较。把两段标注重合的字符数除以它们合起来覆盖的字符数，就能算出重合比例。按默认规则，比例达到 40% 就给这种圈法记 1 张**边界支持票**。完全相同也算支持。

例如，`planning` 有 8 个字符，`project planning` 连空格有 16 个字符。两者重合的 8 个字符占 50%，因此标出 `planning` 的两次采样也支持 `project planning` 这个边界。

| 候选范围 | 完全相同的标注 | 达到 40% 重合要求的采样 | 边界支持票 |
| --- | ---: | --- | ---: |
| `project planning` | 2 次 | 第 1、2、3、4、5 次 | **5** |
| `planning` | 2 次 | 第 1、2、3、4 次 | 4 |
| `project planning skills` | 1 次 | 第 1、2、5 次 | 3 |

本例中，候选范围至少要拿到 3 张边界支持票才有资格入选。`project planning` 同时得到较短和较长两种标注的支持，凭 5 票胜出。表中每一行都是一次独立比较，同一次采样可以支持多个候选范围，但对每个候选最多贡献 1 张边界支持票。

**如果还是选不出来怎么办？** 当一处标注获得足够支持，边界却仍然无法确定时，程序会改用[完整答案投票](#33-完整答案投票与基线回退)。这时要从实际出现过的答案里选一份作为**整句**的结果，之前暂时保留的 `SQL` 也要以那份答案为准。

<details>
<summary>采样失败、回答无技能或补跑时，票数怎么算？</summary>

同一句话计划采样 `N` 次。只要还有 `pending`，就先等候，`prediction` 保持为 `null`。全部位置都尝试过后，程序按 `sample_id` 读取最新结果，同一编号补跑多次也只计一次。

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

例如，前两次回答无技能，第 3、4 次只标出 `SQL`，第 5 次失败。此时有效回答有 4 份，有技能和无技能各 2 票，都没达标。完整答案的票数和平均集合 Jaccard 也相同，最早出现的无技能答案胜出。若第 5 次补跑成功并标出 `SQL`，就有 5 份有效回答，`SQL` 获得 3 张精确票，结果随之改变。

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

平均 IoU 只对标到这个家族的采样求平均。相同边界按 1 计，低于门槛的比较也保留原值。例如 `planning` 的平均 IoU 为 `(0.5 + 0.5 + 1 + 1 + 8/23) ÷ 5 ≈ 0.6696`。本例第一项就分出了胜负，程序以 `family_hard_match` 接受 `project planning`。

</details>

<details>
<summary>同一段文字，有人拆成两个技能、有人合成一个，怎么处理？</summary>

已获得足够精确票的跨度优先保留。与它们重叠的低票变体退出比较。其余跨度只要直接或间接重叠，就归入同一个家族。仅首尾相接不算重叠。程序按不同的采样编号统计家族支持数，忽略支持数低于有效回答数 60% 的家族，对其余家族再做[家族硬匹配](self_annotator.md#17-跨度家族硬匹配)。

以 `Experience with Python and SQL is required.` 为例，方括号表示圈出的范围。

| 采样次序 | 标注结果 |
| --- | --- |
| 第 1、2 次 | `[Python] and [SQL]` |
| 第 3、4 次 | `[Python and SQL]` |
| 第 5 次 | 无技能 |

`Python` 和 `SQL` 各自都和 `Python and SQL` 重叠，因此三种范围属于同一家族。这个家族有 4 次采样支持，达到 3 票门槛。但第 1、2 次采样都在这个家族内圈了两段，程序判为拆分与合并冲突（`family_split_merge_conflict`），不再计算这个家族的 IoU，整句转入完整答案投票。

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

本例最终保留 **`project planning` 和 `SQL`**。前者靠边界支持票胜出，后者靠精确票直接入选。回看最初的 5 份回答，没有一份同时给出这两个准确范围。按跨度计算共识，可以把不同回答中各自得到足够支持的部分合在一起。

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
<summary>归档示例 idx=265，两个边界完全平票时如何选出完整答案？</summary>

下面按当前规则复算文档中记录的 5 份回答。原句保留数据中的拼写和空格。

```text
It would be a plus ( but not requried ) if: You speak additional languages to Danish & English
```

| `sample_id` | 有效预测中的技能文本 |
| ---: | --- |
| 1 | `Danish`、`English` |
| 2 | `speak additional languages` |
| 3 | `additional languages`、`Danish`、`English` |
| 4 | `speak additional languages` |
| 5 | `additional languages`、`Danish`、`English` |

- 5 次采样均有效，`V=5`、`M=3`。`Danish` 和 `English` 都在第 1、3、5 次出现，各获 3 票，直接保留。
- `speak additional languages` 对应 `[48, 74)`，`additional languages` 对应 `[54, 74)`。各有 2 张精确票，均未达到 3 票。合并为家族后，第 2、3、4、5 次共提供 4 份支持。
- 两个边界的 IoU 为 `20/26 ≈ 0.7692`。它们各有 4 张边界支持票，平均 IoU 均为 `(2 + 2 × 20/26) / 4 ≈ 0.8846`，精确票数均为 2。家族完全平票，整句转入完整答案投票。
- 第 2、4 次和第 3、5 次的两种完整答案各有 2 票。前者平均集合 Jaccard 为 0.4，后者约为 0.5333，最终采用第 3、5 次的完整答案。

```json
{
  "has_skill": true,
  "spans": [
    {"start": 54, "end": 74, "text": "additional languages"},
    {"start": 78, "end": 84, "text": "Danish"},
    {"start": 87, "end": 94, "text": "English"}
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
| `idx=2` | 第 1、2、4 次为空集，第 3、5 次只标出 `treatment`。无技能 3 票未达 K=4，有技能 2 票未达 M=3 | 转入完整答案投票，空集以 3 比 2 获胜 |
| `idx=309` | 五份完整答案各 1 票，按采样编号的平均 Jaccard 依次约为 0.4874、0.5897、0.6439、0.5752、0.5424 | 第 3 次的完整答案获胜 |
| `idx=223` | 5 次都在 Stage 3 因原文增删字符而失败，TRF 基线也没有有效结果 | `technical_error`，预测为 `null` |

票数和相似度用于决策，程序不导出逐跨度票数、候选排名或两两 Jaccard 明细。上表根据归档断点离线计算。

<a id="7-powershell-运行示例"></a>

## 4. 离线预览与在线运行

<a id="运行示例"></a>

### 4.1 离线预览

**[code/trf_interaction/preview.py](../code/trf_interaction/preview.py)**、**[runner.py](../code/trf_interaction/runner.py)**

#### Input

使用当前格式的 `output/trf_inference/trf-demo/`。以下两条命令各取第一句，分别预览两轮反思和五次采样。

#### Process

```powershell
python -B .\code\trf_interaction\preview.py --run-id trf-reflect-preview `
  --trf-run output/trf_inference/trf-demo `
  --variant self_reflection --reflection-rounds 2 --limit 1

python -B .\code\trf_interaction\preview.py --run-id trf-sample-preview `
  --trf-run output/trf_inference/trf-demo `
  --variant multi_sample --samples 5 --temperature 0.7 --iou-threshold 0.4 --limit 1
```

#### Output

在 `output/trf_interaction/.previews/<run-id>/` 查看 `manifest.json`、`input_snapshot.json` 和组内的初始断点、预测与状态文件。

- **反思预览**可检查 `reflection_prefix`、`reflection_prompts` 和 `trf_history`。首句合格时，两轮共计划 6 次请求。后续工作区用运行时的回答更新，预览不能预知这些回答。
- **采样预览**可检查三段 `prompts` 和编号 1～5 的待执行断点，计划 15 次请求。

预览不读取模型凭据、不启动线程池、不调用模型。要正式执行，请新建在线运行。预览不接受 `--resume` 或 `--reaggregate-from`。

<a id="独立反思并发"></a>

### 4.2 并发运行

**[scripts/trf_interaction/run.ps1](../scripts/trf_interaction/run.ps1)**、**[reflection_executor.py](../code/common/reflection_executor.py)**、**[concurrent_executor.py](../code/common/concurrent_executor.py)**

#### Input

下面是三个独立实验，按需执行。前两项只需 TRF 基线，第三项需要覆盖相同查询的 [Helpfulness 基线](helpfulness_inference.md)。每条命令均限制为前 10 句，正式全量实验需使用覆盖全量的基线并去掉 `-Limit 10`。在线请求所需的环境变量见[第 1.1 节](#11-运行入口与全局参数)。

#### Process

**全量范围内反思两轮。** `all` 表示在限定的查询中选择 TRF 已完成的句子。若 10 句均已完成基线推理，两轮共计划 `10 × 2 × 3 = 60` 次请求。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-reflect-r2 `
  -TrfRun output/trf_inference/trf-demo `
  -Variant self_reflection -ReflectionRounds 2 -Limit 10 -Workers 4
```

**五次独立采样。** 若每次都走完三个阶段，10 句共执行 50 个 sample，发起 150 次阶段调用。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-sample-n5 `
  -TrfRun output/trf_inference/trf-demo `
  -Variant multi_sample -Samples 5 -Temperature 0.7 -IouThreshold 0.4 -Limit 10 -Workers 4
```

**同时运行全量和分歧反思。** 若只需分歧组，使用 `-Scope disagree`。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-reflect-both `
  -TrfRun output/trf_inference/trf-demo `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -Variant self_reflection -Scope both -ReflectionRounds 2 -Limit 10 -Workers 4
```

`-Workers 4` 将单进程并发上限设为 4。反思按 `(group, idx)` 调度，两个范围共享并发上限。同一任务只有在主线程保存当前阶段后才能继续，不同任务可以处于不同轮次。采样按 `(idx, sample_id)` 调度，同一句的不同采样可以并行。每个工作线程复用独立客户端。

<details>
<summary>零轮导出基线和 Python 在线入口</summary>

将 `-ReflectionRounds` 设为 0 可导出 TRF 基线，无需模型凭据。Python 在线入口为 `runner.py`，新建时与预览使用相同的模式参数。以下第二条命令会实际请求模型。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-reflect-r0 `
  -TrfRun output/trf_inference/trf-demo -Variant self_reflection -ReflectionRounds 0

python -B .\code\trf_interaction\runner.py --run-id trf-sample-python-n5 `
  --trf-run output/trf_inference/trf-demo --variant multi_sample --samples 5 --limit 10 --workers 4
```

</details>

#### Output

前三个实验的运行目录分别为 `output/trf_interaction/trf-reflect-r2/`、`output/trf_interaction/trf-sample-n5/` 和 `output/trf_interaction/trf-reflect-both/`。最后一个目录包含两组独立的预测与状态。组内结果按编号排列，采样完成顺序不影响平票时的选择。

<a id="5-输出"></a>

## 5. 保存与恢复

<a id="保存失败与恢复"></a>

### 5.1 逐句文件与运行统计

**[reflection_checkpoints.py](../code/common/reflection_checkpoints.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[checkpoint_log.py](../code/common/checkpoint_log.py)**、**[failed_responses.py](../code/common/failed_responses.py)**

#### Input

每次提交时，主线程将结果追加到运行根目录的 `checkpoint_updates.jsonl`，执行 `flush` 和 `fsync`。反思每个阶段提交一次，采样每个 sample 提交一次。执行中以终端和增量日志为准，组内导出文件可能尚未刷新。

自我反思和多次采样失败时，如果模型已返回文字，程序会在运行根目录的 `failed_responses.jsonl` 中追加一条记录。日志覆盖回答校验失败（`format_error`），也覆盖已收到回答但用量异常或模型拒答等请求错误（`request_error`）。拒答没有正文时保存拒答理由。

按 `idx`、`group`、`stage` 和反思轮次 `round` 或采样编号 `sample_id` 定位，比较原句 `sentence`、失败阶段的回答 `raw_response` 和错误信息 `error`。回答保留原始空格和换行，当前 API 密钥会被脱敏。

每次失败单独记录，补跑成功后仍保留历史。日志仅供排查，不参与断点恢复或投票。未收到正文的请求错误仍可在断点中查看。旧运行中未保存的回答无法补录。

#### Process

正常结束、可安全保存的中断或恢复时，程序合并增量记录，更新组内断点和逐句结果。已合并的日志会被清理。下图以同时运行两个反思范围的目录为例。独立采样的组目录名为 `multi_sample_all/`，其中也有相同的三种文件。

```text
output/trf_interaction/trf-reflect-both/
├── manifest.json
├── input_snapshot.json
├── checkpoint_updates.jsonl        有未合并记录时保留
├── failed_responses.jsonl          首次有失败回答可记录时创建
├── self_reflection_all/
│   ├── checkpoints.jsonl
│   ├── predictions.jsonl
│   └── statuses.jsonl
└── self_reflection_disagree/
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

**如何看懂状态？** 按 `idx` 对照组内的 `predictions.jsonl` 和 `statuses.jsonl`。`{"has_skill":false,"spans":[]}` 是有效的无技能判断，`prediction=null` 表示当前没有可用预测。

- 反思的 `skipped_agreement` 和 `skipped_source_invalid` 表示本组没有发出该句的请求。`pending`、`request_error`、`format_error` 表示待执行或需恢复的任务。已完成的任务为 `complete`。
- 采样的逐句状态 `complete` 表示已得到合法预测。比如 `idx=76` 只成功了 4 次，仍可输出预测，此时 `has_errors=true`。没有可用答案时为 `technical_error`。仍有待执行任务时为 `pending`。
- 独立反思有任务失败，或采样有样本失败，即使已有部分有效预测，运行仍标为 `completed_with_errors`。正常收尾时，Python 入口返回 1，PowerShell 脚本随之报错。查看组内状态确认失败范围后再恢复。

**如何核对用量？** 独立反思的 `usage_requests` 按提交顺序追加成功阶段的用量，`scope=both` 时每条带 `group`。`usage_all_attempts` 跨次累计成功阶段的输入、输出、总计和缓存 token。服务未报告缓存用量时记 0。采样断点不保存逐次用量。

<a id="独立反思性能统计"></a>

**如何解读 `performance`？** TRF 和 Helpfulness 的独立反思与采样均记录最近一次有待办任务的在线执行。恢复时重新计时，无待办任务则保留上次统计。使用 `-NoProgress` 可关闭终端进度显示。

| 字段 | 含义 |
| --- | --- |
| `workers`、`elapsed_seconds` | 并发上限和本次执行耗时 |
| `completed_tasks`、`failed_tasks`、`tasks_per_minute` | 成功、失败的任务数和每分钟结束的任务数。反思按 `(group, idx)` 计，采样按 `(idx, sample_id)` 计 |
| `completed_stages`、`failed_stages`、`skipped_stages` | 仅反思记录。依次统计成功、失败、因前序失败而留待恢复的后续阶段。启动时跳过的句子不计入 |
| `requests_per_minute`、`stage_latency_ms` | 前者仅反思记录，按每分钟尝试的逻辑阶段计，客户端重试不另计阶段。后者为各阶段平均请求耗时，单位为毫秒 |
| `retry_count`、`total_tokens` | 已知额外重试次数和服务报告的总 token，包含收到响应后发生格式错误的阶段 |
| `checkpoint_writes`、`checkpoint_seconds` | 追加的日志条数和写入秒数，含同步到磁盘的耗时，不含合并快照和刷新输出 |

<a id="6-中断失败与恢复"></a>

### 5.2 从中断或失败处续跑

**[reflection_state.py](../code/common/reflection_state.py)**、**[reflection_checkpoints.py](../code/common/reflection_checkpoints.py)**、**[sampling.py](../code/trf_interaction/sampling.py)**

#### Input

保留整个运行目录，特别是 `manifest.json`、`input_snapshot.json`、各组 `checkpoints.jsonl` 及尚未合并的 `checkpoint_updates.jsonl`。指定原运行 ID 和 `-Resume` 即可。恢复可以调整并发数，省略 `-Workers` 时使用 1。缺少凭据而停在 `prepared` 的运行也可在配置好凭据后恢复。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-reflect-r2 -Resume -Workers 2
.\scripts\trf_interaction\run.ps1 -RunId trf-sample-n5 -Resume -Workers 2
```

#### Process

1. **核对运行。** 按清单识别模式，检查分支、配置、输入数据和显式传入的参数。如果原始来源清单仍在，还会检查服务商。若需修改轮数、采样数、IoU 门槛、温度、模型或查询范围，应另建运行。
2. **重放日志。** 校验完整断点与增量记录的 `checkpoint_sha256`、分组、位置和进度。反思把成功阶段的回复与用量写在同一条记录中，恢复时分别核对各组进度和用量序号，避免重复累计。增量日志只重放以换行结束的完整记录，忽略末尾未换行的残片。已换行的损坏记录会报错。混合实验须先通过所有反思组和证据组的校验。
3. **恢复任务。** 反思仅为有待办阶段的句子重建工作区。逐阶段从后向前查找最近有效回复，缺少时回到基线。采样则保留成功位置，只补失败或未执行的位置。按 Ctrl+C 中断并发运行时，程序停止分派新任务，等待在途请求结束并保存可提交的结果。

| 中断位置 | 恢复动作 |
| --- | --- |
| 反思第 2 轮 Stage 2 已提交，第 3 阶段尚未成功 | 已有 5 条成功回复，使用当轮随 Stage 2 保存的 `stage3_prompts[1]`，只重试第 2 轮 Stage 3 |
| 反思 Stage 2 返回无效 `trfs` | 失败回复不进入 `responses`，恢复时从该轮 Stage 2 继续 |
| 第 4 次独立采样在 Stage 3 失败，另外 4 次成功 | 只重做 `sample_id=4` 的完整三阶段对话，位置编号保持不变 |
| 模型已返回，但本次结果尚未写入断点 | 该反思阶段或该次完整采样可能重发 |
| 所有任务都已成功提交，但导出中断 | 根据断点重建结果，无需重新请求模型 |

<a id="反思输入与断点格式"></a>

<details>
<summary>反思断点校验项</summary>

- 每个已提交的 Stage 2 对应一条非空 `stage3_prompts` 记录。重试 Stage 3 时复用当轮任务和已通过校验的 Stage 2 回答。
- 失败断点的 `error` 含 `stage`、`type` 和 `message`，其他状态的 `error` 为 `null`。零轮和跳过项的预测必须与对应基线一致。
- `usage_requests` 必须是列表，`usage_all_attempts` 必须有四个有效计数。恢复沿用已保存的用量明细，不逐条补齐历史记录。

</details>

#### Output

反思按已提交的成功回复数确定轮次和下一阶段，校验末轮 Stage 3 与最终预测是否一致。采样在补跑期间将该句的预测暂置为 `null`，待本次重试全部返回后重新聚合。每个位置只计最新结果，成功样本不会重复投票。

<a id="对已有采样离线重新聚合"></a>

### 5.3 对已有采样离线重新聚合

**[sampling.py](../code/trf_interaction/sampling.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[voting.py](../code/trf_interaction/voting.py)**

#### Input

以当前格式的采样运行目录为来源。所有位置均须至少尝试过一次，允许有失败。若仍有 `pending` 位置，先恢复原采样运行。反思结果和预览目录不能作为聚合来源。

#### Process

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-sample-revote `
  -ReaggregateFrom output/trf_interaction/trf-sample-n5
```

读取来源的完整断点和未合并日志，逐句统计 `V` 并重新计算门槛，不调用模型、不改写源目录。使用新的 `-RunId`，不能同时指定 `-Resume`、`-Workers` 或修改采样数、IoU 门槛、温度、模型和查询范围。

恢复与离线重聚合均校验 `voting_version`。当前版本为 `skill-span-consensus-fallback-v6-iou`，`settings.voting.aggregation` 保存与自我标注器共用的配置。使用旧投票版本的采样运行不能直接续跑或重聚合。

#### Output

新目录 `output/trf_interaction/trf-sample-revote/` 包含清单、输入快照和 `multi_sample_all/` 下的三个文件。清单写入 `offline_reaggregation=true` 和 `reaggregation_source`。此目录不能用 `-Resume` 补采样。需要补跑时恢复原采样运行，再另建聚合目录。来源仍有失败位置时，重聚合也会保留相应的错误状态。

## 6. 历史运行示例

以下统计沿用项目记录的 `TRF-f1-1215` 基线，示例集与测试集均为 `skill_sentences.json`。反思归档为 `output/trf_interaction/TRF-reflection-r2-1215/`，采样归档为 `output/trf_interaction/TRF-sampling-n5-1215/`。**这些归档使用旧版文件格式，不能直接用于当前命令的恢复或重聚合。** 处理成功数和预测数量用于核对运行过程，不能直接衡量抽取准确率。

| 核对项 | 两轮全量反思 | 五次独立采样 |
| --- | --- | --- |
| 配置 | `R=2`，温度 0.0，并发 4 | `N=5`，温度 0.7，IoU 门槛 0.5，并发 4 |
| 查询与任务 | 326 句中 325 句入选，1 句因基线失败跳过 | 326 句全部采样，共 1,630 次 |
| 阶段或采样结果 | 325 × 2 × 3 = 1,950 个成功阶段 | 1,623 次成功，7 次 `format_error` |
| 最终逐句状态 | 325 句 `complete`，1 句 `skipped_source_invalid` | 325 句 `complete`，1 句 `technical_error` |
| 用量 | `usage_all_attempts.total_tokens` 为 2,296,319，其中缓存 806,400 | `performance.total_tokens` 为 4,448,347，对应本次记录的 1,630 个任务 |
| 运行状态 | `completed` | `completed_with_errors` |

**为什么反思清单只显示 1,235 个成功阶段？** `performance.completed_stages` 统计最近一次在线执行。把各句断点中的 `responses` 长度相加，或统计 `usage_requests` 条数，均得到全程 1,950 个成功阶段。

**同一个失败句在两种模式里发生了什么？** `idx=223` 的 TRF 基线未通过[原文校验](trf_inference.md#18-校验技能标签与字符跨度)，反思直接跳过。采样仍有三段可用提示词，因此独立执行了 5 次，但都在 Stage 3 出现原文增删字符错误。`V=0` 且没有可用基线，最终记为 `technical_error`。其余两次采样错误分别来自 `idx=76` 和 `idx=147`，两句各有 4 份有效回答。按当前规则复核，两句的 `M=3`、`K=4`，各自的 4 份有效回答完全一致。

按当前默认 IoU 门槛 0.4 复算 326 句，283 句通过正例跨度共识，30 句通过无技能共识，12 句由完整答案投票决定，另 1 句无有效预测。与归档预测相比，只有 [idx=265](#32-按跨度计算共识) 的边界发生变化，`speak additional languages` 变为 `additional languages`。

<details>
<summary>历史离线验证记录（20 句固定模拟回复，单独统计断点写入次数）</summary>

以下为引入增量日志前后的历史测试记录，与上面的 326 句模型实验分开统计。反思每句两轮，采样每句五次。下表统计从初始化到正常结束的文件写入次数，预测与状态分别计数。

| 运行 | 完整断点，引入前 → 后 | 每个结果文件，引入前 → 后 | 新增日志条数 |
| --- | ---: | ---: | ---: |
| TRF 反思 | 121 → 2 | 121 → 2 | 120 |
| Helpfulness 反思 | 121 → 2 | 121 → 2 | 120 |
| TRF 采样 | 102 → 2 | 21 → 2 | 100 |
| Helpfulness 采样 | 101 → 2 | 21 → 2 | 100 |

相关测试见[增量断点与恢复](../tests/common/test_interaction_checkpoints.py)、[TRF 反思](../tests/test_trf_reflection.py)、[多次采样](../tests/test_trf_sampling.py)和[投票规则](../tests/test_trf_consensus_voting.py)。

</details>

<a id="8-离线测试"></a>

<details>
<summary>离线验证命令（使用临时运行目录和模拟客户端）</summary>

```powershell
python -B -m pytest -q -p no:cacheprovider `
  tests/test_trf_interaction.py tests/test_trf_reflection.py tests/test_trf_sampling.py `
  tests/test_trf_consensus_voting.py tests/test_trf_iou.py tests/test_trf_stage3_boundaries.py `
  tests/common/test_interaction_checkpoints.py tests/common/test_reflection_executor.py `
  tests/common/test_reflection_render.py tests/common/test_concurrent_executor.py
```

覆盖三阶段提示词、工作区更新、零轮与分歧筛选、独立采样、投票与回退、异常输出、断点合并、并发调度、混合实验和 PowerShell 参数传递。运行整个离线测试集可用 `python -B -m pytest -p no:cacheprovider tests -q`。

</details>

<a id="4-证据模式"></a>

## 证据交互与混合实验

**[runner.py](../code/trf_interaction/runner.py)**、**[sources.py](../code/trf_interaction/sources.py)**、**[core.py](../code/trf_interaction/core.py)**

两个证据模式都从 TRF 基线的 6 条消息出发，追加一条 Stage 4 用户消息。模型根据 Helpfulness 提供的材料复核原句，只返回含 `annotated_sentence` 的 JSON 对象。每个入选句子在每个证据组新增一次调用，各组独立使用基线。

| `-Variant` | Stage 4 可见的材料 | `-Scope both` 生成的组 |
| --- | --- | --- |
| `evidence` | 按原顺序展示示例伪标注、帮助度评分和理由。评分表示示例对目标句的帮助程度，保留全部示例 | `evidence_all`、`evidence_disagree` |
| `evidence_answer` | 上述材料加上 Helpfulness 的初始 Stage 3 候选答案，TRF 可自行保留或修正原判断 | `evidence_answer_all`、`evidence_answer_disagree` |

证据模式和混合实验都需要两份基线。程序先核对完整来源的查询编号、原句、检索参数和入选示例顺序，再按 `idx` 应用 `-Limit`。`all` 范围的证据组要求两边都已完成该句，`disagree` 还要求双方的初始跨度不同。默认范围 `both` 分别执行这两组。

`-Variant all` 依次运行两种证据交互和[自我反思](#2-自我反思流程)。搭配默认的 `-Scope both` 时共六组，四组证据交互和两组反思。反思组沿用[各自的筛选规则](#21-筛选目标句与确定轮数)，全量反思只要求 TRF 已完成该句。证据模式和混合实验均串行执行，不接受 `-Workers`。单独运行证据模式时也不传 `-ReflectionRounds`。

```powershell
# 仅运行带候选答案的全量证据组
.\scripts\trf_interaction\run.ps1 -RunId trf-evidence-answer `
  -TrfRun output/trf_inference/trf-demo -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -Variant evidence_answer -Scope all

# 运行六组混合实验，两个反思组各追加两轮
.\scripts\trf_interaction\run.ps1 -RunId trf-interaction-all-r2 `
  -TrfRun output/trf_inference/trf-demo -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -Variant all -Scope both -ReflectionRounds 2
```

**查看结果和恢复时，按组区分以下文件。**

- 证据组使用 `prompts/records.json` 中保存的消息，每次请求结束后立即追加并同步 `attempts.jsonl`。每 32 次请求及退出时刷新有变化的组，包含 `process.jsonl`、`predictions.jsonl`、`statuses.jsonl` 和 `summary.json`。
- 混合实验根目录的 `cohort.json` 和 `summary.json` 只统计证据组。反思结果见各自的[逐句文件](#51-逐句文件与运行统计)，用量见 `manifest.json` 的 `reflection_usage`。最终运行状态和退出码同时考虑证据组与反思组的失败。
- 用原 `-RunId` 加 `-Resume` 续跑。程序先校验所有证据组的请求日志和反思组的断点，全部通过后才合并和修复文件。已提交的成功请求会被跳过，反思组从首个未成功的阶段继续。
