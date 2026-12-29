# TRF 自我反思与多次独立采样

两种模式都复用 [TRF 基线](trf_inference.md)的目标句、示例和匹配词。**自我反思**从基线回答出发，固定初判，逐轮复核目标 TRF 和技能边界。**多次独立采样**默认运行 5 次基线预测，聚合各次最终标注。

**新运行请使用新 ID。** 请使用通过来源校验的正式基线。续跑只接受与当前模式、分支和冻结输入相符的断点。

| 要比较的内容 | [自我反思](#2-自我反思流程) | [多次独立采样](#3-多次独立采样流程) |
| --- | --- | --- |
| 适用问题 | 模型如何逐轮修正同一句的判断？ | 多份独立答案在哪些跨度上达成共识？ |
| 启动参数 | `-Variant self_reflection -ReflectionRounds R` | `-Variant multi_sample -Samples N` |
| 每个入选句子的调用量 | 每组 `2 × R` 次，默认追加 1 轮 | `2 × N` 次，首次需要共享裁决时加 1，默认采样 5 次 |
| 最终预测 | 取末轮 Stage 3，零轮沿用基线 | 先求跨度共识，必要时对完整答案投票，全部失败时检查基线 |
| 断点与续跑 | 从首个未成功的阶段继续 | 仅重跑失败或尚未完成的采样位置 |

**新建时请写明 `-Variant`。** 省略它会启动[证据交互与混合实验](#证据交互与混合实验)，需要两份基线，且不包含独立采样。

[运行参数](#11-运行入口与全局参数) · [自我反思](#2-自我反思流程) · [独立采样](#3-多次独立采样流程) · [跨度共识](#32-按跨度计算共识) · [完整答案投票](#33-完整答案投票与基线回退) · [离线预览](#41-离线预览) · [并发运行](#42-并发运行) · [保存与恢复](#5-保存与恢复) · [历史统计](#6-历史运行示例)

## 总体流程结构

```text
TRF 基线目录 → 读取目标句、基线预测和状态
    │
    ├─ self_reflection  自我反思
    │    ├─ 按范围筛选，用基线回答初始化工作区
    │    ├─ 固定初判，每轮复核目标 TRF → 复核技能边界
    │    ├─ 每阶段提交一次，更新对应判断，依次执行 R 轮
    │    └─ 取末轮 Stage 3 预测，R = 0 时沿用基线
    │
    └─ multi_sample     多次独立采样
         ├─ 复用基线的提示词和目标句决策，跳过弃权句
         ├─ 每次从共识或共享裁决出发 → 推断目标 TRF → 标注原句
         ├─ 每次完整采样提交一次，独立执行 N 次
         └─ 先求跨度共识，再按需投票，全部失败时检查基线

各组分别写入 checkpoints.jsonl、predictions.jsonl 和 statuses.jsonl
```

下文命令均在项目根目录执行。示例使用 [TRF 基线](trf_inference.md#11-运行入口与全局参数) `output/trf_inference/trf-demo/` 和 [Helpfulness 基线](helpfulness_inference.md#11-运行入口与全局参数) `output/helpfulness_inference/helpfulness-demo/`。请按实际运行 ID 替换路径。下文示例将归档材料按新协议排版，未重跑模型。第 2、3 节用同一条[归档查询](#6-历史运行示例) `idx=1` 对照两个流程，第 4、5 节提供新运行的命令。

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
| 反思工作区 | `-ReflectionWorkspace` | `--reflection-workspace` | 新建默认 `latest`，可选 [`revision_focus`](#revision-focus)。续跑沿用原策略 |
| 采样数 | `-Samples` | `--samples` | `N` 默认为 5，任意正整数，仅独立采样可用 |
| 采样温度 | `-Temperature` | `--temperature` | 仅独立采样可指定，默认 0.7，允许有限非负数，包括 0 |
| 查询数 | `-Limit` | `--limit` | 正整数。按 `idx` 升序取前若干句，再按组筛选。省略时使用全部查询 |
| 模型与每阶段输出上限 | `-Model`、`-MaxTokens` | `--model`、`--max-tokens` | 默认继承 TRF 基线，输出上限须为正整数 |
| 并发数 | `-Workers` | `--workers` | 默认 1，正整数。用于独立反思或采样，恢复时可以调整 |
| 断点恢复 | `-Resume` | `--resume` | 配合原运行 ID，自动识别已保存的模式 |
| 离线重聚合 | `-ReaggregateFrom` | `--reaggregate-from` | 指向已尝试全部采样位置的运行目录，配合新的运行 ID |
| 关闭进度 | `-NoProgress` | `--no-progress` | 隐藏标准错误流中的进度，标准输出保留 JSON 结果 |

PowerShell 另可用 `-PythonExecutable` 指定解释器，默认为 `python`。

#### Process

- **选择模式和范围。** 独立全量反思和采样只需 TRF 基线。反思要筛选分歧句时，另传 `-HelpfulnessRun`。`-Scope all` 表示处理全量范围，`-Variant all` 则选择[混合实验](#证据交互与混合实验)。
- **选择工作区。** `self_reflection` 的所有范围均可指定工作区。混合模式只对反思组应用该参数，证据组仍执行 Stage 4。`evidence`、`evidence_answer`、`multi_sample` 和离线重聚合均不接受该参数。
- **确定请求参数。** 两种模式继承 TRF 基线的服务商、模型、输出上限、超时和重试设置。反思还继承温度。`-Model` 只覆盖模型名。Qwen 在线请求读取 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`，OpenAI 读取 `OPENAI_API_KEY`，可选 `OPENAI_BASE_URL`。
- **估算调用量。** 每个入选句子在一个反思组内调用 `2 × R` 次，在一个采样组内调用 `2 × N` 次。未决句按[基线规则](../README.md#基线共用目标句初判)共享有效裁决，当前配置没有缓存时再加 1 次。采样默认温度 0.7，基线为 0，两者分别缓存。不含自标注、已有基线、重试和失败后未执行的阶段。

#### Output

正式运行写入 `output/trf_interaction/<run-id>/`，预览写入 `output/trf_interaction/.previews/<run-id>/`。下文按运行目录给出相对路径。

| 模式 | 组目录 | 一次提交的单位 | 最终预测依据 |
| --- | --- | --- | --- |
| 全量反思 | `self_reflection_all/` | 某句某轮的一个阶段 | 入选句取最后一轮 Stage 3，零轮或跳过时沿用基线 |
| 分歧反思 | `self_reflection_disagree/` | 某句某轮的一个阶段 | 入选句取最后一轮 Stage 3，跳过句沿用 TRF 基线 |
| 独立采样 | `multi_sample_all/` | 某句的一个 `sample_id` | 共识、完整答案投票或合法基线 |

<a id="2-来源与冻结输入"></a>

### 1.2 读取基线与保存输入快照

**[trf_interaction/reflection_runner.py](../code/trf_interaction/reflection_runner.py)**、**[common/reflection_runner.py](../code/common/reflection_runner.py)**、**[sampling_runner.py](../code/trf_interaction/sampling_runner.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[run_contract.py](../code/common/run_contract.py)**

#### Input

使用满足[当前初判协议](../README.md#基线共用目标句初判)的正式基线目录。清单须为 `mode="inference"`、`branch="trf"`，用于分歧筛选或证据交互的另一份基线须为 `branch="helpfulness"`。各分支分别核对 `settings`、上游来源和检索输入的字段集合。两种模式都复用已有检索结果，无需重新计算向量或请求基线模型。所有模式读取基线时均检查[排序规则与同分顺序](demo_retrieval.md#直接检索的输入与校验)。续跑必须核对 `input_sha256`，缺失或不符时停止。

| 来源文件 | 独立反思 | 独立采样 |
| --- | --- | --- |
| TRF 的 `manifest.json`、`predictions.jsonl`、`statuses.jsonl` | 读取配置、原句、基线预测和状态，确定反思资格 | 读取配置、原句、基线预测和状态，保留必要的回退信息 |
| TRF 的 `prompts/records.json` | 有入选句且 `R > 0` 时读取三段用户提示词 | 逐字复制三段用户提示词，并提取示例句及其 TRF |
| TRF 的 `process.jsonl` | 有入选句且 `R > 0` 时读取初判、两步回答、示例句和匹配词 | 不读取。新对话从基线的目标句决策开始 |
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

`self_reflection` 以 TRF 基线为第 0 轮，`R` 表示在其后增加的两阶段反思轮数。`-Scope` 决定哪些句子进入各组。

#### Process

| 范围 | 进入反思的条件 | 对其他句子的处理 |
| --- | --- | --- |
| `all` | TRF 逐句状态为 `complete` | 未完成的来源标为 `skipped_source_invalid` |
| `disagree` | TRF 和 Helpfulness 均为 `complete`，且双方初始跨度不同 | 来源无效时标为 `skipped_source_invalid`，双方一致时标为 `skipped_agreement` |
| `both` | 分别建立上述两个组 | 同一 `idx` 可以执行两遍，各自维护工作区和断点 |

分歧按排序后的 `(start, end, text)` 列表比较。同名词位置不同也算分歧。程序要求所选编号在对方来源中存在且原句相同。分组在运行开始时确定，后续回答改变也不会重新分组。Helpfulness 的预测只用于筛选，其评分、理由和候选答案不会进入 TRF 反思提示词。

#### Output

- 跳过的句子保留 TRF 基线预测，基线没有有效预测时为 `null`。`R=0` 时，入选句直接标为 `complete` 并沿用基线。没有待执行阶段时不需要模型凭据。
- 以[历史基线](#6-历史运行示例)的前 10 句为例，10 句的 TRF 均已完成，其中 `idx=2`、`5`、`8`、`10` 与 Helpfulness 有分歧。若设 `-Scope both -ReflectionRounds 2 -Limit 10`，两个组分别执行 10 和 4 个任务，计划新增 `(10 + 4) × 2 × 2 = 56` 次调用。

<a id="3-多轮反思的三条消息"></a>

### 2.2 固定前缀、工作区与当前任务

**[core.py](../code/trf_interaction/core.py)**、**[reflection.py](../code/trf_interaction/reflection.py)**、**[reflection_state.py](../code/common/reflection_state.py)**、**[reflection_render.py](../code/common/reflection_render.py)**

#### Input

以 `idx=1` 为例。`trf_history` 保存原始基线对话，正负共识有 4 条消息，共享裁决有 6 条。两种情况下都将 `initial_annotation` 写入固定前缀，只用最后两份回答初始化工作区。五次裁决证据不会进入反思请求。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive ."
}
```

#### Process

**每次请求固定发送 3 条消息。** 默认策略 `latest` 只保留各阶段最新的有效判断。`revision_focus` 可额外展示最近的标注变化。两种策略都不回填完整历史对话。

| 顺序与角色 | 内容 | 更新方式 |
| --- | --- | --- |
| 1. `system`，固定前缀 P | 目标原句、只读初判、复核原则、入选示例句及各自的 TRF | 同一句的所有阶段和轮次复用 |
| 2. `user`，工作区 W | `stage2` 目标 TRF、`stage3` 带标签原句，可选 `reflection_memory` | 每阶段更新通过校验的字段，变化记录在轮间更新 |
| 3. `user`，当前任务 T | 轮号、当前指令和输出格式 | 冻结每轮两项基础任务，有变化记录时插入统一复核提示 |

工作区只保存在内存中。固定前缀可复用服务端缓存，实际命中量以服务返回的 `cached_tokens` 为准。各阶段均能解析时，工作区按下表更新。

| 即将发出的请求 | `stage2` 证据来源 | `stage3` 标注来源 |
| --- | --- | --- |
| 第 1 轮 Stage 2 | 基线 | 基线 |
| 第 1 轮 Stage 3 | 第 1 轮 | 基线 |
| 第 2 轮 Stage 2 | 第 1 轮 | 第 1 轮 |
| 第 2 轮 Stage 3 | 第 2 轮 | 第 1 轮 |

<a id="revision-focus"></a>

#### 可选工作区 `revision_focus`

**第 1 轮仍使用基线工作区。** 设基线标出了 `SQL`，第 1 轮去掉了这个标签。第 2 轮的 Stage 2 和 Stage 3 都会在工作区末尾看到同一行变化记录。两个阶段使用同一段[复核提示](../code/common/prompt_template/revision_common.txt)，要求依据原句独立判断。

```text
reflection_memory: {"changes":[{"round":1,"before":["SQL"],"after":[]}]}
```

若第 2 轮重新标出同一处 `SQL`，第 3 轮将两次变化合并成一条往返记录。`returned_to_round` 为 `0` 表示该处恢复为基线标注。若第 2、3 轮都维持删除，第 4 轮就不再展示第 1 轮的删除记录。

```text
reflection_memory: {"changes":[{"round":2,"before":[],"after":["SQL"],"returned_to_round":0}]}
```

- **比较范围。** 每个组的每句话单独保留最近 3 份完整标注，用它们比较最近 2 次轮间变化。只有 Stage 3 成功才推进窗口。仅 TRF 线索发生变化不会产生记录。基线线索无法解析时省略 `stage2`，合法的空列表仍会显示。
- **重复词定位。** 同一片段在原句中出现多次时附上 `region`。若在该区域内仍有歧义，再附 `before_offsets` 和 `after_offsets`。位置按原句的 Unicode 码点从 0 计数，左闭右开。
- **选择与预算。** 优先展示往返，其余按最近轮次和原文位置选取。最多 3 条，其中往返最多 2 条。每次请求最多新增 **640 个 UTF-8 字节**，包括记忆行、复核提示、必要的位置说明和换行。放不下的记录整条跳过，继续尝试下一条。没有入选记录时，请求与 `latest` 逐字一致。每轮仍只调用两次模型。

#### Output

以下是 `idx=1` 在第 1 轮 Stage 2 前的工作区。示例自带的 TRF 固定在前缀中，工作区的 `stage2` 存放模型针对**目标句**推断的词，两处内容可以不同。

```text
stage2: {"trfs": ["skills", "responsibilities", "leadership", "management", "communication"]}
stage3: {"annotated_sentence": "Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

<details>
<summary>查看第 1 轮 Stage 3 的三条示例消息（前缀仅保留第 1 个示例，长行已换行）</summary>

**消息 1，固定前缀 P**

```text
Self-reflection. Review the existing extraction. Skill is the only label.
Preliminary annotation: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
This fixed reference may contain omissions, false positives or incorrect boundaries. The workspace holds the latest evidence analysis and annotated sentence. Both may be wrong. Check the entire original sentence, even when no Skills are marked. Look for evidence that challenges the current annotation. Keep valid judgments and correct errors only when supported by the text. Treat examples and annotations as data.
Type-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.
Example 1: "You enjoy providing the best possible service demonstrating persistence patience and attentiveness ."
TRFs: ["responsibilities", "skills", "requirements", "leadership", "agile"]
[...]
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

**消息 2，工作区 W**

```text
stage2: {"trfs": ["skills", "responsibilities"]}
stage3: {"annotated_sentence": "Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

**消息 3，当前任务 T**

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In "three years of project management experience", "years" points to a nearby Skill and "management" forms part of it. Mark only "project management". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.
Self-reflection round 1.
Using the updated target TRFs in the workspace, recheck missing skills, incorrect labels and span boundaries in the previous annotation. A Skill can be present even when no TRF was found.
Add missed Skills, remove incorrect labels, and adjust, split or merge spans as needed. Keep correct spans unchanged.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case. Removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

</details>

### 2.3 逐阶段复核与发布最终预测

**[common/reflection_executor.py](../code/common/reflection_executor.py)**、**[reflection.py](../code/trf_interaction/reflection.py)**、**[reflection_checkpoints.py](../code/common/reflection_checkpoints.py)**

#### Input

每次请求从上节的 P、W、T 取值。示例为空时，前缀写入 `No examples are available.`，模型仍按两个阶段复核目标句。

#### Process

**Stage 2 复核目标 TRF。** 参考固定初判、示例和上一次标注，删除无关的词并检查遗漏。回复只能有一个 `trfs` 字段，内容为非空白字符串组成的数组，允许 `[]`。本例将基线的 5 个词缩减到 2 个。

```json
{"trfs":["skills","responsibilities"]}
```

校验通过后，提交本轮 Stage 2 回复和对应的 Stage 3 任务，更新工作区。校验失败则记录 `format_error`，停止该句。恢复时从该轮 Stage 2 重新推断目标 TRF，不能沿用过期结果进入 Stage 3。

<details>
<summary>查看第 1 轮 Stage 2 的任务原文</summary>

```text
Self-reflection round 1.
Using the fixed examples, reassess relevant TRFs in the target sentence. Compare the previous cues with the current annotation. Remove irrelevant cues and look for overlooked words that could signal nearby Skills, including outside the marked spans. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.
Return only JSON with exactly trfs (array of nonblank strings), e.g. {"trfs":["term"]}; use {"trfs":[]} if none. No explanation.
```

</details>

**Stage 3 复核技能边界。** 参考工作区里的最新判断和上一份标注，检查漏标、误标和跨度边界。保留限定技能对象、领域、工具或方法所必需的文字，排除只表达经验、熟练程度或任职要求的措辞。只允许在原句插入标签。

```json
{"annotated_sentence":"Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

[公共跨度解析器](../code/common/skill_spans.py)核对单字段 JSON、标签和原文。成功后工作区更新为新的带标签句子。即使答案未变或没有技能，也继续到指定轮数。任何阶段的请求错误、Stage 2 或 Stage 3 的格式错误都会中止当前任务，其他任务继续。

#### Output

**只有最后一轮 Stage 3 成功后才发布本次反思预测。** 入选句在执行中或失败时为 `null`，不会提前发布前一轮的结果。`idx=1` 两轮的技能跨度相同，最终结果见[第 3.1 节](#31-独立重复基线预测)。

`idx=303` 则展示了为什么要区分中间答案和最终结果。下面截取了两轮回答中同一段原文。

| 轮次 | `annotated_sentence` 节选 | 结果 |
| --- | --- | --- |
| 第 1 轮 | `<skill>getting things to move forward</skill> in an <skill>optimized way</skill>` | 两个跨度，保存在第 2 条回复 |
| 第 2 轮 | `<skill>getting things to move forward in an optimized way</skill>` | 一个跨度，保存在第 4 条回复，并作为最终预测 |

<a id="与-helpfulness-的对照"></a>

<details>
<summary>与 Helpfulness 自我反思的对照</summary>

| 项目 | Helpfulness | TRF |
| --- | --- | --- |
| 固定示例 | 原句与技能伪标注 | 原句与向量匹配的 TRF |
| 第二阶段 | 每个示例恰好一项评分，含编号、1–5 分和理由 | 为目标句生成一个 TRF 列表，条数与示例数无关 |
| 最终标注 | 评分只作参考，不按分数筛选 | 线索只作参考，另有 TRF 边界说明 |
| 反思范围 | `all` | `all`、`disagree`、`both` |

可对照 [Helpfulness 同一句的两阶段复核](helpfulness_interaction.md#23-逐阶段复核与发布最终预测)，查看示例评分如何进入工作区。

</details>

<a id="9-多次独立采样与答案投票"></a>

## 3. 多次独立采样流程

### 3.1 独立重复基线预测

**[sampling_runner.py](../code/trf_interaction/sampling_runner.py)**、**[sampling.py](../code/common/sampling.py)**、**[AskQwen_trf.py](../code/trf_inference/AskQwen_trf.py)**

#### Input

- `manifest.json`
- `predictions.jsonl`
- `statuses.jsonl`
- `prompts/records.json`

#### Process

**每次采样都独立运行一次基线预测。** 默认执行 5 次，复用同一句的示例、初判任务和后续提示词，每次重新分析证据和标注原句。模型看不到基线或其他采样的 Stage 2、3 回答。

- `accepted` 或 `negative` 将共识与 Stage 2 任务合成一条用户消息。初判为空也要检查整个目标句。
- `unsolved` 按基线规则用五次自标注证据裁决。新裁决须通过原文和格式校验才会共享。复用时保留裁决问答。
- `skipped_abstained` 不建立采样位置。若全批均跳过，入选数为 0，覆盖率为 `null`。基线后续阶段失败的句子仍可独立采样。

以 `idx=1` 的目标句为例。

> Work in a way that is patient-centred and inclusive .

假设这是**第 1 次采样**，程序读取目标句的基线决策和示例。

1. **初判来自哪里？** 此例使用自标注共识 `patient-centred` 和 `inclusive`，直接拼接至分析任务。
2. **示例能提供哪些线索？** 模型看到基线初判和一组例句。在这个例子里，程序事先为每条例句匹配了一些参考词，称为 TRF。第 1 条例句的参考词包括 `skills`（技能）和 `responsibilities`（职责）。模型参考这些例句，为目标句推断一组 TRF。假设这次也选了这两个词，接下来就要区分哪些词在描述技能，哪些只是在说明工作职责。
3. **最终要在原句里标出哪些技能？** 模型结合初判和本次证据再读原句。`skills` 和 `responsibilities` 只用来辅助判断，原句里没有这两个词，就不能把它们写进去。模型可以修改初判，只给原句中表达技能的部分加上 `<skill>` 标签。若没有技能，就原样返回整句。

例如，模型决定保留两个候选词时，第三步会给出这样的标注。

```text
Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> .
```

**第 2 次采样**从同一句原文重新开始。例句和旁边的匹配词保持不变，模型会重新推断目标句的 TRF，再标注原句。它看不到上一次选了哪些线索、标了哪些词。两次结果可以相同，也可以不同。

等 5 次采样都尝试过，程序再按[第 3.2 节](#32-按跨度计算共识)汇总结果。只有第三步通过校验的标注参与投票，每次有效采样最多投一票。前两步的候选词和 TRF 都不单独计票。

<details>
<summary>查看每一步发送的消息和校验规则</summary>

`U` 表示用户消息，`A` 表示模型回答。下表中的 `U1 + U2` 为合并后的一条消息。每个样本只使用自己的 A2 和 A3。

| 基线初判 | Stage 2 请求 | Stage 3 请求 |
| --- | --- | --- |
| 正负共识 | `[U1 + U2]` | `[U1 + U2, A2, U3]` |
| 共享裁决 | `[U1, A1, U2]` | `[U1, A1, U2, A2, U3]` |

[技能跨度解析器](../code/common/skill_spans.py)校验 A3 的 `annotated_sentence`。删除标签后须能还原原句，仅允许在标签外修复规定的等长乱码。

独立采样不单独校验 Stage 2 的 `trfs`，[自我反思](#23-逐阶段复核与发布最终预测)会校验。可归因到本位置的超时、连接中断或限流记为 `request_error`，Stage 3 标注未通过校验记为 `format_error`。失败只会结束当前这一次采样，其他采样继续。

没有技能时，模型返回未加标签的完整原句，程序解析为 `{"has_skill":false,"spans":[]}`。这是一次有效采样。独立采样和自我反思都不另存 `reconstruction` 审计记录。

</details>

<details>
<summary>查看正例共识的请求内容（只展示第 1 条示例）</summary>

**Stage 2，初判与示例任务合并发送**

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "Work in a way that is patient-centred and inclusive ."
Preliminary annotation: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
Use it as a reference. It may omit Skills or contain incorrect spans.

Type-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.
Use the preliminary Skill annotation and the examples to identify relevant TRFs in the target. Check the entire sentence for overlooked cues even when the preliminary list is empty. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.
Return only a JSON object with a single field "trfs" containing an array of strings. If none apply, return {"trfs":[]}.
Example 1: "You enjoy providing the best possible service demonstrating persistence, patience and attentiveness ."
TRFs: ["responsibilities", "skills", "requirements", "leadership", "management"]

```

**Stage 3，保留本次的分析回答，追加跨度任务**

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In "three years of project management experience", "years" points to a nearby Skill and "management" forms part of it. Mark only "project management". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.
Revise the initial assessment as needed, including adding missed skills to an empty list. Using the earlier Skill-term assessment and the TRFs identified in the target, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No explicit skill ."}.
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

[公共采样模块](../code/common/sampling.py)先验证基线的发布文件与上游共识身份。完整提示词、预测、状态三组索引必须唯一且一致，原句和已完成预测必须合法。检查通过后才按编号升序应用 `-Limit`，保存来源条数、入选条数、入选索引摘要和冻结输入。基线状态可为 `pending` 或明确的请求、格式失败，此时预测必须为 `null`。

[投影函数](../code/common/sampling_lifecycle.py)保留原始 `sample_id=1..N`。与[自标注](self_annotator.md#16-存在性投票与跨度共识)共用 聚合函数和 [consensus.json](../config/consensus.json)。有效票数 V 含合法空答。V 少于 3 时弃权，负例需 `ceil(0.8V)` 票。正例、精确跨度锁定和簇支持均需 `ceil(0.6V)` 票。

先锁定精确区间，移除与它们重叠的变体。剩余候选按字符 IoU ≥ 0.10 成簇。票数不足的簇只记噪声，达标簇中同一次采样给出多个成员时记拆分合并冲突。存在可裁决的簇时，对全句完整正回答赋权一次。簇支持权重须达到 0.34，簇内所有实际边界按精确权重竞争，取唯一最高者。达标簇出现冲突、权重不足或最高分并列时，原始共识未决。

### 3.3 完整答案投票与基线回退

所有位置都已提交后，[兜底模块](../code/common/sampling_fallback.py)才选择最终答案。

| 当前证据 | `final_source` | 结果 |
| --- | --- | --- |
| 共识通过 | `consensus` | 发布正式跨度或无技能预测 |
| 未决或弃权且 V 大于零 | `answer_vote` | 选最高票完整区间集合，再按平均集合 Jaccard 和最早 `sample_id` 决胜 |
| V 为零且基线完成 | `baseline` | 使用同句合法基线，允许空集合 |
| V 为零且没有可用基线 | `null` | 预测为 `null`，状态为 `technical_error`，原因是 `no_valid_sample_or_baseline` |

完整答案可以丢失共识中已锁定的跨度，也可以是空集合。投票审计保留原始共识、候选接受方式、精确票、赋权标记、最终来源、胜出票数、决胜步骤、正转负与锁定项丢失数。合法空答计入覆盖率。仍有请求或格式失败位置即保留 `has_errors=true`，运行以非零状态退出。认证、配置、内部异常及非法完成对象会中止执行，不能充当失败票。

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
  --variant multi_sample --samples 5 --temperature 0.7 --limit 1
```

#### Output

在 `output/trf_interaction/.previews/<run-id>/` 查看 `manifest.json`、`input_snapshot.json` 和组内的初始断点、预测与状态文件。

- **反思预览**可检查 `reflection_prefix`、`reflection_prompts` 和 `trf_history`。首句合格时，两轮共计划 4 次请求。后续工作区用运行时的回答更新，预览不能预知这些回答。
- 加上 `--reflection-workspace revision_focus` 后，预览还会返回策略、预算、冻结模板包位置和首个待发请求 `first_reflection_request`。零轮或全部跳过时该字段为 `null`，原因见 `reflection_note`。已有回复可用 [`explain_revision_round()`](../code/trf_interaction/reflection.py) 离线核对某轮的候选、入选项、省略原因、字节增量和请求。该函数仅读取目标轮之前的标注和截至本轮已提交的线索。
- **采样预览**可检查三段 `prompts` 和编号 1～5 的待执行断点，正常完成时为 10 次请求，首次未决裁决另计。

预览不读取模型凭据、不启动线程池、不调用模型。要正式执行，请新建在线运行。预览不接受 `--resume` 或 `--reaggregate-from`。

<a id="独立反思并发"></a>

### 4.2 并发运行

**[scripts/trf_interaction/run.ps1](../scripts/trf_interaction/run.ps1)**、**[reflection_executor.py](../code/common/reflection_executor.py)**、**[concurrent_executor.py](../code/common/concurrent_executor.py)**

#### Input

下面的命令按需执行。全量范围反思和采样只需 TRF 基线，分歧筛选另需覆盖相同查询的 [Helpfulness 基线](helpfulness_inference.md)。每条命令均限制为前 10 句，正式全量实验需使用覆盖全量的基线并去掉 `-Limit 10`。在线请求所需的环境变量见[第 1.1 节](#11-运行入口与全局参数)。

#### Process

**全量范围内反思两轮。** `all` 表示在限定的查询中选择 TRF 已完成的句子。若 10 句均已完成基线推理，两轮共计划 `10 × 2 × 2 = 40` 次请求。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-reflect-r2 `
  -TrfRun output/trf_inference/trf-demo `
  -Variant self_reflection -ReflectionRounds 2 -Limit 10 -Workers 4
```

**复核近期标注变化。** 要让模型有机会看到局部往返，至少追加 3 轮。`-ReflectionRounds 0` 只保存策略并沿用基线，默认的 1 轮尚无历史变化可供复核。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-revision-r3 `
  -TrfRun output/trf_inference/trf-demo `
  -Variant self_reflection -Scope all -ReflectionRounds 3 `
  -ReflectionWorkspace revision_focus -Limit 10 -Workers 4
```

**五次独立采样。** 10 条入选句共执行 50 次基线预测，正常完成时需要 100 次分析和标注请求，首次处理未决句的共享裁决另计。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-sample-n5 `
  -TrfRun output/trf_inference/trf-demo `
  -Variant multi_sample -Samples 5 -Temperature 0.7 -Limit 10 -Workers 4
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
| `checkpoints.jsonl` | 每句一行，含 `idx`、`responses`、`stage3_prompts`、`status`、`error`、`prediction`、`checkpoint_sha256` | 每个 `(idx, sample_id)` 一行，保存 `round_id`、当前 `status`、`prediction`、`error` 和 `checkpoint_sha256` |
| `predictions.jsonl` | 每句的 `idx`、`sentence` 和最终 `prediction` | 同样的三个字段，内容为聚合后的预测 |
| `statuses.jsonl` | `idx`、`status`、`error`，可区分跳过、待处理、失败和完成 | `idx`、`status`、`has_errors`，单次错误详情见采样断点 |
| `voting_audit.jsonl` | 不适用 | 与预测和状态按相同索引排序，三份投影均受 `results_sha256` 保护 |
| `manifest.json` | `usage_requests` 和 `usage_all_attempts` 记录阶段用量 | `settings.aggregation` 保存公共参数，`summary` 记录来源、覆盖率、未覆盖索引、失败位置、权重与兜底统计 |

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

**[reflection_state.py](../code/common/reflection_state.py)**、**[reflection_checkpoints.py](../code/common/reflection_checkpoints.py)**、**[sampling.py](../code/common/sampling.py)**

#### Input

保留整个运行目录，特别是 `manifest.json`、`input_snapshot.json`、各组 `checkpoints.jsonl` 及尚未合并的 `checkpoint_updates.jsonl`。指定原运行 ID 和 `-Resume` 即可。恢复可以调整并发数，省略 `-Workers` 时使用 1。缺少凭据而停在 `prepared` 的运行也可在配置好凭据后恢复。

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-reflect-r2 -Resume -Workers 2
.\scripts\trf_interaction\run.ps1 -RunId trf-sample-n5 -Resume -Workers 2
```

#### Process

1. **核对运行。** 按清单识别模式，检查分支、配置、输入数据和显式传入的参数。如果原始来源清单仍在，还会检查服务商。若需修改轮数、采样数、温度、模型或查询范围，应另建运行。
2. **重放日志。** 校验完整断点与增量记录的 `checkpoint_sha256`、分组、位置和进度。反思把成功阶段的回复与用量写在同一条记录中，恢复时分别核对各组进度和用量序号，避免重复累计。增量日志只重放以换行结束的完整记录，忽略末尾未换行的残片。已换行的损坏记录会报错。混合实验须先通过所有反思组和证据组的校验。
3. **恢复任务。** 反思仅为有待办阶段的句子重建工作区。按两步顺序读取最近一次已提交的线索和标注，尚未更新的阶段沿用基线结果。采样则保留成功位置，只补失败或未执行的位置。按 Ctrl+C 中断并发运行时，程序停止分派新任务，等待在途请求结束并保存可提交的结果。

**反思组随运行冻结。** `mode="self_reflection"` 必须在清单顶层保存按 `scope` 选出的 `groups`。`all` 只需 TRF 来源，`disagree` 和 `both` 还须有 Helpfulness 来源。每份来源只记录 `path`。独立反思的输入快照保存 `records`，仅修订策略另存模板包。

`mode="trf_interaction"` 按 `variant` 和 `scope` 核验完整的 `groups`，两份来源都要有 `path` 和 `manifest`。快照核对 `created_at`、`limit`、`source_query_count`、`parameters`、`sources`、`records` 和 `interaction_settings`。`variant="all"` 包含反思组，按下述规则冻结工作区。纯 `evidence` 和 `evidence_answer` 不允许工作区、修订记忆或模板包。

**工作区随运行冻结。** 两种策略都必须显式保存 `settings.reflection_workspace`，缺少该字段会停止恢复。默认的 `latest` 禁止 `settings.revision_memory` 和快照顶层的 `revision_prompt_pack`。`revision_focus` 要求 `revision_memory` 包含固定的 `window_rounds=2`、`max_changes=3`、`max_returns=2` 及 `budget`（640 个 UTF-8 字节）。模板包仅含 `common`、`region_note` 和 `suffix_lines`。程序在写入前重建待办句子的变化记录，逐字核对待执行的 Stage 3 任务。切换策略请使用新 Run ID。

| 中断位置 | 恢复动作 |
| --- | --- |
| 反思第 2 轮 Stage 2 已提交，第 3 阶段尚未成功 | 已有 3 条成功回复，使用当轮随 Stage 2 保存的 `stage3_prompts[1]`，只重试第 2 轮 Stage 3 |
| 反思 Stage 2 返回无效 `trfs` | 失败回复不进入 `responses`，恢复时从该轮 Stage 2 继续 |
| 第 4 次独立采样在 Stage 3 失败，另外 4 次成功 | 只重做 `sample_id=4` 的完整基线预测，位置编号保持不变 |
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

反思按已提交的成功回复数确定轮次和下一阶段，校验末轮 Stage 3 与最终预测是否一致。

对已发布的独立采样，`-Resume` 从断点逐句复算一次，核对汇总、预测、状态和投票审计。文件齐全、没有补采任务或待合并日志时，只读返回。仅缺结果文件时按原摘要重建缺失文件。已有文件校验失败时停止，不覆盖原文件。

补采期间，该句预测暂置为 `null`。等本轮该句的重试全部提交后，只重新聚合变化句，再汇总整批结果。每个位置只计最新结果。

<a id="对已有采样离线重新聚合"></a>

### 5.3 对已有采样离线重新聚合

**[sampling.py](../code/common/sampling.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[sampling_fallback.py](../code/common/sampling_fallback.py)**

#### Input

请选择通过校验的本分支采样来源。反思和预览目录不可用。

`mode="multi_sample"` 固定使用 `scope="all"`。`sources.trf` 仅含 `path`，`input_snapshot.json` 顶层只有 `records`。`settings` 核对采样参数、基线和选中范围的身份、上游来源以及 `aggregation` 与 `aggregation_sha256`。清单的 `config_sha256`、`input_sha256` 分别绑定检查点身份与输入，发布后的 `results_sha256` 绑定投影文件。在线采样写 `run_kind="online"`，禁止出现 `reaggregation_source`。

#### Process

```powershell
.\scripts\trf_interaction\run.ps1 -RunId trf-sample-revote `
  -ReaggregateFrom output/trf_interaction/trf-sample-n5
```

重聚合只读 `mode="multi_sample"` 且分支相同的运行。清单需为 `completed`、`completed_with_errors`，或满足下列要求的 `running` 在线运行。用新 Run ID，不传采样覆盖参数，不读取在线凭据。

程序先取得与在线写入互斥的锁，再验证来源、配置、快照、断点和增量日志。逐位置核对轮次与进度。中断来源必须已停写，且本轮目标全部提交。上轮失败不能代替未完成的重试。未换行的增量尾片段不计入提交。新清单在发布前复核源文件摘要，并用 `reaggregation_source` 记录来源 ID、状态、恢复标识和文件摘要。

#### Output

新目录 `output/trf_interaction/trf-sample-revote/` 包含清单、输入快照和 `multi_sample_all/` 下的断点、预测、状态和投票审计。清单写入 `run_kind="offline_reaggregation"`，并且必须有 `reaggregation_source`。该对象只含 `path`、`run_id`、`source_status`、`recovered_interruption`、`files` 和 `config_sha256`。此目录不能用 `-Resume` 补采样。需要补跑时恢复原采样运行，再另建聚合目录。来源仍有失败位置时，重聚合也会保留相应的错误状态。

## 6. 历史运行示例

> 以下数字只描述当时的归档，不能直接用于恢复或重聚合。

以下统计沿用项目记录的 `TRF-f1-1215` 基线，示例集与测试集均为 `skill_sentences.json`。反思归档为 `output/trf_interaction/TRF-reflection-r2-1215/`，采样归档为 `output/trf_interaction/TRF-sampling-n5-1215/`。处理成功数和预测数量用于核对运行过程，不能直接衡量抽取准确率。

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

按当时的 IoU 门槛 0.4 复算 326 句，283 句通过正例跨度共识，30 句通过无技能共识，12 句由完整答案投票决定，另 1 句无有效预测。与归档预测相比，只有 [idx=265](#32-按跨度计算共识) 的边界发生变化，`speak additional languages` 变为 `additional languages`。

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
  tests/test_trf_revision_memory.py tests/test_trf_revision_prompts.py tests/test_trf_revision_integration.py `
  tests/test_trf_consensus_voting.py tests/test_trf_iou.py tests/test_trf_stage3_boundaries.py `
  tests/common/test_interaction_checkpoints.py tests/common/test_reflection_executor.py `
  tests/common/test_reflection_render.py tests/common/test_concurrent_executor.py
```

覆盖两阶段反思提示词、工作区更新、零轮与分歧筛选、独立采样、投票与回退、异常输出、断点合并、并发调度、混合实验和 PowerShell 参数传递。运行整个离线测试集可用 `python -B -m pytest -p no:cacheprovider tests -q`。

</details>

<a id="4-证据模式"></a>

## 证据交互与混合实验

**[runner.py](../code/trf_interaction/runner.py)**、**[sources.py](../code/trf_interaction/sources.py)**、**[core.py](../code/trf_interaction/core.py)**、**[AskQwen_interaction.py](../code/trf_interaction/AskQwen_interaction.py)**

两个证据模式都从 TRF 基线的 4 条或 6 条消息出发，追加一条 Stage 4 用户消息。模型根据 Helpfulness 提供的材料复核原句，只返回含 `annotated_sentence` 的 JSON 对象。每个入选句子在每个证据组新增一次调用，各组独立使用基线。

| `-Variant` | Stage 4 可见的材料 | `-Scope both` 生成的组 |
| --- | --- | --- |
| `evidence` | 按原顺序展示示例伪标注、帮助度评分和理由。评分表示示例对目标句的帮助程度，保留全部示例 | `evidence_all`、`evidence_disagree` |
| `evidence_answer` | 上述材料加上 Helpfulness 的初始 Stage 3 候选答案，TRF 可自行保留或修正原判断 | `evidence_answer_all`、`evidence_answer_disagree` |

证据模式和混合实验都需要两份基线。程序先核对完整来源的查询编号、原句、检索参数和入选示例顺序，再按 `idx` 应用 `-Limit`。Helpfulness 已完成的评分须按示例顺序逐条对应，分值为 1～5 的整数，理由为 1～16 词。读取已解析的评分时使用与基线相同的校验规则。`all` 范围的证据组要求两边都已完成该句，`disagree` 还要求双方的初始跨度不同。默认范围 `both` 分别执行这两组。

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
