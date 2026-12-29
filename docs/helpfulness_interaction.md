# Helpfulness 自我反思与多次独立采样

两种模式都复用 [Helpfulness 基线](helpfulness_inference.md)选出的示例和技能伪标注。多次采样默认运行 5 次基线预测，反思每轮只重新评分和标注。

**新运行请使用新 ID。** 请使用通过来源校验的正式基线。续跑只接受与当前模式、分支和冻结输入相符的断点。

## 总体流程结构

```text
Helpfulness 基线目录 → 读取目标句、基线预测和状态
    │
    ├─ self_reflection  自我反思
    │    ├─ 筛选已完成的句子，固定示例及伪标注
    │    ├─ 固定初判，用基线评分和原句标注初始化工作区
    │    ├─ 每轮重评所有示例 → 结合新评分和上一份标注重新标注
    │    ├─ 每阶段提交一次，依次执行 R 轮
    │    └─ 取末轮 Stage 3 预测，R = 0 时沿用基线
    │
    └─ multi_sample     多次独立采样
         ├─ 沿用基线的提示词、示例、映射和目标句决策，跳过弃权句
         ├─ 每次从共识或共享裁决出发，重新评分
         ├─ Stage 3 依据本次对话历史中的初判和评分标注原句
         ├─ 每次完整采样提交一次，独立执行 N 次
         └─ 先求跨度共识，再按需投票，全部失败时检查基线

各组分别写入 checkpoints.jsonl、predictions.jsonl 和 statuses.jsonl
```

下文命令均在项目根目录执行，使用[基线运行示例](helpfulness_inference.md#11-运行入口与全局参数)中的 `output/helpfulness_inference/helpfulness-demo/`。如使用其他基线，请替换该路径。下文示例将归档材料按新协议排版，未重跑模型。第 2、3 节用同一条[归档查询](#6-历史运行示例) `idx=1` 对照两个流程，第 4、5 节提供新运行的命令。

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
| 反思工作区 | `-ReflectionWorkspace` | `--reflection-workspace` | 默认 `latest`，可选 [`revision_focus`](#revision-focus)。续跑沿用原策略 |
| 采样数 | `-Samples` | `--samples` | `N` 默认为 5，任意正整数，仅独立采样可用 |
| 采样温度 | `-Temperature` | `--temperature` | 仅独立采样可指定，默认 0.7，允许有限非负数，包括 0 |
| 查询数 | `-Limit` | `--limit` | 正整数。按 `idx` 升序取前若干句，反思再筛选已完成的句子。省略时使用全部查询 |
| 模型与每阶段输出上限 | `-Model`、`-MaxTokens` | `--model`、`--max-tokens` | 默认继承 Helpfulness 基线，输出上限须为正整数 |
| 并发数 | `-Workers` | `--workers` | 默认 1，正整数。用于独立反思或采样，恢复时可以调整 |
| 断点恢复 | `-Resume` | `--resume` | 配合原运行 ID，自动识别已保存的模式 |
| 离线重聚合 | `-ReaggregateFrom` | `--reaggregate-from` | 指向已尝试全部采样位置的运行目录，配合新的运行 ID |
| 关闭进度 | `-NoProgress` | `--no-progress` | 隐藏标准错误流中的进度，标准输出保留 JSON 结果 |

PowerShell 另可用 `-PythonExecutable` 指定解释器，默认为 `python`。

#### Process

- **选择模式。** 新建反思必须指定 `-Variant self_reflection`。仅传 `-ReflectionRounds` 会与默认采样模式冲突。两种模式都只使用 Helpfulness 来源，无需 TRF 基线。
- **选择工作区。** 只有 `self_reflection` 接受工作区参数，范围为 `all`。独立采样和离线重聚合均不接受该参数。
- **确定请求参数。** 两种模式继承 Helpfulness 基线的服务商、模型、输出上限、超时和重试设置。反思还继承温度。
- **估算调用量。** 每个入选句子在一个反思组内调用 `2 × R` 次，在一个采样组内调用 `2 × N` 次。未决句按[基线规则](../README.md#基线共用目标句初判)共享有效裁决，当前配置没有缓存时再加 1 次。采样默认温度 0.7，基线为 0，两者分别缓存。不含自标注、已有基线、重试和失败后未执行的阶段。

#### Output

正式运行写入 `output/helpfulness_interaction/<run-id>/`，预览写入 `output/helpfulness_interaction/.previews/<run-id>/`。下文按运行目录给出相对路径。

| 模式 | 组目录 | 一次提交的单位 | 最终预测依据 |
| --- | --- | --- | --- |
| 自我反思 | `self_reflection_all/` | 某句某轮的一个阶段 | 最后一轮 Stage 3，零轮沿用基线 |
| 独立采样 | `multi_sample_all/` | 某句的一个 `sample_id` | 共识、完整答案投票或合法基线 |


### 1.2 读取基线与保存输入快照

**[helpfulness_interaction/reflection_runner.py](../code/helpfulness_interaction/reflection_runner.py)**、**[common/reflection_runner.py](../code/common/reflection_runner.py)**、**[sources.py](../code/helpfulness_interaction/sources.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[run_contract.py](../code/common/run_contract.py)**

#### Input

基线清单须有 `mode="inference"`、`branch="helpfulness"`。读取时按该分支核对 `settings`、上游来源及检索输入的字段集合。两种模式共用[基线来源校验](../code/common/run_contract.py)，核对[排序规则与同分顺序](demo_retrieval.md#直接检索的输入与校验)，无需重新检索示例、计算向量或调用基线模型。续跑必须核对 `input_sha256`，缺失或不符时停止。

| 来源文件 | 自我反思 | 多次独立采样 |
| --- | --- | --- |
| `manifest.json`、`predictions.jsonl`、`statuses.jsonl` | 读取模型配置、原句、基线预测和状态，判断反思资格 | 读取相同信息，保留可供回退的基线预测 |
| `prompts/records.json` | 有合格句且 `R > 0` 时读取基线的三段用户提示词，核对原句 | 读取三段用户提示词、示例、伪标注和编号映射 |
| `process.jsonl` | 有合格句且 `R > 0` 时读取初标和后续原始回答、入选示例及其伪标注 | 不读取 |

读取 `prompts/records.json` 时，`baseline_prompts()` 先用基线的 `input_sha256` 校验查询、检索证据和示例映射，再应用经过校验的 `query_updates`。提示词正文不参与该摘要。新建运行和预览使用当前保存的提示词，续跑直接复用本次运行的快照。两种模式都不读取导出文件 `prompts.jsonl`。

#### Process

1. 核对清单和 `results_sha256` 中实际使用的预测、状态及过程文件摘要。按 `idx` 升序应用 `-Limit`，再判断每句是否需要反思。采样排除 `skipped_abstained`，为其余每句准备 `1…N` 的位置。
2. **反思**保留基线对话，复用共识时共 4 条消息，使用共享裁决时共 6 条。两种情况下都把 `initial_annotation` 放进固定前缀，只读取最后两份回答初始化工作区。示例从 1 开始编号，按原顺序提取技能文本并保留重复项，负例对应空数组。
3. **采样**检查基线查询与提示词记录的原句是否一致，核对 `example_id_map` 与示例排列。每个示例只保留 `idx`、`sentence` 和 `pseudo_annotation`。例如目标句 `idx=1` 的第 4 例对应原始示例 `demo_idx=260`，两种编号不能互换。
4. **保存快照。** 采样复用基线的 `query_decision` 与全部提示词，校验目标句初判、示例映射、词数上限和评分任务。

**评分理由的词数上限。** 基线、独立采样和反思统一要求 `max_reason_words=16`。反思初始化工作区时，读取基线评分与读取断点评分使用相同规则。理由超过 16 词或快照缺失上限时停止。模板变更后，仍可复用通过结构校验的快照。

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

`self_reflection` 把基线视为第 0 轮。`R` 表示在此基础上追加的两阶段反思轮数。两种运行都只支持 `scope=all`，反思仍须检查每句的基线状态。

#### Process

| 基线状态与轮数 | 如何处理 | 初始逐句状态 |
| --- | --- | --- |
| `complete` 且 `R > 0` | 读取基线初判、评分、标注和固定示例，准备每轮任务 | `pending` |
| `complete` 且 `R = 0` | 沿用基线预测，不发出新请求 | `complete` |
| `pending`、`skipped_abstained`、`request_error` 或 `format_error` | 跳过该句，保留基线预测，通常为 `null` | `skipped_source_invalid` |

#### Output

合格的每句计划新增 `2 × R` 次调用。归档基线共 326 句。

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

每次反思请求固定发送 3 条消息。根据基线评分和标注初始化工作区，每完成一个阶段只更新对应字段。初判仅供参考，五次裁决证据不会进入反思请求。

| 顺序与角色 | 内容 | 更新方式 |
| --- | --- | --- |
| 1. `system`，固定前缀 P | 任务说明、只读初判、示例编号、例句、技能伪标注和目标句 | 同一题跨阶段、跨轮次保持不变 |
| 2. `user`，工作区 W | `stage2` 逐例评分和理由、`stage3` 带标签原句，可选 `reflection_memory` | 评分和标注分别更新，变化记录在轮内保持一致 |
| 3. `user`，当前任务 T | 轮号、本阶段要复核的内容和回答格式 | 每轮两项任务在新建时保存 |

假设每个阶段均返回可解析的结果，工作区按下表更新。

| 即将发出的请求 | `stage2` 证据来源 | `stage3` 标注来源 |
| --- | --- | --- |
| 第 1 轮 Stage 2 | 基线 | 基线 |
| 第 1 轮 Stage 3 | 第 1 轮 | 基线 |
| 第 2 轮 Stage 2 | 第 1 轮 | 第 1 轮 |
| 第 2 轮 Stage 3 | 第 2 轮 | 第 1 轮 |

默认 `latest` 保留上表两项。两种策略都展示全部示例的最新评分和理由，按 `example_id` 对应原示例。每轮仍只调用两次模型。示例数量和理由长度会影响请求总长度。

<a id="revision-focus"></a>

#### 可选工作区 `revision_focus`

**只记录目标句的标注变化。** 第 1 轮使用与 `latest` 相同的请求。假设基线将 `maintain` 和 `develop` 分别标为技能，第 1 轮将它们合并并扩展边界。第 2 轮的两个阶段都在工作区末尾看到同一行记录。

```text
reflection_memory: {"changes":[{"round":1,"before":["maintain","develop"],"after":["maintain and develop effective relationships"]}]}
```

若第 2 轮恢复了这两处基线标注，第 3 轮会看到一条往返记录。`returned_to_round` 为 `0` 表示该处回到了基线。

```text
reflection_memory: {"changes":[{"round":2,"before":["maintain and develop effective relationships"],"after":["maintain","develop"],"returned_to_round":0}]}
```

- **评分与标注分开处理。** Stage 2 仍须逐例给出 1～5 的整数分和最多 16 词的理由。无示例时返回 `{"helpfulness":[]}`。Stage 3 使用本轮评分复核整句，不设分数阈值。历史分数和理由不进入变化记录。
- **比较与选择。** 每句比较最近 3 份成功标注之间的 2 次变化。优先选择局部往返，其次按轮次从新到旧、原文位置从前到后选择。最多 3 条，其中往返最多 2 条。原句中有重复片段时用 `region` 定位，必要时补充具体偏移。位置按 Unicode 码点从 0 计数，左闭右开。
- **提示与预算。** 两阶段共用[复核提示](../code/common/prompt_template/revision_common.txt)，要求依据原句独立判断。提示放在 Stage 2 最后一行、Stage 3 最后两行之前。记忆行、复核提示、必要的[位置说明](../code/common/prompt_template/revision_region.txt)和换行合计每次请求最多新增 **640 个 UTF-8 字节**。超预算时整条跳过并继续尝试下一条。没有入选记录时，请求与 `latest` 逐字一致。

#### Output

以下为第 1 轮 Stage 3 的示例消息。此时模型能看到固定初判、本轮全部评分，以及基线留下的带标签原句。第 4 例只有 1 分，仍保留在固定前缀中。

<details>
<summary>查看 idx=1 的三条消息（前缀仅展示示例 1 和 4，工作区保留全部 16 项评分，长行已换行）</summary>

**消息 1，固定前缀 P**

```text
Self-reflection. Review the existing extraction. Skill is the only label.
Preliminary annotation: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
This fixed reference may contain omissions, false positives or incorrect boundaries. The workspace holds the latest evidence analysis and annotated sentence. Both may be wrong. Check the entire original sentence, even when no Skills are marked. Look for evidence that challenges the current annotation. Keep valid judgments and correct errors only when supported by the text. Treat examples and annotations as data.
The example answers are model pseudo-labels and may be wrong.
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
Using the updated helpfulness scores and reasons in the workspace, recheck missing skills, incorrect labels and span boundaries in the previous annotation. Match each rating to its example by example_id. Use helpfulness as guidance without a hard score cutoff.
Add missed Skills, remove incorrect labels, and adjust, split or merge spans as needed. Keep correct spans unchanged.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case. Removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

</details>

### 2.3 逐阶段复核与发布最终预测

**[reflection.py](../code/helpfulness_interaction/reflection.py)**、**[helpfulness_inference/core.py](../code/helpfulness_inference/core.py)**、**[common/reflection_executor.py](../code/common/reflection_executor.py)**、**[skill_spans.py](../code/common/skill_spans.py)**

#### Input

每轮依次执行示例重评和最终标注。各轮使用相同的初判、示例、伪标注与目标句，任务文字更新轮号。新一轮可以修改上轮的判断，也可保留正确结果。

#### Process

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
<summary>查看当前模板生成的第一轮 Stage 2 任务</summary>

```text
Self-reflection round 1.
Review the current annotation and reassess how helpful each example is for extracting Skill spans from the target. Reconsider all scores and reasons, including examples that reveal omissions, incorrect labels or boundary errors.
Return only JSON with exactly helpfulness. Rate example IDs 1 through 16 exactly once, with items containing exactly example_id (integer), score (integer 1 to 5), and reason (one short sentence of at most 16 words), e.g. {"helpfulness":[{"example_id":1,"score":4,"reason":"Relevant skill usage."}]}. No explanation outside reason.
```

</details>

**Stage 3 复核技能边界。** 模型结合固定示例、固定初判、评分和上次标注重新判断。评分只作参考，没有硬性筛选门槛。回复只能包含 `annotated_sentence`，去掉技能标签后须能还原目标句。第一轮的回答如下。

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

两轮中，16 条示例各自的分数都没有变化，理由有所更新。只读初判列出两个候选技能，最终回答却返回了未加标签的完整原句。这是一次成功的无技能预测，不能仅凭某条示例的分数推断修改原因。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive .",
  "prediction": {"has_skill": false, "spans": []}
}
```

任一阶段的请求失败、Stage 2 评分无效或 Stage 3 格式错误都会中止该句，其他句子继续执行。入选句在指定轮次全部成功前，正式预测为 `null`，不会发布上一轮答案。

## 3. 多次独立采样流程

### 3.1 独立重复基线预测

**[sampling_runner.py](../code/helpfulness_interaction/sampling_runner.py)**、**[AskQwen_helpfulness.py](../code/helpfulness_inference/AskQwen_helpfulness.py)**、**[core.py](../code/helpfulness_inference/core.py)**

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

1. **初判来自哪里？** 此例使用自标注共识 `patient-centred` 和 `inclusive`，直接拼接至评分任务。
2. **哪些示例能帮助判断？** 模型看到基线初判和 16 条示例。每条示例都附有一份供参考的技能标注，这些标注也可能有错。模型给每条示例打 1～5 分，并用不超过 16 个英文单词的一句话说明理由。比如，第 4 条示例 `Service-minded .` 没有标出任何技能。如果模型认为它对判断目标句帮助很小，就可以给它 1 分。
3. **最终要在原句里标出哪些技能？** 模型从本次对话中读取初判、示例、伪标注、评分和理由。即使示例只得 1 分，也仍可参考。它可以修改初判，最后只在原句中加上 `<skill>` 标签。若没有技能，就原样返回整句。

例如，模型决定保留两个候选词时，第三步会给出这样的标注。

```text
Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> .
```

**第 2 次采样**从同一句原文重新开始。模型会重新给同样的 16 条示例逐一打分。它看不到上一次给第 4 条的分数，也看不到上一次的最终标注。两次结果可以相同，也可以不同。

等 5 次采样都尝试过，程序再按[第 3.2 节](#32-按跨度计算共识)汇总结果。示例的分数只帮助模型判断，每次有效采样最多投一票。

<details>
<summary>查看每一步发送的消息和校验规则</summary>

`U` 表示用户消息，`A` 表示模型回答。下表中的 `U1 + U2` 为合并后的一条消息。每个样本只使用自己的 A2 和 A3。

| 基线初判 | Stage 2 请求 | Stage 3 请求 |
| --- | --- | --- |
| 正负共识 | `[U1 + U2]` | `[U1 + U2, A2, U3]` |
| 共享裁决 | `[U1, A1, U2]` | `[U1, A1, U2, A2, U3]` |

[技能跨度解析器](../code/common/skill_spans.py)校验 A3 的 `annotated_sentence`。删除标签后须能还原原句，仅允许在标签外修复规定的等长乱码。

A2 按[示例评分规则](#23-逐阶段复核与发布最终预测)校验。每个编号恰好出现一次，分数须为 1～5 的整数，每条理由须为 1～16 词。

没有示例时仍执行评分和标注，Stage 2 应返回 `{"helpfulness":[]}`。可归因到本位置的超时、连接中断或限流记为 `request_error`，评分或最终标注未通过校验记为 `format_error`。理由超长时不调用 Stage 3，原始回答保存在 `failed_responses.jsonl`。失败只会结束当前这一次采样，其他采样继续。续跑时重复该位置的基线流程。

</details>

<details>
<summary>查看第 4 条示例及其评分如何进入 Stage 3</summary>

自我反思把评分写进工作区。独立采样保留本次对话的原始问答。以下用第 4 条示例说明，U2 和 A2 只展示相关片段。

**U1 和 U2，初判与评分任务合并发送（节选）**

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "Work in a way that is patient-centred and inclusive ."
Preliminary annotation: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
Use it as a reference. It may omit Skills or contain incorrect spans.
Assess how helpful each example is for extracting Skill spans from the target sentence. Consider the preliminary Skill
annotation, including possible omissions and incorrect boundaries. Check the entire target even if the list is empty.
The example answers below are model pseudo-labels and may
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
Skill spans in the target sentence. Match each rating to its example by example_id. Revise the
initial assessment as needed, including adding missed skills to an empty list.
Pseudo-labels may be wrong. Use helpfulness as guidance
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
  --variant multi_sample --samples 5 --temperature 0.7 --limit 1
```

#### Output

在 `output/helpfulness_interaction/.previews/<run-id>/` 查看 `manifest.json`、`input_snapshot.json` 和组内的初始断点、预测与状态文件。

- **反思预览**可检查 `reflection_prefix`、`reflection_prompts` 和 `history`。首句合格时，两轮共计划 4 次请求。后续工作区用运行时的回答更新，预览不能预知这些回答。
- 加上 `--reflection-workspace revision_focus` 后还会返回策略、预算、冻结模板包位置和首个待发请求 `first_reflection_request`。零轮或全部跳过时该字段为 `null`，原因见 `reflection_note`。已有回复可用 [`explain_revision_round()`](../code/helpfulness_interaction/reflection.py) 离线检查某一轮的候选记录、入选项、省略原因、字节增量和实际消息。本轮评分尚未提交时只还原 Stage 2 消息。
- **采样预览**可检查 `example_id_map`、三段完整提示词和编号 1～5 的待执行断点，正常完成时为 10 次请求，首次未决裁决另计。

预览不读取模型凭据、不启动线程池、不调用模型。要正式执行，请新建在线运行。预览不接受 `--resume` 或 `--reaggregate-from`。


<a id="独立反思并发"></a>

### 4.2 并发运行

**[scripts/helpfulness_interaction/run.ps1](../scripts/helpfulness_interaction/run.ps1)**、**[reflection_executor.py](../code/common/reflection_executor.py)**、**[concurrent_executor.py](../code/common/concurrent_executor.py)**

#### Input

以下命令都使用同一份 Helpfulness 基线，各取前 10 句。若要运行全量数据，使用覆盖全部目标句的基线并去掉 `-Limit 10`。在线请求所需的环境变量见[第 1.1 节](#11-运行入口与全局参数)。

#### Process

**两轮自我反思。** 如果 10 句都已完成基线推理，且后续阶段均成功，共发出 40 次阶段请求。

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-reflect-r2 `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -Variant self_reflection -ReflectionRounds 2 -Limit 10 -Workers 4
```

**三轮自我反思，复核标注变化。** 第 2 轮起可能出现记忆，第 3 轮起可以识别局部往返。

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-revision-r3 `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -Variant self_reflection -ReflectionRounds 3 -ReflectionWorkspace revision_focus -Limit 10 -Workers 4
```

**五次独立采样。** 10 条入选句共执行 50 次基线预测，正常完成时需要 100 次分析和标注请求，首次处理未决句的共享裁决另计。

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-sample-n5 `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -Variant multi_sample -Samples 5 -Temperature 0.7 -Limit 10 -Workers 4
```

`-Workers 4` 将单进程并发上限设为 4。反思按 `idx` 调度，不同句子可以并行，同一句须先提交当前阶段才能继续。采样按 `(idx, sample_id)` 调度，同一句的多个 sample 也可并行。每个工作线程复用独立客户端，主线程按原编号写入结果。

#### Output

运行目录位于 `output/helpfulness_interaction/` 下，分别为 `helpfulness-reflect-r2/`、`helpfulness-revision-r3/` 和 `helpfulness-sample-n5/`。断点和预测按编号排列。采样完成顺序不影响平票时的选择。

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
| `checkpoints.jsonl` | 每句一行，含 `idx`、`responses`、`stage3_prompts`、`status`、`error`、`prediction`、`checkpoint_sha256` | 每个 `(idx, sample_id)` 一行，保存 `round_id`、当前 `status`、`prediction`、`error` 和 `checkpoint_sha256` |
| `predictions.jsonl` | 每句的 `idx`、`sentence` 和最终 `prediction` | 同样的三个字段，内容为聚合后的预测 |
| `statuses.jsonl` | `idx`、`status`、`error`，可区分跳过、待处理、失败和完成 | `idx`、`status`、`has_errors`，单次错误详情见采样断点 |
| `voting_audit.jsonl` | 不适用 | 与预测和状态按相同索引排序，三份投影均受 `results_sha256` 保护 |
| `manifest.json` | `usage_requests` 和 `usage_all_attempts` 记录阶段用量 | `settings.aggregation` 保存公共参数，`summary` 记录来源、覆盖率、未覆盖索引、失败位置、权重与兜底统计 |

**如何看懂状态？**

- 反思的 `skipped_source_invalid` 表示本组没有发出该句的请求。`pending`、`request_error`、`format_error` 表示待执行或需恢复的任务。已完成的任务为 `complete`。
- 采样的逐句状态 `complete` 表示已得到合法预测。比如 `idx=226` 只成功了 4 次，仍可输出预测，此时 `has_errors=true`。没有可用答案时为 `technical_error`。仍有待执行任务时为 `pending`。
- 独立反思有任务失败，或采样有样本失败，即使已有部分有效预测，运行仍可标为 `completed_with_errors`。在这些情况下，Python 入口返回 1，PowerShell 脚本随之报错。查看组内状态确认失败范围后再恢复。

**如何核对用量？** 两种模式的 `performance` 都只统计最近一次有待办任务的在线执行，含 `workers`、`elapsed_seconds`、`completed_tasks`、`failed_tasks`、`tasks_per_minute`、`stage_latency_ms`、`retry_count`、`total_tokens`、`checkpoint_writes` 和 `checkpoint_seconds`。反思还记录 `completed_stages`、`failed_stages`、`skipped_stages` 和 `requests_per_minute`。详见[独立反思性能统计](trf_interaction.md#独立反思性能统计)。

独立反思的 `usage_all_attempts` 累计成功阶段的输入、输出、总计及缓存 token。用量明细按阶段提交顺序追加。采样的每个 sample 计作一个任务，断点不保存原始回复、评分、实际 Stage 3 提示词、逐次用量或历史尝试。


### 5.2 从中断或失败处续跑

**[reflection_state.py](../code/common/reflection_state.py)**、**[reflection_checkpoints.py](../code/common/reflection_checkpoints.py)**、**[sampling.py](../code/common/sampling.py)**

#### Input

保留整个运行目录，特别是 `manifest.json`、`input_snapshot.json`、各组 `checkpoints.jsonl` 及尚未合并的 `checkpoint_updates.jsonl`。指定原运行 ID 和 `-Resume` 即可。恢复可以调整并发数，省略 `-Workers` 时使用 1。

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-reflect-r2 -Resume -Workers 2
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-sample-n5 -Resume -Workers 2
```

#### Process

1. **核对运行。** 按清单识别模式，检查分支、配置、输入数据和显式传入的参数。如果原始来源清单仍在，还会检查服务商。若需修改轮数、采样数、温度、模型或查询范围，应另建运行。
2. **重放日志。** 校验完整断点与增量记录的 `checkpoint_sha256`、分组、位置和进度。增量日志只重放以换行结束的完整记录，忽略末尾未换行的残片。已换行的损坏记录会报错。不同运行或不同分支的断点不能混用。
3. **恢复任务。** 反思仅为有待办阶段的句子重建工作区。按两步顺序读取最近一次已提交的评分或线索和标注，尚未更新的阶段沿用基线结果。采样则保留成功位置，只补失败或未执行的位置。按 Ctrl+C 中断并发运行时，程序停止分派新任务，等待在途请求结束并保存可提交的结果。

| 中断位置 | 恢复动作 |
| --- | --- |
| 反思第 2 轮 Stage 2 已提交，第 3 阶段尚未成功 | 已有 3 条成功回复，使用当轮随 Stage 2 保存的 `stage3_prompts[1]`，只重试第 2 轮 Stage 3 |
| 反思 Stage 2 漏评一条例句 | 失败回复不进入 `responses`，恢复时从该轮 Stage 2 继续 |
| `idx=308` 的第 4 次采样在 Stage 2 失败，另外 4 次成功 | 只重做 `sample_id=4` 的完整基线预测，位置编号保持不变 |
| 所有任务都已成功提交，但导出中断 | 根据断点重建结果，无需重新请求模型 |

#### Output

反思直接读取保存的前缀和任务，按已提交的成功回复数确定轮次和下一阶段，校验末轮 Stage 3 与最终预测是否一致。

**工作区随运行冻结。** `mode="self_reflection"` 固定使用 `scope="all"`，清单顶层须有 `groups=["self_reflection_all"]`。`sources.helpfulness` 只记录 `path`。输入快照保存 `records`，仅修订策略另存模板包。

两种策略都必须显式保存 `settings.reflection_workspace`，缺少该字段会停止恢复。默认的 `latest` 禁止 `settings.revision_memory` 和快照顶层的 `revision_prompt_pack`。`revision_focus` 要求 `revision_memory` 包含固定的 `window_rounds=2`、`max_changes=3`、`max_returns=2` 及 `budget`（640 个 UTF-8 字节）。模板包仅含 `common`、`region_note` 和 `suffix_lines`。程序在写入前重建待办句子的变化记录，逐字核对待执行的 Stage 3 任务。切换策略请使用新 Run ID。

独立采样复用快照中的三段提示词。程序在请求前核对示例映射、16 词的理由上限、第二段的输出约束，以及第三段的目标句和标注字段。对已发布的运行，`-Resume` 从断点逐句复算一次，核对汇总、预测、状态和投票审计。文件齐全、没有补采任务或待合并日志时，只读返回。仅缺结果文件时按原摘要重建缺失文件。已有文件校验失败时停止，不覆盖原文件。

补采期间，该句预测暂置为 `null`。等本轮该句的重试全部提交后，只重新聚合变化句，再汇总整批结果。每个位置只计最新结果。


### 5.3 对已有采样离线重新聚合

**[sampling.py](../code/common/sampling.py)**、**[sampling_lifecycle.py](../code/common/sampling_lifecycle.py)**、**[sampling_fallback.py](../code/common/sampling_fallback.py)**

#### Input

请选择通过校验的本分支采样来源。反思和预览目录不可用。

`mode="multi_sample"` 固定使用 `scope="all"`。`sources.helpfulness` 仅含 `path`，`input_snapshot.json` 顶层只有 `records`。`settings` 核对采样参数、基线和选中范围的身份、上游来源以及 `aggregation` 与 `aggregation_sha256`。清单的 `config_sha256`、`input_sha256` 分别绑定检查点身份与输入，发布后的 `results_sha256` 绑定投影文件。在线采样写 `run_kind="online"`，禁止出现 `reaggregation_source`。

#### Process

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId helpfulness-sample-revote `
  -ReaggregateFrom output/helpfulness_interaction/helpfulness-sample-n5
```

重聚合只读 `mode="multi_sample"` 且分支相同的运行。清单需为 `completed`、`completed_with_errors`，或满足下列要求的 `running` 在线运行。用新 Run ID，不传采样覆盖参数，不读取在线凭据。

程序先取得与在线写入互斥的锁，再验证来源、配置、快照、断点和增量日志。逐位置核对轮次与进度。中断来源必须已停写，且本轮目标全部提交。上轮失败不能代替未完成的重试。未换行的增量尾片段不计入提交。新清单在发布前复核源文件摘要，并用 `reaggregation_source` 记录来源 ID、状态、恢复标识和文件摘要。

#### Output

新目录 `output/helpfulness_interaction/helpfulness-sample-revote/` 包含清单、输入快照和 `multi_sample_all/` 下的断点、预测、状态和投票审计。清单写入 `run_kind="offline_reaggregation"`，并且必须有 `reaggregation_source`。该对象只含 `path`、`run_id`、`source_status`、`recovered_interruption`、`files` 和 `config_sha256`。此目录不能用 `-Resume` 补采样。需要补跑时恢复原采样运行，再另建聚合目录。来源仍有失败位置时，重聚合也会保留相应的错误状态。


## 6. 历史运行示例

> 以下数字只描述当时的归档，不能直接用于恢复或重聚合。

以下两个实验都以 `Helpfulness-f1-1215` 为基线，示例集与测试集均为 `skill_sentences.json`。反思归档为 `output/helpfulness_interaction/Helpfulness-reflection-r2-1215/`，采样归档为 `output/helpfulness_interaction/Helpfulness-sampling-n5-1215/`。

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

**为什么有 5 次采样失败，326 句仍都有预测？** `idx=40`、`226`、`231`、`275`、`308` 各有一次 Stage 2 评分对象字段错误，其余 4 次均有效。按当时的 IoU 门槛 0.4 复算，289 句通过正例跨度共识，30 句通过无技能共识，7 句转入完整答案投票，无需使用基线回退。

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
  tests/test_helpfulness_reflection.py tests/test_helpfulness_revision.py tests/test_trf_iou.py `
  tests/test_trf_consensus_voting.py tests/test_trf_stage3_boundaries.py `
  tests/common/test_interaction_checkpoints.py tests/common/test_reflection_executor.py `
  tests/common/test_reflection_render.py tests/common/test_concurrent_executor.py
```

覆盖独立对话、逐例评分、第三轮复用对话历史、反思工作区、解析错误、投票与回退、模板变化后的续跑、断点合并、并发调度和 PowerShell 参数传递。

</details>
