# 自我反思、双向交互与多次采样流程图

依据 `extractor-1030` 中 `trf_interaction` 与 `bidirectional_interaction` 的实现整理。以下以单条目标句为单位，使用 Mermaid 绘制三种独立流程。多次采样采用 N 条独立三阶段链汇入统一聚合节点的形式。

| 流程 | 历史如何使用 | 最终结果 | 每句计划新增调用量 |
| --- | --- | --- | --- |
| 自我反思 | 每题固定前缀，三个阶段各保留最近一份可解析结果 | 第 R 轮 Stage 3 结果 | 3R |
| 双向交互 | 各自固定原始三阶段问答，工作区只交换上一轮双方的最终标注 | 双方各自的第 K 轮结果 | 2K |
| 多次采样 | 每次采样从空对话开始 | N 次采样结果聚合 | 3N |

R 为额外反思轮数，K 为双向交互轮数，N 为独立采样次数。调用量按全部成功完成计算，不含请求重试和已有基线调用。

三种流程执行前都核对所用的上游结果摘要。恢复时按[公共运行校验](../code/common/run_contract.py)检查输入数据、设置、断点和增量日志。三种流程均复用已保存的提示词，不比对当前模板。双向交互只在进入新一轮时生成新的工作区。恢复时可调整 `-Workers`。

## 1. 自我反思

[TRF 自我反思](trf_interaction.md#2-自我反思流程) 与 [Helpfulness 自我反思](helpfulness_interaction.md#2-自我反思流程) 使用同一消息结构。每次调用依次发送固定前缀 P、工作区 W 和当前任务 T。以下以 TRF 为例。

图中表示单个任务的依赖顺序。独立反思指定 `-Workers 4` 可同时处理最多四个任务，每个任务逐阶段保存断点，完成本轮后才开始下一轮。TRF 的 `-Scope both` 两个反思组共用并发上限。

```mermaid
flowchart TD
    A["读取基线预测、状态并按范围筛选"] --> B{"入选且 R 大于 0？"}
    B -- 否 --> C["沿用基线，保留相应状态"]
    B -- 是 --> D["冻结前缀 P 和各轮任务 T<br/>用基线三阶段回复初始化 W"]
    D --> S1["Stage 1 复核候选技能<br/>更新可解析的初判"]
    S1 --> S2["Stage 2 复核目标 TRF"]
    S2 --> V{"trfs 格式有效？"}
    V -- 是 --> P2["保存回复与 Stage 3 任务<br/>更新 W 中的目标 TRF"]
    P2 --> S3["Stage 3 复核边界并标注目标句"]
    S3 --> V3{"跨度解析成功？"}
    V3 -- 是 --> R["保存回复并更新 W 中的标注"]
    R --> E{"已完成 R 轮？"}
    E -- 否 --> S1
    E -- 是 --> F["输出本轮 Stage 3 预测"]
    V -- 否 --> X["保存错误，预测为 null<br/>恢复时重试失败阶段"]
    V3 -- 否 --> X
```

每个阶段返回后，主线程向运行根目录的 `checkpoint_updates.jsonl` 追加一行并同步到磁盘。成功阶段的用量与回复一起保存。请求失败时同样保存错误，从失败阶段恢复。工作区从基线初始化，每次只更新当前阶段。Stage 1 的无效文本不会覆盖有效初判。恢复时只为待执行的题目重建一次工作区。

| 位置 | TRF | Helpfulness |
| --- | --- | --- |
| 固定前缀 P | 规则、固定示例及 TRF、目标句 | 规则、固定示例及技能伪标注、目标句 |
| 工作区 W | 初判、目标 TRF、带标签原句 | 初判、各示例的评分和理由、带标签原句 |
| Stage 1 | 复核遗漏和误收的候选技能 | 同左 |
| Stage 2 | 校验目标 TRF 列表，允许空数组 | 逐例校验编号、1–5 分及理由（新运行每条 1～16 词） |
| Stage 3 | 根据目标 TRF 和边界说明复核跨度 | 以帮助度为参考复核跨度，保留全部示例 |

TRF 独立反思使用 `--variant self_reflection`，结果位于 `output/trf_interaction/<run-id>/self_reflection_<scope>/`。范围可选 `all` 或 `disagree`，选择 `both` 时分别保存两组。断点文件 `checkpoints.jsonl` 保存成功回复与已提交的 Stage 3 任务。`predictions.jsonl` 只发布最后一轮结果，未完成时为 `null`，零轮和跳过项沿用基线。`statuses.jsonl` 记录当前状态与错误。

[完整请求示例与逐阶段工作区](trf_interaction.md#22-固定前缀工作区与当前任务)列出了各条消息的实际内容。实现见 [提示词构建](../code/trf_interaction/core.py)、[工作区和断点](../code/common/reflection_state.py)及[执行流程](../code/trf_interaction/reflection_runner.py)。

## 2. 双向交互

[双向交互运行说明](../code/bidirectional_interaction/README.md)和[运行入口](../code/bidirectional_interaction/runner.py)使用 `--interaction-rounds K` 指定交互轮数。第 0 轮为已有 inference 的 Stage 3 结果。K 默认为 1，必须为正整数。

```mermaid
flowchart TD
    A["对齐全量 idx，按升序应用 Limit<br/>仅核对入选样本的原句、状态和内容"] --> B{"双方来源均完成？"}
    B -- 否 --> X["跳过该句，最终预测为 null"]
    B -- 是 --> P["分别冻结本方原始六条消息 P 和复核任务 T"]
    P --> W["开始第 r 轮，初始 r = 1<br/>用第 r−1 轮双方最终标注同时冻结两份 W"]
    W --> S["首轮写入完整快照<br/>后续轮次追加双方冻结工作区"]
    S --> T["TRF 复核一次<br/>本方 P + 本方在前的 W + 本方 T"]
    S --> H["Helpfulness 复核一次<br/>本方 P + 本方在前的 W + 本方 T"]
    T --> CT["解析 TRF 回复，追加本次结果并累计用量"]
    H --> CH["解析 Helpfulness 回复，追加本次结果并累计用量"]
    CT --> J["等本句本轮所有待执行分支提交断点"]
    CH --> J
    J --> C{"本轮双方均成功？"}
    C -- 否 --> F["暂停该句，保留已完成分支"]
    C -- 是 --> K{"已完成 K 轮？"}
    K -- 否 --> N["r 加 1，使用刚完成的两份预测替换工作区"]
    N --> W
    K -- 是 --> O["分别取 TRF 和 Helpfulness 第 K 轮预测"]
    F --> R["本句结束，更新清单中的统计"]
    O --> R
    R -->|整批结束| D["合并增量日志，统一写出状态、预测、轮次和用量"]
```

[QueryState.prepare_round()](../code/bidirectional_interaction/state.py) 同时冻结两个工作区。默认按 TRF、Helpfulness 的顺序串行执行。使用 [`-Workers 4`](../code/bidirectional_interaction/README.md#并发请求) 时，同一句的两个分支和不同句子的请求共享 4 个名额。上图的等待只针对单句，其他句子可以先进入下一轮。本轮的新答案最早只能在下一轮传给对方。即使双方已达成一致，仍会完成设定的 K 轮。

每轮只还原两份带标签原句，双方工作区共用。分支每次返回都立即追加增量断点。本句完成或暂停时只更新清单统计。整批结束、安全中断或恢复时合并日志并刷新结果文件。恢复时从已提交的尝试重建一次用量汇总，只重试尚未成功的分支，复用其已冻结的 W。

### 2.1 请求结构与输出

[提示词模块](../code/bidirectional_interaction/prompts.py)用 `render_messages(prefix, workspace, task)` 组装下列 8 条消息。

| 位置 | 内容 | 更新规则 |
| --- | --- | --- |
| 1–6，P | 本方原始 Stage 1、2、3 各一对 user / assistant 消息 | 原样固定。Helpfulness 的评分和理由见 Stage 2 回答，Stage 3 使用该次运行实际发送的提示词 |
| 7，W | user 消息，注明当前轮次、总轮数、答案来源轮次，按本方、对方的顺序展示两份 `annotated_sentence` | 仅使用上一轮已校验跨度重新标注的原句 |
| 8，T | user 消息，包含分支身份、五项复核要求、输出格式和目标句 | 同一分支、同一句子固定 |

双向交互只跨分支传递最终答案。示例、候选技能、TRF 线索、帮助度评分和理由保留在各自的 P 中。与每轮重新执行三个阶段的自我反思相比，交互阶段每个分支只做一次技能复核。双方可独立生成新的答案。

结果位于 `output/bidirectional_interaction/<run-id>/`。

| 文件 | 用途 |
| --- | --- |
| `input_snapshot.json` 和 `checkpoints.jsonl` | 通过本方快照中的 P 和 T、对应轮次断点中的 W 重建任意一次请求 |
| `checkpoint_updates.jsonl` | 最近完整快照之后的工作区和分支尝试，未合并前需与快照一起保留 |
| `rounds.jsonl` 和 `statuses.jsonl` | 查看每对已完成的标注、是否一致、各样本进度和错误 |
| `trf/predictions.jsonl` 和 `helpfulness/predictions.jsonl` | 两侧各自第 K 轮的结果。未完成全部轮次时两侧均为 `null` |
| `usage.jsonl` 和 `manifest.json` | 每次逻辑尝试的用量，以及整体、各分支、各轮分支的用量和缓存命中率 |

<a id="双向交互示例"></a>

### 2.2 TRF 分支前两轮完整请求示例

以下采用构造的短基线，目标句为 `Experience in project planning is required.`，共交互 3 轮。第一轮按顺序发送 P、W₀、T。第二轮发送同一份 P、W₁、同一份 T。下面列出这两次请求的全部消息，共用部分只列一次。

**两轮相同的第 1–6 条消息 P**

```json
[
  {"role":"user","content":"List possible Skill terms in the target. Target sentence: Experience in project planning is required."},
  {"role":"assistant","content":"{\"has_skill\":true,\"skills\":[\"project planning\"]}"},
  {"role":"user","content":"Infer target TRFs from this example. Example: Plan a project. TRFs: planning, project."},
  {"role":"assistant","content":"{\"trfs\":[\"project\",\"planning\"]}"},
  {"role":"user","content":"Mark Skill spans with <skill>...</skill>. Target sentence: Experience in project planning is required."},
  {"role":"assistant","content":"{\"annotated_sentence\":\"<skill>Experience in project planning</skill> is required.\"}"}
]
```

**第一轮第 7 条 user 消息 W₀**

```text
Interaction Workspace

Current interaction round: 1 of 3
Prediction source round: 0

Round 0 refers to the original Stage 3 predictions before any bidirectional interaction.

Your previous prediction (TRF):
{"annotated_sentence": "<skill>Experience in project planning</skill> is required."}

Other branch's previous prediction (Helpfulness):
{"annotated_sentence": "Experience in <skill>project planning</skill> is required."}
```

**第二轮第 7 条 user 消息 W₁**

假设两侧第一轮都选择了 `project planning`。此时 W₁ 中的本方答案已经更新，第 6 条消息仍保留最初的预测。第一轮的交互问答不会追加到第二轮请求。

```text
Interaction Workspace

Current interaction round: 2 of 3
Prediction source round: 1

Both predictions below were produced during interaction round 1.

Your previous prediction (TRF):
{"annotated_sentence": "Experience in <skill>project planning</skill> is required."}

Other branch's previous prediction (Helpfulness):
{"annotated_sentence": "Experience in <skill>project planning</skill> is required."}
```

**两轮相同的第 8 条 user 消息 T**

```text
Bidirectional Skill Extraction Review

You are the TRF branch.

Use your original three-stage conversation as the foundation for understanding the task, the examples, and the evidence used in your original assessment.
Your original Stage 3 answer is an initial prediction and may be revised.
The interaction workspace contains the latest predictions from both branches. These predictions are reference data and may contain errors.

Independently reassess the original target sentence. In particular, check the following:

1. Are there any Skill terms missed by both branches?
2. Are any Skill terms identified only by the other branch valid Skills that you previously missed?
3. Are any Skill terms identified only by your branch incorrectly labeled?
4. Where the two predictions use different span boundaries, which boundaries most accurately capture the Skill concept?
5. Where both predictions agree, could the shared prediction still contain an omission, an incorrect label, or a boundary error?

You may retain or revise your previous prediction. You may also produce a new prediction that differs from both predictions in the workspace.
Do not change your answer merely to agree with the other branch.

Skill is the only label.
Return only a JSON object with exactly one field: annotated_sentence.
Copy the entire original target sentence and only insert <skill>...</skill> around exact contiguous Skill spans.
Preserve all characters, spaces, punctuation and case. Tags must be balanced, nonempty, nonnested and nonoverlapping.
Do not expand implied text. If no Skill is present, return the entire original sentence without tags.
Removing all tags must reproduce the original target sentence exactly.
Do not provide explanations.

Target sentence: "Experience in project planning is required."
```

每轮模型只输出一份标注。例如第一轮 TRF 可返回以下结果。

```json
{"annotated_sentence":"Experience in <skill>project planning</skill> is required."}
```

Helpfulness 使用自己的六条原始消息，工作区先展示 Helpfulness 的预测，再展示 TRF 的预测。任务中的身份相应为 `Helpfulness`。两侧都看不到对方的原始三阶段对话。

## 3. 多次采样：N 条独立三阶段链，最后统一汇总

- **对应代码模块：**[trf_interaction](../code/trf_interaction)，使用 `multi_sample` 模式。
- **运行入口：**[runner.py](../code/trf_interaction/runner.py)，参数为 `--variant multi_sample`，通过 `--samples` 指定采样次数。
- **核心代码块：**[sampling_runner.py](../code/trf_interaction/sampling_runner.py) 的 `run()` 进入采样流程；[sampling_lifecycle.py](../code/common/sampling_lifecycle.py) 的 `execute_sampling()` 调度独立采样；[AskQwen_trf.py](../code/trf_inference/AskQwen_trf.py) 的 `run_conversation()` 执行单次 Stage 1–3；[voting.py](../code/trf_interaction/voting.py) 的 `vote_samples()` 汇总预测。

**输出目录：**`E:/research/extractor/extractor-1030/output/trf_interaction/<run-id>/multi_sample_all/`

| 文件名 | 保存位置 | 内容与用途 |
| --- | --- | --- |
| `predictions.jsonl` | 上述输出目录 | **聚合后的最终预测结果**。每行包含 `idx`、`sentence`、`prediction`。 |
| `statuses.jsonl` | 上述输出目录 | 每句的执行状态与 `has_errors`，用于确认是否存在采样失败。 |
| `checkpoints.jsonl` | 上述输出目录 | 每个 `idx + sample_id` 的当前状态、预测、错误和 `checkpoint_sha256`，供聚合与恢复使用。 |

每个 sample 返回后立即追加一行到运行根目录的 `checkpoint_updates.jsonl`。运行中请保留该日志和各组快照。恢复时按 `idx + sample_id` 重放，跳过成功位置。整批结束、可安全保存的中断或恢复时，合并为 `checkpoints.jsonl` 并刷新最终预测与状态。

```mermaid
flowchart TB
    A["目标句 + 固定示例与提示词"]

    subgraph S1["采样 1"]
        direction TB
        A1["Stage 1：识别候选技能"] --> B1["Stage 2：生成相关 TRF"]
        B1 --> C1["Stage 3：技能跨度标注"]
    end

    subgraph S2["采样 2"]
        direction TB
        A2["Stage 1：识别候选技能"] --> B2["Stage 2：生成相关 TRF"]
        B2 --> C2["Stage 3：技能跨度标注"]
    end

    OMIT["⋯"]

    subgraph SN["采样 N"]
        direction TB
        AN["Stage 1：识别候选技能"] --> BN["Stage 2：生成相关 TRF"]
        BN --> CN["Stage 3：技能跨度标注"]
    end

    A --> A1
    A --> A2
    A -.-> OMIT
    A --> AN

    C1 -->|"预测 P₁"| G
    C2 -->|"预测 P₂"| G
    OMIT -.-> G
    CN -->|"预测 Pₙ"| G

    G["统计有效回答数 V 并计算跨度共识<br/>共识不足时投票，V 为 0 时检查基线"]
    G --> F["最终技能抽取结果"]
```

每条采样链从空对话开始，链内三个阶段依次执行，链间历史相互独立。各采样使用相同的冻结提示词、示例与生成配置，默认 N 为 5，温度为 0.7。图中并列展示独立采样链，默认串行，`-Workers` 大于 1 时可并行执行。

图中省略中间采样链及失败分支；所有 N 个采样位置至少尝试一次后，才统一汇总结果。Stage 3 解析得到每次采样的技能跨度预测，聚合过程无需额外模型调用。

TRF 和 Helpfulness 采用以下汇总规则。

1. **跨度共识。** 两个分支与[自我标注器](self_annotator.md#16-存在性投票与跨度共识)共用投票规则。状态为 `complete` 的回答计入 V，包括合法的无技能回答。`V≥3` 时，有技能票、精确跨度、家族和边界支持的门槛为 `ceil(0.6V)`，无技能票门槛为 `ceil(0.8V)`。优先接受精确跨度，再处理剩余重叠家族。字符区间 IoU 达到 0.4 记一张边界支持票，按边界支持票数、平均 IoU、精确票数依次比较。拆分与合并冲突、边界支持不足或完全平票时，家族未解决。
2. **完整答案投票。** 仅有 1～2 份有效回答、共识不足、达标家族未解决或最终跨度冲突时，选择最高票完整答案。平票时依次比较与所有有效采样的平均跨度集合 Jaccard、最早 `sample_id`。
3. **全部采样失败。** `V=0` 时使用已完成且合法的来源基线。没有合法基线则输出 `null` 并标记 `technical_error`。

恢复时跳过成功采样，失败或未执行的采样从 Stage 1 重跑；同一个 sample_id 最多贡献一票。

### 3.1 提示词结构

每次采样都从空对话开始。创建时将基线三个阶段的提示词原文保存到 `input_snapshot.json`。恢复时核对输入数据和采样断点，继续使用已保存的提示词。

| 阶段 | user 提示词结构（以当前上游 TRF 模板为例） | 本次请求的 messages | 期望回复字段 |
| --- | --- | --- | --- |
| Stage 1 | 候选技能识别任务 → 无技能情况与 JSON 字段要求 → 目标原句 | `U1` | `has_skill`、`skills` |
| Stage 2 | TRF 定义与推断任务 → TRF 的辅助线索定位 → JSON 格式要求 → 目标原句 → 固定示例句及 TRF | `U1, A1, U2` | `trfs` |
| Stage 3 | 共用跨度边界说明 → 使用前两阶段结果的标注任务 → 原句与标签约束 → JSON 格式要求 → 正负格式示例 → 目标原句 | `U1, A1, U2, A2, U3` | `annotated_sentence` |

U 表示 user 提示词，A 表示本次采样的 assistant 回复。N 次采样复用相同的 U1、U2、U3，回答只在所属采样链内传递；采样编号不会被拼入提示词。Stage 1、2 的字段是提示词要求，最终跨度由 Stage 3 解析得到。

### 3.2 提示词案例：一次独立的三阶段采样

仍使用目标句 `Experience in project planning is required.`，以及示例句 `You will support project planning .` 和示例 TRF `project`、`planning`。下列案例展示来源采用当前上游 TRF 模板时的完整 user 提示词；历史来源的文本以运行快照为准。

**Stage 1 user 提示词：**

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List each possible skill term, or represent None with has_skill=false and skills=[]. Return only a JSON object with boolean has_skill and string-list skills. If has_skill=true, skills must be nonempty.
Target sentence: "Experience in project planning is required."
```

**Stage 2 user 提示词：**

```text
TRFs are corpus-level terms related to Skill extraction. Based on the example sentences and their vector-matched TRFs, infer relevant TRFs for the target sentence. These TRFs are retrieval cues, not verified Skill spans or ground-truth annotations. Return only a JSON object: {"trfs": ["term", ...]}. An empty list is allowed.
Target sentence: "Experience in project planning is required."
Example 1: "You will support project planning ."
TRFs: ["project", "planning"]
```

**Stage 3 user 提示词：**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience, proficiency, and job requirements. Use these cues together with the sentence context to distinguish peripheral wording from the skill concept itself. Retain words needed to specify the skill's object, domain, tool, or method; exclude wording that only describes experience, degree of proficiency, or requirements. For example, in experience in project planning, mark project planning. TRFs are auxiliary cues, not verified skill boundaries.
Using the earlier Skill-term assessment and inferred TRFs, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No explicit skill ."}.
Target sentence: "Experience in project planning is required."
```

Stage 3 的示意回复如下，仅展示格式：

```json
{"annotated_sentence":"Experience in <skill>project planning</skill> is required."}
```

下一次采样重新从 Stage 1 的空对话开始，使用同样的三份 user 提示词。各次 Stage 3 预测最终进入本节流程图中的汇总节点；汇总由代码完成，没有额外的模型提示词。
