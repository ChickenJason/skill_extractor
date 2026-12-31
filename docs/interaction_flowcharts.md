# 自我反思、双向交互与多次采样流程图

下图以一条目标句为例，展示 TRF 与 Helpfulness 如何使用同一份初判、更新本分支的判断和汇总独立采样结果。

| 流程 | 历史如何使用 | 最终结果 | 每句计划新增调用量 |
| --- | --- | --- | --- |
| 自我反思 | 固定初判，仅更新证据与标注 | 第 R 轮 Stage 3 结果 | 每分支每组 2R |
| 双向交互 | 保留各自的基线对话，参考对方上一轮的标注修正自己的答案 | 双方各自的第 K 轮结果 | 两路共 2K |
| 多次采样 | 每次独立执行基线预测 | N 次采样结果聚合 | 每分支 2N，共享裁决另计 |

R 为额外反思轮数，K 为双向交互轮数，N 为独立采样次数。调用量按入选句全部成功完成计算，不含请求重试和已有基线调用。未决句在当前配置下无可用裁决时，采样额外请求一次，两路和各次采样共享有效结果。

三种流程执行前都核对所用的上游结果摘要。恢复时按[公共运行校验](../code/common/run_contract.py)的模式规则核对清单字段、`config_sha256`、`input_sha256`、断点和增量日志。三种流程均复用已保存的提示词，不比对当前模板。双向交互只在进入新一轮时生成新的工作区。恢复时可调整 `-Workers`。

## 1. 自我反思

[TRF 自我反思](trf_interaction.md#2-自我反思流程) 与 [Helpfulness 自我反思](helpfulness_interaction.md#2-自我反思流程) 使用同一消息结构。每次调用依次发送固定前缀 P、工作区 W 和当前任务 T。以下以 TRF 为例。

图中表示单个任务的依赖顺序。独立反思指定 `-Workers 4` 可同时处理最多四个任务，每个任务逐阶段保存断点，完成本轮后才开始下一轮。TRF 的 `-Scope both` 两个反思组共用并发上限。

```mermaid
flowchart TD
    A["读取基线预测、状态并按范围筛选"] --> B{"入选且 R 大于 0？"}
    B -- 否 --> C["沿用基线，保留相应状态"]
    B -- 是 --> D["固定目标句、初判、示例与任务<br/>用基线证据和标注初始化 W"]
    D --> W["准备本轮工作区<br/>可选复核近期标注变化"]
    W --> S2["Stage 2 复核目标 TRF 或重新评估示例帮助度"]
    S2 --> V{"证据格式有效？"}
    V -- 是 --> P2["保存回复与 Stage 3 任务<br/>更新 W 中的证据"]
    P2 --> S3["Stage 3 复核边界并标注目标句"]
    S3 --> V3{"跨度解析成功？"}
    V3 -- 是 --> R["保存回复并更新 W 中的标注"]
    R --> E{"已完成 R 轮？"}
    E -- 否 --> W
    E -- 是 --> F["输出本轮 Stage 3 预测"]
    V -- 否 --> X["保存错误，预测为 null<br/>恢复时重试失败阶段"]
    V3 -- 否 --> X
```

每个阶段返回后，主线程向运行根目录的 `checkpoint_updates.jsonl` 追加一行并同步到磁盘。成功阶段的用量与回复一起保存。Stage 3 读取本轮的 Stage 2 证据和上次的标注。失败时保存错误，恢复时重建工作区并从失败阶段继续。

[TRF](trf_interaction.md#revision-focus) 和 [Helpfulness](helpfulness_interaction.md#revision-focus) 的反思清单都要求顶层 `groups` 与所选范围一致，并显式保存 `settings.reflection_workspace`。默认策略为 `latest`，不含修订记忆和模板包。选择 `revision_focus` 时，配置与模板包同时冻结。从第 2 轮起可附上最近两次轮间标注变化，从第 3 轮起可标明局部往返。仅线索、评分或理由变化不会生成记录。同一轮的两个阶段复用相同的变化记录和复核提示，每次请求最多增加 640 个 UTF-8 字节。续跑按原策略从已提交的标注重建记录。

| 位置 | TRF | Helpfulness |
| --- | --- | --- |
| 固定前缀 P | 规则、初判、固定示例及 TRF、目标句 | 规则、初判、固定示例及技能伪标注、目标句 |
| 工作区 W | 最新目标 TRF、带标签原句，可选近期标注变化 | 各示例的最新评分和理由、带标签原句，可选近期标注变化 |
| Stage 2 | 校验目标 TRF 列表，允许空数组 | 逐例校验编号、1–5 分及理由（每条 1～16 词） |
| Stage 3 | 根据目标 TRF 和边界说明复核跨度 | 以帮助度为参考复核跨度，保留全部示例 |

TRF 独立反思使用 `--variant self_reflection`，结果位于 `output/trf_interaction/<run-id>/self_reflection_<scope>/`。范围可选 `all` 或 `disagree`，选择 `both` 时分别保存两组。断点文件 `checkpoints.jsonl` 保存成功回复与已提交的 Stage 3 任务。`predictions.jsonl` 只发布最后一轮结果，未完成时为 `null`，零轮和跳过项沿用基线。`statuses.jsonl` 记录当前状态与错误。

[完整请求示例与逐阶段工作区](trf_interaction.md#22-固定前缀工作区与当前任务)列出了各条消息的实际内容。实现见 [提示词构建](../code/trf_interaction/core.py)、[工作区和断点](../code/common/reflection_state.py)及[执行流程](../code/trf_interaction/reflection_runner.py)。

## 2. 双向交互

[双向交互运行说明](../code/bidirectional_interaction/README.md)和[运行入口](../code/bidirectional_interaction/runner.py)使用 `--interaction-rounds K` 指定交互轮数。第 0 轮为已有 inference 的 Stage 3 结果。K 默认为 1，必须为正整数。新建时用 `-InteractionWorkspace` / `--interaction-workspace` 选策略，默认 `latest`。续跑省略该参数会继承原策略，切换策略须用新运行名。

```mermaid
flowchart TD
    A["对齐全量 idx，按升序应用 Limit<br/>仅核对入选样本的原句、状态和内容"] --> B{"双方来源均完成？"}
    B -- 否 --> X["跳过该句，最终预测为 null"]
    B -- 是 --> P["固定本方基线对话 P 和基础任务"]
    P --> W["开始第 r 轮，初始 r = 1<br/>用第 r−1 轮双方标注生成两份基础工作区"]
    W --> V{"revision_focus 且有变化入选？"}
    V -- 是 --> M["按本方和对方的视角分别选择变化<br/>将入选记录附在对应 W 末尾"]
    V -- 否 --> L["直接使用基础 W 和 T"]
    M --> S["同时冻结两份 W<br/>首轮写完整快照，后续轮次追加日志"]
    L --> S
    S --> Q["由各自冻结的 W 还原本轮 T<br/>有变化记录才加复核提示"]
    Q --> T["TRF 判断自己的标注是否需要修改<br/>本方 P + 本方在前的 W + T"]
    Q --> H["Helpfulness 判断自己的标注是否需要修改<br/>本方 P + 本方在前的 W + T"]
    T --> CT["解析 TRF 回复，追加本次结果并累计用量"]
    H --> CH["解析 Helpfulness 回复，追加本次结果并累计用量"]
    CT --> J["等本句本轮所有待执行分支提交断点"]
    CH --> J
    J --> C{"本轮双方均成功？"}
    C -- 否 --> F["暂停该句，保留已完成分支"]
    C -- 是 --> K{"已完成 K 轮？"}
    K -- 否 --> N["r 加 1，准备下一轮"]
    N --> W
    K -- 是 --> O["分别取 TRF 和 Helpfulness 第 K 轮预测"]
    F --> R["本句结束，更新清单中的统计"]
    O --> R
    R -->|整批结束| D["合并增量日志，统一写出状态、预测、轮次和用量"]
```

[QueryState.prepare_round()](../code/bidirectional_interaction/state.py) 同时冻结两个工作区。默认按 TRF、Helpfulness 的顺序串行执行。使用 [`-Workers 4`](../code/bidirectional_interaction/README.md#并发请求) 时，同一句的两个分支和不同句子的请求共享 4 个名额。上图的等待只针对单句，其他句子可以先进入下一轮。本轮的新答案最早只能在下一轮传给对方。即使双方已达成一致，仍会完成设定的 K 轮。

每轮只还原两份带标签原句，双方工作区共用。分支每次返回都立即追加增量断点。本句完成或暂停时只更新清单统计。整批结束、安全中断或恢复时合并日志并刷新结果文件。恢复时从已提交的尝试重建一次用量汇总，只重试尚未成功的分支，复用其已冻结的 W。

### 2.1 请求结构与输出

[提示词模块](../code/bidirectional_interaction/prompts.py)用 `render_messages(prefix, workspace, task)` 组装消息。正负共识对应 6 条，带共享裁决的基线对应 8 条。

| 位置 | 内容 | 更新规则 |
| --- | --- | --- |
| 1–4 或 1–6，P | 本方实际基线对话，含两对或三对 user / assistant 消息 | 原样固定。保留 Helpfulness 的评分、理由和实际使用的 Stage 3 提示词 |
| 5 或 7，W | user 消息，注明当前轮次、总轮数、来源轮次，按本方、对方的顺序展示两份 `annotated_sentence` | 每轮替换。`latest` 展示上轮标注，`revision_focus` 还可在末尾附一行 `interaction_memory` |
| 6 或 8，T | user 消息，包含专家身份、如何参考对方修正自己的标注、输出格式和目标句 | `latest` 固定。`revision_focus` 仅在 W 带变化记录时，在输出要求前插入 `[Revision review]` 和复核说明 |

两侧只交换技能跨度及其变化。示例、初判、TRF 线索、帮助度评分和理由留在各自的 P 中。两份[基础任务](../code/bidirectional_interaction/prompt_template/task.txt)只在首行区分专家。每位专家依据原句独立判断，不要求达成一致。K 轮仍为每句 2K 次逻辑调用。

**[复核近期变化](../code/bidirectional_interaction/revision.py)**　`revision_focus` 分别比较本方和对方最近两次轮间标注变化（`window_rounds=2`），把同一位置的 `X → Y → X` 折叠为一条往返。先选往返，再按轮次从新到旧、同轮本方优先、原文位置从前到后选择。每次请求最多 6 条（`max_changes=6`），往返最多 4 条（`max_returns=4`）。W、T 连同分隔换行合计最多增加 **1280 个 UTF-8 字节**。过长项整条跳过，继续尝试后续项。持续分歧本身不产生记录。首轮及没有变化入选的轮次，W 和 T 都与 `latest` 逐字节相同。

**清单和快照**　`mode="bidirectional"` 必须显式保存 `settings.interaction_workspace`。`latest` 的 `settings` 只含 `interaction_workspace`、`interaction_rounds`、`limit`、`branches`，`input_snapshot.json` 顶层只有 `records`。`revision_focus` 还必须在 `settings` 中冻结 `revision_memory`，在快照顶层保存 `revision_prompt_pack`（`common`、`region_note`、`suffix_lines=9`）。`latest` 禁止这两项。`config_sha256` 绑定策略及配置，`input_sha256` 只核对 `records` 中的业务数据和助手回复，不含用户提示词、任务文本及提示包。

结果位于 `output/bidirectional_interaction/<run-id>/`。

| 文件 | 用途 |
| --- | --- |
| `input_snapshot.json` 和 `checkpoints.jsonl` | 用快照中的 P、基础任务和该轮冻结的 W 还原请求。`revision_focus` 按 W 中的记录和冻结提示包还原 T |
| `checkpoint_updates.jsonl` | 最近完整快照之后的工作区和分支尝试，未合并前需与快照一起保留 |
| `rounds.jsonl` 和 `statuses.jsonl` | 查看每对已完成的标注、是否一致、各样本进度和错误 |
| `trf/predictions.jsonl` 和 `helpfulness/predictions.jsonl` | 两侧各自第 K 轮的结果。未完成全部轮次时两侧均为 `null` |
| `usage.jsonl` 和 `manifest.json` | 每次逻辑尝试的用量，以及整体、各分支、各轮分支的用量和缓存命中率 |

<a id="双向交互示例"></a>

### 2.2 TRF 分支前两轮完整请求示例

以 `accepted` 的目标句 `Experience in project planning is required.` 为例，使用默认的 `latest` 策略，设定交互 3 轮。下面的用户消息由[当前 TRF 模板](../code/trf_inference/core.py)与[交互模板](../code/bidirectional_interaction/prompts.py)生成，示例及模型回复为演示数据。初判直接写入第 1 条消息。前两轮分别发送 P、W₀、T 和 P、W₁、T。

**两轮相同的第 1–4 条消息 P**

```json
[
  {"role":"user","content":"The following is a preliminary Skill annotation from self-annotation consensus.\nTarget sentence: \"Experience in project planning is required.\"\nPreliminary annotation: {\"has_skill\": true, \"skills\": [\"project planning\"]}\nUse it as a reference. It may omit Skills or contain incorrect spans.\n\nType-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.\nUse the preliminary Skill annotation and the examples to identify relevant TRFs in the target. Check the entire sentence for overlooked cues even when the preliminary list is empty. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.\nReturn only a JSON object with a single field \"trfs\" containing an array of strings. If none apply, return {\"trfs\":[]}.\nExample 1: \"Plan a project.\"\nTRFs: [\"planning\", \"project\"]"},
  {"role":"assistant","content":"{\"trfs\":[\"project\",\"planning\"]}"},
  {"role":"user","content":"For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In \"three years of project management experience\", \"years\" points to a nearby Skill and \"management\" forms part of it. Mark only \"project management\". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.\nRevise the initial assessment as needed, including adding missed skills to an empty list. Using the earlier Skill-term assessment and the TRFs identified in the target, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {\"annotated_sentence\":\"Use <skill>SQL</skill> .\"}. Negative example: {\"annotated_sentence\":\"No explicit skill .\"}.\nTarget sentence: \"Experience in project planning is required.\""},
  {"role":"assistant","content":"{\"annotated_sentence\":\"<skill>Experience in project planning</skill> is required.\"}"}
]
```

**第一轮第 5 条 user 消息 W₀**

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

**第二轮第 5 条 user 消息 W₁**

假设两侧第一轮都选择了 `project planning`。此时 W₁ 中的本方答案已经更新，第 4 条消息仍保留最初的预测。第一轮的交互问答不会追加到第二轮请求。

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

**两轮相同的第 6 条 user 消息 T**

```text
You are the TRF expert.

Maintain your own expert perspective and the analysis approach established in your original conversation.
Use the other expert's previous prediction as a reference. Consider whether it reveals any omissions, incorrect labels, or inaccurate span boundaries in your own previous prediction.

Revise your prediction only when the original target sentence and your own analysis justify a change. Otherwise, retain it.
The other expert's prediction may contain errors. You are not required to reach agreement.
Provide your own updated Skill annotation.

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

Helpfulness 使用自己的基线对话，工作区先展示 Helpfulness 的预测，再展示 TRF 的预测。T 的首行变为 `You are the Helpfulness expert.`，其余内容相同。两侧都看不到对方的原始基线对话。

## 3. 多次采样

[TRF](trf_interaction.md#31-独立重复基线预测) 和 [Helpfulness](helpfulness_interaction.md#31-独立重复基线预测) 使用 `multi_sample` 模式，通过 `--samples` 指定采样次数。[公共采样编排](../code/common/sampling.py)调用[采样调度与逐句投影](../code/common/sampling_lifecycle.py)。各次基线预测完成后，程序依次执行[公共共识](../code/common/consensus/aggregation.py)和必要的[完整答案投票](../code/common/sampling_fallback.py)。

下面以 TRF 的 `output/trf_interaction/<run-id>/multi_sample_all/` 为例。

| 文件名 | 保存位置 | 内容与用途 |
| --- | --- | --- |
| `predictions.jsonl` | 上述输出目录 | **聚合后的最终预测结果**。每行包含 `idx`、`sentence`、`prediction`。 |
| `statuses.jsonl` | 上述输出目录 | 每句的执行状态与 `has_errors`，用于确认是否存在采样失败。 |
| `checkpoints.jsonl` | 上述输出目录 | 每个 `idx + sample_id` 的当前状态、预测、错误和 `checkpoint_sha256`，供聚合与恢复使用。 |
| `voting_audit.jsonl` | 上述输出目录 | 逐句记录有效票、失败位置统计、共识、最终来源与回退情况。预测、状态和投票审计共同受 `results_sha256` 保护。 |

每个 sample 返回后立即追加一行到运行根目录的 `checkpoint_updates.jsonl`。运行中请保留该日志和各组快照。恢复时按 `idx + sample_id` 重放，跳过成功位置。整批结束、可安全保存的中断或恢复时，合并为 `checkpoints.jsonl` 并刷新最终预测与状态。

```mermaid
flowchart TB
    D["基线目标句与示例"] --> Q0{"自标注状态"}
    Q0 -- 弃权 --> SKIP["跳过"]
    Q0 -- 正负共识 --> A["沿用基线初判"]
    Q0 -- 未决 --> AD["按当前配置共享有效裁决"] --> A

    subgraph S1["采样 1"]
        direction TB
        B1["Stage 2 生成目标 TRF 或评分"]
        B1 --> C1["Stage 3：技能跨度标注"]
    end

    subgraph S2["采样 2"]
        direction TB
        B2["Stage 2 生成目标 TRF 或评分"]
        B2 --> C2["Stage 3：技能跨度标注"]
    end

    OMIT["⋯"]

    subgraph SN["采样 N"]
        direction TB
        BN["Stage 2 生成目标 TRF 或评分"]
        BN --> CN["Stage 3：技能跨度标注"]
    end

    A --> B1
    A --> B2
    A -.-> OMIT
    A --> BN

    C1 -->|"预测 P₁"| G
    C2 -->|"预测 P₂"| G
    OMIT -.-> G
    CN -->|"预测 Pₙ"| G

    G["按有效人数判断存在性并锁定精确跨度<br/>检查簇票数和拆分合并冲突，必要时赋权一次"]
    G --> Q{"原始共识通过？"}
    Q -- 是 --> F["合法预测，含空答案"]
    Q -- 否 --> V{"有效回答数大于零？"}
    V -- 是 --> W["完整答案投票"] --> F
    V -- 否 --> B{"基线有合法预测？"}
    B -- 是 --> F
    B -- 否 --> X["technical_error，保留未覆盖原因"]
    F --> P["按相同索引发布预测、状态和投票审计"]
    X --> P
```

默认独立执行 5 次基线预测，温度为 0.7。每次都使用相同的提示词、示例和生成配置，分别生成自己的证据与标注。基线默认温度为 0，温度不同的裁决缓存分开保存。默认串行，`-Workers` 大于 1 时可并行执行。

每句本轮全部位置提交后重新聚合，包含失败位置。补采尚未齐备时保留 `pending`。聚合不请求模型。

TRF 和 Helpfulness 采用以下汇总规则。

1. **跨度共识。** [自标注和两条采样分支](self_annotator.md#16-存在性投票与跨度共识)等权判断存在性并锁定精确跨度。剩余候选按字符 IoU ≥ 0.10 成簇，按簇检查票数和拆分合并冲突。仅需裁决时对全部完整正回答赋权一次。簇权重达到 0.34 后，选择精确权重唯一最高的边界。重要冲突或最高分并列时整句未决。
2. **完整答案投票。** 仅有 1～2 份有效回答、共识不足、达标家族未解决或最终跨度冲突时，选择最高票完整答案。平票时依次比较与所有有效采样的平均跨度集合 Jaccard、最早 `sample_id`。
3. **全部采样失败。** `V=0` 时使用已完成且合法的来源基线。没有合法基线则输出 `null` 并标记 `technical_error`。

在线采样保存 `run_kind="online"`，不带 `reaggregation_source`。恢复只补失败和未执行的位置，按最新证据重算来源、覆盖率及错误数。预测、状态、投票审计的索引一致。完整断点与增量记录能证明本轮终态且源目录已停止写入时，允许离线恢复至新目录。新目录保存 `run_kind="offline_reaggregation"`，用 `reaggregation_source` 记录来源及摘要，不能在线补采。

### 3.1 提示词结构

`U` 表示用户消息，`A` 表示模型回答。下表中的 `U1 + U2` 为合并后的一条消息。每次采样独立生成 A2 和 A3。

| 基线初判 | Stage 2 请求 | Stage 3 请求 |
| --- | --- | --- |
| 正负共识 | `[U1 + U2]` | `[U1 + U2, A2, U3]` |
| 共享裁决 | `[U1, A1, U2]` | `[U1, A1, U2, A2, U3]` |

[技能跨度解析器](../code/common/skill_spans.py)校验 A3 的 `annotated_sentence`。删除标签后须能还原原句，只有标出了技能且各跨度与原句同坐标切片一致时，才允许在标签外修复规定的等长乱码。

### 3.2 提示词案例

以下为 TRF 正共识样本的两次请求。每次采样都从相同的第一条用户消息开始。

**Stage 2 用户消息**

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "Experience in project planning is required."
Preliminary annotation: {"has_skill": true, "skills": ["project planning"]}
Use it as a reference. It may omit Skills or contain incorrect spans.

Type-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.
Use the preliminary Skill annotation and the examples to identify relevant TRFs in the target. Check the entire sentence for overlooked cues even when the preliminary list is empty. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.
Return only a JSON object with a single field "trfs" containing an array of strings. If none apply, return {"trfs":[]}.
Example 1: "You will support project planning ."
TRFs: ["project", "planning"]
```

**Stage 3 用户消息**

在上面的用户消息和本次生成的 TRF 回复后追加以下内容。

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In "three years of project management experience", "years" points to a nearby Skill and "management" forms part of it. Mark only "project management". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.
Revise the initial assessment as needed, including adding missed skills to an empty list. Using the earlier Skill-term assessment and the TRFs identified in the target, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No explicit skill ."}.
Target sentence: "Experience in project planning is required."
```

Stage 3 的示意回复如下，仅展示格式：

```json
{"annotated_sentence":"Experience in <skill>project planning</skill> is required."}
```

各次 Stage 3 预测最终进入本节流程图中的汇总节点。汇总由代码完成，无需额外请求模型。
