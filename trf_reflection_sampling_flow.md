# TRF 自我反思与多次独立采样：流程、Stage 输入输出与提示词

依据 2026-11-28 的当前代码整理。本文描述 `code/trf_interaction` 中的 `self_reflection` 和 `multi_sample`，流程图使用 Mermaid，可在支持 Mermaid 的 Markdown 预览器中查看。

## 1. 两种模式的区别

| 对比项 | 自我反思 `self_reflection` | 多次独立采样 `multi_sample` |
| --- | --- | --- |
| 目的 | 在原有判断和全部成功历史上，反复复核技能与边界 | 对同一句子独立生成多个答案，再进行共识聚合 |
| 起点 | 已完成的原始 TRF 三阶段对话，记作第 0 轮 | 来源中保存的 user 提示词；Stage 3 补充一次共用说明后冻结，每个 sample 从空对话开始 |
| 历史范围 | 原始对话 + 前面所有成功反思步骤 | 仅当前 sample 内已完成的阶段 |
| 示例与 TRF | Stage 2 按冻结数据重新展示原示例及其 TRF | 原始 Stage 2 提示词中已包含示例及其 TRF，原样复用 |
| 次数 | 额外反思 R 轮；默认 1，允许 0 | 完整独立采样 N 次；默认 5，任意正整数 |
| 每句计划新增调用 | `3R`，不含第 0 轮 | `3N`，不把来源答案计作一次采样 |
| 温度 | 继承 TRF 来源配置 | 默认 0.7，支持 `--temperature` 覆盖 |
| 最终预测 | 第 R 轮 Stage 3；R=0 时使用基线 | 跨度共识 → 完整答案投票兜底 → 合法基线兜底 |
| 恢复单位 | 单个 Stage | 完整三阶段 sample |

两种模式都不重新检索示例。代码按句子和轮次／sample 顺序调用模型；“独立采样”指上下文独立，当前实现并非并发采样。

**阅读约定：**`U` 是 user 提示词，`A` 是 assistant 原始回复，`H` 是已成功完成的对话历史。后文“期望输出”描述提示词要求；“程序输出”描述实际解析和保存的结果。示例 JSON 仅说明格式，不代表真实实验结果。

## 2. 自我反思流程

### 2.1 每句总流程

```mermaid
flowchart TD
    SRC["已有 TRF 来源<br/>目标句、原始 U1/A1/U2/A2/U3/A3<br/>基线预测、冻结示例与 TRF"] --> CHECK{"符合所选范围的资格？"}
    CHECK -->|否| SKIP["标记 skipped<br/>沿用 TRF 基线预测；基线失败则为 null"]
    CHECK -->|是| ZERO{"R = 0？"}
    ZERO -->|是| BASE["输出第 0 轮基线预测<br/>不调用模型"]
    ZERO -->|否| INIT["r = 1<br/>H = 原始六条消息"]

    subgraph ROUND["第 r 轮反思：每个 Stage 各调用一次模型"]
        S1["Stage 1：复核候选技能<br/>输入：H + 反思 U1 + 目标句<br/>期望输出：has_skill、skills"]
        L1["原子保存 Stage 1 当前断点<br/>成功后把 U1/A1 加入 H"]
        S2["Stage 2：复核目标 TRF<br/>输入：更新后的 H + 反思 U2<br/>U2 含原示例、示例 TRF、目标句<br/>期望输出：trfs"]
        L2["原子保存 Stage 2 当前断点<br/>成功后把 U2/A2 加入 H"]
        S3["Stage 3：区分技能概念与外围措辞<br/>重新标注技能跨度<br/>输入：更新后的 H + 反思 U3 + 目标句<br/>期望输出：annotated_sentence"]
        PARSE{"Stage 3 标记与原句校验通过？"}
        L3["原子保存 Stage 3 当前断点<br/>成功后把 U3/A3 加入 H<br/>最后一轮保存最终 prediction"]
        S1 --> L1 --> S2 --> L2 --> S3 --> PARSE
        PARSE -->|是| L3
    end

    INIT --> S1
    S1 -. 请求失败 .-> FAIL["保存当前错误<br/>停止当前句后续步骤，继续其他句子<br/>本句最终 prediction = null"]
    S2 -. 请求失败 .-> FAIL
    S3 -. 请求失败 .-> FAIL
    PARSE -->|否：format_error| FAIL
    FAIL -. resume .-> RETRY["从当前断点重建成功历史<br/>从首个未成功 Stage 继续<br/>失败回复不加入 H"]
    L3 --> MORE{"r 小于 R？"}
    MORE -->|是| NEXT["r = r + 1<br/>保留全部成功历史 H"]
    NEXT --> S1
    MORE -->|否| FINAL["输出第 R 轮 Stage 3 预测<br/>不投票，不择优选轮"]
```

图中 Stage 1、2 的成功路径表示收到回复并完成记录，**不表示其 JSON 内容已通过字段校验**；这两个阶段当前不做结构化解析。

范围规则：`scope=all` 选择 TRF 状态为 `complete` 的句子；`scope=disagree` 要求 TRF 和 Helpfulness 均完成，且初始跨度集合不同；`scope=both` 分别运行两组。Helpfulness 在反思模式中仅用于确定分歧范围，其证据和答案不进入反思提示词。分歧集合在运行前冻结，不随反思结果改变。

### 2.2 每个 Stage 的实际输入与输出

令 `H(r-1)` 表示原始六条消息和前 `r-1` 轮全部成功消息。每个请求的 `messages` 都以当前 user 提示词结束。

| Stage | 发送给模型的完整上下文 | 当前 user 提示词结构 | 期望模型回复 | 程序实际处理 |
| --- | --- | --- | --- | --- |
| 1 | `H(r-1) + U(r,1)` | 轮次／回顾指令 → 技能遗漏与误判复核 → 输出要求 → 目标句 | `{"has_skill":true,"skills":["SQL"]}` | 保存原始 A1；成功后加入历史 |
| 2 | `H(r-1) + U(r,1) + A(r,1) + U(r,2)` | 轮次／回顾指令 → 结合本轮 Stage 1 复核 TRF → 全部冻结示例与 TRF → 输出要求 → 目标句 | `{"trfs":["analysis"]}` | 保存原始 A2；成功后加入历史 |
| 3 | `H(r-1) + U(r,1) + A(r,1) + U(r,2) + A(r,2) + U(r,3)` | TRF 共用边界说明 → 轮次／回顾指令 → 结合本轮 Stage 1、2 复核技能及边界 → 标记与输出要求 → 目标句 | `{"annotated_sentence":"Use <skill>SQL</skill> ."}` | 解析成 `has_skill + spans`，不保存独立审计字段；通过校验后加入历史 |

Stage 1、2 的答案通过 assistant 历史消息传给后续阶段，不会先解析为变量再填入后续 user 提示词。Stage 2 的示例只展示句子和 TRF 词列表，不展示示例技能标签、检索分数或 Helpfulness 评分。

完整成功路径的消息数量如下，不含其他系统消息；当前客户端也不额外注入 system 提示词：

```text
第 0 轮：U01 A01 U02 A02 U03 A03                         6 条已保存消息
第 1 轮：+ U11 A11 U12 A12 U13 A13                    累计 12 条
第 2 轮：+ U21 A21 U22 A22 U23 A23                    累计 18 条
……
第 R 轮完成：                                          累计 6 + 6R 条

第 r 轮 Stage 1 / 2 / 3 的请求消息数：                 6r+1 / 6r+3 / 6r+5
```

每轮都会执行设定的三个 Stage，即使预测与上一轮相同也不提前停止。中途失败时最终预测为 `null`，成功回复只用于恢复后续对话；不会自动回退到较早一轮。

### 2.3 自我反思的完整新 user 提示词

以下模板对应 `build_reflection_prompts()`，历史通过 `messages` 单独携带。`{r}` 为反思轮次；`{target_sentence_json}` 为 `json.dumps(sentence, ensure_ascii=False)` 的结果，包含 JSON 引号与必要转义。

**Stage 1：候选技能复核**

```text
Self-reflection round {r}. Review the preceding conversation; retain or revise earlier judgments as warranted.
Reassess possible Skill terms in the target; check for omissions and non-skill text previously included. Skill is the only label.
Return only JSON with exactly has_skill (boolean) and skills (string array). has_skill must equal whether skills is nonempty; no skills: {"has_skill":false,"skills":[]}. No explanation.
Target sentence: {target_sentence_json}
```

**Stage 2：TRF 复核**

```text
Self-reflection round {r}. Review the preceding conversation; retain or revise earlier judgments as warranted.
Using this round's Stage 1 assessment and the examples below, reassess relevant TRFs; remove irrelevant cues and check for omissions. TRFs are retrieval cues, not verified Skill spans.
{examples_and_trfs}
Return only JSON with exactly trfs (string array), e.g. {"trfs":["term"]}; use {"trfs":[]} if none. No explanation.
Target sentence: {target_sentence_json}
```

**Stage 3：完整原句跨度重标注**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience, proficiency, and job requirements. Use these cues together with the sentence context to distinguish peripheral wording from the skill concept itself. Retain words needed to specify the skill's object, domain, tool, or method; exclude wording that only describes experience, degree of proficiency, or requirements. For example, in experience in project planning, mark project planning. TRFs are auxiliary cues, not verified skill boundaries.
Self-reflection round {r}. Review the preceding conversation; retain or revise earlier judgments as warranted.
Using this round's Stage 1 assessment and Stage 2 TRFs, recheck missing skills, incorrect labels and span boundaries. Skill is the only label.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case; removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
Target sentence: {target_sentence_json}
```

其中 `{examples_and_trfs}` 按来源中的顺序展开；每个示例两行，编号从 1 开始：

```text
Example 1: {example_1_sentence_json}
TRFs: {example_1_trf_words_json}
Example 2: {example_2_sentence_json}
TRFs: {example_2_trf_words_json}
...
```

没有示例时，该块为 `No examples are available.`。每个新提示词只包含一次目标句；旧提示词和旧目标句仍存在于完整历史中。

## 3. 多次独立采样流程

### 3.1 每句总流程

```mermaid
flowchart TD
    SRC["TRF 来源快照<br/>目标句 + 原始三个 user 提示词<br/>Stage 2 已含冻结示例与 TRF"] --> FREEZE["仅新运行：Stage 3 缺少边界说明时补充一次<br/>保存实际提示词快照，来源文件不变"]
    FREEZE --> INIT["sample_id = 1<br/>N 默认 5，温度默认 0.7"]
    INIT --> RESET["新 sample：messages 清空<br/>不加入来源 assistant 回复或其他 sample 历史"]

    subgraph SAMPLE["单个独立 sample：完整执行三个 Stage"]
        S1["Stage 1：候选技能初判<br/>输入：原始 U1，其中包含目标句<br/>期望输出：has_skill、skills"]
        S2["Stage 2：推断目标 TRF<br/>输入：U1、A1、原始 U2<br/>U2 含任务、目标句、示例与 TRF<br/>期望输出：trfs"]
        S3["Stage 3：标注技能跨度<br/>输入：U1、A1、U2、A2、冻结 U3<br/>U3 含共用边界说明、标注规则与目标句<br/>期望输出：annotated_sentence"]
        PARSE{"Stage 3 标记与原句校验通过？"}
        S1 --> S2 --> S3 --> PARSE
    end

    RESET --> S1
    PARSE -->|是| GOOD["sample = complete<br/>生成 prediction，贡献一票"]
    PARSE -->|否| BAD["sample = format_error 或 request_error<br/>prediction = null，不贡献选票"]
    S1 -. 请求失败 .-> BAD
    S2 -. 请求失败 .-> BAD
    S3 -. 请求失败 .-> BAD
    GOOD --> SAVE["完整 sample 返回后原子保存当前断点<br/>保存 sample_id、状态、预测或错误"]
    BAD --> SAVE
    SAVE --> MORE{"还有未尝试的 sample 位置？"}
    MORE -->|是| NEXT["sample_id = sample_id + 1"]
    NEXT --> RESET
    MORE -->|否| VOTE["汇总每个 sample_id 的最新结果<br/>跨度共识与完整答案投票<br/>无需额外模型调用"]
    VOTE --> FINAL["保存最终 prediction 与状态"]
```

图中展示新运行的顺序执行。每个 sample 使用相同的冻结 user 提示词、示例顺序、模型与生成配置。源码中的循环逐个 sample 执行；某个 sample 失败后仍继续其余 sample 和其余句子。

来源句子即使尚未完成，也可以进入独立采样，只要目标句和三个原始提示词可用。来源中的完成预测仅用于“全部采样失败”的最终兜底，不加入新对话，也不作为选票。

### 3.2 每个 Stage 的实际输入与输出

| Stage | 本次请求的 messages | 当前 user 提示词结构 | 期望模型回复 | 程序实际处理 |
| --- | --- | --- | --- | --- |
| 1 | `[U1]`，1 条 | 技能候选识别任务 → JSON 字段要求 → 目标句 | `{"has_skill":true,"skills":["SQL"]}` | A1 留在内存，供本 sample 后续阶段使用 |
| 2 | `[U1,A1,U2]`，3 条 | TRF 定义与推断任务 → JSON 输出要求 → 目标句 → 示例及其 TRF | `{"trfs":["analysis"]}` | A2 留在内存，供本 sample 后续阶段使用 |
| 3 | `[U1,A1,U2,A2,U3]`，5 条 | TRF 共用边界说明 → 使用前两阶段信息 → 原句与标签约束 → 单字段 JSON 要求 → 正负格式示例 → 目标句 | `{"annotated_sentence":"Use <skill>SQL</skill> ."}` | 解析一次得到本 sample 的 `has_skill + spans`，写入当前断点；全部位置已尝试后参与聚合 |

```text
sample 1：空历史 → U1 A11 → U2 A12 → U3 A13 → prediction_1
sample 2：空历史 → U1 A21 → U2 A22 → U3 A23 → prediction_2
...
sample N：空历史 → U1 AN1 → U2 AN2 → U3 AN3 → prediction_N

各 sample 的 U1/U2/U3 完全相同；A 只在所属 sample 内传递。
```

### 3.3 独立采样复用的原始提示词结构

**实际调用以当前运行的 `input_snapshot.json` 为准。** 新建 `multi_sample` 读取来源 `prompts/records.json`，原样保留 Stage 1、2；Stage 3 缺少共用边界说明时补充一次，已有说明则不重复，不重建其他文本，也不修改来源文件。恢复直接使用已冻结快照，不临时补充说明。下面展示当前上游 TRF v4 模板；历史来源的其他文本可能不同。

**Stage 1：技能候选初判**

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List each possible skill term, or represent None with has_skill=false and skills=[]. Return only a JSON object with boolean has_skill and string-list skills. If has_skill=true, skills must be nonempty.
Target sentence: {target_sentence_json}
```

**Stage 2：从示例推断目标 TRF**

```text
TRFs are corpus-level terms related to Skill extraction. Based on the example sentences and their vector-matched TRFs, infer relevant TRFs for the target sentence. These TRFs are retrieval cues, not verified Skill spans or ground-truth annotations. Return only a JSON object: {"trfs": ["term", ...]}. An empty list is allowed.
Target sentence: {target_sentence_json}
{examples_and_trfs}
```

这里示例块的展开格式与反思 Stage 2 相同，但排列位置不同：原始 TRF 模板先给目标句，再给示例；反思模板先给示例，再给输出要求和目标句。原始 Stage 2 的 user 文本未显式提到 Stage 1，但模型仍会收到本 sample 的 Stage 1 问答历史。

**Stage 3：原句技能跨度标注**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience, proficiency, and job requirements. Use these cues together with the sentence context to distinguish peripheral wording from the skill concept itself. Retain words needed to specify the skill's object, domain, tool, or method; exclude wording that only describes experience, degree of proficiency, or requirements. For example, in experience in project planning, mark project planning. TRFs are auxiliary cues, not verified skill boundaries.
Using the earlier Skill-term assessment and inferred TRFs, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No explicit skill ."}.
Target sentence: {target_sentence_json}
```

Stage 3 不会在新 user 文本中重新粘贴模型生成的技能列表和 TRF 列表；它通过前面的 A1、A2 读取这些判断。Stage 2 的原示例也保留在同一 sample 的历史中。

### 3.4 采样完成后的聚合流程

以下对应新运行的投票版本 `skill-trf-half-consensus-fallback-v4-iou`，聚合过程完全离线。

```mermaid
flowchart TD
    START["收集 N 个 sample 位置的最新结果"] --> PENDING{"每个位置都至少尝试过一次？"}
    PENDING -->|否| WAIT["最终 prediction = null<br/>保留 pending 状态"]
    PENDING -->|是| CONS{"跨度共识得到 accepted 或 negative？"}
    CONS -->|是| COUT["输出共识跨度集合或无技能答案"]
    CONS -->|否| VALID{"至少一个合法 sample？"}
    VALID -->|是| PLURAL["按完整跨度集合统计票数<br/>最高票并列：平均 Jaccard 降序<br/>仍并列：最早 sample_id"]
    PLURAL --> POUT["输出获胜的完整采样答案"]
    VALID -->|否| BASE{"来源基线已完成且预测合法？"}
    BASE -->|是| BOUT["输出基线预测"]
    BASE -->|否| ERR["prediction = null<br/>status = technical_error"]
    COUT --> SAVE["保存最终 prediction 与状态<br/>不导出票数和聚合审计"]
    POUT --> SAVE
    BOUT --> SAVE
    ERR --> SAVE
```

**共识门槛与边界：**令 `M = ceil(N/2)`，代码使用 `(N + 1) // 2`。最低有效采样数、有技能票数、精确跨度接受票数、重叠家族支持票数均为 M；无技能共识要求 `ceil(0.8N)` 票。失败 sample 不投票，但仍计入总数 N。

先保留精确票数达标的跨度。与其重叠的其他边界不再参与家族匹配；剩余重叠跨度组成家族，每个 sample 对一个家族最多贡献一票。支持达标的家族按以下顺序选择边界：精确票数降序 → 最小字符区间 IoU 降序 → 平均 IoU 降序 → 最早支持 sample_id → 起止位置升序。最小和平均 IoU 只遍历其他不同边界，不按票数加权。选定后检查 `minimum_iou + 1e-12 >= iou_threshold`；未通过则家族未解决，不尝试其他候选。边界未解决、最终跨度冲突或没有稳定跨度时，回退到完整答案投票。

`IoU(a,b)=intersection/(length_a+length_b-intersection)`，以 Python 半开字符区间计算；相邻／不相交区间交集为 0，间隙不计入并集。门槛由 `--iou-threshold` / `-IouThreshold` 独立配置，范围 `(0,1]`，默认 0.5 并随运行冻结。0.5 是待验证初始值，不是旧覆盖率门槛的等价换算。自我标注器仍使用原覆盖率策略。

```mermaid
flowchart TD
    FAMILY["剩余重叠家族：不同 sample 支持达 M"] --> RANK["精确票数 → 最小 IoU → 平均 IoU<br/>最早支持样本 → 起止位置"]
    RANK --> SELECT["只选一个代表边界"]
    SELECT --> CHECK{"minimum_iou + epsilon ≥ 固定门槛？"}
    CHECK -->|是| ACCEPT["暂时接受代表边界"]
    ACCEPT --> DONE{"所有家族均已解决且存在已接受跨度？"}
    DONE -->|否| FALLBACK
    DONE -->|是| CONFLICT{"全部已接受跨度有重叠冲突？"}
    CONFLICT -->|否| OUTPUT["输出共识结果"]
    CONFLICT -->|是| FALLBACK["完整答案投票兜底"]
    CHECK -->|否| FALLBACK
```

Stage 3 用 TRF 辅助区分技能概念与外围措辞，聚合只衡量边界一致性。`project planning` 与其内部 `planning` 的 IoU 双向均为 0.5，同票时由最早支持样本决胜，不无条件选择更长或更短的跨度。家族内字符区间 IoU 与下述完整答案的跨度集合 Jaccard 是不同计算，不能据 IoU 宣称语义准确率提升。

偶数 N 的支持门槛现在是恰好一半，奇数 N 不变。两个重叠的精确跨度若各达到半数票，仍按原冲突处理回退到完整答案投票；互不重叠的半数支持跨度可以同时保留。

**完整答案身份：**按排序后的 `(start, end, text)` 集合比较；不同位置的同名技能不同，跨度排列顺序不影响身份。合法无技能答案是有效的空集合。平票时，候选与所有有效 sample 分别计算跨度集合 Jaccard 后取平均，重复答案的多次采样分别计入；空集对空集取 1，空集对非空集取 0。这个分数只用于最高票候选之间的决胜。

共识允许组合从未在某个 sample 中完整出现过的跨度集合。例如 5 次输出 `{SQL,Python}`、`{SQL,Excel}`、`{Python,Excel}`、`{SQL,Python}`、`{Excel}`，三个跨度各有 3 票，最终可以输出 `{SQL,Python,Excel}`；不要求某个 sample 曾输出完整组合。

票数只用于最终决策，不再输出半数标记、逐跨度支持表、熵或两两 Jaccard 审计。家族排序计算字符区间 IoU；仅在完整答案最高票并列时计算必要的跨度集合 Jaccard。每个句子的采样循环结束后聚合一次，恢复启动时从断点重建结果；其他句子不会在每个 sample 结束后重复聚合。

只要有合法 sample，共识不足时仍输出完整答案投票结果。恢复与 `--reaggregate-from` 都只接受当前投票版本和 schema_version=2 的 checkpoints；旧采样版本、旧快照和 attempts 日志不兼容。离线聚合在新目录保存结果，源目录保持不变。

## 4. 共同的 Stage 3 解析与输出

模型返回单字段 JSON；代码解析后才生成字符跨度。以原句 `Use SQL .` 为例：

```mermaid
flowchart LR
    RAW["模型回复<br/>annotated_sentence：带 skill 标记的完整原句"] --> CHECK["解析 JSON 和标签<br/>校验去标签后的原句"]
    CHECK -->|合法| PRED["程序预测<br/>has_skill + spans<br/>每个 span 含 start、end、text"]
    CHECK -->|不合法| BAD["format_error<br/>prediction = null"]
```

模型期望回复：

```json
{"annotated_sentence":"Use <skill>SQL</skill> ."}
```

程序解析出的预测：

```json
{"has_skill":true,"spans":[{"start":4,"end":7,"text":"SQL"}]}
```

`start`、`end` 是 Python 字符串的零基半开偏移 `[start,end)`，不是 token 索引。无技能时，模型返回完整未标记原句，程序生成 `{"has_skill":false,"spans":[]}`。

公共解析器要求标签平衡、非空、非嵌套、非重叠，并核对原句。仅对源码白名单内的有限乱码替换允许投影回原句，要求长度不变、技能标签内文本不变；其他改写拒绝。反思与采样只保存预测，不保存 reconstruction 审计。

客户端使用 `response_format={"type":"json_object"}`，但没有提供各 Stage 的 JSON Schema。**Stage 1、2 的字段要求来自提示词，程序不逐字段校验，也不以其 `has_skill` 值跳过后续 Stage。**最终技能预测只来自通过解析的 Stage 3；多次采样模式再将这些预测聚合。

## 5. 保存与恢复

两种模式均在新运行时冻结来源、配置、提示词与样本计划。正式输出位于 `output/trf_interaction/<run-id>/`；恢复读取本运行的快照和当前断点，不重新读取来源。新 run-id 不允许覆盖已有运行目录。

| 内容 | 自我反思 | 多次独立采样 |
| --- | --- | --- |
| 组目录 | `self_reflection_all/` 或 `self_reflection_disagree/` | `multi_sample_all/` |
| 提示词快照 | `input_snapshot.json` 保存原始历史与全部 R 轮提示词 | `input_snapshot.json` 保存每句实际三个提示词（Stage 3 已补充说明）和基线，供所有 sample 复用 |
| 当前断点 | `checkpoints.jsonl` 每句保存成功回复、当前状态、错误和最终预测 | `checkpoints.jsonl` 每个 idx + sample_id 保存最新状态、预测和错误 |
| 中间结果 | 不单独导出逐轮审计、中间预测和重复过程文件 | 不保存原始回复、尝试历史、票数明细和聚合审计 |
| 最终结果 | `predictions.jsonl`、`statuses.jsonl` | 同名文件；预测仅含 idx、sentence、prediction，状态另含 has_errors |
| 保存时机 | 每个 Stage 返回后，原子替换当前断点，再更新预测与状态文件 | 完整 sample 返回后原子保存断点；本句采样结束后聚合并更新预测和状态 |
| resume 行为 | 跳过已成功 Stage；从首个未成功 Stage 继续 | 跳过成功 sample；失败或未执行 sample 从 Stage 1 重跑，同一 sample_id 最多贡献一票 |
| 中断影响 | 未提交断点的 Stage 可能重发 | 尚未提交当前断点的 sample 可能从 Stage 1 重发 |

独立反思与采样根目录均只保存 `manifest.json` 和 `input_snapshot.json`，不生成 cohort、summary 和成本统计。混合 variant=all 的统计只覆盖证据组，退出状态仍考虑反思错误。反思恢复检查当前提示词版本，只读取新格式 checkpoints.jsonl，不兼容或转换旧提示词运行／旧日志；旧运行需新建 run-id。采样只读取当前采样版本、当前投票版本、schema_version=2 快照和 checkpoints，恢复及离线重聚合沿用冻结的 IoU 门槛；旧采样运行需新建 run-id，不读取或转换旧尝试日志。采样允许部分 sample 失败后输出合法预测，但运行仍标为 `completed_with_errors`，CLI 返回 1。

## 6. 对应实现位置与版本

| 内容 | 源码位置 |
| --- | --- |
| 参数入口、模式分发与反思调度 | [runner.py](E:/research/extractor/extractor-1030/code/trf_interaction/runner.py) |
| 证据来源校验及公共输入检查 | [sources.py](E:/research/extractor/extractor-1030/code/trf_interaction/sources.py) |
| 独立反思来源加载与调度 | [reflection_runner.py](E:/research/extractor/extractor-1030/code/trf_interaction/reflection_runner.py) |
| 共用 Stage 3 边界说明 | [skill_prompts.py](E:/research/extractor/extractor-1030/code/common/skill_prompts.py) |
| 反思提示词构建 | [core.py](E:/research/extractor/extractor-1030/code/trf_interaction/core.py)，`build_reflection_prompts()` |
| 反思单步请求与解析 | [AskQwen_interaction.py](E:/research/extractor/extractor-1030/code/trf_interaction/AskQwen_interaction.py) |
| 反思当前断点、成功历史恢复与最终输出 | [reflection.py](E:/research/extractor/extractor-1030/code/trf_interaction/reflection.py)，`ReflectionState` |
| 独立采样输入、调度与完整 sample 恢复 | [sampling_runner.py](E:/research/extractor/extractor-1030/code/trf_interaction/sampling_runner.py) |
| 单个独立三阶段对话 | [AskQwen_trf.py](E:/research/extractor/extractor-1030/code/trf_inference/AskQwen_trf.py)，`run_conversation()` |
| 当前上游原始 Stage 1 模板 | [skill_prompts.py](E:/research/extractor/extractor-1030/code/common/skill_prompts.py) |
| 当前上游原始 Stage 2、3 模板 | [TRF core.py](E:/research/extractor/extractor-1030/code/trf_inference/core.py)，`build_prompts()` |
| 公共 Stage 3 解析 | [skill_spans.py](E:/research/extractor/extractor-1030/code/common/skill_spans.py) |
| 共识、完整答案平票与基线兜底 | [voting.py](E:/research/extractor/extractor-1030/code/trf_interaction/voting.py)，复用 [consensus.py](E:/research/extractor/extractor-1030/code/self_annotator/consensus.py) 和 [hard_span_matcher.py](E:/research/extractor/extractor-1030/code/self_annotator/hard_span_matcher.py) |

本文核对的反思提示词版本为 `skill-trf-interaction-v6-boundary-guidance`；当前上游 TRF 模板版本为 `skill-trf-three-stage-v4-boundary-guidance`；采样版本为 `skill-trf-multi-sample-v2-stage3-boundaries`；新投票版本为 `skill-trf-half-consensus-fallback-v4-iou`；公共解析器版本为 `skill-trf-stage3-mojibake-v1`。
