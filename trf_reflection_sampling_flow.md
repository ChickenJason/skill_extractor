# TRF 自我反思与多次独立采样：流程、Stage 输入输出与提示词

本文说明 `code/trf_interaction` 中的 `self_reflection` 和 `multi_sample`。

## 1. 两种模式的区别

| 对比项 | 自我反思 `self_reflection` | 多次独立采样 `multi_sample` |
| --- | --- | --- |
| 目的 | 根据各阶段最新判断复核技能、TRF 与边界 | 对同一句子独立生成多个答案，再进行共识聚合 |
| 起点 | 由基线模型回复初始化工作区 | 来源中保存的 user 提示词，三个阶段按原文冻结，每个 sample 从空对话开始 |
| 历史范围 | 各阶段最多一份可解析结果，每次请求固定三条消息 | 仅当前 sample 内已完成的阶段 |
| 示例与 TRF | 每题的 system 前缀固定包含示例及其 TRF | 原始 Stage 2 提示词中已包含示例及其 TRF，原样复用 |
| 次数 | 额外反思 R 轮；默认 1，允许 0 | 完整独立采样 N 次；默认 5，任意正整数 |
| 每句计划新增调用 | `3R`，不含第 0 轮 | `3N`，不把来源答案计作一次采样 |
| 温度 | 继承 TRF 来源配置 | 默认 0.7，支持 `--temperature` 覆盖 |
| 最终预测 | 第 R 轮 Stage 3；R=0 时使用基线 | 跨度共识 → 完整答案投票兜底 → 合法基线兜底 |
| 恢复单位 | 单个 Stage | 完整三阶段 sample |

两种模式都复用已检索的示例，默认串行。`-Workers 4`（Python 为 `--workers 4`）允许最多四个请求并发。独立反思按 `(group, idx)` 调度，单个任务逐阶段保存再继续。多次采样按 `(idx, sample_id)` 调度，同一句的不同采样可以并行。

**阅读约定：**`U` 是 user 提示词，`A` 是 assistant 原始回复，`H` 是已成功完成的对话历史。后文“期望输出”描述提示词要求；“程序输出”描述实际解析和保存的结果。示例 JSON 仅说明格式，不代表真实实验结果。

## 2. 自我反思流程

### 2.1 每句总流程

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

每个阶段各调用一次模型。请求异常和 Stage 2、3 的格式错误都只中止当前题，其他题继续。Stage 1 返回无法解析的文本时保留上次有效初判，没有则省略。即使本轮没有找到技能，仍按既定轮数执行。

范围 `all` 选择 TRF 已完成的句子。`disagree` 只选择两分支均已完成且基线跨度不同的句子。`both` 分别运行两组。Helpfulness 的预测只用于分歧筛选。独立全量反思无需 Helpfulness。

### 2.2 每个 Stage 的实际输入与输出

每次请求包含固定前缀 P、工作区 W、当前任务 T 三条消息。程序从基线初始化 W，每次只更新当前阶段对应的一行。Stage 2 和 Stage 3 直接复用解析结果。下表假设每阶段均有可解析结果。

| 下一请求 | W 的 stage1 | W 的 stage2 | W 的 stage3 |
| --- | --- | --- | --- |
| 第 1 轮 Stage 1 | 基线初判 | 基线目标 TRF | 基线标注 |
| 第 1 轮 Stage 2 | 第 1 轮初判 | 基线目标 TRF | 基线标注 |
| 第 1 轮 Stage 3 | 第 1 轮初判 | 第 1 轮目标 TRF | 基线标注 |
| 第 2 轮 Stage 1 | 第 1 轮初判 | 第 1 轮目标 TRF | 第 1 轮标注 |

基线和已提交的反思回复保存在本地。历史提示词、无效分析文字和字符偏移数组不会进入 W。每个阶段最多保留一份最新有效结果，单项长度仍可变化。无示例时 P 显示 `No examples are available.`，Stage 2 仍复核目标句，允许返回 `{"trfs":[]}`。

### 2.3 一轮反思的实际提示词

下面的例句用于展示消息格式。P 和 T 由提示词构造函数生成。W 展示第 1 轮 Stage 3 调用前的示意结果。

**第 1 条消息，system 固定前缀 P**

```text
Self-reflection. Update your judgments from the latest structured results in the workspace; do not review a full preceding conversation. Skill is the only label. The examples contain vector-matched TRFs. Treat them as fallible retrieval cues for Skill extraction.
Example 1: "Query data using SQL ."
TRFs: ["database", "query"]
Target sentence: "Use SQL ."
```

**第 2 条消息，user 工作区 W**

```text
stage1: {"has_skill": true, "skills": ["SQL"]}
stage2: {"trfs": ["database", "query"]}
stage3: {"annotated_sentence": "Use SQL ."}
```

**第 3 条消息，user 当前任务 T**

每次只选下面一个任务。后续轮次更新轮号，示例和目标句始终留在前缀中。

Stage 1

```text
Self-reflection round 1.
Reassess possible Skill terms in the target; check for omissions and non-skill text previously included.
Return only JSON with exactly has_skill (boolean) and skills (string array). has_skill must equal whether skills is nonempty; no skills: {"has_skill":false,"skills":[]}. No explanation.
```

Stage 2

```text
Self-reflection round 1.
Using this round's Stage 1 assessment and the fixed examples, reassess relevant TRFs for the target sentence. Reconsider earlier cues, remove irrelevant ones and check for omissions.
Return only JSON with exactly trfs (array of nonblank strings), e.g. {"trfs":["term"]}; use {"trfs":[]} if none. No explanation.
```

Stage 3

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience, proficiency, and job requirements. Use these cues together with the sentence context to distinguish peripheral wording from the skill concept itself. Retain words needed to specify the skill's object, domain, tool, or method; exclude wording that only describes experience, degree of proficiency, or requirements. For example, in experience in project planning, mark project planning. TRFs are auxiliary cues, not verified skill boundaries.
Self-reflection round 1.
Using this round's Stage 1 assessment and the target TRFs in the workspace, recheck missing skills, incorrect labels and span boundaries.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case; removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

示例返回 `{"annotated_sentence":"Use <skill>SQL</skill> ."}` 后，公共解析器得到 `{"has_skill":true,"spans":[{"start":4,"end":7,"text":"SQL"}]}`。只有最后一轮会发布预测。若尚有下一轮，W 中的 stage3 只更新为带标签句子。

## 3. 多次独立采样流程

### 3.1 每句总流程

```mermaid
flowchart TD
    SRC["TRF 来源快照<br/>目标句 + 原始三个 user 提示词<br/>Stage 2 已含冻结示例与 TRF"] --> FREEZE["核对模板与快照哈希<br/>保存实际提示词快照，来源文件不变"]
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
    GOOD --> SAVE["完整 sample 返回后追加一行增量断点<br/>保存 sample_id、状态、预测或错误"]
    BAD --> SAVE
    SAVE --> MORE{"还有未尝试的 sample 位置？"}
    MORE -->|是| NEXT["sample_id = sample_id + 1"]
    NEXT --> RESET
    MORE -->|否| VOTE["汇总每个 sample_id 的最新结果<br/>跨度共识与完整答案投票<br/>无需额外模型调用"]
    VOTE --> FINAL["保存最终 prediction 与状态"]
```

图中展示默认串行执行的情况。每个 sample 使用相同的冻结 user 提示词、示例顺序、模型与生成配置。并发时按原 sample_id 写回结果，某个 sample 失败后仍继续其余 sample 和其余句子。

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

**实际调用以当前运行的 `input_snapshot.json` 为准。** 新建 `multi_sample` 时校验基线 `prompts/records.json`，逐字复制三个阶段的提示词。恢复前核对模板与冻结记录的 SHA-256。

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

独立采样在原 Stage 2 的 user 提示词中展示示例，模型同时收到本 sample 的 Stage 1 问答。自我反思把这些示例固定在 system 前缀中，Stage 2 任务只要求复核目标 TRF 并输出规定格式。

**Stage 3：原句技能跨度标注**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience, proficiency, and job requirements. Use these cues together with the sentence context to distinguish peripheral wording from the skill concept itself. Retain words needed to specify the skill's object, domain, tool, or method; exclude wording that only describes experience, degree of proficiency, or requirements. For example, in experience in project planning, mark project planning. TRFs are auxiliary cues, not verified skill boundaries.
Using the earlier Skill-term assessment and inferred TRFs, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No explicit skill ."}.
Target sentence: {target_sentence_json}
```

Stage 3 不会在新 user 文本中重新粘贴模型生成的技能列表和 TRF 列表；它通过前面的 A1、A2 读取这些判断。Stage 2 的原示例也保留在同一 sample 的历史中。

### 3.4 采样完成后的聚合流程

以下投票与聚合过程完全离线。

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

有合法 sample 但共识不足时，输出完整答案投票结果。恢复与离线重新聚合只接受当前格式的采样断点。重新聚合使用新目录，不改变来源文件。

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

公共解析器要求标签平衡、非空、非嵌套、非重叠，并核对原句。仅对源码白名单内的有限乱码替换允许投影回原句，要求长度不变、技能标签内文本不变。两个模式都不另存 reconstruction 审计。

自我反思只把字段一致的 Stage 1 初判写入工作区，Stage 2 的 `trfs` 校验必须通过才能进入 Stage 3。独立采样保留原有的 Stage 1、2 文本处理方式。两个模式均不会因初判无技能而提前结束，预测都来自通过解析的 Stage 3。

## 5. 保存与恢复

创建新运行时冻结来源、配置、提示词与样本计划。正式输出位于 `output/trf_interaction/<run-id>/`，新 run-id 不允许覆盖已有目录。独立反思和混合反思均使用当前格式的基线。恢复前先核对模板与冻结输入，再读取断点，仅为待执行的题目重建一次 W。若保存了上游清单，还会核对模型服务提供方。

两种模式共用[运行与结果校验](code/common/run_contract.py)。启动时校验上游实际使用的结果文件。恢复时，完整断点和每条增量日志的 `checkpoint_sha256` 都必须与当前运行、分组和记录内容匹配。混合运行还要通过所有证据组的日志校验，之后才会改写断点、发布结果和清理日志。

| 内容 | 自我反思 | 多次独立采样 |
| --- | --- | --- |
| 组目录 | `self_reflection_all/` 或 `self_reflection_disagree/` | `multi_sample_all/` |
| 提示词快照 | `input_snapshot.json` 保存基线历史、固定前缀和各轮任务 | `input_snapshot.json` 保存每句实际三个提示词（Stage 3 已补充说明）和基线，供所有 sample 复用 |
| 当前断点 | `checkpoints.jsonl` 每句保存成功回复、已提交的 Stage 3 任务、状态、错误和最终预测 | `checkpoints.jsonl` 每个 idx + sample_id 保存最新状态、预测和错误 |
| 中间结果 | 不单独导出逐轮审计、中间预测和重复过程文件 | 不保存原始回复、尝试历史、票数明细和聚合审计 |
| 最终结果 | `predictions.jsonl`、`statuses.jsonl` | 同名文件；预测仅含 idx、sentence、prediction，状态另含 has_errors |
| 增量保存 | 每个 Stage 返回后追加一条结果。成功阶段同时保存用量，Stage 2 同时保存下一阶段任务 | 每个 sample 返回后追加该位置的结果。本句采样结束后聚合一次 |
| resume 行为 | 跳过已成功 Stage；从首个未成功 Stage 继续 | 跳过成功 sample；失败或未执行 sample 从 Stage 1 重跑，同一 sample_id 最多贡献一票 |
| 中断影响 | 未提交断点的 Stage 可能重发 | 尚未提交当前断点的 sample 可能从 Stage 1 重发 |

**运行中请保留根目录的 `checkpoint_updates.jsonl`、`manifest.json`、`input_snapshot.json` 和各组断点。** 主线程追加的每一行都立即同步到磁盘。用原 run-id 加 `-Resume` 时，程序重放完整记录，忽略结尾未换行的残片。恢复、正常结束或可安全保存的 Ctrl+C 会合并日志并统一刷新结果。中途进度以终端和增量日志为准。离线重新聚合可以读取未合并的采样日志，源目录保持不变。

反思每个成功阶段的用量写入 manifest。混合模式下反思用量单列在 `reflection_usage`，证据组的统计保留在 summary 中。采样使用冻结的 IoU 门槛。部分 sample 失败时仍可产生合法预测，运行状态为 `completed_with_errors`，CLI 返回 1。

### 离线验证记录

用同一批 20 句测试输入和固定模拟回复对比修改前后。反思每句两轮，采样每句五次。下表统计从初始化到正常结束的文件写入次数，预测与状态分别计数。

| 运行 | 完整断点，修改前 → 后 | 每个结果文件，修改前 → 后 | 新增日志条数 |
| --- | ---: | ---: | ---: |
| TRF 反思 | 121 → 2 | 121 → 2 | 120 |
| Helpfulness 反思 | 121 → 2 | 121 → 2 | 120 |
| TRF 采样 | 102 → 2 | 21 → 2 | 100 |
| Helpfulness 采样 | 101 → 2 | 21 → 2 | 100 |

当前回归测试在临时目录生成实验，覆盖运行中断、尾行残片、增量日志合并和从失败位置恢复。

## 6. 对应实现位置

| 内容 | 源码位置 |
| --- | --- |
| 参数入口、模式分发与反思调度 | [runner.py](E:/research/extractor/extractor-1030/code/trf_interaction/runner.py) |
| 证据来源校验及公共输入检查 | [sources.py](E:/research/extractor/extractor-1030/code/trf_interaction/sources.py) |
| 独立反思来源加载与调度 | [reflection_runner.py](E:/research/extractor/extractor-1030/code/trf_interaction/reflection_runner.py) |
| 共用 Stage 3 边界说明 | [skill_prompts.py](E:/research/extractor/extractor-1030/code/common/skill_prompts.py) |
| 反思前缀与阶段任务 | [core.py](code/trf_interaction/core.py) |
| 证据交互请求与解析 | [AskQwen_interaction.py](code/trf_interaction/AskQwen_interaction.py) |
| 增量日志与反思阶段恢复 | [checkpoint_log.py](code/common/checkpoint_log.py)、[reflection_checkpoints.py](code/common/reflection_checkpoints.py) |
| 工作区增量更新、阶段推进与断点恢复 | [reflection_state.py](code/common/reflection_state.py) |
| TRF 校验、组初始化与预测保存 | [reflection.py](code/trf_interaction/reflection.py) |
| TRF 和 Helpfulness 独立反思的逐阶段调度 | [reflection_executor.py](code/common/reflection_executor.py) 的 `execute_reflections()` |
| 混合运行中反思组的串行执行 | [reflection_runner.py](code/trf_interaction/reflection_runner.py) 的 `run_mixed_reflections()` |
| TRF 采样输入 | [sampling_runner.py](code/trf_interaction/sampling_runner.py) |
| 两个分支共用的采样准备、断点恢复与重聚合 | [sampling.py](code/trf_interaction/sampling.py) |
| 采样输入、调度与结果保存 | [sampling_lifecycle.py](code/common/sampling_lifecycle.py) |
| 单个独立三阶段对话 | [AskQwen_trf.py](E:/research/extractor/extractor-1030/code/trf_inference/AskQwen_trf.py)，`run_conversation()` |
| 当前上游原始 Stage 1 模板 | [skill_prompts.py](E:/research/extractor/extractor-1030/code/common/skill_prompts.py) |
| 当前上游原始 Stage 2、3 模板 | [TRF core.py](E:/research/extractor/extractor-1030/code/trf_inference/core.py)，`build_prompts()` |
| 公共 Stage 3 解析 | [skill_spans.py](E:/research/extractor/extractor-1030/code/common/skill_spans.py) |
| 共识、完整答案平票与基线兜底 | [voting.py](E:/research/extractor/extractor-1030/code/trf_interaction/voting.py)，复用 [consensus.py](E:/research/extractor/extractor-1030/code/self_annotator/consensus.py) 和 [hard_span_matcher.py](E:/research/extractor/extractor-1030/code/self_annotator/hard_span_matcher.py) |
