# extractor-1030：基于 PDR 工作区机制的自我反思修改计划

日期：2026-12-04。状态：**设计计划，尚未实现**。

目标模块：`code/helpfulness_interaction/` 中的 `self_reflection`。本文单独规划自我反思的跨轮上下文改造，与同目录的 `PDR-修改计划.md` 并列，不替代该文件。本文只交付设计，不修改执行代码，不启动模型调用。

## 1. 目标、方法定位与首版范围

当前自我反思只有一条连续对话链：从已有 Helpfulness 基线出发，每轮执行 Stage 1 → Stage 2 → Stage 3，下一轮继承全部历史。它不涉及同时生成五份答案。随着轮数增加，历史里的示例、评分理由和旧答案会反复进入请求。

本计划借鉴 Parallel–Distill–Refine（PDR）的有界工作区思想，将跨轮信息改为：

> **最新完整答案 A + 紧凑工作区 C → 一轮完整三阶段反思 → 更新答案 A → 重建工作区 C → 下一轮。**

首版保持单链，不新增候选分支、候选投票或并行讨论。方法名称建议使用“工作区自我反思”或“PDR-inspired sequential refinement with a compact workspace”，不称为完整复现并行 PDR。

原论文讨论单候选 Sequential Refinement（SR）、带局部错误分析笔记的 SR 变体，以及通过轮间工作区传递信息的 PDR；本文的结构化状态、三阶段技能抽取与具体预算属于本项目适配。[原论文 §3.1–3.2，v1](https://arxiv.org/html/2510.01123v1#S3.SS2)

首版的边界如下：

- 保留每轮三个阶段、固定示例数量和顺序、示例评分与理由、公共跨度解析器。
- 只改变跨轮历史的组织方式；不同时做轮内示例去重、取消理由、减少示例、自动提前停止或更换模型。
- 旧的完整历史反思继续作为默认行为和对照，已有运行按原协议恢复。
- 新增“仅上一轮答案”的低成本对照，检验模型蒸馏是否真的有额外价值。
- 不预先承诺更快或更准确。额外蒸馏有成本，摘要也可能遗失重要信息。

## 2. 三种上下文策略

在 `--variant self_reflection` 内增加上下文策略，不把自我反思改成五候选采样。

| 策略 | 下一轮看到的跨轮信息 | 轮间新增模型调用 | 用途 |
|---|---|---|---|
| `full` | 基线及全部历史对话 | 无 | 旧实现，默认及主对照 |
| `latest_answer` | 上一轮完整答案 A | 无 | 检验简单截断历史是否已经足够 |
| `workspace` | 上一轮完整答案 A + 当前工作区 C | 每次开始下一轮前一次蒸馏 | 本计划主方案 |

三种策略使用同一来源、查询选择、反思轮数、模型、反思温度、固定示例和结果评估口径。`latest_answer` 与 `workspace` 共用相同的新轮提示模板，差别仅在于有无工作区块及其使用说明。

`full` 的旧提示与消息构造不改。不能为了让新旧模板逐字一致而改变旧方法。

## 3. 信息流与调用预算

记 x 为固定输入（目标句、规则、示例及伪标注）；A0 为已有基线答案；Ar 为第 r 轮最终解析答案；Cr 为供第 r+1 轮使用的工作区；R 为追加反思轮数。

```mermaid
flowchart TD
    X["固定输入 x：目标句、规则、示例"]
    B["已有基线 A0 与实际三阶段记录"] --> D0["D0：构建工作区 C0"]
    X --> D0
    D0 --> R1["新对话：反思第 1 轮 S1 → S2 → S3"]
    B --> R1
    X --> R1
    R1 --> A1["程序保存完整答案 A1"]
    A1 --> D1["D1：结合 C0 与本轮结果，重建 C1"]
    D0 --> D1
    D1 --> R2["新对话：反思第 2 轮 S1 → S2 → S3"]
    A1 --> R2
    X --> R2
    R2 --> A2["程序保存完整答案 A2"]
    A2 --> D2["D2：结合 C1 与本轮结果，重建 C2"]
    D1 --> D2
    D2 --> R3["新对话：反思第 3 轮 S1 → S2 → S3"]
    A2 --> R3
    X --> R3
    R3 --> Y["最终答案 A3；不再蒸馏"]
```

图中基线进入第一轮的内容仅为 A0，基线原始回复只供 D0 使用；各轮原始回复供紧随该轮的蒸馏使用，不沿箭头传成累积对话。

### 3.1 精确执行顺序

R>0 时：

1. 读取已有基线，不重新请求基线；通过 D0 得到 C0。
2. 第 r 轮从空消息列表开始，读取 x、A(r-1) 和 C(r-1)，执行三个阶段。
3. Stage 3 成功后，程序保存 Ar。
4. 若 r<R，执行 Dr，产生新的 Cr，替换模型下一轮看到的旧工作区。
5. 若 r=R，直接发布 Ar，不生成 CR。

旧工作区和旧回复可以保留在本地检查点中用于恢复、核查，但构造请求时只选择当前轮需要的部分。**本地保存历史与把历史发送给模型是两件事。**

### 3.2 调用数

以下均以已有基线为起点，统计完整成功执行的逻辑调用，不含网络重试与恢复重发：

| 策略 | 追加 R 轮 | R=1 | R=3 |
|---|---:|---:|---:|
| full | 3R | 3 | 9 |
| latest_answer | 3R | 3 | 9 |
| workspace | 3R + R = 4R | 4 | 12 |

workspace 的 R 次蒸馏包括初始化 D0 和轮间 D1…D(R-1)。若从零生成基线，三种方法都另加基线的 3 次调用，并在报告中分开列出。

R=0 时三种策略均直接导出来源结果，不读取反思历史、不创建工作区、不访问凭据或网络。无技能是合法答案，R>0 时仍执行指定轮数，不触发提前停止。

### 3.3 预期节省来自哪里

新方案使每轮模型可见输入由“固定输入 + 最新答案 + 有界笔记 + 本轮对话”组成，不随已完成轮数堆积旧对话。答案大小仍受目标句长度影响，固定示例也有成本，不能把整个请求都宣称为 1024 tokens。

原方法累计发送的历史在各轮输出长度近似稳定时可能呈二次增长；新方法主要随轮数线性增长。这是信息流分析，不是实际延迟结论。模型输出长度、缓存命中、排队、重试都会影响测得的时间。

## 4. 输入与状态：精确答案和摘要分开保存

### 4.1 固定输入 x

冻结目标句原文、任务规则、全部示例及伪标注、示例编号映射、新轮提示模板、蒸馏模板及生成配置。示例数量从输入读取，当前数据即使为 16 个，也不能在解析器中硬编码。

示例正文不装进每份工作区；每轮 Stage 2/3 仍按当前反思规则提供原有示例。本版保留轮内重复呈现方式，用于隔离“跨轮历史压缩”这一变化。

### 4.2 完整答案 Ar

由公共 Stage 3 解析器得到的 `has_skill` 与 `spans` 构成。跨度必须保留 start、end、text，按原解析器的字符位置约定处理。

- 程序直接保存和传递完整答案，不让蒸馏模型重新输出或删改答案。
- 同一词在不同位置是不同跨度，不能只按文本合并。
- Ar 不受摘要生成预算限制；不能为压缩而截掉某些技能。
- 正式 `predictions.jsonl` 只在第 R 轮成功后发布最终答案；内部 `latest_prediction` 与正式预测分离。

程序比较 A(r-1) 和 Ar，确定性地产生新增、删除跨度及稳定的 change_id。边界变化可以表示为一项删除加一项新增，不由程序猜测其语义正确性。

### 4.3 紧凑工作区 Cr

工作区是待检查的判断和提示，不是经过外部验证的事实。建议首版使用以下三个字段：

| 字段 | 子项结构 | 语义与限制 |
|---|---|---|
| `open_checks` | `spans: [{start,end,text}]`、`question: string` | 尚未解决的遗漏、误判或边界问题；可以引用目标句中的新位置，但只能作为待检查提议 |
| `decision_notes` | `change_id: string`、`note: string` | 解释本轮真实发生的答案变化；change_id 必须来自程序给出的当前差异列表；解释仍是模型判断 |
| `example_cautions` | `example_id: integer`、`note: string` | 与下一轮判断有关的示例警示，引用固定示例 ID，不复制全文 |

合法的空工作区示例：

```json
{
  "open_checks": [],
  "decision_notes": [],
  "example_cautions": []
}
```

首版建议分别最多 6、4、4 个子项，作为版本化协议固定；摘要 token 预算另行控制。初始化 D0 没有轮间答案变化，`decision_notes` 必须为空。后续旧的变化说明不直接累加：仍需处理的问题转写为 `open_checks`，已失效判断删除。

对 `spans` 校验整数位置、边界和 `target[start:end] == text`；对 change_id 与 example_id 校验存在性和所属范围；检查顶层字段、类型、数组上限和非空字符串。允许全局问题使用空 spans 数组。

这些检查只能确认结构与引用合法，不能证明摘要的语义判断正确。摘要中声称“已确认正确”、捏造旧轮原因或遗漏关键问题，仍需人工抽查或专门评估。

## 5. 蒸馏输入、提示词与预算

### 5.1 初始化 D0

新运行读取来源成功三阶段的实际记录。D0 的模型输入投影为：

- 原题、任务规则和固定示例，各提供一份。
- 完整基线预测 A0。
- 来源 Stage 1/2/3 的成功回复文本。
- 空的旧工作区与空的轮间差异列表。

不把来源六条消息中的整套 user 提示再次全部重放。原始来源记录用于输入提取和必要校验，实际 D0 提示单独冻结。这是本项目的信息筛选选择，不声称保留全部原始提示措辞。

### 5.2 后续 Dr

只读取 x、A(r-1)、Ar、当前答案差异、上一份工作区 C(r-1) 和第 r 轮的三阶段成功回复。不读取第 0…r-1 轮的完整回复列表。

这使压缩调用本身也避免无限增长。其输入允许包含本轮完整评分理由，以判断应保留哪些示例警示；压缩输出不要求复述所有评分。

### 5.3 蒸馏提示词骨架

```text
Build a compact workspace for the next round of Skill extraction.

You receive the target, fixed examples with pseudo-labels,
the previous workspace, the latest round outputs, exact predictions,
and a program-computed list of answer changes.

All predictions, ratings, pseudo-labels, and old notes are unverified.
The exact latest prediction is stored separately; do not rewrite it.
Keep unresolved questions and useful example cautions.
Retire stale or contradicted notes. Do not concatenate old notes.
Do not invent a historical rationale or claim that a change is correct.

For decision_notes, use only supplied current change IDs.
For example_cautions, use only supplied example IDs.
Any proposed target span must match the target exactly and remains a hypothesis.
Empty arrays are valid. Do not invent a problem merely to fill the workspace.

Return only the specified JSON object within the workspace budget.

{FROZEN_RULES_AND_EXAMPLES}
{PREVIOUS_WORKSPACE_OR_EMPTY}
{PREVIOUS_AND_LATEST_PREDICTIONS}
{CURRENT_CHANGE_LIST}
{LATEST_ROUND_RESPONSES}

Target sentence:
{TARGET_SENTENCE_JSON}
```

### 5.4 工作区预算与失败处理

建议默认蒸馏生成预算 1024 tokens、蒸馏温度 0.0；开发集可比较 512 与 1024。数值是拟定项目配置，不是原论文统一默认值。

- 为蒸馏单独传入生成上限，不占用三阶段反思的输出上限配置。
- 校验后保存原始 JSON 文本，并将该文本直接作为下一轮工作区，避免再扩写成长提示。
- finish_reason 表示截断、JSON 不完整、字段错误或非法引用时，记录失败，不进入下一轮。
- 不自动增加摘要预算、不追加摘要修复调用、不静默回退到完整历史。
- 明确区分 API 生成上限、可见 JSON token 数、隐藏推理 token 和整条请求输入长度。只有匹配模型的 tokenizer 或可靠 usage 能支持相应计数；字符数不得冒充 token 数。
- 不向摘要预算内塞入完整答案 A 或示例正文来掩盖实际输入成本。

## 6. 每轮三阶段反思如何修改

### 6.1 Stage 1：新会话中的重新初判

第一条 user 消息包含上一轮完整答案、当前工作区（latest_answer 不含该块）、反思任务与目标句：

```text
Review the previous Skill extraction against the original target.
Check omissions, non-skill text, and span boundaries.

Previous prediction (unverified):
{EXACT_PREVIOUS_PREDICTION}

Workspace (unverified; workspace strategy only):
{VALIDATED_WORKSPACE_JSON}

You may retain, reject, or add Skill terms.
Repetition across rounds is not evidence of correctness.
An empty previous prediction does not remove the need to inspect the target.

Return only JSON with exactly has_skill and skills.
Do not provide an explanation.

Target sentence:
{TARGET_SENTENCE_JSON}
```

沿用现有非审计反思路径：保留 Stage 1 回复为本轮上下文，不新增强制 Stage 1 JSON 解析失败门槛。无技能也继续 Stage 2/3。

### 6.2 Stage 2：重新评估原有全部示例

使用本轮 Stage 1 回复重新评分。保留固定示例、伪标注警示、1–5 分和简短理由的要求；所有示例 ID 必须恰好出现一次。既不继承上一轮评分，也不把工作区警示当成已经验证的评分结论。

### 6.3 Stage 3：使用本轮评分完成抽取

成功解析本轮评分后，使用现有反思提示构造逻辑生成实际 Stage 3 提示。输出仍为单字段 `annotated_sentence`，经过现有跨度与重建校验得到 Ar。

新轮的请求消息数为 1、3、5。A 和 C 进入本轮第一条消息，随本轮历史自然传到 Stage 2/3；不额外拼接旧轮原始对话。

## 7. 来源、参数与兼容约定

### 7.1 来源与查询选择

沿用 `--helpfulness-run`、`scope=all`、按 idx 排序后应用 limit，再判断来源状态的顺序。首版只对来源 complete 的查询执行反思，其他查询沿用 `skipped_source_invalid` 与来源预测，不通过重新生成基线补齐。

R>0 时复用当前反思来源读取逻辑或其等价投影，读取实际对话和固定示例。latest_answer 为控制信息访问范围，不向模型发送来源回复。来源 complete 但缺少执行必需字段时明确报输入错误，不静默改成跳过。

新运行检查实际需要的字段、基线跨度和示例引用。任务开始前冻结输入，恢复不重新读取来源内容，也不依赖来源目录存在。

### 7.2 拟新增接口

下列参数及命令都是设计接口，当前不能视为已实现。

| Python 参数 | PowerShell 参数 | 设计行为 |
|---|---|---|
| `--variant self_reflection` | `-Variant self_reflection` | 继续使用现有反思入口 |
| `--reflection-context` | `-ReflectionContext` | full / latest_answer / workspace；新运行省略为 full |
| `--reflection-rounds` | `-ReflectionRounds` | 沿用默认 1、允许 0；三轮实验显式传 3 |
| `--workspace-max-tokens` | `-WorkspaceMaxTokens` | workspace 默认 1024，正整数，只控制蒸馏 |
| `--workspace-temperature` | `-WorkspaceTemperature` | workspace 默认 0.0，有限非负数 |
| `--model`、`--max-tokens` | `-Model`、`-MaxTokens` | 延续来源继承与显式覆盖；max-tokens 作用于反思三阶段 |
| `--resume` | `-Resume` | 按本次 manifest 的策略精确恢复 |

反思生成温度继续继承来源；不重新解释现有仅用于采样的 `--temperature`。蒸馏与反思使用同一模型和 provider。首版不引入独立候选数、worker 数或多模型路由。

参数解析保留 None，创建新运行时才解析默认值。恢复时省略参数表示采用冻结值；显式冲突报错。旧 manifest 缺少 reflection_context 时解释为 full。

workspace 专用参数在 full、latest_answer、multi_sample 中拒绝；三种反思策略仍拒绝 samples、iou-threshold、reaggregate-from 和通用 temperature。若日后合入完整 pdr 模式，其候选参数也不能误入本方案。R=0 的 workspace 预算可冻结但不触发调用。

### 7.3 示意命令

```powershell
python -B .\code\helpfulness_interaction\runner.py `
  --run-id Helpfulness-reflection-workspace-r3 `
  --variant self_reflection `
  --reflection-context workspace `
  --helpfulness-run output/helpfulness_inference/Helpfulness-1115-f1 `
  --reflection-rounds 3 `
  --workspace-max-tokens 1024
```

仅答案对照使用新的 run-id，并把 reflection-context 改为 latest_answer，去掉 workspace 专用参数。旧完整历史对照使用 full 或省略该参数。已有 full 运行不得通过 resume 转换为新策略。

## 8. 状态机、断点与失败规则

### 8.1 明确下一步动作

workspace 的成功阶段序列为：

```text
D0 → R1.S1 → R1.S2 → R1.S3 → D1 → R2.S1 → R2.S2 → R2.S3
   → D2 → R3.S1 → R3.S2 → R3.S3 → complete
```

latest_answer 序列仅包含各轮 S1/S2/S3。不能沿用旧实现“只用回复数除以 3 推断全部进度”的方法来解释包含蒸馏的新检查点。

每个动作采用稳定标识，例如 `distill:0`、`round:2:stage2`，记录已提交状态和可推导的 next_action。加载时核对动作依赖，防止出现没有工作区却进入下一轮的状态。

### 8.2 保存内容与提交顺序

| 状态块 | 需保存的内容 |
|---|---|
| query | idx、策略、状态、错误、latest_prediction、正式 final_prediction、next_action |
| distillations | D0…D(R-1) 的实际提示或等价冻结输入、原始 JSON、已校验工作区、预算与调用统计 |
| rounds | 各轮实际 Stage 1 提示、成功回复、解析评分、实际 Stage 3 提示、解析答案、答案差异、调用统计 |

每个成功阶段原子提交之后，才允许进入依赖它的下一个阶段。尤其是：

- Stage 2 回复、解析评分和动态 Stage 3 提示在一次提交中保存。
- Stage 3 的完整 Ar 与该阶段完成状态一起提交；随后才允许调用 Dr。
- Dr 的校验结果、原始工作区 JSON 和其生成配置一起提交；随后才创建下一轮会话。
- 先提交检查点，再更新派生 predictions/statuses；两者之间中断可以从检查点重建输出。

恢复跳过已提交成功动作，不重新摘要已有工作区、不重新解析成功评分以构建不同提示。远端已完成但本地尚未提交时仍可能重发，不承诺远端 exactly-once。

完整旧轮记录可存在本地，但必须由独立的请求构造函数选择当前轮状态，禁止直接把持久化的所有 rounds 拼成 messages。

### 8.3 失败规则

请求失败、摘要非法或 Stage 2/3 解析失败时，停止本题后续动作，保留先前成功状态，继续其他题。最终预测为 null；恢复从该失败动作重试。

不回退到基线、上一轮答案、旧工作区或完整历史，不通过临时省略摘要来继续。合法空工作区不属于失败；空答案不等于请求失败。存在反思失败的运行沿用 completed_with_errors 和非零退出码；来源无效而按协议跳过的查询不因此增加运行错误。

保留现有客户端有界网络重试，不再叠加额外重试层。错误信息脱敏。

### 8.4 输出与版本

```text
output/helpfulness_interaction/<run-id>/
  manifest.json
  input_snapshot.json
  self_reflection_workspace_all/     # workspace 策略
    checkpoints.jsonl
    predictions.jsonl
    statuses.jsonl
```

latest_answer 使用 `self_reflection_latest_answer_all/`；full 保持 `self_reflection_all/`。每次运行只有自己的策略组目录，不混合三种结果。

新策略冻结上下文策略、轮数、提示版本、工作区 schema、检查点版本、模型、已解析 provider 和全部生成配置。凭据通过对应环境变量读取，不能写入文件。恢复只依据本次冻结 provider 配置创建客户端，不能因来源或环境中的默认 provider 变化而切换服务。

新版本检查仅用于新策略，不追溯改变旧 full 的恢复约定。不读取其他策略的检查点，不覆盖已有 run-id。

## 9. 性能记录与成本口径

按 D0、各轮 Stage 1/2/3、各次轮间蒸馏分别记录：

- 模型调用耗时、逻辑调用数、实际尝试次数及失败类型。
- 输入、输出和总 token；可获得时记录缓存命中与推理 token。
- 工作区可见长度、当前轮请求长度、保存耗时。
- 每次启动或恢复的活动耗时，以及完整运行的活动耗时合计。

不把两次启动之间的用户暂停间隔计入活动耗时。重试等待已包含在客户端 latency 中时，不重复相加。失败后恢复的历史尝试仍需计入成本，不应被新的成功状态覆盖掉统计。

当前公共客户端主要返回三项总 token，缺少缓存明细，缺失 usage 也可能被归一化为 0。若实现完整指标，最小化新增 usage_available 及可选明细字段，同时保留旧返回字段；无法确认的消耗标记 unknown，不能把缺失当作已知零成本。网络重试通常只返回最后一次响应的 usage，因此报告已知 token 与未覆盖尝试数，不把已知 token 冒充所有远端消耗。

本方案仍有每轮示例评分，也增加蒸馏调用。只有在实际节省的历史处理成本超过新增蒸馏及相关开销时，才能声称更快；缓存会影响这一比较。

## 10. 实验设计与判断标准

### 10.1 最低对照

从同一基线出发，在相同查询上比较 full、latest_answer、workspace，主实验固定追加三轮，明确对应 9、9、12 次逻辑调用。可以另比较 workspace 的 512/1024 预算，预算选择使用开发数据，最终测试不用于调参。

R=0 基线用于观察追加反思到底带来了多少增益。首版逐题串行，三种策略采用相同调度；记录模型、provider、时间段和其他共享接口任务，避免把服务负载变化解释为算法加速。

若增加等调用数或等 token 对照，单独报告匹配方式。相同轮数不等于相同成本，12 次与 9 次不能表述为天然公平的计算预算。摘要步骤还包含额外分析，效果变化不应全部归因于删除历史。

### 10.2 指标与质量检查

报告精确跨度 precision/recall/F1、技术失败率、已知总 token、总活动耗时及单题耗时分布。评估必须覆盖同一目标查询集合，并显式报告 null、来源跳过和成功数；可以另列共同成功子集，但不能只用成功子集掩盖新策略失败。

逐轮统计新增、删除和边界变化、答案不变率及反复翻转情况。真实标签只由离线评估读取，不能进入摘要、工作区、评分或反思提示。

抽查工作区是否遗漏重要疑问、将旧错误写成确定事实、反复传播伪标注误导，或因预算截断而丢失信息。结构合法率不能代替语义质量。

### 10.3 决策原则

- latest_answer 若在预先约定的质量容忍范围内接近 workspace，优先考虑简单方案，避免不必要的蒸馏调用。
- workspace 若优于 latest_answer，需要同时报告它额外付出的调用和 token；不能只展示压缩率。
- workspace 若减少输入却没有降低时间，结论应为上下文受控，而不是已实现加速。
- 若 F1 明显下降，检查信息丢失和错误锚定，不通过只挑有利样本来解释结果。
- 质量容忍范围与主要比较指标在运行前确定；本文不虚构实验结果或预设有效性。

## 11. 拟修改文件与复用范围

下列路径相对 extractor-1030；新增文件是未来实施项。

| 文件 | 计划改动 |
|---|---|
| `code/helpfulness_interaction/runner.py` | 添加上下文策略参数；新建/恢复按 manifest 分发；保留旧 full 默认入口 |
| `scripts/helpfulness_interaction/run.ps1` | 增加 ReflectionContext、WorkspaceMaxTokens、WorkspaceTemperature 及参数转发 |
| `code/helpfulness_interaction/reflection_workspace.py`（新增） | 工作区 schema/解析、蒸馏提示、新轮提示、答案差异、新策略状态机 |
| `code/helpfulness_interaction/reflection_workspace_runner.py`（新增） | 输入投影、两种新策略的串行执行、检查点、恢复、输出及统计 |
| `code/helpfulness_interaction/reflection.py` | 优先直接复用 render_examples、freeze_prompts 等纯函数；必要调整只做等价提取，不改变旧 full 行为 |
| `code/helpfulness_interaction/preview.py` | 沿公共入口支持策略预览；动态工作区采用明确占位符 |
| `code/common/qwen_client.py`（按指标需要） | 可选扩展 usage 可用性与缓存/推理明细，兼容旧字段，不改变请求或重试语义 |
| `tests/test_helpfulness_reflection_workspace.py`（新增） | 信息流、预算、状态依赖、恢复、失败、参数与指标测试 |
| `helpfulness_interaction.md` | 增加三种上下文策略、算法区别、调用数和恢复说明 |

复用现有公共跨度解析器、评分解析器、反思示例构造、原子写入及 provider/client 基础设施。当前 `run_reflection_step` 会丢弃部分客户端元数据，新策略应使用轻量包装保存 raw 元数据或等价执行辅助函数，不直接假设旧函数已满足统计要求。

首版不改变保存频率、批量重写策略或旧检查点结构，以免把存储优化与算法变化混在一起。

## 12. 实施顺序与验收

### 12.1 分步实施

1. 固定三种策略的接口、输入投影、提示与状态格式；完成离线预览。
2. 先实现 latest_answer，验证每轮从新消息列表开始、上一轮答案精确传递、R 轮调用为 3R。
3. 加入 D0 与轮间蒸馏，接入 workspace；验证 R 轮调用为 4R，最终轮后不调用蒸馏。
4. 完成各阶段原子检查点与恢复，确保成功动作不重发，恢复只读取本次产物。
5. 补齐失败、usage 可用性、运行段时间与参数冲突处理。
6. 运行离线回归；未来实施通过后再按单题接口冒烟、小批量对照、完整实验逐步推进。本文不执行这些在线步骤。

### 12.2 必需离线测试

- R=0 无调用，R=1 的 workspace 为 4 次，R=3 为 12 次；latest_answer 对应 3/9 次。
- 原始 full 消息序列和旧默认行为保持不变；新策略每轮消息数严格为 1、3、5。
- 用带轮次标记的 fake client 验证旧轮回复与旧工作区不会出现在下一轮消息中；Dr 也不得读取无限累积历史。
- 完整答案原样保留，摘要不能更改跨度；同词不同位置、空答案、重叠边界疑问均按协议处理。
- Stage 3 只能使用本轮 Stage 2 评分；Stage 1 不增加原先没有的强制解析失败条件。
- 校验工作区非法字段、条目上限、错误位置、未知示例和 change_id；截断及不完整 JSON 不进入下一轮。
- D0、每个反思阶段、轮间蒸馏和最终发布前后模拟中断；成功阶段不重发，检查点可重建派生输出。
- 旧工作区已提交但新轮尚未开始、Stage 3 已提交但下一摘要未开始等边界均正确恢复。
- 来源移除后新策略仍可恢复；模型/provider/策略/轮数/预算冲突被拒绝，旧 full manifest 无新字段仍可恢复。
- 无技能、空工作区仍完成规定轮数；来源无效的跳过规则与旧反思一致。
- 调用统计在失败后恢复时不丢失；缺失 usage 不被报告成确认的零消耗。
- 预览不读取凭据、不联网，不把占位符当作真实模型输出。

运行新增测试及 `test_helpfulness_reflection.py`、`test_helpfulness_sampling.py`、`test_demo_helpfulness.py`；如扩展公共客户端，再运行对应公共测试。

### 12.3 交付验收

能够创建、预览、执行和恢复两种新上下文策略；最终答案仍来自指定最后一轮 Stage 3；工作区和精确答案的责任边界清楚；可以比较质量、失败率、token 与实际耗时；旧实验入口和恢复行为不受影响。

## 13. 后续可选：真正并行的反思 PDR

本节不属于首版实施范围。如单链工作区有效，再从同一当前答案与工作区出发，探索两条并行反思链，蒸馏其分歧，最后执行一条修正链。

一个这样的组合需要 2×3 + 1 + 3 = 10 次调用，不包含为起点额外生成工作区的费用。它与三轮顺序反思的 9 次调用、信息路径和有效深度均不同，不能作为同一个算法的纯调度加速来报告。

并行分支可能产生相同答案；如果改变温度或提示以鼓励多样性，应作为额外实验因素记录。不能把本节的多分支设计悄悄合入单链主实验。

## 14. 与原 PDR 计划的关系及参考

| 项目 | 原 `PDR-修改计划.md` | 本计划 |
|---|---|---|
| 起点 | 从冻结题目生成多个新候选 | 继承已有基线答案进行反思 |
| 主要结构 | 5 个独立候选 → 蒸馏 → 1 条修正链 | 1 条反思链，每轮边界更新工作区 |
| 首要研究问题 | 候选综合能否优于投票 | 压缩跨轮历史能否保留质量并改善成本/耗时 |
| 初始调用预算 | K=5 时 19 次 | 基线后 R=3 时 12 次；简单截断对照为 9 次 |
| 首版并发 | 候选并发 | 无新增并发 |
| 结果来源 | 修正链 Stage 3 | 第 R 轮反思 Stage 3 |

两份计划是不同方法实验，可以分别实现、分别评估。本文参数、结构化笔记和三阶段适配均为项目设计，不表述为原论文已验证的技能抽取结论。

参考：

- [Rethinking Thinking Tokens: LLMs as Improvement Operators，arXiv:2510.01123v1](https://arxiv.org/abs/2510.01123v1)。
- 同目录 `PDR-修改计划.md`。
- 当前 `code/helpfulness_interaction/reflection.py`、`reflection_runner.py`、`runner.py` 与 `helpfulness_interaction.md`。
