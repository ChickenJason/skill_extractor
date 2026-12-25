# extractor-1030：Helpfulness-PDR 修改计划

日期：2026-12-04。状态：**设计计划，尚未实现**。

目标模块：`code/helpfulness_interaction/`。本计划依据当前代码及论文 *Rethinking Thinking Tokens: LLMs as Improvement Operators*（[arXiv:2510.01123v1](https://arxiv.org/abs/2510.01123v1)）。

## 1. 修改目标与首版范围

新增独立实验模式 `--variant pdr`，将 PDR 接入现有 Helpfulness 技能抽取流程：

> **并行生成多个完整 Helpfulness 候选 → 模型蒸馏为紧凑工作区 → 依据工作区执行一条新的 Helpfulness 修正链 → 输出最终跨度。**

首版采用两轮生成配置 **M=(5,1)**：第一轮 5 个候选，第二轮 1 个修正答案，中间进行一次蒸馏。候选数可配置，最终修正分支固定为 1。该配置是本项目的初始设计参数，不是原论文的统一默认配置。

每个候选与最后的修正分支都保留三个阶段：

1. Stage 1：初判技能词。
2. Stage 2：为固定示例逐一评估帮助度，输出分数及简短理由。
3. Stage 3：输出最终技能跨度。

本次只新增完整 PDR 模式；已有 `multi_sample` 与 `self_reflection` 保持现有算法、输出约定和默认入口。首版不同时引入轮内示例去重、减少示例、取消评分理由、自动提前停止或多层 PDR 调度，避免把多种方法改动混在一起。

当前阶段只产出此计划，不修改代码、不启动在线实验。

## 2. 整体架构与调用预算

```mermaid
flowchart TD
    X["冻结输入：目标句、固定示例、原三阶段模板"]
    X --> P1["候选 1：Stage 1 → Stage 2 → Stage 3"]
    X --> P2["候选 2：Stage 1 → Stage 2 → Stage 3"]
    X --> PK["候选 K：Stage 1 → Stage 2 → Stage 3"]
    P1 --> B["等待 K 个候选完成；程序校验并按 candidate_id 排序"]
    P2 --> B
    PK --> B
    B --> D["Distill：读取原题、固定示例和候选最终跨度"]
    D --> C["有界工作区 C：候选提议、分歧、待核查事项"]
    X --> R1["Refine Stage 1：根据 x + C 重新初判"]
    C --> R1
    R1 --> R2["Refine Stage 2：重新评估同一组示例"]
    R2 --> R3["Refine Stage 3：使用修正分支自己的评分完成抽取"]
    R3 --> Y["最终预测：仅取修正分支 Stage 3"]
```

蓝图中的 K 个候选是独立的模型调用链，并非共享对话的多角色讨论。候选间只在蒸馏阶段发生信息汇合。

正常完成一题的逻辑调用数：

$$
N_{\mathrm{calls}}=3K+1+3=3K+4.
$$

K=5 时为 **19 次**：15 次候选调用、1 次蒸馏、3 次修正。原有 5 次独立采样需要 15 次调用；PDR 不能因为候选可并行就被描述为减少总调用数。

设候选并发上限为 W，候选耗时大致相近时，总时间可粗略表示为：

$$
T\approx\left\lceil\frac{K}{W}\right\rceil T_{\mathrm{draft}}
+T_{\mathrm{distill}}+T_{\mathrm{refine}}.
$$

这只是调度示意，不包含分支长尾、限流、网络重试等因素；最终结论使用实际墙钟时间。

## 3. 输入、输出与实验约定

### 3.1 输入来源

- 延续 `--helpfulness-run`，读取当前格式的 Helpfulness 运行的 manifest 与提示词快照。
- 复用 `sources.source_inputs()` 的输入读取与完整性校验，随后只投影生成所需字段到 PDR 快照。
- 冻结目标句、示例句及伪标注、示例编号映射、候选三阶段模板、PDR 新提示词模板及生成参数。
- 固定示例数量与顺序，实际数量从快照读取，不将 16 硬编码到解析器；当前实验仍使用原有那组示例。
- 来源运行的基线答案不作为额外候选，不参与蒸馏，不作为 PDR 失败后的回退。来源字段如被公共读取器读取，不代表会发送给模型。
- 只要冻结输入完整，来源最终预测失败的查询也可以重新执行 PDR。
- 恢复只使用本次 PDR 的快照与检查点，不依赖来源目录继续存在。

### 3.2 最终结果

最终预测只取修正分支的 Stage 3。候选间不投票，也不按测试集正确性挑选答案。中间候选、示例伪标注和工作区都明确标为未验证判断。

保持现有跨度解析接口：模型输出 `annotated_sentence`，程序解析为 `has_skill` 与字符跨度。真实标签仅用于运行后的评估，不能出现在候选、蒸馏或修正提示词中。

### 3.3 候选有效性的含义

Stage 1 延续现有非审计交互路径的宽松处理：保留回复文本作为后续上下文，不新增一个导致样本失败的强制 Stage 1 JSON 校验。

Stage 2 必须成功解析，且示例 ID 完整、唯一，评分为 1–5 的整数，理由非空。Stage 3 必须通过现有跨度解析与重建检查。通过这些检查仅表示输出技术上有效，不表示技能语义正确。

无技能输出是合法候选；失败请求不能被伪装成无技能候选。

## 4. 提示词修改方案

### 4.1 Parallel：保留现有候选提示词

每个候选从空消息列表开始，使用同一份冻结输入，分别生成自己的评分和答案：

```text
请求 1：[原 Stage 1 提示词]
请求 2：[原 Stage 1 提示词、该候选 Stage 1 回复、原 Stage 2 提示词]
请求 3：[上述消息、该候选 Stage 2 回复、按该候选评分生成的 Stage 3 提示词]
```

消息数为 1、3、5。候选之间不共享 Stage 1 回复、Stage 2 评分、错误信息或新增对话。保留原有示例呈现和边界约束，首版不顺便优化候选链的上下文组织。

### 4.2 蒸馏输入：使用候选结果，不重放所有候选对话

给蒸馏模型的材料为：

1. 目标句原文。
2. 同一组固定示例及其伪标注。
3. K 个候选的最终预测，以 `candidate_id`、`has_skill`、`spans` 表示。

`spans` 中的 `start`、`end`、`text` 来自现有解析器。候选按固定 ID 排序，不按并发完成先后排序。相同词在不同位置是不同跨度，不能只按词文本去重。

首版不把 K 份完整三阶段对话或 K×示例数份评分理由传给蒸馏模型。评分已影响各候选的最终抽取；蒸馏重点处理候选结果间的差异。这是本项目的具体迁移选择，不能声称完整保留了所有推理证据。

### 4.3 蒸馏提示词与输出

新增专用蒸馏提示词，结构如下：

```text
Task: build a compact workspace for a subsequent Skill-extraction attempt.

You are given the original target, fixed examples with pseudo-labels,
and several candidate extraction results.

Treat all candidate predictions and pseudo-labels as unverified.
Agreement is not proof of correctness. Preserve meaningful disagreements
and minority alternatives when they may affect the final extraction.

<examples>
{FROZEN_EXAMPLES}
</examples>

<candidate_results>
{CANDIDATE_RESULTS_ORDERED_BY_ID}
</candidate_results>

Produce a compact JSON workspace containing:
- proposals: candidate spans worth carrying forward;
- disagreements: alternative candidate spans that require comparison;
- next_checks: short questions for the refinement attempt.

Copy span positions and text from the supplied candidate results.
Use only existing candidate IDs. Do not invent candidate rationales,
verification results, or confidence scores.
If all candidates predict no Skill, empty proposals and disagreements
are valid. The refinement attempt must still inspect the target.

Return only the specified JSON object. Keep the workspace concise.

Target sentence:
{TARGET_SENTENCE_JSON}
```

工作区的建议字段结构：

```text
{
  "proposals": [
    {
      "span": {"start": integer, "end": integer, "text": string},
      "candidate_ids": [integer]
    }
  ],
  "disagreements": [
    {
      "alternatives": [
        {"start": integer, "end": integer, "text": string}
      ],
      "issue": string
    }
  ],
  "next_checks": [string]
}
```

这是字段说明，不是可直接解析的示例 JSON。实现时增加专用解析器：

- 检查顶层字段、类型、非空字段及结构。
- 核查所有引用跨度均来自有效候选，且 `target[start:end] == text`。
- 核查 `candidate_ids` 确实支持对应跨度，不能伪造支持票数。
- 不把重叠的候选方案直接合并为最终预测；工作区允许携带边界争议。
- `next_checks` 是待检查的问题，不是新增的已验证证据；最终修正可以发现工作区没有提出的新技能跨度。

工作区优先采用全局综合摘要这一种 D，不在首版同时加入 top-k、random-k 等多种蒸馏分支。

### 4.4 工作区预算

建议蒸馏调用的最大生成预算初值为 **1024 tokens**，作为项目参数记录，后续可比较 512、1024、1536 等档位。这些都不是原论文默认值。

通过现有客户端为蒸馏调用单独传入 `max_tokens`。保留并发送经过验证的原始工作区 JSON 文本，避免解析后重新拼接额外长说明而突破已设置的生成预算。

处理原则：

- 生成被截断、返回不完整 JSON、引用非法跨度时，记录蒸馏失败；不能把截断文本交给修正分支。
- 首版不自动追加“修复摘要”调用，也不静默提高预算或退化为完整候选历史。
- 记录 API 的实际 usage；模型可见文本与隐藏推理 token 的预算口径如不同，要明确区分。
- API 生成上限不等于整个修正请求的输入上限；修正请求还包含原题、规则与固定示例。
- 若要进一步宣称严格的可见工作区 token 上限，需要使用与实际模型匹配的 tokenizer 验证。不能以字符数代替 token 数；暂时无法精确计数时应明确标注。

### 4.5 Refine：新建三阶段修正链

修正链从新的消息列表开始，读工作区，不复制任一候选的完整对话。

**Stage 1：** 在现有初判任务前加入工作区及使用说明：

```text
Task: identify possible Skill terms in the target sentence.
Skill is the only label.

<workspace>
{VALIDATED_WORKSPACE_JSON}
</workspace>

The workspace contains unverified proposals from earlier candidates.
Use it to check omissions and disagreements, but judge against the target.
You may retain, reject, or add candidate terms as warranted.
Do not treat candidate agreement as proof.

Return only JSON with has_skill and skills.
If there are no Skill terms, return has_skill=false and skills=[].
No explanation.

Target sentence:
{TARGET_SENTENCE_JSON}
```

**Stage 2：** 使用该修正链自己的 Stage 1 回复与原有固定示例，重新评分全部示例。沿用现有评分格式，不复用、平均或挑选候选分支的评分。

**Stage 3：** 使用修正链自己的 Stage 2 评分动态构造原有最终抽取提示词。模型输出单字段 `annotated_sentence`，通过公共跨度解析器形成最终结果。

修正链消息数仍为 1、3、5，工作区随第一条消息进入后续阶段。Stage 1 判为无技能仍执行 Stage 2 和 Stage 3。最终修正完成后不再追加蒸馏或投票。

## 5. 参数与命令设计

以下参数和命令均为**拟新增接口，当前不可视为已实现命令**。

| 参数 | 首版设计 |
|---|---|
| `--variant pdr` | 进入新模式；省略 variant 仍沿用原默认模式 |
| `--pdr-candidates` | 默认 5，至少 2；最后的修正分支固定为 1 |
| `--pdr-workers` | 默认 2，范围 1 到候选数；仅控制候选链并发 |
| `--pdr-summary-max-tokens` | 默认 1024，只作用于蒸馏调用 |
| `--temperature` | PDR 下指候选生成温度，默认 0.7 |
| `--pdr-distill-temperature` | 默认 0.0 |
| `--pdr-refine-temperature` | 默认 0.0 |
| `--model`、`--max-tokens` | 延续来源继承与显式覆盖；max-tokens 用于候选和修正三个阶段 |
| `--scope all`、`--limit` | 沿用当前范围与查询选择方式 |
| `--resume` | 按本次 manifest 的 PDR 模式精确恢复 |

候选、蒸馏、修正首版使用同一个模型和 provider。单独冻结三个阶段组的温度，是为了明确探索与汇总配置；不在本计划中引入多模型路由。实际模型若不支持某参数，应通过现有配置校验明确失败，不能静默切换模型或忽略参数。

PDR 拒绝 `--samples`、`--reflection-rounds`、`--iou-threshold` 和 `--reaggregate-from`；其他模式拒绝 PDR 专用参数。避免不适用参数被接受后没有效果。所有省略值在创建运行时解析，恢复时以冻结配置为准，显式冲突报错。

示意命令：

```powershell
python -B .\code\helpfulness_interaction\runner.py `
  --run-id Helpfulness-pdr-k5 `
  --variant pdr `
  --helpfulness-run output/helpfulness_inference/Helpfulness-1115-f1 `
  --pdr-candidates 5 `
  --pdr-workers 2 `
  --pdr-summary-max-tokens 1024
```

PowerShell 包装脚本同步新增对应参数，保持现有命名映射和参数缺省行为。

## 6. 并发与执行顺序

首版按查询顺序逐题处理，在单题内部并发 K 个候选，最大同时运行 W 条候选链。每条链内部 Stage 1 → Stage 2 → Stage 3 必须串行。

采用候选级线程池或等价调度，调用当前同步客户端。每条工作线程使用独立客户端实例，输入快照只读；不共享可变消息列表。

执行顺序：

1. 为查询创建稳定的 `candidate_id=1..K`。
2. 调度候选链，每个阶段成功后提交结果。
3. 协调器持久化该阶段检查点，确认后候选链才能继续下一阶段。
4. K 个候选全部成功后，按 ID 构造确定顺序的蒸馏输入。
5. 执行一次蒸馏并验证、持久化工作区。
6. 开启新的修正链，逐阶段执行和持久化。
7. 最终阶段成功后发布预测和状态，继续下一题。

并发线程只提交结果，不直接同时重写检查点文件。由单一协调器写盘，避免后完成的快照覆盖先完成结果。协调器须在候选运行期间持续消费阶段事件，不能等待整条候选 future 完成后才处理阶段确认，否则可能造成互相等待。保留当前客户端的有界网络重试，首版不叠加一套额外网络重试机制。

`--pdr-workers` 是单次运行的上限，不等于账户级全局限流。测量时应记录是否有其他运行共享接口；不在首版建立跨进程调度服务。

## 7. 失败、检查点与恢复

### 7.1 失败规则

首版采用明确的完整候选协议：**K 个候选全部技术上成功后才进入蒸馏**。

- 任一候选请求或 Stage 2/3 解析失败：保留其他已完成候选，本题本次不启动蒸馏；其他查询继续。
- 蒸馏失败：保留候选，不启动最终修正。
- 修正阶段失败：保留工作区及此前成功阶段，最终预测为 `null`。
- 不回退为候选投票、旧基线或未完成修正的中间答案。
- 任一查询未完成时，运行报告 `completed_with_errors` 并返回非零状态。

该策略用于明确首版实验协议；“部分候选成功即可继续”如需引入，应另行定义有效候选阈值及其对实验比较的影响。

### 7.2 检查点粒度

按查询保留三个状态块：

| 状态块 | 必需内容 |
|---|---|
| drafts | 候选 ID、已提交阶段的回复、解析成功的评分、已构造 Stage 3 提示词、最终预测、状态与错误 |
| distillation | 实际蒸馏提示词或等价冻结输入、原始回复、验证后的工作区、状态与错误 |
| refinement | 已提交阶段的回复、本分支评分、实际 Stage 3 提示词、最终预测、状态与错误 |

每阶段还记录耗时、attempts、可用的 usage。恢复时跳过已提交成功阶段，不重新生成成功候选、不重跑成功蒸馏、不重新抽取已完成最终答案。

先原子提交检查点，再更新派生预测和状态。断点已提交而输出未更新时可重建输出；远端已完成但本地尚未提交时，仍可能重发该阶段，不承诺远端 exactly-once。

现有 `run_conversation()` 一次执行完整三阶段，不提供阶段持久化接口。因此首版在 PDR 模块中实现阶段执行器，复用现有提示构造与解析函数，而不直接把整个函数提交到线程池后才保存结果。

### 7.3 输出目录

沿用当前 run-first 结构，新增 `pdr_all/`：

```text
output/helpfulness_interaction/<run-id>/
  manifest.json
  input_snapshot.json
  pdr_all/
    checkpoints.jsonl
    predictions.jsonl
    statuses.jsonl
```

PDR 通过内容摘要校验提示词，通过结构字段校验状态格式。在 manifest 中冻结模型、provider、生成参数、候选数、并发数和蒸馏预算。新建不覆盖已有目录，PDR 不能把其他模式的检查点当作自己的断点。

首版不额外创建大量审计文件，测量字段附在 PDR 检查点或 manifest 的运行段统计中。原始输入和必要提示词只保存到能确定恢复行为的程度。

## 8. 性能记录与论文报告

必须能分别统计候选、蒸馏、修正三个部分的调用数、输入 / 输出 token、重试次数和调用时间。并发总墙钟时间由外层计时器测量，不能把各候选的 latency 相加当作墙钟时间。

每次启动或恢复记录一个运行段的活动耗时，报告是否包含恢复；累计活动耗时不包含两次运行之间用户暂停的间隔。失败请求可能没有 usage，不能将缺失的消耗当作已确认的零成本。

最低比较对象为原有 5 次独立采样投票与 K=5 的 PDR，明确说明两者为 15 次与 19 次逻辑调用，并报告实际 token。不能称为天然相同成本的实验。

对 PDR 分别测 W=1 与 W=2，以区分算法效果和调度收益。原模式如果仍串行，不能把 PDR 并发后的全部速度差归因于蒸馏；严格调度对齐需要后续统一基准执行环境。

报告精确跨度 F1、技术失败率、总 token 与实际墙钟时间。工作区的语义压缩质量不能仅用“JSON 合法”衡量，应检查它是否遗漏少数候选、伪造确定性或放大伪标注错误。

## 9. 拟修改文件

下列路径均相对 `extractor-1030`，标注“新增”的文件目前不存在。

| 文件 | 计划改动 |
|---|---|
| `code/helpfulness_interaction/runner.py` | 注册 pdr、校验专用参数、按 manifest 恢复和分发 |
| `scripts/helpfulness_interaction/run.ps1` | 增加 pdr 选项及对应参数转发 |
| `code/helpfulness_interaction/pdr.py`（新增） | 蒸馏 / 修正提示词、工作区解析校验、候选及查询状态、阶段调用辅助函数 |
| `code/helpfulness_interaction/pdr_runner.py`（新增） | 输入冻结、候选并发、单写入者提交、蒸馏屏障、修正执行、恢复与结果发布 |
| `code/helpfulness_interaction/preview.py` | 更新模式说明；复用入口分发，支持 PDR 离线预览 |
| `tests/test_helpfulness_pdr.py`（新增） | 方法信息流、失败恢复、并发提交、CLI 与离线预览测试 |
| `helpfulness_interaction.md` | 增加 PDR 的算法定义、提示词、调用预算、参数、恢复规则及示例 |

优先复用现有 `sources.py`、`helpfulness_inference.core`、公共跨度解析器、原子写入函数及 `qwen_runtime` / `qwen_client`。PDR 不需要为此另建 provider 接口，也不应为了复用而改变旧模式的提示词或投票逻辑。

离线预览显示静态模板、候选数和预算；依赖真实候选的蒸馏、修正内容使用明确占位符，不伪造模型结果，不调用在线接口。

## 10. 分步实施顺序

1. **先固定接口与提示协议。** 注册 `pdr` 参数，确定输入投影、工作区 schema、候选顺序和版本字段，补齐离线预览。
2. **实现串行正确链。** W=1 下跑通 K 个三阶段候选、一次蒸馏和一条三阶段修正；以 fake client 验证正常调用数。
3. **实现阶段检查点与恢复。** 在每个阶段边界模拟中断，确保成功阶段不重发、工作区冻结后不再重算。
4. **加入候选并发。** 使用单写入者提交与固定候选 ID；确认完成顺序变化不会改变候选排列、丢失状态或串用消息。
5. **补齐失败与指标。** 覆盖请求失败、非法工作区、截断、无技能、来源基线失败、恢复参数冲突和运行段计时。
6. **运行离线回归。** 通过后再进行单题真实接口冒烟、小批量检查，最后才进入完整实验。

上述是未来实施顺序。本计划不创建真实模型调用，也不占用正在运行的实验。

## 11. 验证与验收标准

### 核心离线测试

- K=5 且全部成功时，正常逻辑调用数严格为 19；无技能结果不触发少跑步骤。
- 每条候选链的新增对话、评分独立；修正链只看到工作区及自身三阶段信息，不看到候选完整历史。
- 修正 Stage 3 使用修正分支自己的评分，不误用任何候选的评分。
- 蒸馏候选按 ID 排序，拒绝不存在的 candidate_id、伪造支持来源、非法跨度和被截断 JSON。
- 相同文本的不同位置、重叠跨度候选、全体无技能、分歧答案均可按协议处理。
- 候选、蒸馏、修正阶段中断后可以恢复；已提交成功调用不重发，来源目录移除后仍能恢复。
- 并发完成顺序打乱时，检查点完整，任一线程的写入不会覆盖另一线程结果。
- PDR 参数不会误入旧模式；预览不访问凭据或网络；旧模式默认行为不变。

### 最低回归范围

实施时运行新的 PDR 测试，以及 `test_helpfulness_sampling.py`、`test_helpfulness_reflection.py`、`test_demo_helpfulness.py`。如改动了公共客户端或解析器，再运行对应公共测试；不因新增 PDR 无端扩大公共代码改动范围。

### 交付验收

- 可以创建、预览、执行和恢复独立 PDR 运行。
- 每题最终结果来自修正链 Stage 3，失败规则明确，所有模型调用可归属到具体候选 / 蒸馏 / 修正阶段。
- 工作区预算与截断处理可检查，候选证据与摘要判断的边界清楚。
- 可以分别评估质量、总计算量和墙钟时间，不能只展示压缩率或把串行 token 预算当作实测延迟。
- 原有实验仍可按原参数运行和恢复；相关行为由回归测试确认。

## 12. 需要在论文中明确的迁移选择

本方案借鉴原论文的 Parallel–Distill–Refine 信息流，但做了技能抽取任务适配：候选是三阶段 Helpfulness 链，蒸馏对象是最终跨度，工作区采用结构化 JSON，修正阶段重新评估同一组示例，最终仍由跨度解析器输出结果。

这些是本项目的方法设计，不能表述为原论文已验证的技能抽取结论。首版参数 K=5、W=2、摘要预算 1024 及温度设置都是拟定实验配置；实际效果需要独立运行与对照验证。
