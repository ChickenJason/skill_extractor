# TRF 与 Helpfulness 双向交互

下面是[原始句子文件](../data/raw/skill_sentences.json)中编号为 5（`idx=5`）的句子。

```text
As a promotor you therefore need to engage people in the streets and inspire them to support the cause by conveying knowledge about how <ORGANIZATION> works .
```

TRF 和 Helpfulness 都找到了 `inspire`，但对后面几个词要不要一起标出来，给出了不同的答案。

| 专家        | 基础推理时标出的文字                  |
| ----------- | ------------------------------------- |
| TRF         | `inspire them to support the cause` |
| Helpfulness | `inspire`                           |

双向交互让两位专家先看看对方标了什么，再各自回到原句检查。双方可以保留原答案、调整范围，也可以发现之前都漏掉的技能。**最后会得到两份预测，双方可以有不同意见。** 如果需要把两份预测汇成一份，可以再交给 [Fusion Agent](fusion_agent.md) 复核。

第一次使用时，先[离线预览前 10 句](#11-离线预览前-10-句)，再[正式运行](#31-正式运行)。已有运行记录时，可以直接[查看结果](#33-查看每轮结果和最终预测)或[从断点恢复](#42-从断点恢复)。

## 总体流程结构

```text
sources.py       读取 TRF 和 Helpfulness 的基础推理结果
    ↓
                 按句子编号 idx 配对，选取本次要处理的句子
    ├─ 任一方没完成基础推理 → 记下原因，跳过这句话
    └─ 双方都完成
         ↓
state.py         用上一轮的两份答案，同时准备好本轮双方要看的内容
prompts.py       每位专家各收到 8 条消息
    ├─ 离线预览 → 保存第一轮输入，到此结束
    └─ 正式运行
         ↓
executor.py      TRF 复核一次        Helpfulness 复核一次
                       ↓                    ↓
skill_spans.py   核对带标签的原句，算出每项技能的位置
checkpoints.py   每收到一份结果就保存一次进度
    ├─ 任一方失败 → 保留成功的一方，暂停这句话
    ├─ 双方成功，还有下一轮 → 交换本轮答案，再分别复核
    └─ 双方完成最后一轮
         ↓
runner.py        分别导出 TRF 和 Helpfulness 的最终预测
```

**第 0 轮**指两位专家已经做完的基础推理。**第 1 轮**看第 0 轮的答案，**第 2 轮**看第 1 轮的答案。即使 TRF 先回答，Helpfulness 也要到下一轮才能看到这次的新答案。

下文用正式运行 `output/bidirectional_interaction/Bidirectional-r3-1222/` 的记录，展示[第 5 句的三轮标注](#24-第-5-句的三轮标注)和[第 116 句的失败重试](#42-从断点恢复)。这次运行使用 `TRF-1222` 和 `Helpfulness-1222` 两份基础推理结果。

以下命令在项目根目录用 PowerShell 执行，文件路径也从这里算起。为了方便试跑，预览和新建运行的命令都只取前 10 句，并使用独立的运行名。

## 1. 准备输入与离线预览

### 1.1 离线预览前 10 句

**[run.ps1](../scripts/bidirectional_interaction/run.ps1)**（启动脚本）、**[preview.py](../code/bidirectional_interaction/preview.py)**（进入预览模式）、**[runner.py](../code/bidirectional_interaction/runner.py)**（准备输入并保存预览文件）

#### Input

- `output/trf_inference/TRF-1222/`（`-TrfRun` / `--trf-run`，已有的 [TRF 基础推理](trf_inference.md)结果）
- `output/helpfulness_inference/Helpfulness-1222/`（`-HelpfulnessRun` / `--helpfulness-run`，已有的 [Helpfulness 基础推理](helpfulness_inference.md)结果）
- `args.run_id`（`-RunId` / `--run-id`，本次预览名为 `bidirectional-preview`）
- `args.interaction_rounds`（`-InteractionRounds` / `--interaction-rounds`，要额外复核几轮，填正整数，默认 1，本例为 3）
- `args.limit`（`-Limit` / `--limit`，按 `idx` 从小到大取前几句，填正整数，省略时处理全部句子）
- `preview`（PowerShell 使用 `-Preview`。直接用 Python 时运行 `preview.py`，无需 API 密钥）

#### Process

两个目录都要选基础推理的正式运行目录，里面应当有 `manifest.json`。如果使用自己的数据，替换下面命令里的两个目录即可。

```powershell
.\scripts\bidirectional_interaction\run.ps1 -RunId bidirectional-preview `
  -TrfRun output/trf_inference/TRF-1222 `
  -HelpfulnessRun output/helpfulness_inference/Helpfulness-1222 `
  -InteractionRounds 3 -Limit 10 -Preview
```

**预览只准备第一轮输入。** 第 2、3 轮要用上一轮的新答案，预览时还看不到这两轮的消息。再次预览时请换一个未使用的 `-RunId`，避免与已有目录重名。

#### Output

- `output/bidirectional_interaction/.previews/bidirectional-preview/input_snapshot.json`（原句、两位专家的基础预测、各自的三阶段问答和复核任务）
- `output/bidirectional_interaction/.previews/bidirectional-preview/checkpoints.jsonl`（第一轮双方将要对照的答案，见[第 2.2 节](#22-交换上一轮的两份答案)）
- `output/bidirectional_interaction/.previews/bidirectional-preview/statuses.jsonl`（逐句查看哪些句子可以开始，哪些会跳过）
- `output/bidirectional_interaction/.previews/bidirectional-preview/manifest.json`（来源目录、模型设置、轮数和用量汇总）
- `output/bidirectional_interaction/.previews/bidirectional-preview/rounds.jsonl`（已完成轮次，预览时为空）
- `output/bidirectional_interaction/.previews/bidirectional-preview/usage.jsonl`（每次请求的用量，预览时为空）
- `output/bidirectional_interaction/.previews/bidirectional-preview/trf/predictions.jsonl`（TRF 的最终预测，预览时每句的 `prediction` 都是 `null`）
- `output/bidirectional_interaction/.previews/bidirectional-preview/helpfulness/predictions.jsonl`（Helpfulness 的最终预测，预览时同样为 `null`）

先看终端摘要里的 `statuses` 和 `planned_logical_calls`。本例前 10 句都可以交互。每句每轮两位专家各回答一次，所以正式运行的计划请求数为 `10 句 × 3 轮 × 2 位专家 = 60 次`。**本次预览实际请求 0 次。**

### 1.2 检查哪些句子可以交互

**[sources.py](../code/bidirectional_interaction/sources.py)**（读取并核对两份结果）、**[run_contract.py](../code/common/run_contract.py)**（检查运行清单）、**[io_utils.py](../code/common/io_utils.py)**（按编号读取记录）、**[skill_spans.py](../code/common/skill_spans.py)**（核对技能位置）

#### Input

**TRF 用到的文件**

- `output/trf_inference/TRF-1222/manifest.json`（运行类型、模型和生成参数）
- `output/trf_inference/TRF-1222/predictions.jsonl`（句子编号、原句和最终预测）
- `output/trf_inference/TRF-1222/statuses.jsonl`（每句是否完成、出错原因）
- `output/trf_inference/TRF-1222/process.jsonl`（三个阶段的模型回复）
- `output/trf_inference/TRF-1222/prompts/records.json`（三个阶段的提示词和原句）

**Helpfulness 用到的文件**

- `output/helpfulness_inference/Helpfulness-1222/manifest.json`（运行类型、模型和生成参数）
- `output/helpfulness_inference/Helpfulness-1222/predictions.jsonl`（句子编号、原句和最终预测）
- `output/helpfulness_inference/Helpfulness-1222/statuses.jsonl`（每句是否完成、出错原因）
- `output/helpfulness_inference/Helpfulness-1222/process.jsonl`（三个阶段的模型回复）
- `output/helpfulness_inference/Helpfulness-1222/prompts.jsonl`（实际使用的提示词。该归档在第 3 阶段重列了评分和理由，当前版本直接读取第 2 阶段的对话历史）

#### Process

1. **检查两个运行目录。** 两份清单的 `mode` 都应为 `inference`，分支分别为 `trf` 和 `helpfulness`。
2. **按编号配对。**
3. **选取要处理的句子。** 程序先核对全部编号，再按编号升序取前 `-Limit` 句。只对选中的句子逐条检查内容。
4. **检查两位专家是否都完成了标注。** 状态为 `complete` 时，程序会核对技能位置和三个阶段的问答。若标为成功却缺少提示词或回复，或者技能位置对不上原文，程序会报错。若任一方状态为 `pending`、`request_error` 或 `format_error`，就跳过该句，继续处理其他句子。

**两位专家都要有可用答案。** 一位专家明确判断无技能，算作回答成功。如果有一位专家没能给出答案，这句话就会跳过。

跳过的句子也算在 `-Limit` 内。正式运行 `Bidirectional-r3-1222` 处理了全部 326 句。`idx=223` 的 TRF 基础推理在第 3 阶段出现 `format_error`，所以这句话被跳过。其余 325 句都完成了三轮交互，计划请求 `325 × 3 × 2 = 1950` 次。

#### Output

- `snapshot["records"]`（选中的句子，列表中的每个 `record` 保存 `idx`、`sentence`、`branches` 和 `eligible`）
- `record["eligible"]`（两位专家都完成基础推理时为 `True`，否则为 `False`）
- `record["branches"][branch]["prediction"]`（该专家的第 0 轮答案，`branch` 取 `"trf"` 或 `"helpfulness"`）
- `record["branches"][branch]["status"]`（该专家的基础推理状态，可用来查找跳过的原因）

## 2. 每轮怎样交换答案

每位专家每轮收到 **8 条消息，回答 1 次**。以 TRF 为例，前 6 条是它自己做基础推理时的问答，第 7 条列出上一轮的两份答案，第 8 条告诉它要检查什么。对同一个句子和同一位专家，换到下一轮时只有第 7 条会变。

### 2.1 保留本方原来的六条消息

**[sources.py](../code/bidirectional_interaction/sources.py)**（还原原始问答）、**[runner.py](../code/bidirectional_interaction/runner.py)**（保存输入快照）

#### Input

- `prompts["prompts"][stage]`（第 1.2 节提示词文件中，本方在该阶段收到的实际问题）
- `responses[stage]["content"]`（本方 `process.jsonl` 中该阶段的原始回复）
- `stage`（依次取 `"stage1"`、`"stage2"`、`"stage3"`）

#### Process

基础推理分三个阶段。每个阶段有一个问题和一个回复，按原顺序放在一起，正好是六条消息。

| 消息位置   | TRF 看到自己的哪些内容                   | Helpfulness 看到自己的哪些内容   |
| ---------- | ---------------------------------------- | -------------------------------- |
| 第 1、2 条 | 初步找出原句中的技能                     | 初步找出原句中的技能             |
| 第 3、4 条 | 根据示例推断原句中哪些词可能提示技能出现 | 给示例的帮助程度打分并说明理由   |
| 第 5、6 条 | 参考相关词，在原句中标出技能             | 参考评分和理由，在原句中标出技能 |

这六条消息合称 `prefix`，也就是每次请求开头固定保留的部分。每一对里，提问的角色是 `user`，回答的角色是 `assistant`。TRF 会看到自己的相关词和示例，Helpfulness 会看到自己的评分和理由。**双方交换的只有最终标注**，各自的示例和推理过程留在自己的六条消息里。

#### Output

- `record["branches"]["trf"]["prefix"]`（TRF 原来的六条消息）
- `record["branches"]["helpfulness"]["prefix"]`（Helpfulness 原来的六条消息）

两组消息都保存在第 1.1 节的 `input_snapshot.json` 中。交互时会重复使用这六条消息，无需再向模型提问三次。

### 2.2 交换上一轮的两份答案

**[state.py](../code/bidirectional_interaction/state.py)**（确定本轮使用哪两份答案）、**[prompts.py](../code/bidirectional_interaction/prompts.py)**（生成第 7 条消息）、**[checkpoints.py](../code/bidirectional_interaction/checkpoints.py)**（保存本轮输入）

#### Input

- `self.record["sentence"]`（正在处理的原句）
- `self.record["branches"]`（第 1 轮从这里读取两位专家的基础预测）
- `self.rounds[-1]`（从第 2 轮开始，读取刚刚完成的上一轮结果）
- `self.total_rounds`（设定的总轮数，本例为 3）

#### Process

第 7 条消息叫作 `workspace`。可以把它理解为一张对照表，列出当前是第几轮、答案来自哪一轮，以及两位专家分别标出了什么。

1. 程序按上一轮每项技能的起点 `start` 和终点 `end`，把 `<skill>` 和 `</skill>` 放回原句中。这样双方都能直接看到每项技能从哪里开始、到哪里结束。
2. 在任一方回答前，程序就把两份对照表都准备好。两位专家看到的是同一对答案，各自的答案排在前面。
3. 本轮谁先回答都不会改变对方已经拿到的内容。等两份新答案都成功保存后，程序才用它们准备下一轮。

<details>
<summary>查看第 5 句第 1 轮的第 7 条消息（TRF 视角）</summary>

```text
Interaction Workspace

Current interaction round: 1 of 3
Prediction source round: 0

Round 0 refers to the original Stage 3 predictions before any bidirectional interaction.

Your previous prediction (TRF):
{"annotated_sentence": "As a promotor you therefore need to <skill>engage people</skill> in the streets and <skill>inspire them to support the cause</skill> by <skill>conveying knowledge about how <ORGANIZATION> works</skill> ."}

Other branch's previous prediction (Helpfulness):
{"annotated_sentence": "As a promotor you therefore need to <skill>engage people</skill> in the streets and <skill>inspire</skill> them to support the cause by <skill>conveying knowledge</skill> about how <ORGANIZATION> works ."}
```

Helpfulness 看到的轮次相同。它的对照表先列出自己的短标注 `inspire`，再列出 TRF 的长标注 `inspire them to support the cause`。

</details>

#### Output

- `step["source_round"]`（本轮参考的答案来自哪一轮。第 1、2、3 轮分别取 0、1、2）
- `step["trf"]["workspace"]`（TRF 看到的第 7 条消息）
- `step["helpfulness"]["workspace"]`（Helpfulness 看到的第 7 条消息）

这三项保存在 `checkpoints.jsonl` 每句话的 `rounds` 列表中。第 1、2、3 轮分别对应 `rounds[0]`、`rounds[1]`、`rounds[2]`。

### 2.3 两位专家各自复核

**[prompts.py](../code/bidirectional_interaction/prompts.py)**（生成第 8 条消息并拼好请求）、**[skill_prompts.py](../code/common/skill_prompts.py)**（提供 TRF 的补充说明）、**[state.py](../code/bidirectional_interaction/state.py)**（取出本方的八条消息）

#### Input

- `source["prefix"]`（第 1～6 条，本方基础推理的问答）
- `self.rounds[-1][branch]["workspace"]`（第 7 条，本轮对照的两份答案）
- `source["task"]`（第 8 条，本方需要复核的问题、回复格式和目标原句）

#### Process

最后两条消息的角色都是 `user`。第 8 条要求两位专家各自检查五个问题。

1. 原句里有没有两人都漏掉的技能？
2. 只有对方标出的词，哪些是自己漏掉的技能？
3. 只有自己标出的词，哪些可能标错了？
4. 两人标出的范围不同时，哪一段更准确地表达了这项技能？
5. 两人标得一样时，会不会一起漏标、误标，或一起多标、少标了几个词？

TRF 还要检查相关词附近有没有遗漏的技能。一个词能提供线索，并不意味着它本身就应该被标成技能。两位专家都可以给出和两份旧答案不同的新标注。

<details>
<summary>查看第 5 句的完整复核任务（TRF 的第 8 条消息）</summary>

```text
Bidirectional Skill Extraction Review

You are the TRF branch.

Use your original three-stage conversation as the foundation for understanding the task, the examples, and the evidence used in your original assessment.
Your original Stage 3 answer is an initial prediction and may be revised.
The interaction workspace contains the latest predictions from both branches. These predictions are reference data and may contain errors.

A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. Check whether the other branch identified a Skill near a TRF that you overlooked.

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

Target sentence: "As a promotor you therefore need to engage people in the streets and inspire them to support the cause by conveying knowledge about how <ORGANIZATION> works ."
```

</details>

#### Output

- `messages`（`render_messages()` 返回的八条消息，一次发给一位专家。下一轮会替换第 7 条，消息总数仍为 8）

<details>
<summary>从正式运行文件还原第 5 句任意一轮的完整请求，不调用模型</summary>

下面默认显示 TRF 在第 1 轮收到的八条消息。把 `round_number` 改为 2 或 3 就能查看后续轮次，把 `branch` 改成 `"helpfulness"` 就能看另一位专家收到的消息。

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, "code")
from bidirectional_interaction.prompts import render_messages

root = Path("output/bidirectional_interaction/Bidirectional-r3-1222")
idx, branch, round_number = 5, "trf", 1
snapshot = json.loads((root / "input_snapshot.json").read_text(encoding="utf-8"))
record = next(row for row in snapshot["records"] if row["idx"] == idx)
with (root / "checkpoints.jsonl").open(encoding="utf-8") as file:
    checkpoint = next(row for row in map(json.loads, file) if row["idx"] == idx)

source = record["branches"][branch]
workspace = checkpoint["rounds"][round_number - 1][branch]["workspace"]
messages = render_messages(source["prefix"], workspace, source["task"])
for number, message in enumerate(messages, 1):
    print(number, message["role"], message["content"])
```

</details>

### 2.4 第 5 句的三轮标注

**[state.py](../code/bidirectional_interaction/state.py)**（记录每一轮的答案）、**[executor.py](../code/bidirectional_interaction/executor.py)**（决定何时开始下一轮）

#### Input

- `output/bidirectional_interaction/Bidirectional-r3-1222/input_snapshot.json`（按 `idx=5` 查看第 0 轮双方的基础预测）
- `output/bidirectional_interaction/Bidirectional-r3-1222/rounds.jsonl`（查看同一句话在第 1、2、3 轮的两份预测和 `agrees`）
- `output/bidirectional_interaction/Bidirectional-r3-1222/checkpoints.jsonl`（查看双方每一轮收到的 `workspace` 和返回的 `content`）

#### Process

第 5 句有三处技能标注。两位专家从头到尾都保留了 `engage people`。先看第二处 `inspire` 的范围怎样变化。

| 轮次 | 参考的答案 | TRF 标出的文字 | Helpfulness 标出的文字 |
| --- | --- | --- | --- |
| 第 0 轮 | 基础推理 | `inspire them to support the cause` | `inspire` |
| 第 1 轮 | 第 0 轮的两份答案 | `inspire` | `inspire` |
| 第 2 轮 | 第 1 轮的两份答案 | `inspire them to support the cause` | `inspire` |
| 第 3 轮 | 第 2 轮的两份答案 | `inspire them to support the cause` | `inspire` |

第三处 `conveying knowledge` 也有同样的变化。第 1 轮，两位专家都只标出了这两个词。第 2 轮，TRF 又把后面的 `about how <ORGANIZATION> works` 包含进来，Helpfulness 仍只保留前两个词。第 3 轮双方各自保留了上一轮的答案。

**第 1 轮结束时，双方的三处标注完全相同。** 第 2 轮开始时，两人看到的也都是这份相同的标注。复核后，TRF 改了两处范围，Helpfulness 到第 3 轮才看到这些改动。

<details>
<summary>对照第 2、3 轮的第 7 条消息（TRF 视角）</summary>

第 2 轮读取第 1 轮的答案，两份标注相同。

```text
Interaction Workspace

Current interaction round: 2 of 3
Prediction source round: 1

Both predictions below were produced during interaction round 1.

Your previous prediction (TRF):
{"annotated_sentence": "As a promotor you therefore need to <skill>engage people</skill> in the streets and <skill>inspire</skill> them to support the cause by <skill>conveying knowledge</skill> about how <ORGANIZATION> works ."}

Other branch's previous prediction (Helpfulness):
{"annotated_sentence": "As a promotor you therefore need to <skill>engage people</skill> in the streets and <skill>inspire</skill> them to support the cause by <skill>conveying knowledge</skill> about how <ORGANIZATION> works ."}
```

第 3 轮读取第 2 轮的答案，两份标注在 `inspire` 和 `conveying knowledge` 两处出现分歧。

```text
Interaction Workspace

Current interaction round: 3 of 3
Prediction source round: 2

Both predictions below were produced during interaction round 2.

Your previous prediction (TRF):
{"annotated_sentence": "As a promotor you therefore need to <skill>engage people</skill> in the streets and <skill>inspire them to support the cause</skill> by <skill>conveying knowledge about how <ORGANIZATION> works</skill> ."}

Other branch's previous prediction (Helpfulness):
{"annotated_sentence": "As a promotor you therefore need to <skill>engage people</skill> in the streets and <skill>inspire</skill> them to support the cause by <skill>conveying knowledge</skill> about how <ORGANIZATION> works ."}
```

</details>

#### Output

- `self.completed_rounds`（双方都已完成的轮数，第 5 句最终为 3）
- `self.rounds[-1]["trf"]["prediction"]`（最后一轮 TRF 的预测）
- `self.rounds[-1]["helpfulness"]["prediction"]`（最后一轮 Helpfulness 的预测）

第 5 句在 `rounds.jsonl` 中有三行，`agrees` 依次为 `true`、`false`、`false`。即使第 1 轮已经一致，程序仍会按 `-InteractionRounds 3` 继续完成后两轮。

## 3. 正式运行与查看结果

### 3.1 正式运行

**[run.ps1](../scripts/bidirectional_interaction/run.ps1)**（启动脚本）、**[runner.py](../code/bidirectional_interaction/runner.py)**（组织交互）、**[qwen_runtime.py](../code/common/qwen_runtime.py)**（读取模型设置）

**[executor.py](../code/bidirectional_interaction/executor.py)**（安排两位专家的请求）、**[concurrent_executor.py](../code/common/concurrent_executor.py)**（控制并发数）、**[qwen_client.py](../code/common/qwen_client.py)**（调用模型）

#### Input

- `output/trf_inference/TRF-1222/`（`-TrfRun`，TRF 的基础推理目录）
- `output/helpfulness_inference/Helpfulness-1222/`（`-HelpfulnessRun`，Helpfulness 的基础推理目录）
- `args.run_id`（`-RunId` / `--run-id`，本例为 `bidirectional-r3-demo`。以英文字母或数字开头，其余可用英文字母、数字、点、下划线和连字符）
- `args.interaction_rounds`（`-InteractionRounds`，本例交互 3 轮）
- `args.limit`（`-Limit`，本例取前 10 句）
- `args.workers`（`-Workers` / `--workers`，一次最多允许多少个模型请求，填正整数，默认 1，本例为 4）

<details>
<summary>查看模型设置、环境变量和可选参数</summary>

两位专家各自沿用基础推理时的模型、温度、最大输出长度、超时和重试设置。本例两位专家都使用 Qwen 的 `qwen3.7-plus`。只需配置当前服务商对应的环境变量。

- `DASHSCOPE_API_KEY`（Qwen 的 API 密钥）
- `DASHSCOPE_BASE_URL`（Qwen 的服务地址）
- `OPENAI_API_KEY`（OpenAI 的 API 密钥）
- `OPENAI_BASE_URL`（OpenAI 的可选服务地址，默认 `https://api.openai.com/v1`）
- `args.no_progress`（`-NoProgress` / `--no-progress`，隐藏进度，保留最后的 JSON 摘要）
- `$PythonExecutable`（PowerShell 的 `-PythonExecutable` 参数，指定解释器，默认 `python`）

</details>

#### Process

下面的命令会实际调用模型。它只取前 10 句，结果写入新的 `bidirectional-r3-demo` 目录。只想检查消息时，请用[第 1.1 节的预览命令](#11-离线预览前-10-句)。

```powershell
.\scripts\bidirectional_interaction\run.ps1 -RunId bidirectional-r3-demo `
  -TrfRun output/trf_inference/TRF-1222 `
  -HelpfulnessRun output/helpfulness_inference/Helpfulness-1222 `
  -InteractionRounds 3 -Limit 10 -Workers 4
```

**`-Workers 4` 表示两位专家、所有句子合计最多同时发出 4 个请求。** 例如，第 1 句的两位专家占用 2 个名额，第 2 句的两位专家也占用 2 个名额。

- 第 1 句的两份答案都保存成功后，就可以进入第 2 轮，不需要等第 2 句。
- 如果第 1 句只有一位专家成功，程序会保留它的答案，暂停这句话。其他句子照常处理。
- 省略 `-Workers` 时，程序一次发一个请求，同一轮先问 TRF，再问 Helpfulness。双方看到的仍然是上一轮的答案。

#### Output

- `output/bidirectional_interaction/bidirectional-r3-demo/`（上面命令新建的运行目录，终端摘要里的 `run_root` 指向这里）

第 3.2 节到第 4.1 节引用的是完整运行 `Bidirectional-r3-1222` 的文件。要查看自己试跑的结果，把下列路径中的运行名换成 `bidirectional-r3-demo`。

- `output/bidirectional_interaction/Bidirectional-r3-1222/input_snapshot.json`（本次选中的原句、基础预测、原始问答和复核任务）
- `output/bidirectional_interaction/Bidirectional-r3-1222/manifest.json`（两位专家的来源、模型配置、交互轮数、运行状态和用量）
- `output/bidirectional_interaction/Bidirectional-r3-1222/checkpoints.jsonl`（每句各轮的对照内容、回复、预测和错误，运行中的最新记录见[第 4.1 节](#41-保存进度和统计用量)）

### 3.2 从模型回复中找出技能位置

**[runner.py](../code/bidirectional_interaction/runner.py)**（接收回复）、**[parse_answers.py](../code/self_annotator/parse_answers.py)**（读取标签）、**[skill_spans.py](../code/common/skill_spans.py)**（比对原句并生成预测）

#### Input

- `output/bidirectional_interaction/Bidirectional-r3-1222/input_snapshot.json`（取 `idx=5` 的 `sentence`，用于核对原文）
- `output/bidirectional_interaction/Bidirectional-r3-1222/checkpoints.jsonl`（取同一句的 `rounds[2].helpfulness.content`，即第 3 轮 Helpfulness 的回复）

下面是 Helpfulness 在第 3 轮返回的原始标注。

```json
{
  "annotated_sentence": "As a promotor you therefore need to <skill>engage people</skill> in the streets and <skill>inspire</skill> them to support the cause by <skill>conveying knowledge</skill> about how <ORGANIZATION> works ."
}
```

#### Process

1. **检查标签。** 模型用 `<skill>...</skill>` 圈出技能。标签要成对，不能嵌套或重叠，也不能只圈住空白。没有技能时，原样返回整句。
2. **核对原句。** 去掉标签后，文字、空格、大小写和标点都应与原句相同。如果标签外的个别乱码被换成了等长字符，程序会按[原文还原规则](trf_inference.md#18-校验技能标签与字符跨度)检查能否还原。普通文字被改写或增删时，该次回复记为 `format_error`。
3. **计算位置。** 从 0 开始数原句字符，标签本身不占位置。`inspire` 从位置 69 开始，共 7 个字符，所以 `start=69`、`end=76`。用 `sentence[69:76]` 恰好能取出这个词。

#### Output

- `result["content"]`（本次收到的回复原文）
- `result["prediction"]`（解析成功后包含 `has_skill` 和 `spans`。没有技能时为 `{"has_skill":false,"spans":[]}`，处理失败时为 `None`）
- `result["status"]`（成功为 `complete`，请求失败为 `request_error`，回复格式不合要求为 `format_error`）
- `result["error"]`（失败时记录错误类型和脱敏后的说明）

### 3.3 查看每轮结果和最终预测

**[state.py](../code/bidirectional_interaction/state.py)**（判断本句完成了几轮）、**[runner.py](../code/bidirectional_interaction/runner.py)**（导出轮次和结果）、**[run_contract.py](../code/common/run_contract.py)**（写入预测与状态文件）

#### Input

- `state.record`（这句话的编号、原句和两位专家的初始答案）
- `state.rounds`（每轮双方的预测、状态和错误）
- `state.completed_rounds`（双方都已成功的轮数）

#### Process

查某句话时，先在 `statuses.jsonl` 里找它的 `idx`，再看 `rounds.jsonl` 和两份最终预测。

| 想知道什么         | 看哪个字段                                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------------------- |
| 这句话交互完了吗   | `status`。全部轮次都成功才是 `complete`                                                          |
| 做到第几轮了       | `current_round` 是当前轮次，`completed_rounds` 是双方都完成的轮数                                |
| 哪一位专家出了问题 | `branches.trf` 和 `branches.helpfulness` 各自的 `status`、`error`                            |
| 每轮各自标了什么   | `rounds.jsonl` 里的 `trf_prediction` 和 `helpfulness_prediction`。一轮双方都成功后才有该轮记录 |
| 两位专家意见一致吗 | `agrees` 比较两份完整预测。所有技能的文字和位置都相同才是 `true`                                 |

**第 5 句完成了三轮交互，但最终标注仍有两处不同。** 在 `statuses.jsonl` 中，`status="complete"` 表示两位专家都完成了三轮，`agrees=false` 表示两份最终预测有差异。

| 第 5 句的最终预测 | TRF | Helpfulness |
| --- | --- | --- |
| 第一处 | `engage people` | `engage people` |
| 第二处 | `inspire them to support the cause` | `inspire` |
| 第三处 | `conveying knowledge about how <ORGANIZATION> works` | `conveying knowledge` |

在这批完成交互的 325 句中，最终有 284 句的两份标注完全相同，41 句仍有分歧。这里统计的是两位专家是否一致，不能据此判断标注是否正确。

#### Output

- `output/bidirectional_interaction/Bidirectional-r3-1222/statuses.jsonl`（每句一行，双方共用。未完成全部轮次时，`agrees` 为 `null`）
- `output/bidirectional_interaction/Bidirectional-r3-1222/rounds.jsonl`（每句每个已完成的交互轮次占一行，从第 1 轮开始）
- `output/bidirectional_interaction/Bidirectional-r3-1222/trf/predictions.jsonl`（TRF 最后一轮的预测）
- `output/bidirectional_interaction/Bidirectional-r3-1222/helpfulness/predictions.jsonl`（Helpfulness 最后一轮的预测）

`idx=223` 在基础推理阶段就缺少 TRF 的有效答案，状态为 `skipped_source_invalid`。这句话没有进入交互，两份最终预测里的 `prediction` 都是 `null`。同样，只要最后一轮还有一方没完成，两份最终预测就都会保持 `null`。已完成的轮次仍能在 `rounds.jsonl` 里查看。

<details>
<summary>查看第 5 句的最终状态及两份预测原文</summary>

`statuses.jsonl` 中的记录如下。

```json
{
  "idx": 5,
  "status": "complete",
  "completed_rounds": 3,
  "current_round": 3,
  "branches": {
    "trf": {"status": "complete", "error": null},
    "helpfulness": {"status": "complete", "error": null}
  },
  "agrees": false
}
```

`trf/predictions.jsonl` 中的记录如下。

```json
{
  "idx": 5,
  "sentence": "As a promotor you therefore need to engage people in the streets and inspire them to support the cause by conveying knowledge about how <ORGANIZATION> works .",
  "prediction": {
    "has_skill": true,
    "spans": [
      {"text": "engage people", "start": 36, "end": 49},
      {"text": "inspire them to support the cause", "start": 69, "end": 102},
      {"text": "conveying knowledge about how <ORGANIZATION> works", "start": 106, "end": 156}
    ]
  }
}
```

`helpfulness/predictions.jsonl` 中的记录如下。

```json
{
  "idx": 5,
  "sentence": "As a promotor you therefore need to engage people in the streets and inspire them to support the cause by conveying knowledge about how <ORGANIZATION> works .",
  "prediction": {
    "has_skill": true,
    "spans": [
      {"text": "engage people", "start": 36, "end": 49},
      {"text": "inspire", "start": 69, "end": 76},
      {"text": "conveying knowledge", "start": 106, "end": 125}
    ]
  }
}
```

</details>

要把两份最终预测交给 [Fusion Agent](fusion_agent.md#11-准备来源清单)，把来源清单里的 `trf` 和 `helpfulness` 都设为 `output/bidirectional_interaction/Bidirectional-r3-1222`。Fusion 会分别进入对应的子目录读取预测。

## 4. 保存进度与断点恢复

### 4.1 保存进度和统计用量

**[checkpoints.py](../code/bidirectional_interaction/checkpoints.py)**（保存每轮的进度）、**[usage.py](../code/bidirectional_interaction/usage.py)**（统计请求用量）、**[executor.py](../code/bidirectional_interaction/executor.py)**（记录并发和耗时）、**[runner.py](../code/bidirectional_interaction/runner.py)**（更新运行清单）

#### Input

- `state.rounds[-1]`（当前轮双方看到的内容和处理状态）
- `branch`（本次回答的专家，取 `"trf"` 或 `"helpfulness"`）
- `result`（本次请求的回复、预测、错误和用量）

#### Process

第一轮开始前，程序先保存两位专家将要看到的内容。之后，每收到一份回复就保存一次。准备好下一轮双方的第 7 条消息时，也会把它们一起保存。

运行中如果想知道进展，先看终端和 `manifest.json`。每当一句话全部完成或因错误暂停，程序会更新清单。最新的逐条记录在 `checkpoint_updates.jsonl` 里。正常结束或恢复运行时，程序会合并这些记录，再更新预测、状态和用量文件。中断时如果能安全写入，也会执行这一步。

#### Output

- `output/bidirectional_interaction/Bidirectional-r3-1222/checkpoint_updates.jsonl`（临时日志，每行保存新一轮双方的第 7 条消息，或一位专家的一次尝试。合并成功后自动清除）
- `output/bidirectional_interaction/Bidirectional-r3-1222/checkpoints.jsonl`（完整进度，每轮保留双方各自的 `workspace`、最近一次回复、预测、错误和历次用量 `usage_attempts`）
- `output/bidirectional_interaction/Bidirectional-r3-1222/usage.jsonl`（每次已保存的尝试占一行，用 `idx`、`round`、`branch` 和 `attempt` 定位）
- `output/bidirectional_interaction/Bidirectional-r3-1222/manifest.json`（`usage_summary` 汇总历次用量，`performance` 记录最近一次实际发出请求时的速度、耗时和重试次数）

**计划请求 1950 次，为什么实际记录了 1951 次？** 325 句各交互 3 轮，两位专家每轮各回答一次，正常需要 1950 次。第 116 句第 3 轮的 TRF 回复出现格式错误，恢复时多请求了 1 次。最终 TRF 记录了 976 次尝试，Helpfulness 记录了 975 次。

| 要查的用量                     | `manifest.json` 中的字段                                                                           |
| ------------------------------ | ---------------------------------------------------------------------------------------------------- |
| 累计请求次数，包括失败的尝试   | `usage_summary.overall.calls`                                                                      |
| TRF 累计使用的 token 数        | `usage_summary.by_branch.trf.total_tokens`                                                         |
| 第 2 轮 Helpfulness 的请求次数 | `usage_summary.by_round["2"].helpfulness.calls`                                                    |
| 输入中有多少比例命中了缓存     | `usage_summary.overall.cache_hit_rate`，即缓存 token 数除以输入 token 数。输入为 0 时值为 `null` |

### 4.2 从断点恢复

**[runner.py](../code/bidirectional_interaction/runner.py)**（读取原运行设置）、**[checkpoints.py](../code/bidirectional_interaction/checkpoints.py)**（合并进度）、**[state.py](../code/bidirectional_interaction/state.py)**（判断本轮谁还没完成）、**[executor.py](../code/bidirectional_interaction/executor.py)**（安排后续请求）

#### Input

- `args.run_id`（`-RunId`，填写需要继续的运行名。下方命令沿用第 3.1 节的 `bidirectional-r3-demo`）
- `args.resume`（`-Resume` / `--resume`，继续正式运行，不能和 `-Preview` 一起用）
- `args.workers`（`-Workers`，本例从 4 调低到 2）
- `output/bidirectional_interaction/bidirectional-r3-demo/manifest.json`（原运行的来源、模型设置、轮数和进度）
- `output/bidirectional_interaction/bidirectional-r3-demo/input_snapshot.json`（原句、基础预测、六条原始问答消息和复核任务）
- `output/bidirectional_interaction/bidirectional-r3-demo/checkpoints.jsonl`（已保存的轮次和双方各自的进度）
- `output/bidirectional_interaction/bidirectional-r3-demo/checkpoint_updates.jsonl`（若存在，读取尚未合并的完整记录）

#### Process

需要暂停时可以按 `Ctrl+C`。并发运行时程序会停止发送新请求，等已发出的请求返回或超时，再保存结果。**请保留整个正式运行目录**，特别是还没合并的临时日志。

```powershell
.\scripts\bidirectional_interaction\run.ps1 -RunId bidirectional-r3-demo -Resume -Workers 2
```

恢复时，程序先读回原来的输入和进度，再判断每句话该从哪里继续。

| 逐句状态                              | 恢复时怎么处理                                                   |
| ------------------------------------- | ---------------------------------------------------------------- |
| `complete`                          | 已经跑完全部轮次，不再请求                                       |
| `pending`                           | 继续当前轮还没完成的部分。如果上一轮双方刚好都成功，就准备下一轮 |
| `request_error` 或 `format_error` | 用这一轮原先准备好的消息，只重试没有成功的专家                   |
| `skipped_source_invalid`            | 基础推理没有完成，仍然跳过。修复基础结果后要换一个运行名重新开始 |

**实际重试发生在第 116 句。** `Bidirectional-r3-1222` 中 `idx=116` 的原句是 `Understanding of UX development process`。在 `output/bidirectional_interaction/Bidirectional-r3-1222/usage.jsonl` 中筛选 `idx=116`、`round=3`，可以看到三条记录。

| 专家 | 尝试序号 `attempt` | 状态 `status` | 本次用量 `total_tokens` |
| --- | ---: | --- | ---: |
| TRF | 1 | `format_error` | 1965 |
| TRF | 2 | `complete` | 1967 |
| Helpfulness | 1 | `complete` | 3460 |

Helpfulness 第一次就成功了。TRF 第一次返回的内容未通过格式检查，恢复时只有 TRF 又请求了一次。重试仍使用第 2 轮的两份答案。第 3 轮完成后，双方都把整句标成了技能。

```json
{
  "annotated_sentence": "<skill>Understanding of UX development process</skill>"
}
```

因此，`statuses.jsonl` 中第 116 句的最终状态是 `complete`，`agrees` 为 `true`。要查之前失败过几次，需要看 `usage.jsonl` 中的尝试记录。

#### Output

- `output/bidirectional_interaction/bidirectional-r3-demo/checkpoints.jsonl`（合并上次和本次的进度）
- `output/bidirectional_interaction/bidirectional-r3-demo/rounds.jsonl`（补上新完成的轮次）
- `output/bidirectional_interaction/bidirectional-r3-demo/statuses.jsonl`（更新每句话和两位专家的最新状态）
- `output/bidirectional_interaction/bidirectional-r3-demo/trf/predictions.jsonl`（更新 TRF 的最终预测）
- `output/bidirectional_interaction/bidirectional-r3-demo/helpfulness/predictions.jsonl`（更新 Helpfulness 的最终预测）
- `output/bidirectional_interaction/bidirectional-r3-demo/usage.jsonl`（保留失败的尝试，补上本次重试的用量）
- `output/bidirectional_interaction/bidirectional-r3-demo/manifest.json`（更新整体状态、进度和累计用量）

恢复时可以调整 `-Workers`。来源目录、句数限制和轮数可以省略，重新指定时必须与原运行一致。如果所有请求都已经完成，程序只根据断点重新生成结果文件，无需 API 密钥。

要调整交互轮数或换用更新后的基础推理结果，请用新的 `-RunId` 启动正式运行。

全部句子完成时，整体状态为 `completed`。这次第 116 句重试成功后，第 223 句仍因基础推理失败而跳过，所以整批运行仍显示 `completed_with_errors`，并返回非零退出码。其余 325 句的结果已保存。
