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

双向交互让两位专家参考对方的标注，沿用各自的分析方法，回到原句判断自己的答案是否需要修改。**最后会得到两份预测，双方可以有不同意见。** 如果需要把两份预测汇成一份，可以再交给 [Fusion Agent](fusion_agent.md) 复核。

第一次使用时，先[离线预览前 10 句](#11-离线预览前-10-句)，再[正式运行](#31-正式运行)。已有运行记录时，可以直接[查看结果](#33-查看每轮结果和最终预测)或[从断点恢复](#42-从断点恢复)。

## 总体流程结构

```text
sources.py       读取 TRF 和 Helpfulness 的基础推理结果
    ↓
                 按句子编号 idx 配对，选取本次要处理的句子
    ├─ 任一方没完成基础推理 → 记下原因，跳过这句话
    └─ 双方都完成
         ↓
state.py         用上一轮的两份标注同时准备双方的工作区
revision.py      选择 revision_focus 时，按各自视角整理近期变化并生成复核提示
prompts.py       每位专家各收到 6 条或 8 条消息
    ├─ 离线预览 → 保存第一轮输入，到此结束
    └─ 正式运行
         ↓
executor.py      TRF 给出本轮标注    Helpfulness 给出本轮标注
                       ↓                    ↓
skill_spans.py   核对带标签的原句，算出每项技能的位置
checkpoints.py   每收到一份结果就保存一次进度
    ├─ 任一方失败 → 保留成功的一方，暂停这句话
    ├─ 双方成功，还有下一轮 → 交换本轮答案，再各自判断是否需要修改
    └─ 双方完成最后一轮
         ↓
runner.py        分别导出 TRF 和 Helpfulness 的最终预测
```

**第 0 轮**指两位专家已经做完的基础推理。**第 1 轮**看第 0 轮的答案，**第 2 轮**看第 1 轮的答案。即使 TRF 先回答，Helpfulness 也要到下一轮才能看到这次的新答案。

下文用归档 `output/bidirectional_interaction/Bidirectional-r3-1222/` 展示[第 5 句的三轮标注](#24-第-5-句的三轮标注)和[第 116 句的失败重试](#42-从断点恢复)。这批记录使用当时的交互提示词，仅供查阅。预览和新实验使用符合[当前初判协议](../README.md#基线共用目标句初判)的 `trf-demo` 和 `helpfulness-demo`。

新建时用两份 `mode="inference"` 清单的 `branch` 区分专家，并按 `results_sha256` 核对预测、状态和过程文件。双向运行的 `mode` 为 `bidirectional`。`sources.trf` 和 `sources.helpfulness` 各只含 `path`、`run_id`。`settings.branches` 下每路分别保存 `model` 和 `generation`。所有双向清单都必须显式记录 `settings.interaction_workspace`。

| 工作区策略 | `manifest.json` 的 `settings` | `input_snapshot.json` 顶层 |
| --- | --- | --- |
| `latest`（默认） | `interaction_workspace`、`interaction_rounds`、`limit`、`branches`，不得含 `revision_memory` | 仅 `records`，不得含 `revision_prompt_pack` |
| `revision_focus` | 除上述四项，还必须有 `revision_memory`，固定 `window_rounds=2`、`max_changes=6`、`max_returns=4`、`budget={"unit":"utf8_bytes","limit":1280}` | `records` 和 `revision_prompt_pack`，后者冻结 `common`、`region_note`、`suffix_lines=9` |

恢复时先检查字段集合。`config_sha256` 绑定运行配置，包括 `settings` 中的策略和可选的 `revision_memory`。`input_sha256` 只根据 `records` 中的原句、来源状态、预测、基线助手回复等业务数据计算，不包括用户提示词、基础交互任务文本或 `revision_prompt_pack`。旧清单若缺少策略字段，不能按默认值续跑。

以下命令在项目根目录用 PowerShell 执行，文件路径也从这里算起。为了方便试跑，预览和新建运行的命令都只取前 10 句，并使用独立的运行名。

## 1. 准备输入与离线预览

### 1.1 离线预览前 10 句

**[run.ps1](../scripts/bidirectional_interaction/run.ps1)**（启动脚本）、**[preview.py](../code/bidirectional_interaction/preview.py)**（进入预览模式）、**[runner.py](../code/bidirectional_interaction/runner.py)**（准备输入并保存预览文件）

#### Input

- `output/trf_inference/trf-demo/`（`-TrfRun` / `--trf-run`，已有的 [TRF 基础推理](trf_inference.md)结果）
- `output/helpfulness_inference/helpfulness-demo/`（`-HelpfulnessRun` / `--helpfulness-run`，已有的 [Helpfulness 基础推理](helpfulness_inference.md)结果）
- `args.run_id`（`-RunId` / `--run-id`，本次预览名为 `bidirectional-preview`）
- `args.interaction_rounds`（`-InteractionRounds` / `--interaction-rounds`，要交互几轮，填正整数，默认 1，本例为 3）
- `args.interaction_workspace`（`-InteractionWorkspace` / `--interaction-workspace`，默认 `latest`。选择 `revision_focus` 可复核双方的近期标注变化）
- `args.limit`（`-Limit` / `--limit`，按 `idx` 从小到大取前几句，填正整数，省略时处理全部句子）
- `preview`（PowerShell 使用 `-Preview`。直接用 Python 时运行 `preview.py`，无需 API 密钥）

#### Process

两个目录都要选基础推理的正式运行目录，里面应当有 `manifest.json`。如果使用自己的数据，替换下面命令里的两个目录即可。

```powershell
.\scripts\bidirectional_interaction\run.ps1 -RunId bidirectional-preview `
  -TrfRun output/trf_inference/trf-demo `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -InteractionRounds 3 -Limit 10 -Preview
```

**预览只准备第一轮输入。** 第 2、3 轮要用上一轮的新答案，预览时还看不到这两轮的消息。再次预览时请换一个未使用的 `-RunId`，避免与已有目录重名。

#### Output

- `output/bidirectional_interaction/.previews/bidirectional-preview/input_snapshot.json`（原句、两位专家的基础预测、各自的基线对话和交互任务）
- `output/bidirectional_interaction/.previews/bidirectional-preview/checkpoints.jsonl`（第一轮双方将要对照的答案，见[第 2.2 节](#22-交换上一轮的两份答案)）
- `output/bidirectional_interaction/.previews/bidirectional-preview/statuses.jsonl`（逐句查看哪些句子可以开始，哪些会跳过）
- `output/bidirectional_interaction/.previews/bidirectional-preview/manifest.json`（来源目录、模型设置、轮数和用量汇总）
- `output/bidirectional_interaction/.previews/bidirectional-preview/rounds.jsonl`（已完成轮次，预览时为空）
- `output/bidirectional_interaction/.previews/bidirectional-preview/usage.jsonl`（每次请求的用量，预览时为空）
- `output/bidirectional_interaction/.previews/bidirectional-preview/trf/predictions.jsonl`（TRF 的最终预测，预览时每句的 `prediction` 都是 `null`）
- `output/bidirectional_interaction/.previews/bidirectional-preview/helpfulness/predictions.jsonl`（Helpfulness 的最终预测，预览时同样为 `null`）

先看终端摘要里的 `statuses` 和 `planned_logical_calls`。本例前 10 句都可以交互。每句每轮两位专家各回答一次，所以正式运行的计划请求数为 `10 句 × 3 轮 × 2 位专家 = 60 次`。**本次预览实际请求 0 次。**

在预览命令中加上 `-InteractionWorkspace revision_focus` 并换一个预览名，终端摘要会多出 `interaction_workspace`、`revision_memory`、`revision_prompt_pack`（值为 `input_snapshot.json#revision_prompt_pack`）和 `first_interaction_requests`。最后一项列出首个可交互样本的 `idx`、`round` 和两侧 `messages`。若没有可交互样本，该项为 `null`，另有 `interaction_note` 说明原因。第 1 轮还没有轮间变化，想看复核提示可直接读第 2.5 节的离线示例。

### 1.2 检查哪些句子可以交互

**[sources.py](../code/bidirectional_interaction/sources.py)**（读取并核对两份结果）、**[run_contract.py](../code/common/run_contract.py)**（检查运行清单）、**[io_utils.py](../code/common/io_utils.py)**（按编号读取记录）、**[skill_spans.py](../code/common/skill_spans.py)**（核对技能位置）

#### Input

**TRF 用到的文件**

- `output/trf_inference/trf-demo/manifest.json`（运行类型、模型和生成参数）
- `output/trf_inference/trf-demo/predictions.jsonl`（句子编号、原句和最终预测）
- `output/trf_inference/trf-demo/statuses.jsonl`（每句是否完成、出错原因）
- `output/trf_inference/trf-demo/process.jsonl`（初判来源、初判结果和后续模型回复）
- `output/trf_inference/trf-demo/prompts/records.json`（三个阶段的提示词和原句）

**Helpfulness 用到的文件**

- `output/helpfulness_inference/helpfulness-demo/manifest.json`（运行类型、模型和生成参数）
- `output/helpfulness_inference/helpfulness-demo/predictions.jsonl`（句子编号、原句和最终预测）
- `output/helpfulness_inference/helpfulness-demo/statuses.jsonl`（每句是否完成、出错原因）
- `output/helpfulness_inference/helpfulness-demo/process.jsonl`（初判来源、初判结果和后续模型回复）
- `output/helpfulness_inference/helpfulness-demo/prompts.jsonl`（实际使用的提示词，评分和理由取自第 2 阶段的对话历史）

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

每位专家每轮回答 1 次。当前基线直接使用共识时，初步标注与 Stage 2 任务合在一条用户消息里，基线前缀共 4 条，追加工作区和交互任务后共 6 条。未决句有额外一对裁决问答，共 8 条。任意一方为 `skipped_abstained` 时跳过该句。

以下按归档示例的 8 条消息编号。以 TRF 为例，前 6 条是它自己的基线问答 P，第 7 条是工作区 W，第 8 条是交互任务 T。默认 `latest` 每轮只替换 W。`revision_focus` 在有变化入选时，会在 W 末尾附上变化记录，在 T 的输出要求前加入复核提示。两种策略的消息条数相同。

### 2.1 保留本方基线对话

**[sources.py](../code/bidirectional_interaction/sources.py)**（还原原始问答）、**[runner.py](../code/bidirectional_interaction/runner.py)**（保存输入快照）

#### Input

- `prompts["prompts"]` 保存三个阶段的任务文本。
- `responses["stage1"]` 保存初判内容、来源 `source` 和决策状态 `decision_status`。
- `responses["stage2"]["content"]` 和 `responses["stage3"]["content"]` 保存本方的证据分析和最终回答。

#### Process

[共用对话还原函数](../code/common/inference_conversation.py)先核对初判来源和状态，再按实际发送顺序构造固定前缀 `prefix`。每对问答的角色依次为 `user` 和 `assistant`。

| 初判状态 | 前缀开头 | 后续问答 | 前缀长度 |
| --- | --- | --- | --- |
| `accepted`、`negative` | 初步标注与 Stage 2 任务合成一条用户消息 | Stage 2 回答和 Stage 3 问答 | 4 条 |
| `unsolved` | 五次采样证据与共享裁决问答 | Stage 2、3 各一对问答 | 6 条 |
| `abstained` | 跳过该句 | 无 | 0 条 |

**两位专家只交换技能跨度标注及其变化。** TRF 的示例和线索词、Helpfulness 的示例、评分和理由都保留在各自的固定前缀 `prefix` 中。

#### Output

- `record["branches"]["trf"]["prefix"]`（TRF 的 4 条或 6 条基线消息）
- `record["branches"]["helpfulness"]["prefix"]`（Helpfulness 的 4 条或 6 条基线消息）

两组消息都保存在第 1.1 节的 `input_snapshot.json` 中。交互时直接复用基线消息，无需重新请求模型生成初判。

### 2.2 交换上一轮的两份答案

**[state.py](../code/bidirectional_interaction/state.py)**（确定本轮使用哪两份答案）、**[prompts.py](../code/bidirectional_interaction/prompts.py)**（生成第 7 条消息）、**[checkpoints.py](../code/bidirectional_interaction/checkpoints.py)**（保存本轮输入）

#### Input

- `self.record["sentence"]`（正在处理的原句）
- `self.record["branches"]`（第 1 轮从这里读取两位专家的基础预测）
- `self.rounds[-1]`（从第 2 轮开始，读取刚刚完成的上一轮结果）
- `revision_focus` 还从同一句的已完成轮次和基线中取出窗口内的标注，用于比较本方和对方各自的变化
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

### 2.3 参考对方的标注，判断自己的答案是否需要修改

**[task.txt](../code/bidirectional_interaction/prompt_template/task.txt)**（共用交互模板）、**[prompts.py](../code/bidirectional_interaction/prompts.py)**（填入专家名称和目标原句，组装请求）、**[state.py](../code/bidirectional_interaction/state.py)**（取出本方本轮的消息）

#### Input

- `source["prefix"]`（第 1～6 条，本方基础推理的问答）
- `self.rounds[-1][branch]["workspace"]`（第 7 条，本轮对照的两份答案）
- `source["task"]`（第 8 条的基础任务，含回复格式和目标原句。若 W 中有变化记录，还需用快照中的提示包还原本轮 T）

#### Process

最后两条消息的角色都是 `user`。两位专家共用基础任务模板。对于同一句话，基础任务只有首行的 `<branch>` 分别填为 `TRF` 和 `Helpfulness`。各自的分析方法和证据已经保存在 P 中。

每位专家参考 W 中对方上一轮的回答，判断自己的标注是否有遗漏、误标或边界偏差。以第 5 句的第二处标注为例，看到对方只标了 `inspire`，TRF 可以回到原句，结合自己的分析判断 `them to support the cause` 是否属于这项技能。只有依据充分才修改，否则保留自己的标注。Helpfulness 也从自身视角做同样的判断。双方可以继续持有不同意见。

<details>
<summary>用当前模板生成第 5 句的基础任务 T（以 TRF 为例）</summary>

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

Target sentence: "As a promotor you therefore need to engage people in the streets and inspire them to support the cause by conveying knowledge about how <ORGANIZATION> works ."
```

</details>

#### Output

- `messages`（`render_messages()` 返回的八条消息，一次发给一位专家。下一轮会替换第 7 条，按当轮 W 决定第 8 条是否加入复核提示）

<details>
<summary>从历史归档还原第 5 句当时的完整请求，不调用模型</summary>

下面直接读取归档快照中当时的 T，默认显示当时 TRF 在第 1 轮收到的八条消息。把 `round_number` 改为 2 或 3 就能查看后续轮次，把 `branch` 改成 `"helpfulness"` 就能看另一位专家收到的消息。新建的 `revision_focus` 运行还需要还原复核提示，方法见第 2.5 节。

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

**第 1 轮结束时，双方的三处标注完全相同。** 第 2 轮开始时，两人看到的也都是这份相同的标注。这一轮 TRF 改了两处范围，Helpfulness 到第 3 轮才看到这些改动。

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

### 2.5 第 5 句的边界为什么值得再看一次？

**以下片段是离线重建。** `Bidirectional-r3-1222` 是历史归档。这里沿用第 2.4 节记录的标注，用当前的[工作区与复核模板](../code/bidirectional_interaction/revision.py)重建 `revision_focus` 下的 W 和 T。归档请求里没有这些新增片段，也不能由此推断使用新策略后模型会怎样回答。

**第 1 轮（`source_round=0`）** 的 W 列出两份基线标注。第 2 轮起，程序取最近最多 3 对已完成的预测，分别沿两位专家自己的时间顺序比较相邻标注，最多比较两次轮间变化。例如，准备第 3 轮时比较第 0、1、2 轮，准备第 4 轮时只比较第 1、2、3 轮。若两人一直意见不同却都没改过，分歧已在 W 的两份完整标注中可见，不写入 `interaction_memory`。第 1 轮、窗口内没有变化或没有记录能入选时，W、T 都与同轮 `latest` 逐字节相同。

**第 2 轮，双方刚刚达成一致。** 只看第 1 轮的答案，看不出 TRF 曾经标得更长。对照基线，TRF 缩短了两处边界，Helpfulness 没改。`round` 记录变化发生在哪一轮。`actor` 相对于接收消息的专家，因而同一修改在两侧分别记为 `self` 和 `peer`。一直没变的 `engage people` 不占记录名额。

TRF 的 W 末尾空一行，追加这一行。

```text
interaction_memory: {"changes":[{"round":1,"actor":"self","before":["inspire them to support the cause"],"after":["inspire"]},{"round":1,"actor":"self","before":["conveying knowledge about how <ORGANIZATION> works"],"after":["conveying knowledge"]}]}
```

Helpfulness 的 W 末尾追加这一行。

```text
interaction_memory: {"changes":[{"round":1,"actor":"peer","before":["inspire them to support the cause"],"after":["inspire"]},{"round":1,"actor":"peer","before":["conveying knowledge about how <ORGANIZATION> works"],"after":["conveying knowledge"]}]}
```

**准备第 3 轮时，可以看到 TRF 在第 2 轮把两处边界改回了基线。** 同一局部的 `X → Y → X` 合成一条往返记录。`returned_to_round: 0` 表示第 2 轮恢复了该处的第 0 轮标注。第 1 轮缩短边界的记录已折叠，两个位置合计只占两条。

TRF 看到自己的两次往返。

```text
interaction_memory: {"changes":[{"round":2,"actor":"self","before":["inspire"],"after":["inspire them to support the cause"],"returned_to_round":0},{"round":2,"actor":"self","before":["conveying knowledge"],"after":["conveying knowledge about how <ORGANIZATION> works"],"returned_to_round":0}]}
```

Helpfulness 看到对方的两次往返。

```text
interaction_memory: {"changes":[{"round":2,"actor":"peer","before":["inspire"],"after":["inspire them to support the cause"],"returned_to_round":0},{"round":2,"actor":"peer","before":["conveying knowledge"],"after":["conveying knowledge about how <ORGANIZATION> works"],"returned_to_round":0}]}
```

**这两轮的 T 在哪里变化？** 程序在 `Skill is the only label.` 开始的最后 9 行前插入以下两行，随后空一行，保留原来的输出要求和目标句。

```text
[Revision review]
Review the recorded annotation changes against the original sentence. Annotations and changes from either expert may be incorrect. Make an independent judgment from textual evidence, regardless of agreement, revision order, or frequency.
```

提示要求两位专家独立依据原句判断。双方曾经同意、谁改得更晚、某个答案出现得更多，都不能说明该标注正确。

**如何选择记录？** 先选往返，再按轮次从新到旧、同轮 `actor="self"` 优先于 `actor="peer"`、原句位置从前到后排序。片段在原句中重复才给出 `region`。若在这个区域内仍无法唯一定位，再加 `before_offsets` 和 `after_offsets`，按原句从 0 开始的 Unicode 码点计数，右端不含。只要有一条入选记录带 `region`，就在 `[Revision review]` 前共用一行[位置说明](../code/common/prompt_template/revision_region.txt)。

每位专家每次请求最多选 **6 条变化，其中往返最多 4 条**。W 的 `\n\ninteraction_memory: {"changes":[...]}` 与 T 的复核提示、可选位置说明和分隔换行合计最多增加 **1280 个 UTF-8 字节**。过长的记录整条跳过，继续尝试较短的后续记录。往返满额后仍可选普通变化。在第 5 句的重建示例中，第 2 轮每侧请求增加 509 字节，第 3 轮每侧增加 553 字节。无需额外蒸馏请求，K 轮每句仍计划 2K 次逻辑调用。

<details>
<summary>离线核查当前 revision_focus 运行中的某一轮</summary>

使用新运行快照中的基础任务和提示包，从 `checkpoints.jsonl` 取同一句的 `rounds`。[explain_interaction_round()](../code/bidirectional_interaction/revision.py) 只用目标轮之前已完成的标注，按分支返回候选、入选项、跳过原因、实际新增字节和重建消息。下例假定第 2 轮已完成。请把目录名换成自己的运行名。

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, "code")
from bidirectional_interaction.revision import explain_interaction_round

root = Path("output/bidirectional_interaction/bidirectional-focus-r3")
settings = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["settings"]
snapshot = json.loads((root / "input_snapshot.json").read_text(encoding="utf-8"))
record = next(r for r in snapshot["records"] if r["idx"] == 5)
with (root / "checkpoints.jsonl").open(encoding="utf-8") as file:
    steps = next(r["rounds"] for r in map(json.loads, file) if r["idx"] == record["idx"])

audit = explain_interaction_round(
    record, steps, 3, settings["interaction_rounds"], snapshot["revision_prompt_pack"],
    config=settings["revision_memory"],
)
for branch, view in audit.items():
    print(branch, view["added_bytes"], view["memory_line"], view["omitted_counts"])
```

若要核对已冻结的请求，直接取该轮断点的 `workspace`，用同模块的 `render_task_for_workspace()` 和冻结提示包还原 T，再调用 `render_messages(prefix, workspace, task)`。这也是失败重试时的做法，不重新挑选变化。

</details>

## 3. 正式运行与查看结果

### 3.1 正式运行

**[run.ps1](../scripts/bidirectional_interaction/run.ps1)**（启动脚本）、**[runner.py](../code/bidirectional_interaction/runner.py)**（组织交互）、**[qwen_runtime.py](../code/common/qwen_runtime.py)**（读取模型设置）

**[executor.py](../code/bidirectional_interaction/executor.py)**（安排两位专家的请求）、**[concurrent_executor.py](../code/common/concurrent_executor.py)**（控制并发数）、**[qwen_client.py](../code/common/qwen_client.py)**（调用模型）

#### Input

- `output/trf_inference/trf-demo/`（`-TrfRun`，TRF 的基础推理目录）
- `output/helpfulness_inference/helpfulness-demo/`（`-HelpfulnessRun`，Helpfulness 的基础推理目录）
- `args.run_id`（`-RunId` / `--run-id`，本例为 `bidirectional-r3-demo`。以英文字母或数字开头，其余可用英文字母、数字、点、下划线和连字符）
- `args.interaction_rounds`（`-InteractionRounds`，本例交互 3 轮）
- `args.interaction_workspace`（`-InteractionWorkspace` / `--interaction-workspace`，本例沿用默认 `latest`。要运行第 2.5 节的策略，请加 `-InteractionWorkspace revision_focus`，并使用独立的 `-RunId`，如 `bidirectional-focus-r3`）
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
  -TrfRun output/trf_inference/trf-demo `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-demo `
  -InteractionRounds 3 -Limit 10 -Workers 4
```

**`-Workers 4` 表示两位专家、所有句子合计最多同时发出 4 个请求。** 例如，第 1 句的两位专家占用 2 个名额，第 2 句的两位专家也占用 2 个名额。

- 第 1 句的两份答案都保存成功后，就可以进入第 2 轮，不需要等第 2 句。
- 如果第 1 句只有一位专家成功，程序会保留它的答案，暂停这句话。其他句子照常处理。
- 省略 `-Workers` 时，程序一次发一个请求，同一轮先问 TRF，再问 Helpfulness。双方看到的仍然是上一轮的答案。

#### Output

- `output/bidirectional_interaction/bidirectional-r3-demo/`（上面命令新建的运行目录，终端摘要里的 `run_root` 指向这里）

第 3.2 节到第 4.1 节引用的是完整运行 `Bidirectional-r3-1222` 的文件。要查看自己试跑的结果，把下列路径中的运行名换成 `bidirectional-r3-demo`。

- `output/bidirectional_interaction/Bidirectional-r3-1222/input_snapshot.json`（归档的原句、基础预测、原始问答和当时的交互任务）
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

要把两份最终预测交给 [Fusion Agent](fusion_agent.md#11-准备来源清单)，把来源清单里的 `trf` 和 `helpfulness` 都设为 `output/bidirectional_interaction/bidirectional-r3-demo`。Fusion 会分别进入对应的子目录读取预测。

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
- `output/bidirectional_interaction/bidirectional-r3-demo/input_snapshot.json`（原句、基础预测、本方 4 条或 6 条基线消息和交互任务）
- `output/bidirectional_interaction/bidirectional-r3-demo/checkpoints.jsonl`（已保存的轮次和双方各自的进度）
- `output/bidirectional_interaction/bidirectional-r3-demo/checkpoint_updates.jsonl`（若存在，读取尚未合并的完整记录）

#### Process

需要暂停时可以按 `Ctrl+C`。并发运行时程序会停止发送新请求，等已发出的请求返回或超时，再保存结果。**请保留整个正式运行目录**，特别是还没合并的临时日志。

```powershell
.\scripts\bidirectional_interaction\run.ps1 -RunId bidirectional-r3-demo -Resume -Workers 2
```

`-Resume` / `--resume` 省略工作区参数时继承清单中的策略。显式指定冲突值时，程序会在写文件或请求模型前拒绝恢复。`revision_focus` 先在内存中回放增量日志，检查待续句两侧的基础任务布局及未完成分支的冻结工作区，包括变化条数、跨度位置和字节预算。通过检查后再修复输出，并按下表继续。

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

恢复沿用快照里的基础任务。`revision_focus` 还会复用冻结的提示包和本轮 W 中已选的记录。要切换工作区策略、使用新版提示词、调整轮数或换用新的基础推理结果，请用新的 `-RunId` / `--run-id` 启动正式运行。

全部句子完成时，整体状态为 `completed`。这次第 116 句重试成功后，第 223 句仍因基础推理失败而跳过，所以整批运行仍显示 `completed_with_errors`，并返回非零退出码。其余 325 句的结果已保存。
