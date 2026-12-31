# TRF / Helpfulness 双向交互

首次使用可先看[双向交互说明文档](../../docs/bidirectional_interaction.md)，跟着第 5 句的例子查看双方收到的消息、每轮标注和最终预测。

输入为两个已保存的三阶段 inference 运行。每条有效句子交互 K 轮，双方每轮各独立标注一次，共 2K 次逻辑调用，不含重试。K 默认为 1，必须为正整数。中途答案一致也会完成全部轮次，最后分别发布双方第 K 轮预测。

## 每轮发送的消息

已有共识的句子每轮发送 6 条，带共享裁决的句子每轮发送 8 条。弃权句跳过。

| 位置 | 角色 | 内容 | 何时变化 |
| --- | --- | --- | --- |
| 1–4 或 1–6，固定前缀 P | 两对或三对 user / assistant | 本方实际基线对话，保留原始顺序和字符 | 同一样本、同一分支内固定 |
| 5 或 7，工作区 W | user | 当前轮次、总轮数、来源轮次、本方和对方上一轮的 `annotated_sentence` | 每轮整体替换。`revision_focus` 可在末尾附一行 `interaction_memory` |
| 6 或 8，交互任务 T | user | 专家身份、如何参考对方修正自己的标注、输出约束及目标原句 | 基础任务固定。仅当 W 附有变化记录时，在输出约束前插入复核提示 |

第 0 轮指双方原始 Stage 3 的预测。第一轮在 W 中再次显示本方初始预测，便于与对方对照。第 r 轮的两份 W 在调用任一模型之前一起冻结，均使用第 r−1 轮结果。无论两个请求的发出顺序和返回顺序如何，本轮先返回的答案最早只能在下一轮进入对方请求。

读取基线时对每份有效预测标准化一次。公共解析器只扫描一次新回答的标签，有限的乱码恢复也复用扫描结果，仍检查标签内文本和唯一跨度映射。每轮按双方已校验的跨度各还原一份带标签原句，两侧 W 复用这两份答案。候选技能、TRF 线索、示例、评分和理由留在各自的 P 内。先前的交互提示词和回复留在磁盘上。模型每次只看到 P、当前 W 和 T。

双方共用 [task.txt](prompt_template/task.txt)。对同一句话，[build_task()](prompts.py) 只在首行填入不同的专家名称。各自的分析方法和证据保留在 P 中。每位专家参考 W 中对方的标注，判断自己上一轮是否漏标、误标或划错边界。原句和自身分析支持修改时才调整，否则保留原答案。双方无需达成一致。

每位专家只允许返回形如 `{"annotated_sentence":"Use <skill>SQL</skill> ."}` 的单字段 JSON。公共跨度解析器校验标签与原句，保留现有有限的乱码恢复规则，生成 `has_skill` 和 `spans`。

[流程图和两轮请求示例](../../docs/interaction_flowcharts.md#双向交互示例)展示了具体消息。自我反思每轮重新分析证据和标注。双向交互每轮只更新各自的标注。需要一份最终答案时，可将两份预测交给 [Fusion Agent](../fusion_agent/README.md) 综合裁决。

## 选择工作区

`-InteractionWorkspace`（Python 为 `--interaction-workspace`）可选 `latest` 或 `revision_focus`。新建时默认 `latest`，W 展示上一轮双方的完整标注，T 直接用快照中的基础任务。两种策略在分支间都只传递技能跨度信息，示例、TRF 线索、Helpfulness 评分和理由只留在本方 `prefix`。K 轮仍为每句 2K 次逻辑调用，不增加蒸馏请求。

**`revision_focus` 复核的是每位专家自己的轮间变化。** 第 1 轮（`source_round=0`）没有变化可比较。第 2 轮起，[revision.py](revision.py) 取最近最多 3 对已完成的预测，分别比较本方（`self`）和对方（`peer`）相邻两轮的标注。准备第 3 轮时比较第 0、1、2 轮，准备第 4 轮时只比较第 1、2、3 轮。若两人一直有分歧、各自却没改过，W 中的两份标注已显示这种分歧，不另记变化。

1. 同一局部的 `X → Y → X` 合为一条，`returned_to_round` 指向最初的 X。片段在原句中重复才加 `region`，在该区域内仍有歧义才附 `before_offsets`、`after_offsets`。位置按原句 Unicode 码点从 0 起算，右端不含。
2. 先选往返，再按轮次从新到旧、同轮 `actor="self"` 优先于 `actor="peer"`、原文位置从前到后排序。每位专家每次最多选 6 条，其中往返最多 4 条。往返满额后仍可选普通变化。
3. W 末尾追加 `\n\ninteraction_memory: {"changes":[...]}`。T 在 `Skill is the only label.` 开始的最后 9 行之前插入 [`[Revision review]` 和复核要求](prompt_template/revision_common.txt)。若有 `region`，再在该提示前放一行[位置说明](../common/prompt_template/revision_region.txt)，多条共用。两处新增文本连同分隔换行合计最多 **1280 个 UTF-8 字节**。某条记录超限时整条跳过，继续尝试后续较短的记录。

第 1 轮、窗口内无人修改或没有任何记录能入选时，W 和 T 都与同轮的 `latest` 逐字节相同。

## 输入和运行

程序先读取双方文件，检查各文件的 `idx` 唯一性及索引集合对齐。然后按 `idx` 升序应用 `-Limit`，仅对入选样本核对原句、状态和三阶段内容，构造固定前缀与任务。未入选样本的跨度、原句或回答有误不影响本次运行。文件无法解析、缺少索引或集合不匹配仍会阻止运行。

每个来源的 `manifest.json` 只读一次。先核对[基线初判](../../README.md#基线共用目标句初判)和自标注来源，再从 `settings` 读取模型和生成参数。允许模型、参数和示例不同，两个分支须使用同一模型服务提供方。

- 两边均需 `manifest.json`、`predictions.jsonl`、`statuses.jsonl` 和 `process.jsonl`。原始回答来自 `process.jsonl` 中的 `responses`。程序按各基线清单的 `results_sha256` 核对读取的预测、状态和过程记录。
- TRF 使用 `prompts/records.json`。Helpfulness 使用 `prompts.jsonl` 还原实际发送的提示词，评分和理由保留在 Stage 2 问答中。还原时检查 `responses.stage1.source` 与 `decision_status`，缺失或冲突时停止。
- 入选样本的双方原句须逐字符一致。已完成的来源必须具有完整三阶段上下文及合法预测。任一来源未完成的样本标记为 `skipped_source_invalid`，跳过交互。`-Limit` 包含这些跳过项。

在项目根目录先离线预览三条样本。预览无需凭据，冻结第一轮工作区，写入 `output/bidirectional_interaction/.previews/<run-id>/`。`-Limit` 按 `idx` 升序选择前若干条。去掉该参数可预览完整来源。

```powershell
.\scripts\bidirectional_interaction\run.ps1 `
  -RunId bidirectional-workspace-check `
  -TrfRun output/trf_inference/trf-baseline `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-baseline `
  -InteractionRounds 3 -InteractionWorkspace revision_focus -Limit 3 -Preview
```

只有 `revision_focus` 预览会在终端摘要中增加 `interaction_workspace`、`revision_memory`、`revision_prompt_pack`（指向 `input_snapshot.json#revision_prompt_pack`）和 `first_interaction_requests`。最后一项给出首个可交互样本的 `idx`、`round` 和两侧 `messages`。若无可用样本，该项为 `null`，并显示 `interaction_note`。预览不生成后续轮次的回答。

正式运行独立写入 `output/bidirectional_interaction/<run-id>/`。Qwen 使用 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`，OpenAI 使用 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL`。

```powershell
.\scripts\bidirectional_interaction\run.ps1 `
  -RunId bidirectional-workspace-r3 `
  -TrfRun output/trf_inference/trf-baseline `
  -HelpfulnessRun output/helpfulness_inference/helpfulness-baseline `
  -InteractionRounds 3 -InteractionWorkspace revision_focus -Workers 4
```

Python 入口为 `code/bidirectional_interaction/runner.py` 和同目录的 `preview.py`。参数为 `--run-id`、`--trf-run`、`--helpfulness-run`、`--interaction-rounds`、`--interaction-workspace`、`--limit`、`--workers`、`--resume` 和 `--no-progress`。预览不接受恢复参数。

预览和正式运行各自冻结设置。`-Resume` / `--resume` 省略工作区参数时继承原策略，显式指定冲突值会在写文件和请求模型前报错。切换策略须换用新的 `-RunId` / `--run-id`。

## 并发请求

`-Workers`（Python 为 `--workers`）取正整数，每次省略均按 1 执行，逐句逐轮先调用 TRF，再调用 Helpfulness。上例的 `-Workers 4` 表示单进程内所有句子、两个分支合计最多 4 个请求在途。一句每轮最多同时发出两个请求，只跑一句时，设为 2 就能并发标注。预览、来源全部无效和没有待执行请求的恢复均无需凭据，也不启动线程池。

[调度器](executor.py) 按 `(idx, round, branch)` 分派请求。工作线程按分支复用各自的客户端，主线程按返回顺序逐个提交。某句的两侧均成功保存后才能进入下一轮，其他句子独立推进。客户端内部重试占用原有名额。服务商的每分钟请求和 token 配额仍然适用，遇到限流可调低 Workers 后恢复。参见[双向交互流程图](../../docs/interaction_flowcharts.md#2-双向交互)和[文件与恢复](#文件与恢复)。

## 文件与恢复

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 工作区策略、模型配置、来源路径、轮数、输入数据摘要、状态、累计 `usage_summary` 和本次执行的 `performance` |
| `input_snapshot.json` | `records` 保存每句各分支的 `prefix`、基础 `task`、原始预测和来源状态。`revision_focus` 另存共享的 `revision_prompt_pack` |
| `checkpoints.jsonl` | 完整快照，含每句的 `checkpoint_sha256` 及各轮 `source_round`、双方 `workspace`、回复、预测、错误及 `usage_attempts` |
| `checkpoint_updates.jsonl` | 最近快照之后的增量日志，记录后续轮次的两份工作区或单个分支的一次尝试，合并成功后清除 |
| `rounds.jsonl` | 双方都完成的每一轮预测和 `agrees` |
| `statuses.jsonl` | 每句完成轮数、当前轮次、双方状态及错误 |
| `usage.jsonl` | 每个已提交逻辑调用尝试的用量 |
| `trf/predictions.jsonl`、`helpfulness/predictions.jsonl` | 双方各自第 K 轮结果，未完成全部 K 轮时均为 `null` |

**查看实时进度时，先看 `manifest.json` 中的统计，再看 `checkpoint_updates.jsonl` 的最新记录。** 只读 `checkpoints.jsonl` 会看到上一次完整快照。正式运行的保存顺序如下。

1. 启动时一次性保存全部首轮工作区和初始结果。随后每冻结一对新工作区、每收到一个分支结果，主线程都追加一行日志并执行 `flush` 和 `fsync`。一次尝试的结果和用量写在同一行。
2. 每句完成或因错误暂停时更新 `manifest.json`，保留该句已成功的分支。其他句子独立推进。此时状态、预测、轮次与用量明细文件可能滞后。
3. 正常结束、可安全提交的 Ctrl+C 或恢复时，若存在增量日志，先原子替换完整快照，再清除日志。统一刷新状态、预测、轮次和用量明细。

并发运行时按 Ctrl+C 会停止派发，取消尚未开始的请求，等待在途请求返回或超时，保存已返回的结果并刷新输出。默认命令行在提交分支时会先完成当前断点和用量更新。写盘失败时停止继续提交。若进程被强制终止，服务端已经处理但未写入断点的请求可能在恢复时重发。

**恢复未结束的运行时，请保留同一目录中的快照和增量日志，并使用支持增量日志的入口。** 恢复按写入顺序读取完整行，忽略文件末尾因中断而未写入换行符的片段。已换行但无法解析的记录会报错。若快照已替换但日志仍在，已完成的轮次和已提交的尝试不会重复计数。

恢复时先在内存中回放日志，核对两侧进度及用量，再修复滞后的输出。只重试当前轮尚未成功的分支。`revision_focus` 在写回前检查待续句两侧的基础任务和未完成分支的冻结 W。重试直接从 W 读取已选变化，按冻结提示包还原 T，不重扫历史来选取变化。只有开始新一轮时才根据已完成的预测生成新的 W。

Workers 不参与恢复时的参数校验。可在串行与并发间切换，以下命令把上例调整为 2 个并发请求。

```powershell
.\scripts\bidirectional_interaction\run.ps1 -RunId bidirectional-workspace-r3 -Resume -Workers 2
```

**离线查看请求。** `latest` 可直接调用 `render_messages(prefix, workspace, task)`。`revision_focus` 先用 [render_task_for_workspace()](revision.py) 从冻结 W 和提示包还原本轮 T，再组装消息。要核查某条变化为何入选或被跳过，可调用同文件的 `explain_interaction_round(record, completed_steps, round_number, total_rounds, pack, config=...)`，传入该句断点中已完成的 `rounds`、快照提示包和清单中的 `revision_memory`。它按分支返回候选、入选项、跳过原因、`added_bytes` 及完整消息，不调用模型。

**冻结字段。** `mode="bidirectional"` 的 `sources.trf`、`sources.helpfulness` 各只含 `path`、`run_id`。`settings.branches` 中每路只含 `model`、`generation`。所有运行都必须显式保存 `settings.interaction_workspace`。

| 策略 | `manifest.json` 的 `settings` | `input_snapshot.json` 顶层 |
| --- | --- | --- |
| `latest` | 仅 `interaction_workspace`、`interaction_rounds`、`limit`、`branches`，禁止 `revision_memory` | 仅 `records`，禁止 `revision_prompt_pack` |
| `revision_focus` | 上述四项加 `revision_memory`，固定 `window_rounds=2`、`max_changes=6`、`max_returns=4`、`budget={"unit":"utf8_bytes","limit":1280}` | `records` 和 `revision_prompt_pack`，包内为 `common`、`region_note`、`suffix_lines=9` |

`config_sha256` 绑定运行配置，包括工作区策略和可选的 `revision_memory`。`input_sha256` 仅从 `records` 的业务数据计算，包括原句、来源状态、预测及基线助手回复，排除用户提示词、基础任务文本和 `revision_prompt_pack`。字段缺失、多余或摘要不符都会阻止恢复。要改轮数或采用新版任务和提示包，请新建运行。

正式断点与增量日志逐条核对 `checkpoint_sha256`，再检查当前轮位置、待执行分支的工作区和已完成分支的预测。恢复用量汇总时一并核对历史预测的跨度及各次用量，无需重新解析历史回复。所有检查通过后才修复输出并继续。原始来源可移走，若来源清单仍在则核对模型服务商。已全部完成的运行无需凭据。

预览正常结束返回 0。任一来源无效时摘要仍会标明 `has_errors=true`。正式运行存在失败、未完成或来源无效样本时返回非零退出码。

## 用量统计

`usage.jsonl` 按 `idx`、`round`、`branch` 和从 1 开始的 `attempt` 标识一次尝试。`status` 保存本次结果，`usage` 记录 `prompt_tokens`、`completion_tokens`、`total_tokens`、`cached_tokens`。格式错误仍保留服务端返回的用量。没有返回数据的字段按 0 计，不估算客户端内部重试产生的未知消耗。恢复后的再次调用会新增一条记录，已成功的分支不会重复计数。

`manifest.json` 的 `usage_summary` 按 `overall`、`by_branch`、`by_round[轮次][分支]` 汇总。`calls` 包含已提交的失败尝试，可能高于计划逻辑调用数。`uncached_tokens` 等于输入总量减缓存总量。`cache_hit_rate` 等于缓存总量除以输入总量，输入为 0 时为 `null`。预览的用量明细为空。

每次增量提交成功后，内存汇总只增加本次尝试的用量。每句结束时更新清单中的汇总，完整明细在输出刷新时按固定顺序生成。恢复时从快照和日志中已提交的尝试重建一次汇总，不累加旧 manifest 中的计数，也不复查历史尝试的状态顺序。必要的用量字段无法读取或汇总时，程序报告对应样本、轮次和分支。

## 性能统计

`manifest.json` 的 `performance` 只统计本次在线执行。恢复时从零开始，若已无待执行请求则保留原值。预览和首次运行即全部跳过的情况不产生该字段。

| 字段 | 含义 |
| --- | --- |
| `workers`、`elapsed_seconds` | 本次请求并发上限和执行耗时 |
| `completed_tasks`、`failed_tasks`、`tasks_per_minute` | 本次完成、因错误暂停的句数及两者合计的每分钟处理量 |
| `requests`、`failed_requests`、`requests_per_minute` | 已提交的分支尝试总数、其中失败的次数和每分钟总尝试数 |
| `branch_latency_ms` | 按 `trf` 和 `helpfulness` 分别统计的平均请求耗时，单位为毫秒 |
| `retry_count`、`total_tokens` | 客户端报告的内部重试次数和已知 token 总数 |
| `checkpoint_writes`、`checkpoint_seconds` | 执行期间追加工作区和分支结果的日志条数及写入总秒数，不含完整快照合并与结果文件写入 |

## 离线测试

```powershell
python -m pytest tests/test_bidirectional_revision.py tests/test_bidirectional_interaction.py tests/test_bidirectional_concurrency.py tests/test_bidirectional_checkpoints.py -q
```

伪客户端覆盖 1 至 10 轮的请求结构、基础任务仅专家名称不同、两侧视角、往返折叠、字节上限、冻结输入校验、同步冻结、真实 Stage 3 提示词、输入及断点校验、失败恢复、用量重建和 PowerShell 参数传递。并发测试控制两个分支的返回顺序，检查跨句独立推进、奇数并发上限、串并行输出一致、降并发恢复、Ctrl+C 和写盘中断。断点测试覆盖日志尾行截断、完整行损坏、合并中断和失败尝试的去重。
