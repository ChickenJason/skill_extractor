# Fusion Agent 双专家技能跨度汇聚

每次运行给 TRF 和 Helpfulness 各指定一个运行目录。Fusion Agent 读取已发布的结果，逐句对齐后调用一次模型独立裁决。它不重新检索示例、不调用上游专家，也不重跑反思或交互。参见[流程、真实样本和三条完整提示词](../../docs/fusion_agent.md)。

## 1. 指定来源

[默认清单](../../config/fusion_sources.example.json) 使用两位专家的基础推理结果。清单中只允许 `trf` 与 `helpfulness` 两个字段，各填一个非空目录字符串。清单路径和其中的相对路径均从项目根目录解析，也可使用绝对路径。

```json
{
  "trf": "output/trf_inference/trf-baseline",
  "helpfulness": "output/helpfulness_inference/helpfulness-baseline"
}
```

两侧可独立选择四种策略。例如，TRF 使用两轮自我反思，Helpfulness 使用五次采样后发布的聚合结果。

```json
{
  "trf": "output/trf_interaction/TRF-reflection-r2",
  "helpfulness": "output/helpfulness_interaction/Helpfulness-sampling-n5"
}
```

要读取同一次双向交互的双方答案，两个字段都填该运行的根目录。也可只为一位专家选择双向交互。

```json
{
  "trf": "output/bidirectional_interaction/bidirectional-r3",
  "helpfulness": "output/bidirectional_interaction/bidirectional-r3"
}
```

程序读取 `manifest.json` 中的 `mode`、`branch` 和 `provider.resolved`。单分支来源须明确标识对应专家。双向交互须同时声明两个来源，可供双方共用。信息缺失、分支错误或目录不存在时，在创建汇聚运行前报错。

| 策略 | 清单依据 | 预测和状态的位置 |
|---|---|---|
| 基础推理 | `mode=inference` | 根目录 |
| 多次采样 | `mode=multi_sample` | `multi_sample_all/` |
| 自我反思 | `mode=self_reflection` | `self_reflection_all/` |
| 双向交互 | `mode=bidirectional` | `trf/` 或 `helpfulness/` 下的预测，根目录下的共享状态 |

基础推理须通过[初判来源](../../README.md#基线共用目标句初判)和自标注证据校验。独立反思须核对 `groups`、显式的 `settings.reflection_workspace` 和输入快照。`latest` 不带修订记忆及提示包，`revision_focus` 必须两者齐全。多次采样须已发布且状态为 `completed` 或 `completed_with_errors`，并核对配置身份、输入摘要格式及 `multi_sample_all/` 下预测、状态、投票审计的索引和摘要。

对 `mode="bidirectional"` 来源，[读取程序](sources.py)核对 `sources` 中两路路径和运行 ID，并按显式的 `settings.interaction_workspace` 检查 `input_snapshot.json`。`latest` 的快照顶层仅含 `records`，禁止 `settings.revision_memory` 和快照中的 `revision_prompt_pack`。`revision_focus` 要求清单中的 `settings.revision_memory` 符合固定配置，快照顶层同时含 `records` 和有效的 `revision_prompt_pack`。即使只取一侧预测也要通过这些检查。

`mode="fusion"` 的清单按来源模式检查精确字段。`sources.trf` 和 `sources.helpfulness` 各含 `mode`、`path`、`run_id`。只有多次采样来源另带 `settings`、`config_sha256`、`input_sha256`、`results_sha256`。Fusion 自身的 `settings` 只含 `model`、`generation`、`limit`。恢复时核对本次运行的 `config_sha256` 和整个 `input_snapshot.json` 的 `input_sha256`。快照顶层只有 `records`。

合法空答 `[]` 和带 `has_errors=true` 的合法预测都提供证据。技术失败在 `source_statuses` 保留 `technical_error`，原因见 `sampling_evidence`。分支未选中该句时记为 `missing`。任一侧提供证据即计划一次裁决，双方均无证据则写 `skipped_source_invalid`。任一侧缺失均计入 `partial_inputs`。恢复校验冻结的来源、输入及请求计划，不依赖父目录。

## 2. 对齐和裁决

每侧的预测与状态必须具有相同的唯一整数 `idx`。先校验全部记录、原句和跨度，再对两个索引集合取并集，按 `idx` 升序应用 `-Limit`。一侧的两个文件都为空时按另一侧的索引处理。两侧都没有句子或缺少必需文件时会报错。相同索引的原句须逐字符一致，重复索引、错误偏移、重叠跨度、状态与预测矛盾等问题会终止本次运行。

- `complete` 的有效结果保留全部技能跨度，按位置排序。双方相同也分别列出。
- `[]` 表示专家明确判断无技能。即使双方都是空列表，模型仍会检查是否漏标。
- `null` 表示该专家缺少这条记录或未成功发布预测。只要另一方有效就会裁决。两侧都为 `null` 时标记 `skipped_source_invalid`，该句不发起请求。

| 顺序 | 角色 | 内容 |
|---|---|---|
| 1，[P](prompt_template/role.txt) | `system` | 独立裁决者的职责、初判来源、两位专家的分析方法和技能边界原则 |
| 2，[W](prompt_template/legend.txt) | `user` | 字段及偏移说明、原句和两位专家各自的最终跨度 |
| 3，[T](prompt_template/task.txt) | `user` | 验证候选技能、补充漏标、确定跨度边界，返回单字段 JSON |

两位专家从自标注共识或共享裁决得到初判，再分别使用 TRF 线索和示例帮助度进行分析。两路可能沿用同一份初判，即使标注一致，Fusion 仍需依据原句独立判断。三项裁决任务在一次调用中完成，最终边界可以与两路预测都不同。见[三条消息示例](../../docs/fusion_agent.md#23-组装三条消息)。

下面是归档基线样本 `idx=17` 的第二条消息所含数据。Helpfulness 的预测格式无效，TRF 的结果仍可用于复核。偏移按 Python 字符串计数，从 0 开始，右端不含。

```json
{
  "sentence": "You can read the Latin alphabet",
  "TRF": [{"text": "read the Latin alphabet", "start": 8, "end": 31}],
  "Helpfulness": null
}
```

模型只接收这三个字段的样本数据。具体策略、路径、失败原因、采样次数、内部评分、示例和人工标签都不进入请求。模型可以保留、组合、修正、删除或新增原文中的技能跨度，只返回 `{"annotated_sentence":"..."}`。无技能时原样返回整句。公共解析器校验原文及标签，沿用既有有限乱码恢复规则，得到 `has_skill` 和 `spans`。

## 3. 运行与恢复

在项目根目录执行。先用一个独立的预览 ID 核对双方最终预测和三条实际消息。预览只写入 `output/fusion_agent/.previews/<run-id>/`，无需凭据。

```powershell
.\scripts\fusion_agent\run.ps1 -RunId fusion-preview-01 -SourcesConfig config/fusion_sources.example.json -Limit 5 -Preview
```

请先生成当前格式的专家运行，再把两个目录写入清单。历史目录只供归档查看。

默认继承所选 TRF 运行的模型、服务提供方、最大输出长度、超时和请求重试设置，温度默认为 0。基础推理、采样和反思取 `settings`，双向交互取 `settings.branches.trf`。Qwen 使用 `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL`，OpenAI 使用 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL`。`-Model` 只更换同一服务上的模型名称。

```powershell
.\scripts\fusion_agent\run.ps1 -RunId fusion-base-01 -SourcesConfig config/fusion_sources.example.json -Workers 4
```

中断或有失败的句子时，可以用同一个 Run ID 调低并发数继续。

```powershell
.\scripts\fusion_agent\run.ps1 -RunId fusion-base-01 -Resume -Workers 2
```

| PowerShell | Python | 用途 |
|---|---|---|
| `-RunId` | `--run-id` | 必填，已有正式运行需使用恢复模式 |
| `-SourcesConfig` | `--sources-config` | 新运行和预览必填 |
| `-Model` | `--model` | 覆盖模型名称 |
| `-Temperature` | `--temperature` | 覆盖温度 |
| `-MaxTokens` | `--max-tokens` | 覆盖最大输出长度 |
| `-Limit` | `--limit` | 正整数，默认全量，包含跳过项 |
| `-Workers` | `--workers` | 单进程最大在途请求数，正整数，每次省略时使用 1 |
| `-Preview` | `--preview` | 仅检查输入和提示词 |
| `-Resume` | `--resume` | 从冻结输入和断点恢复，不能与预览组合 |
| `-NoProgress` | `--no-progress` | 关闭进度，保留 JSON 摘要 |
| `-PythonExecutable` | 使用指定解释器启动 | 默认为 `python` |

Python 入口为 `code/fusion_agent/runner.py`。也可直接调用 `code/fusion_agent/preview.py` 预览。

### 并发请求

`-Workers 4` 允许同时裁决最多 4 个句子。每个句子仍把两位专家的预测一起发送给模型，只做一次逻辑请求。[调度器](executor.py) 按 `idx` 分派任务，某句完成并保存后立即补入下一句。即使第 1 句响应较慢，第 5 句也可以在第 2 句保存后开始。

每个工作线程复用自己的客户端，客户端内部重试占用原名额。多个进程的请求数会叠加，仍需留意服务商的每分钟请求和 token 限额。遇到限流时可按 Ctrl+C，再用较小的 `-Workers` 恢复。并发数不进入冻结配置，串行和并发可以互相续跑。预览、全部来源无效、无需补请求的恢复都不取凭据、不创建线程池。

## 4. 输出与故障处理

正式结果保存在 `output/fusion_agent/<run-id>/`。主线程按返回顺序逐句[追加断点](checkpoints.py)并同步到磁盘。初始化、恢复、正常结束或可安全保存的中断时，程序按 `idx` 顺序生成完整结果。运行期间请看终端进度或增量日志。清单在有新结果提交时约每 5 秒更新一次，可能落后于断点。

| 文件 | 内容 |
|---|---|
| `manifest.json` | 配置、双方策略及路径、运行 ID、输入数据摘要、计划逻辑调用数、状态和用量汇总 |
| `input_snapshot.json` | 冻结的输入快照，含原句、`predictions.trf`、`predictions.helpfulness` 和 `source_statuses` |
| `prompts.jsonl` | 实际发送的三条消息，跳过项为空列表 |
| `checkpoints.jsonl` | 最近一次完整快照，含每句的 `checkpoint_sha256`、状态、预测、历次回复、还原记录、错误和用量 |
| `checkpoint_updates.jsonl` | 临时增量日志，每行保存 `checkpoint_sha256`、`idx`、尝试序号和本次结果，合并后清除 |
| `predictions.jsonl` | 按 `idx` 排序的 `idx`、`sentence`、`prediction` |
| `statuses.jsonl` | 当前状态、`missing_sources` 中各专家的缺失或失败原因和裁决错误 |
| `usage.jsonl` | 按 `idx` 与 `attempt` 标识每次已提交的逻辑调用及其用量 |

正式快照与增量日志共用[断点校验](checkpoints.py)。`config_sha256` 标识本次运行、输入数据和配置。每行的 `checkpoint_sha256` 由该标识和行内容算出。成功记录的原始回复必须能还原原句，并与已保存的预测、字符跨度和还原记录一致。程序同时检查失败信息、尝试顺序和用量字段。程序会在内存中回放日志，核对每句的尝试次数和完成状态，再写入结果。若清单中的发布摘要格式损坏或断点进度倒退，原快照和日志均会保留。

**备份或迁移未完成的运行时请保留整个目录，包括增量日志。** 恢复时核对原句、双方预测、来源状态和模型设置，按 `idx` 从 `prompts.jsonl` 读取已保存的消息。程序不重新生成或比对提示词。随后回放日志，合并快照，修复结果并重建用量。已合并的同一次尝试不会重复计入。最后一行没有写完时保留此前完整的记录。完整行损坏、配置摘要不符或记录冲突时，程序会在写文件和请求模型前报错。恢复无需重新读取原始来源。要使用新版 P 和 T、采用新增的上游结果或修改模型配置，请使用新的 Run ID。

| 情况 | 处理方式 |
|---|---|
| 请求或格式失败 | 保留错误和已知用量，预测为 `null`，其他句子继续。恢复只补 `pending`、`request_error`、`format_error` 的句子 |
| 并发时按 Ctrl+C | 停止派发，取消未启动的任务，等待在途请求返回或超时，保存结果并刷新输出 |
| 写盘失败或强制终止 | 以已写入的断点为准。服务端已经处理、本地尚未保存的请求可能在恢复时重发 |

`planned_logical_calls` 统计至少有一方有效的句子，`partial_inputs` 统计任一方缺失的句子（含双方缺失）。`usage_summary.calls` 包括恢复时新增的逻辑调用。底层网络重试不作为新的推理阶段。服务端未返回的用量按零记录。只要存在可用输入并成功裁决，部分来源缺失可正常完成。正式运行包含失败或全部来源无效的样本时返回非零退出码。

`manifest.json` 的 `performance` 记录最近一次实际派发请求时的统计。恢复有待处理句子时重新计时，只修复输出时保留上次记录。跨次累计用量见 `usage_summary`。

| 字段 | 含义 |
|---|---|
| `workers`、`elapsed_seconds`、`tasks_per_minute` | 并发上限、执行秒数和每分钟处理的句数 |
| `completed_tasks`、`failed_tasks` | 本次提交的成功与失败句数，跳过项不计入 |
| `stage_latency_ms.fusion`、`retry_count` | 平均请求耗时（毫秒）和已知的额外网络重试次数 |
| `total_tokens` | 本次已提交尝试的已知 token 总数 |
| `checkpoint_writes`、`checkpoint_seconds` | 增量日志追加次数与写入秒数 |

## 5. 离线测试

```powershell
python -m pytest -q tests/test_fusion_agent.py tests/test_fusion_concurrency.py
```

测试使用临时的运行目录和模拟客户端，覆盖全部 16 种策略配对、身份校验、索引并集、空答案与缺失的区别、消息一致性、单次裁决与 PowerShell 参数传递。并发测试还检查动态补位、乱序返回、串并行结果一致、调整并发数续跑、Ctrl+C、写盘失败及断点合并中断。
