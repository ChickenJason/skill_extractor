# Fusion Agent 双专家技能跨度汇聚

每次运行给 TRF 和 Helpfulness 各指定一个运行目录。Fusion Agent 读取已发布的结果，逐句对齐后调用一次模型独立裁决。它不重新检索示例、不调用上游专家，也不重跑反思或交互。参见[流程、真实样本和三条完整提示词](../../Fusion_Agent.md)。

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
| 基础推理 | `compatibility` | 根目录 |
| 多次采样 | `mode=multi_sample` | `multi_sample_all/` |
| 自我反思 | `mode=self_reflection` | `self_reflection_all/` |
| 双向交互 | `mode=bidirectional` | `trf/` 或 `helpfulness/` 下的预测，根目录下的共享状态 |

每侧只读取所选运行的清单、`predictions.jsonl` 和 `statuses.jsonl`。增强实验无需原始基线目录或逐次采样断点。采样结果以上游发布的最终答案为准，包含上游在全部采样失败时已经发布的有效回退结果。汇聚阶段不会自行切换策略或补读基线。

## 2. 对齐和裁决

每侧的预测与状态必须具有相同的唯一整数 `idx`。先校验全部记录、原句和跨度，再对两个索引集合取并集，按 `idx` 升序应用 `-Limit`。一侧的两个文件都为空时按另一侧的索引处理。两侧都没有句子或缺少必需文件时会报错。相同索引的原句须逐字符一致，重复索引、错误偏移、重叠跨度、状态与预测矛盾等问题会终止本次运行。

- `complete` 的有效结果保留全部技能跨度，按位置排序。双方相同也分别列出。
- `[]` 表示专家明确判断无技能。即使双方都是空列表，模型仍会检查是否漏标。
- `null` 表示该专家缺少这条记录或未成功发布预测。只要另一方有效就会裁决。两侧都为 `null` 时标记 `skipped_source_invalid`，该句不发起请求。

| 顺序 | 角色 | 内容 |
|---|---|---|
| 1 | `system` | 独立裁决角色、两位专家的三阶段方法和技能边界原则 |
| 2 | `user` | 字段及偏移说明、原句和两位专家各自的最终跨度 |
| 3 | `user` | 五项复核任务和单字段输出格式 |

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

默认继承所选 TRF 运行的模型、服务提供方、最大输出长度、超时和请求重试设置，温度默认为 0。基础推理取 `compatibility`，采样和反思取 `settings`，双向交互取 `settings.branches.trf`。Qwen 使用 `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL`，OpenAI 使用 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL`。`-Model` 只更换同一服务上的模型名称。

```powershell
.\scripts\fusion_agent\run.ps1 -RunId fusion-base-01 -SourcesConfig config/fusion_sources.example.json
.\scripts\fusion_agent\run.ps1 -RunId fusion-base-01 -Resume
```

| PowerShell | Python | 用途 |
|---|---|---|
| `-RunId` | `--run-id` | 必填，已有正式运行需使用恢复模式 |
| `-SourcesConfig` | `--sources-config` | 新运行和预览必填 |
| `-Model` | `--model` | 覆盖模型名称 |
| `-Temperature` | `--temperature` | 覆盖温度 |
| `-MaxTokens` | `--max-tokens` | 覆盖最大输出长度 |
| `-Limit` | `--limit` | 正整数，默认全量，包含跳过项 |
| `-Preview` | `--preview` | 仅检查输入和提示词 |
| `-Resume` | `--resume` | 从冻结输入和断点恢复，不能与预览组合 |
| `-NoProgress` | `--no-progress` | 关闭进度，保留 JSON 摘要 |
| `-PythonExecutable` | 使用指定解释器启动 | 默认为 `python` |

Python 入口为 `code/fusion_agent/runner.py`。也可直接调用 `code/fusion_agent/preview.py` 预览。

## 4. 输出与故障处理

正式结果保存在 `output/fusion_agent/<run-id>/`。每句请求返回后先原子保存断点，再刷新结果、状态和统计。

| 文件 | 内容 |
|---|---|
| `manifest.json` | 配置、双方策略及路径、运行 ID、模板与快照校验值、计划逻辑调用数、状态和用量汇总 |
| `input_snapshot.json` | 冻结的输入快照，含原句、`predictions.trf`、`predictions.helpfulness` 和 `source_statuses` |
| `prompts.jsonl` | 实际发送的三条消息，跳过项为空列表 |
| `checkpoints.jsonl` | 每句当前状态、预测、历次回复、解析记录、错误和用量 |
| `predictions.jsonl` | 按 `idx` 排序的 `idx`、`sentence`、`prediction` |
| `statuses.jsonl` | 当前状态、`missing_sources` 中各专家的缺失或失败原因和裁决错误 |
| `usage.jsonl` | 按 `idx` 与 `attempt` 标识每次已提交的逻辑调用及其用量 |

请求或格式失败时保留错误，当前预测为 `null`，继续下一句。恢复只重试尚未请求或失败的句子。恢复会核对冻结输入、按当前模板重新生成的消息、已保存的提示词和模型设置，按断点修复输出并重建用量，无需重新读取原始来源。只有需要发起请求时才检查凭据。若要采用新增的上游结果或修改配置，请创建新运行。

`planned_logical_calls` 统计至少有一方有效的句子，`partial_inputs` 统计任一方缺失的句子（含双方缺失）。`usage_summary.calls` 包括恢复时新增的逻辑调用。底层网络重试不作为新的推理阶段。服务端未返回的用量按零记录。只要存在可用输入并成功裁决，部分来源缺失可正常完成。正式运行包含失败或全部来源无效的样本时返回非零退出码。

## 5. 离线测试

```powershell
python -m pytest -q tests/test_fusion_agent.py
```

测试使用临时的运行目录和模拟客户端，覆盖全部 16 种策略配对、身份校验、索引并集、空答案与缺失的区别、消息一致性、单次裁决、断点恢复与 PowerShell 预览。
