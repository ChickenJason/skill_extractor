# self_annotator

对每条句子请求五个独立结构化响应，解析 Skill 字符跨度，执行存在性投票、跨度家族聚合和 hard span match，最后导出正式标注与完整决策。

完整流程、各脚本的输入输出和投票示例见[自我标注器说明](../../docs/self_annotator.md)。需要排查断点或复核结果时，可直接查看[断点恢复](../../docs/self_annotator.md#12-主流程调度与断点恢复)和[运行结果验证](../../docs/self_annotator.md#19-运行结果验证)。

## 配置与提示词

自我标注没有默认数据集。每次新建、续跑或预检都要指定输入文件（PowerShell 用 `-InputPath`，Python 用 `--input`）。以下配置每条采样 5 次，温度为 `0.7`，输出 token 上限为 `1024`。

| 配置 | 模型 | 提示词 | 响应格式 |
|---|---|---|---|
| `config/self_annotator_qwen.json`（默认） | `qwen3.7-plus` | `skill_annotation_qwen.txt` | JSON object |
| `config/self_annotator_qwen_20260526.json`（快照） | `qwen3.7-plus-2026-05-26` | `skill_annotation_qwen.txt` | JSON object |
| `config/self_annotator_gpt6_luna.json` | `gpt-6-luna` | `skill_annotation_gpt.txt` | 严格 JSON Schema |
| `config/self_annotator_gpt6_sol.json` | `gpt-6-sol` | `skill_annotation_gpt.txt` | 严格 JSON Schema |

各模型配置通过 `defaults` 引用同目录的 [annotation_defaults.json](../../config/annotation_defaults.json)。公共文件包含采样、聚合、输出和通用模型设置。自定义配置中也应移除 `input` 字段。各配置指定服务商、模型名、响应约束与模板。加载时先读取公共值，再用当前配置覆盖同名字段。自定义配置也可以直接提供全部字段。运行清单在 `settings` 中记录输入、模型、采样和聚合设置。

模板位于 `code/self_annotator/prompt_template/`。两份 Qwen 配置共用 `skill_annotation_qwen.txt`，GPT-6 Luna 和 Sol 共用 `skill_annotation_gpt.txt`。其他模板可通过自定义配置的 `prompt.template` 指定。

GPT 配置同时启用 `model.structured_output=true` 和 `model.strict_schema=true`。请求发送 `response_format.type="json_schema"`、`strict=true`，只允许一个必填字符串字段 `annotated_sentence`，禁止额外字段。配置冲突、接口不支持或模型拒绝都会显式失败，不会退回 JSON mode。原始响应的 `response_format` 字段记录请求格式；模型拒绝记录为不可重试的失败样本。

客户端对 `gpt-6-luna` 和 `gpt-6-sol` 显式发送 `reasoning_effort="none"`，并将配置中的 `generation.max_tokens` 转为请求参数 `max_completion_tokens`。Qwen 请求使用 `max_tokens`，`enable_thinking` 仅作用于 Qwen。

## 凭据与运行

在终端环境变量中设置凭据，不要将真实 API key 写入配置：

- Qwen：需要 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。
- GPT：需要 `OPENAI_API_KEY`；可选的 `OPENAI_BASE_URL` 未设置时使用 `https://api.openai.com/v1`，无需设置 `DASHSCOPE_BASE_URL`。

程序根据配置的 provider 读取对应环境变量。切换模型时直接选择已有配置，无需复制文件。向量化（embedding）的凭据仍由其原有流程管理。

在项目根目录执行以下任一命令，`RunId` 应使用尚未存在的新名称：

```powershell
# Qwen，完整 326 条
.\scripts\self_annotator\run.ps1 `
  -InputPath .\data\raw\skill_sentences.json `
  -RunId extractor-qwen-t07 `
  -ConfigPath .\config\self_annotator_qwen.json `
  -FailFast

# GPT-6 Luna，完整 326 条
.\scripts\self_annotator\run.ps1 `
  -InputPath .\data\raw\skill_sentences.json `
  -RunId extractor-gpt6-luna-t07 `
  -ConfigPath .\config\self_annotator_gpt6_luna.json `
  -FailFast

# GPT-6 Sol，完整 326 条
.\scripts\self_annotator\run.ps1 `
  -InputPath .\data\raw\skill_sentences.json `
  -RunId extractor-gpt6-sol-t07 `
  -ConfigPath .\config\self_annotator_gpt6_sol.json `
  -FailFast
```

不传 `-ConfigPath` 时使用 Qwen 配置。可用 `-PythonExecutable` 指定解释器，`-Limit` 限制条数。

### 句子级并发

默认串行。用 `-Workers 4`（Python 为 `--workers 4`）让一个进程同时处理最多 4 句。每句的 5 次请求依次发送，整个进程最多有 4 个在途请求。每个线程复用自己的客户端。主线程按句子完成顺序追加到 `raw/responses.jsonl`，后续解析、聚合和选择仍按 `idx` 排序。

```powershell
# 以 4 路并发启动
.\scripts\self_annotator\run.ps1 -RunId self-parallel-01 -InputPath .\data\raw\skill_sentences.json -Workers 4 -FailFast

# 如需中断后续跑，可用同一个 RunId 调低并发数
.\scripts\self_annotator\run.ps1 -RunId self-parallel-01 -InputPath .\data\raw\skill_sentences.json -Resume -Workers 2 -FailFast
```

并发数必须为正整数。它不参与续跑的配置一致性检查，也不影响离线重聚合。`-FailFast` 在收到首条未取得 5 次成功响应的句子后停止分配新句子，等已分配的句子完成并保存后再报错。并发运行时按 Ctrl+C 也会等待正在执行的句子完成并保存，可能需要等待模型响应或重试。

`manifest.json` 的 `performance` 记录最近一次在线采样的并发数、耗时、每分钟处理的句数、各采样位置的平均请求耗时、重试次数和 Token 用量。同一清单的 `summary` 按每个 `idx` 的最新一组回答汇总请求状态、采样次数和 Token 用量。

中断后使用同一 Run ID 加 `-Resume`，并用 `-InputPath` 指定原数据文件。文件位置可变，内容须与原运行一致。省略 `-Limit` 时沿用原值。待补采句子直接使用 `prompts/records.json` 中的 `prompt`。修改模板只影响新运行。

### 断点恢复与增量处理

主入口在同一进程内完成采样、解析、聚合和选择。新运行和 `--validate-only` 会读取模板并检查占位符。续跑时检查原始输入、服务商、模型、响应结构及采样与聚合参数，不比对提示词正文。只有待采样的句子需要模型凭据。

- 读取原始响应时，逐行核对运行 ID、`idx` 是否在选中范围内，以及原句是否与该 `idx` 的输入一致。检查五个采样位置和整句状态后，每句只取最后一组回答。末尾若因强制中断留下未换行的半截记录，校验通过后会自动修复或截断。
- 每句 5 次请求全部成功记为 `complete`，部分成功记为 `partial_failed`，全部失败记为 `failed`。默认会处理其余句子，有不完整的句子时运行状态为 `completed_with_errors`，仍会发布后处理结果。`-Resume` 只对缺失或未完整成功的句子重新采样 5 次，并按最新一组的有效回答数重新计算该句的投票门槛。已收到 5 次成功响应的句子即使解析失败，也不会自动补采。
- 响应变化后，缓存有效时只对相关句子重新解析、聚合和筛选。程序按 `idx` 合并结果，原子更新输出文件及汇总。在配置兼容的前提下，若 `postprocessing.vote_basis` 和 `postprocessing.aggregation_output_version` 与当前值（`valid_votes`、`3`）不一致，程序会复用有效解析结果，重新聚合和筛选全部句子。
- `manifest.json` 的 `postprocessing` 保存解析器标识、各句响应摘要、JSONL 与 `selected/annotations.json` 的内容摘要、`selected/summary.json` 的大小和修改时间，以及上次验证结果。运行完成后，只有文件未变化，且解析、共识、不确定性审计、决策与正式标注的五项发布摘要均匹配时，恢复才会直接返回缓存结果。缺失派生文件时从已有数据重建相应阶段。
- `manifest.json` 用 `annotations_sha256` 校验正式标注。只读验证会先核对解析结果、共识和决策，再从 `decisions.jsonl` 的 `accepted` 和 `negative` 记录重建预期标注，逐条比对字段类型、内容和顺序。即使文件长度和修改时间相同，替换后的标注也不能命中缓存。
- 通过校验后，若首次执行在采样完成后中断，可从原始回复重建后续阶段。独立检查可使用 `validator.py`。自标注器发布与恢复时保留完整性检查。下游的 TRF 词表提取和[公共检索](../../docs/demo_retrieval.md)检查运行完成状态、编号与原句、技能跨度，不再比对自标注产物摘要和数据集身份。检索另检查向量和所选排序规则的必需字段。

## 输入、输出与离线验证

输入是 JSON 数组，每项至少包含唯一整数 `idx` 和非空、非纯空白字符串 `sentence`，原句不能包含 `<skill>` 或 `</skill>`。先校验整个文件，再按 `-Limit` 截取前 N 条。`dataset_id` 由完整输入文件的 SHA-256 前 16 位生成。两份筛选结果均带有 `dataset_id`、`record_id`、`source_sha256` 和 `idx`。

每句固定采样 5 次，以通过解析和标注复核的有效回答数 `V` 计算六项投票门槛。直接解析成功和恢复成功的回答权重相同。请求、解析或复核失败的回答均不计入 `V`。`V < 3` 时弃权（`abstained`）。无技能票达到 `V × 80%` 时为正式负例（`negative`），有技能票达到 `V × 60%` 时进入跨度聚合，其余情况为 `unsolved`。门槛保留一位小数。

相同字符区间的票数达到 `V × 60%` 时直接接受。与它重叠的低票变体只记入审计。其余候选按字符重叠分组，家族覆盖的不同采样数达到 `V × 60%` 时，进入[跨度家族硬匹配](../../docs/self_annotator.md#17-跨度家族硬匹配)。同一次采样在家族内给出多个跨度时记为拆分与合并冲突。

每个候选与支持该家族的每次标注计算字符区间 IoU，达到 `aggregation.hard_match.iou_threshold`（默认 0.4）记一票。平均值计入全部家族采样，含自身及低于门槛的比较。按边界支持票数、平均 IoU、精确票数依次降序比较。至少获得 `ceil(V × 60%)` 张边界支持票且唯一胜出时接受。拆分冲突、支持票不足或三项完全平票时，家族未解决。至少接受一个跨度、没有未解决家族且接受的跨度互不重叠时，整句为 `accepted`，否则为 `unsolved`。

运行目录为 `output/self_annotator/<run-id>/`，主要文件包括：

- `prompts/records.json` 保存本次选中句子的提示词快照。
- `raw/responses.jsonl` 按整句追加五次采样的原始响应。
- `parsed/samples.jsonl` 记录每次采样的请求状态、解析结果、恢复方法和失败原因。
- `aggregated/consensus.jsonl` 保存原句、最终标注、整句状态、投票摘要及决策原因。每个最终跨度带有字符区间、精确票数和接受方式。
- `aggregated/aggregation_audit.jsonl` 按 `idx` 关联共识，记录有效回答数下限、六项投票门槛、无效采样、跨度过滤、家族匹配、候选排序与冲突检查。
- `aggregated/uncertainty_audit.jsonl` 只保存 `idx`、有效采样编号 `valid_sample_indexes` 和各次有效采样的跨度标识集合 `sample_label_ids`。`span_f1` 和 `span_jaccard` 按 `idx` 关联决策后评分。文件摘要对应清单中的 `audit_sha256`。
- `selected/annotations.json` 只含 `accepted` 和 `negative`，`spans` 为字符串列表。
- `selected/decisions.jsonl` 保留四类决策、投票结果、接受的字符区间和判定原因。`unsolved` 与 `abstained` 的 `has_skill` 为 `null`，`spans` 为空。
- `selected/summary.json` 汇总四类决策、正式正负例数和技能跨度数。校验器用 `formal_annotations` 核对正式标注条数。
- `manifest.json` 记录运行状态、输入、配置与结果摘要。当前运行采用 `schema_version=6` 和 `mode=self_annotation`。

以下校验不调用模型：

```powershell
python .\code\self_annotator\runner.py `
  --config .\config\self_annotator_gpt6_luna.json `
  --run-id validation-only `
  --input .\data\raw\skill_sentences.json `
  --validate-only

python .\code\self_annotator\validator.py `
  --config .\config\self_annotator_qwen.json `
  --run-id skill-annotations
```

第一条命令用 `--validate-only` 检查配置、输入与模板，不创建运行目录，也不验证在线模型权限。第二条命令只读检查已有运行，请将 `skill-annotations` 替换为实际 Run ID，并使用与运行协议和聚合设置一致的配置。`valid` 表示文件和记录之间一致。评估标注质量时应使用独立的人工标注样本。

## 离线重聚合

当前共识协议为 `span-xmlc-majority-iou-v3`。更换共识协议或 IoU 门槛后，请用新 Run ID 离线重聚合。`-Resume` 要求配置与原运行一致。

提供当前格式的原始自标注目录，其中应有 `manifest.json`、`prompts/records.json` 和 `raw/responses.jsonl`。状态为 `completed` 或 `completed_with_errors` 且所有选中句子都有五个采样位置时，可以离线重聚合。失败的采样保留原状态。需要补采时，请先对原运行使用 `-Resume`。

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId replay-qwen `
  -ConfigPath .\config\self_annotator_qwen.json `
  -ReaggregateFrom .\output\self_annotator\skill-annotations
```

派生运行写入 `output/self_annotator/replay-qwen/`，保留来源的数据集标识、输入摘要和记录数。`raw/source_reference.json` 记录来源路径与摘要，原始响应和提示词快照仍在来源目录中。若要再次重聚合，仍需指定原始目录。旧版清单和派生目录均不能作为来源。
