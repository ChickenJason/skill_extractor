# self_annotator

对每条句子请求五个独立结构化响应，解析 Skill 字符跨度，执行存在性投票、跨度家族聚合和 hard span match，最后导出正式标注与完整决策。

完整流程、各脚本的输入输出和投票示例见[自我标注器说明](../../docs/self_annotator.md)。需要排查断点或复核结果时，可直接查看[断点恢复](../../docs/self_annotator.md#12-主流程调度与断点恢复)和[运行结果验证](../../docs/self_annotator.md#19-运行结果验证)。

## 配置与提示词

`config` 中的四份配置如下，默认输入均为 `data/raw/skill_sentences.json`（326 条），每条采样 5 次，温度均为 `0.7`，输出 token 上限均为 `1024`。

| 配置 | 模型 | 提示词 | 响应格式 |
|---|---|---|---|
| `config/self_annotator_qwen.json`（默认） | `qwen3.7-plus-2026-05-26` | `skill_annotation_qwen.txt` | JSON object |
| `config/self_annotator_gpt6_luna.json` | `gpt-6-luna` | `skill_annotation_gpt.txt` | 严格 JSON Schema |
| `config/self_annotator_gpt6_sol.json` | `gpt-6-sol` | `skill_annotation_gpt.txt` | 严格 JSON Schema |
| `config/self_annotator_gpt6_sol_minimal.json` | `gpt-6-sol` | `skill_annotation_minimal.txt` | 严格 JSON Schema |

四份配置通过 `defaults` 引用同目录的 [annotation_defaults.json](../../config/annotation_defaults.json)。公共文件包含数据、采样、聚合、输出和通用模型设置。各配置指定服务商、模型名、响应约束与模板。加载时先读取公共值，再用当前配置覆盖同名字段。自定义配置也可以直接提供全部字段。运行清单在 `compatibility` 中记录输入、模型、采样和聚合设置，另存模板与提示词快照的摘要。

模板位于 `code/self_annotator/prompt_template/`。GPT 两份标准配置共用同一模板。极简模板要求保留动作及必要的对象或补足语，仅在各跨度可独立表达含义时拆分并列技能。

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
  -RunId extractor-qwen-t07 `
  -ConfigPath .\config\self_annotator_qwen.json `
  -FailFast

# GPT-6 Luna，完整 326 条
.\scripts\self_annotator\run.ps1 `
  -RunId extractor-gpt6-luna-t07 `
  -ConfigPath .\config\self_annotator_gpt6_luna.json `
  -FailFast

# GPT-6 Sol，完整 326 条
.\scripts\self_annotator\run.ps1 `
  -RunId extractor-gpt6-sol-t07 `
  -ConfigPath .\config\self_annotator_gpt6_sol.json `
  -FailFast

# GPT-6 Sol 极简模板，先处理前 10 句
.\scripts\self_annotator\run.ps1 `
  -RunId extractor-gpt6-sol-minimal-10 `
  -ConfigPath .\config\self_annotator_gpt6_sol_minimal.json `
  -Limit 10 -FailFast
```

不传 `-ConfigPath` 时使用 Qwen 配置。可用 `-PythonExecutable` 指定解释器，`-InputPath` 指定输入，`-Limit` 限制条数。

### 句子级并发

默认串行。用 `-Workers 4`（Python 为 `--workers 4`）让一个进程同时处理最多 4 句。每句的 5 次请求依次发送，整个进程最多有 4 个在途请求。每个线程复用自己的客户端。主线程按句子完成顺序追加到 `raw/responses.jsonl`，后续解析、聚合和选择仍按 `idx` 排序。

```powershell
# 以 4 路并发启动
.\scripts\self_annotator\run.ps1 -RunId self-parallel-01 -Workers 4 -FailFast

# 如需中断后续跑，可用同一个 RunId 调低并发数
.\scripts\self_annotator\run.ps1 -RunId self-parallel-01 -Resume -Workers 2 -FailFast
```

并发数必须为正整数。它不参与续跑的配置一致性检查，也不影响离线重聚合。`-FailFast` 在收到首条未取得 5 次成功响应的句子后停止分配新句子，等已分配的句子完成并保存后再报错。并发运行时按 Ctrl+C 也会等待正在执行的句子完成并保存，可能需要等待模型响应或重试。

`manifest.json` 的 `performance` 记录最近一次在线采样的并发数、耗时、每分钟处理的句数、各采样位置的平均请求耗时、重试次数和 Token 用量。`raw/summary.json` 仍按整次运行中每个 `idx` 的最新记录汇总。

中断后保持原输入、条数限制、模型和采样设置，使用同一 Run ID 加 `-Resume`。程序校验服务商、响应结构、模板正文和提示词快照。模板仅改名时，请同步更新配置中的 `prompt.template`。正文有变动时须使用新 Run ID。

### 断点恢复与增量处理

主入口在同一进程内完成采样、解析、聚合和选择。每次启动都会加载模板并校验占位符，恢复时还核对原始输入和冻结提示词的哈希。只有待采样的句子需要模型凭据。

- 读取原始响应时，先逐行核对运行 ID、模型、冻结原句、提示词和五个采样位置，再按 `idx` 取最后一组。独立解析的 `--input` 必须与本运行的原始回答内容相同。
- 每句 5 次请求全部成功记为 `complete`，部分成功记为 `partial_failed`，全部失败记为 `failed`。默认会处理其余句子，有不完整的句子时运行状态为 `completed_with_errors`，仍会发布后处理结果。`-Resume` 只对缺失或未完整成功的句子重新采样 5 次。已收到 5 次成功响应的句子即使解析失败，也不会自动补采。
- 响应变化后，缓存有效时只对相关句子重新解析、聚合和筛选。程序按 `idx` 合并结果，原子更新输出文件及汇总。
- `manifest.json` 的 `postprocessing` 保存解析器标识、各句响应摘要、JSONL 与 `selected/annotations.json` 的内容摘要、各 `summary.json` 的大小和修改时间，以及上次验证结果。运行完成后，只有文件未变化，且解析、共识、不确定性审计、决策与正式标注的五项发布摘要均匹配时，恢复才会直接返回缓存结果。缺失派生文件时从已有数据重建相应阶段。
- 单独运行 `parse_answers.py` 或 `consensus.py` 时，若新内容改变，程序先撤销下游结果的发布摘要及缓存，保留原文件。请依次执行后续聚合和选择，或在主入口使用 `-Resume`。在重新发布前，检索和抽取会拒绝旧决策。内容一致的重算不会使已发布的决策失效。
- `manifest.json` 用 `annotations_sha256` 校验正式标注。只读验证会先核对解析结果、共识和决策，再从 `decisions.jsonl` 的 `accepted` 和 `negative` 记录重建预期标注，逐条比对字段类型、内容和顺序。即使文件长度和修改时间相同，替换后的标注也不能命中缓存。
- 通过校验后，若首次执行在采样完成后中断，可从原始回复重建后续阶段。独立检查可使用 `validator.py`。检索和抽取都会核对决策文件与清单中的摘要和数据集身份。显式指定的审计文件也须与已发布的内容一致。

## 输入、输出与离线验证

输入是 JSON 数组，每项至少包含唯一整数 `idx` 和非空、非纯空白字符串 `sentence`，原句不能包含 `<skill>` 或 `</skill>`。先校验整个文件，再按 `-Limit` 截取前 N 条。`dataset_id` 由完整输入文件的 SHA-256 前 16 位生成。两份筛选结果均带有 `dataset_id`、`record_id`、`source_sha256` 和 `idx`。

每句固定采样 5 次，只有解析通过且跨度合法的样本能投票。有效样本少于 3 个时弃权（`abstained`）。至少 4 票无技能时为正式负例（`negative`）。至少 3 票有技能时进入跨度聚合，其余情况为 `unsolved`。

相同字符区间达到 3 票时直接接受。与它重叠的低票变体只记入审计。其余候选按字符重叠分组，覆盖至少 3 个不同采样的家族使用锚点覆盖率做硬匹配。至少接受一个跨度、没有未解决家族且接受的跨度互不重叠时，整句为 `accepted`，否则为 `unsolved`。

运行目录为 `output/self_annotator/<run-id>/`，主要文件包括：

- `prompts/records.json` 保存本次选中句子的提示词快照。
- `raw/responses.jsonl` 按整句追加五次采样的原始响应。
- `parsed/samples.jsonl` 记录每次采样的解析结果、恢复方法和失败原因。
- `aggregated/consensus.jsonl` 保存逐句投票结果和跨度共识。
- `aggregated/aggregation_audit.jsonl` 记录票数、边界变体、家族和锚点比较。
- `aggregated/uncertainty_audit.jsonl` 记录有效回答间的跨度集合 Jaccard、标签熵和跨度数量，对应清单中的 `audit_sha256`。
- `selected/annotations.json` 只含 `accepted` 和 `negative`，`spans` 为字符串列表。
- `selected/decisions.jsonl` 保留四类决策、投票结果、接受的字符区间和判定原因。`unsolved` 与 `abstained` 的 `has_skill` 为 `null`，`spans` 为空。
- `manifest.json` 记录运行状态、输入、配置与结果摘要。当前运行采用 `schema_version=5` 和 `mode=self_annotation`。

以下校验不调用模型：

```powershell
python .\code\self_annotator\runner.py `
  --config .\config\self_annotator_gpt6_luna.json `
  --run-id validation-only `
  --validate-only

python .\code\self_annotator\validator.py `
  --config .\config\self_annotator_qwen.json `
  --run-id skill-annotations
```

第一条命令用 `--validate-only` 检查配置、输入与模板，不创建运行目录，也不验证在线模型权限。第二条命令只读检查已有运行，请将 `skill-annotations` 替换为实际 Run ID，并使用与运行协议和聚合设置一致的配置。`valid` 表示文件和记录之间一致。评估标注质量时应使用独立的人工标注样本。

## 离线重聚合

提供当前格式的原始自标注目录，其中应有 `manifest.json`、`prompts/records.json` 和 `raw/responses.jsonl`。状态为 `completed` 或 `completed_with_errors` 且所有选中句子都有五个采样位置时，可以离线重聚合。失败的采样保留原状态。需要补采时，请先对原运行使用 `-Resume`。

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId replay-qwen `
  -ConfigPath .\config\self_annotator_qwen.json `
  -ReaggregateFrom .\output\self_annotator\skill-annotations
```

派生运行写入 `output/self_annotator/replay-qwen/`，保留来源的数据集标识、输入摘要和记录数。`raw/source_reference.json` 记录来源路径与摘要，原始响应和提示词快照仍在来源目录中。若要再次重聚合，仍需指定原始目录。旧版清单和派生目录均不能作为来源。
