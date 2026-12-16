# self_annotator

对每条句子请求五个独立结构化响应，解析 Skill 字符跨度，执行存在性投票、跨度家族聚合和 hard span match，最后导出正式标注与完整决策。

## 配置与提示词

`config` 中的四份配置如下，默认输入均为 `data/raw/skill_sentences.json`（326 条），每条采样 5 次，温度均为 `0.7`，输出 token 上限均为 `1024`。

| 配置 | 模型 | 提示词 | 响应格式 |
|---|---|---|---|
| `config/self_annotator_qwen.json`（默认） | `qwen3.7-plus-2026-05-26` | `skill_annotation_qwen.txt` | JSON object |
| `config/self_annotator_gpt6_luna.json` | `gpt-6-luna` | `skill_annotation_gpt.txt` | 严格 JSON Schema |
| `config/self_annotator_gpt6_sol.json` | `gpt-6-sol` | `skill_annotation_gpt.txt` | 严格 JSON Schema |
| `config/self_annotator_gpt6_sol_minimal.json` | `gpt-6-sol` | `skill_annotation_minimal.txt` | 严格 JSON Schema |

四份配置通过 `defaults` 引用同目录的 [annotation_defaults.json](../../config/annotation_defaults.json)。公共文件包含数据、采样、聚合、输出和通用模型设置。各配置指定服务商、模型名、响应约束与模板。加载时先读取公共值，再用当前配置覆盖同名字段。自定义配置也可以直接提供全部字段。运行清单保存展开后的实际设置。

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

- 每条响应都要与运行 ID、模型、冻结原句、提示词和五个采样位置匹配。每个 `idx` 取同一运行中最后一次合法重试的结果。独立解析的 `--input` 必须与本运行的原始回答内容相同。采样未完成的句子仍整句重试五次。响应变化后，只对相关句子重新解析、聚合和选择。程序按 `idx` 合并结果，原子更新输出文件及汇总。
- `manifest.json` 的 `postprocessing` 保存解析器标识、各句响应摘要、JSONL 与 `selected/annotations.json` 的内容摘要、各 `summary.json` 的大小和修改时间，以及上次验证结果。运行完成后，只有文件未变化，且解析、共识、不确定性审计、决策与正式标注的五项发布摘要均匹配时，恢复才会直接返回缓存结果。缺失派生文件时从已有数据重建相应阶段。
- 单独运行 `parse_answers.py` 或 `consensus.py` 时，若新内容改变，程序先撤销下游结果的发布摘要及缓存，保留原文件。请依次执行后续聚合和选择，或在主入口使用 `-Resume`。在重新发布前，检索和抽取会拒绝旧决策。内容一致的重算不会使已发布的决策失效。
- `manifest.json` 用 `annotations_sha256` 校验正式标注。只读验证会先核对解析结果、共识和决策，再从 `decisions.jsonl` 的 `accepted` 和 `negative` 记录重建预期标注，逐条比对字段类型、内容和顺序。即使文件长度和修改时间相同，替换后的标注也不能命中缓存。
- 通过校验后，若首次执行在采样完成后中断，可从原始回复重建后续阶段。独立检查可使用 `validator.py`。检索和抽取都会核对决策文件与清单中的摘要和数据集身份。显式指定的审计文件也须与已发布的内容一致。

## 输入、输出与离线验证

输入是 JSON 数组，每项至少包含唯一整数 `idx` 和非空 `sentence`。运行时根据输入哈希生成 `dataset_id`；输出记录包含 `dataset_id`、`record_id`、`source_sha256` 和 `idx`。

运行目录为 `output/self_annotator/<run-id>/`，主要文件包括：

- `prompts/records.json`：提示词快照。
- `raw/responses.jsonl`：五次采样的原始响应。
- `parsed/samples.jsonl`：解析结果，保留解析修复记录。
- `aggregated/consensus.jsonl`：跨度共识。
- `selected/annotations.json`：正式标注。
- `selected/decisions.jsonl`：完整决策。
- `manifest.json`：输入、配置和状态合同。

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

`--validate-only` 检查输入与提示词结构，不验证在线模型权限。解析成功率和采样一致率不能替代标注质量评估；泛化评估应使用未参与提示词设计的独立人工标注样本。

## 离线重聚合

已完成且采用当前格式的自标注运行可离线重聚合。提供含 `manifest.json`、`prompts/records.json` 和 `raw/responses.jsonl` 的来源目录并指定新 Run ID。

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId replay-qwen `
  -ConfigPath .\config\self_annotator_qwen.json `
  -ReaggregateFrom .\output\self_annotator\skill-annotations
```

派生运行保留来源的数据集标识、输入哈希和记录数，写入 `output/self_annotator/` 的新目录。来源文件保持原样。归档的历史运行不能作为来源。
