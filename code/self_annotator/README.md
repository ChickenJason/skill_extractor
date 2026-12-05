# self_annotator

对每条句子请求五个独立结构化响应，解析 Skill 字符跨度，执行存在性投票、跨度家族聚合和 hard span match，最后导出正式标注与完整决策。

## 配置与提示词

`config` 中的三份主配置如下，默认输入均为 `data/raw/skill_sentences.json`（326 条），每条采样 5 次，温度均为 `0.7`，输出 token 上限均为 `1024`。

| 配置 | 模型 | 提示词 | 响应格式 |
|---|---|---|---|
| `config/self_annotator_qwen.json`（默认） | `qwen3.7-plus-2026-05-26` | `skill_annotation_qwen.txt` | JSON object |
| `config/self_annotator_gpt6_luna.json` | `gpt-6-luna` | `skill_annotation_gpt.txt` | 严格 JSON Schema |
| `config/self_annotator_gpt6_sol.json` | `gpt-6-sol` | `skill_annotation_gpt.txt` | 严格 JSON Schema |

另存的极简提示词实验配置为 `config/self_annotator_gpt6_sol_minimal_v1.json`，对应 `skill_annotation_minimal_v1.txt`。它只要求识别可能的技能、在原文插入标签并输出单字段 JSON，不规定技能类别或边界判断流程。使用 `--limit 16` 可测试默认数据集的前 16 句；模型为 `gpt-6-sol`，温度为 `0.7`，每句采样 5 次。

`config/self_annotator_gpt6_sol_minimal_v2.json` 对应 `skill_annotation_minimal_v2.txt`，在 v1 上增加语义完整性要求：活动技能保留动作及必要的对象或补足语，避免只截取名词或拆碎完整动作；并列技能仅在各跨度可独立表达含义时拆分。其余提示词内容和运行参数沿用 v1。

提示词位于 `code/self_annotator/prompt_template/`。Qwen 沿用原提示词；两个 GPT 主配置共用已选定的 zero-shot 提示词。主配置的模板正文保持不变，仅使用按模型系列命名的文件与标识。主配置文件名和提示词名称不包含实验版本号；独立实验保留版本号，数据格式的 Schema 版本标识继续保留。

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

不传 `-ConfigPath` 时使用 Qwen 配置。可用 `-PythonExecutable` 指定解释器，`-Input` 指定输入，`-Limit` 限制条数。`-FailFast` 在一条记录未能取得完整五次成功响应时停止。

当前配置启动的运行中断后，保持原配置、输入、条数限制与 RunId，并加 `-Resume`。输入、模型、采样参数、提示词快照或 Schema 不一致时拒绝续跑。当前清单统一记录严格模式及 Schema 信息；Qwen 明确记录 `strict_schema=false` 和空 Schema 信息，不再为旧清单省略这些字段。旧配置与模板入口已移除，旧运行应作为历史结果查看或离线重聚合，不通过新配置续跑。

## 输入、输出与离线验证

输入是 JSON 数组，每项至少包含唯一整数 `idx` 和非空 `sentence`。运行时根据输入哈希生成 `dataset_id`；输出记录包含 `schema_version`、`dataset_id`、`record_id`、`source_sha256` 和 `idx`。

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
  --run-id extractor-1031
```

`--validate-only` 检查输入与提示词结构，不验证在线模型权限。解析成功率和采样一致率不能替代标注质量评估；泛化评估应使用未参与提示词设计的独立人工标注样本。

## 离线重聚合

完整历史运行保留了 `manifest.json` 和 `raw/responses.jsonl`，可不调用模型而重新解析和聚合，并使用新的运行 ID：

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId replay-qwen `
  -ConfigPath .\config\self_annotator_qwen.json `
  -ReaggregateFrom .\output\self_annotator\self-annotator-0921
```

原 manifest 中的绝对路径保留为历史来源记录。离线重聚合读取 `-ReaggregateFrom` 指向的本地文件，将新结果写入 `output/self_annotator/`，原始结果保持不变。
