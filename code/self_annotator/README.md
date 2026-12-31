# self_annotator

每句采样五次。解析 Skill 字符跨度后，公共共识模块依次判定存在性、锁定精确跨度、裁决剩余簇。正式集仅收录 `accepted` 和 `negative`。

完整流程、各脚本的输入输出和投票示例见[自我标注器说明](../../docs/self_annotator.md)。需要排查断点或复核结果时，可直接查看[断点恢复](../../docs/self_annotator.md#12-主流程调度与断点恢复)和[运行结果验证](../../docs/self_annotator.md#运行结果验证)。

## 配置与提示词

自我标注没有默认数据集。每次新建、续跑或预检都要指定输入文件（PowerShell 用 `-InputPath`，Python 用 `--input`）。以下配置每条采样 5 次，温度为 `0.7`，输出 token 上限为 `1024`。

| 配置 | 模型 | 提示词 | 响应格式 |
|---|---|---|---|
| `config/self_annotator_qwen.json`（默认） | `qwen3.7-plus` | `skill_annotation_qwen.txt` | JSON object |
| `config/self_annotator_qwen_20260526.json`（快照） | `qwen3.7-plus-2026-05-26` | `skill_annotation_qwen.txt` | JSON object |
| `config/self_annotator_gpt6_luna.json` | `gpt-6-luna` | `skill_annotation_gpt.txt` | 严格 JSON Schema |
| `config/self_annotator_gpt6_sol.json` | `gpt-6-sol` | `skill_annotation_gpt.txt` | 严格 JSON Schema |

模型配置通过 `defaults` 引用 [annotation_defaults.json](../../config/annotation_defaults.json)，指定服务商、模型、响应约束与模板。输入路径由命令行传入。共识参数只从 [consensus.json](../../config/consensus.json) 读取，模型和默认配置不能覆盖。运行清单的 `settings` 保存完整参数和 `aggregation_sha256`。

模板位于 `code/self_annotator/prompt_template/`。Qwen 配置共用 `skill_annotation_qwen.txt`，GPT-6 Luna 和 Sol 共用 `skill_annotation_gpt.txt`。其他模板可通过自定义配置的 `prompt.template` 指定。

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

默认串行。用 `-Workers 4`（Python 为 `--workers 4`）让一个进程同时处理最多 4 句。每句的 5 次请求依次发送，整个进程最多有 4 个在途请求。每个线程复用自己的客户端。主线程按返回顺序逐位置追加到 `raw/sample_attempts.jsonl`，后处理前按 `idx` 生成按句快照。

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

- `raw/sample_attempts.jsonl` 按每次请求结果追加，记录运行、轮次、原始位置 `sample_index=0..4` 和尝试序号。持久化后才更新内存。成功位置固定，请求成功但解析失败时也保留原记录。恢复只补请求失败和未提交的位置。
- `collecting` 阶段按本轮目标回放。若全部提交后才中断，恢复时直接后处理，即使最后一条是失败记录。未换行的完整末条通过校验后保留，未写完的片段只能在验证可信前缀后处理。已换行坏记录、回退或重复提交会终止恢复。
- `postprocessing` 阶段将每句五个位置按编号合并成 `raw/responses.jsonl`。增量处理只重算变化的句子。后处理若中断，通过原始证据重建，无需模型。最后提交 `published` 清单及文件摘要。
- 已发布的在线运行先核对身份、日志、快照、缓存和文件摘要。后处理缓存 `postprocessing` 仅含 `vote_basis`、`responses` 和 `summary_sha256`。已有文件摘要不符、缓存缺失或字段集合不符时拒绝恢复。
- 没有待补采位置且 9 份文件的摘要均匹配时，续跑直接从 `selected/summary.json` 读取正式标注数，不重新解析、聚合或写入文件。仅缺派生文件时，只重算受影响的阶段并核对确定性产物的原摘要。
- `manifest.json` 用 `results_sha256["selected/annotations.json"]` 校验正式标注。只读验证会先核对解析结果、共识和决策，再从 `decisions.jsonl` 的 `accepted` 和 `negative` 记录重建预期标注，逐条比对字段类型、内容和顺序。即使文件长度和修改时间相同，替换后的标注也不能命中缓存。
- [公共检索](../../docs/demo_retrieval.md)和 TRF 提取只接受字段、来源和摘要均通过校验的已发布决策。独立验证用 `validator.py`，不修改运行目录。

## 输入、输出与离线验证

输入是 JSON 数组，每项至少包含唯一整数 `idx` 和非空、非纯空白字符串 `sentence`，原句不能包含 `<skill>` 或 `</skill>`。先校验整个文件，再按 `-Limit` 截取前 N 条。`dataset_id` 由完整输入文件的 SHA-256 前 16 位生成。两份筛选结果均带有 `dataset_id`、`record_id`、`source_sha256` 和 `idx`。

每句固定采样 5 次，第一阶段对通过解析和复核的 `V` 份回答等权投票，包括有效空回答。请求、解析或复核失败的回答均不计入 `V`。`V < 3` 时弃权（`abstained`）。无技能票达到 `V × 80%` 时为正式负例（`negative`），有技能票达到 `V × 60%` 时进入跨度聚合，其余情况为 `unsolved`。支持人数门槛向上取整。

达到支持人数的精确区间直接锁定。剩余区间按字符 IoU ≥ 0.10 成簇。检查簇支持人数和拆分合并冲突后，用全部有效正回答的一致性权重裁决达标簇的边界。详见[共识与示例](../../docs/self_annotator.md#16-存在性投票与跨度共识)。

运行目录为 `output/self_annotator/<run-id>/`，主要文件包括：

- `prompts/records.json` 保存本次选中句子的提示词快照。
- `raw/sample_attempts.jsonl` 保留历次尝试，`raw/responses.jsonl` 是按句排序的最新快照。
- `parsed/samples.jsonl` 记录每次采样的请求状态、解析结果、恢复方法和失败原因。
- `aggregated/consensus.jsonl` 保存原句、最终标注、整句状态、投票摘要及决策原因。每个最终跨度带有字符区间、精确票数和接受方式。
- `aggregated/aggregation_audit.jsonl` 按 `idx` 关联共识，记录投票门槛、无效采样、跨度过滤、家族匹配、候选排序与冲突检查。仅在实际赋权时记录正回答的权重和配对证据。`exact_labels` 中每项只含 `label_id`、`text`、`start`、`end`、`sample_indexes`、`exact_votes` 和 `is_accepted`。最后一项表示是否由精确票直接锁定。
- `aggregated/uncertainty_audit.jsonl` 只保存 `idx`、有效采样编号 `valid_sample_indexes` 和各次有效采样的跨度标识集合 `sample_label_ids`。`span_f1` 和 `span_jaccard` 按 `idx` 关联决策后评分。文件摘要记在 `results_sha256["aggregated/uncertainty_audit.jsonl"]`。
- `selected/annotations.json` 只含 `accepted` 和 `negative`，`spans` 为字符串列表。
- `selected/decisions.jsonl` 保留四类决策、投票结果、接受的字符区间和判定原因。`unsolved` 与 `abstained` 的 `has_skill` 为 `null`，`spans` 为空。
- `selected/summary.json` 汇总四类决策、正式正负例数和技能跨度数。校验器用 `formal_annotations` 核对正式标注条数。汇总含动态时间戳 `updated_at`，不计入 `results_sha256`。
- `manifest.json` 的 `mode` 为 `self_annotation`，按 `run_kind` 校验清单和 `settings` 的精确字段集合。`config_sha256` 绑定运行种类、服务商和配置，`settings.input_sha256` 标识输入，`settings.aggregation_sha256` 由规范化的 `{"aggregation": …}` 计算。
- 清单顶层的 `results_sha256` 按相对路径记录 6 份确定性发布产物的文件摘要，涵盖解析样本、共识、两份审计、完整决策和正式标注。在线运行写 `run_kind="online"`，另用 `raw_sha256`、`attempts_sha256` 和 `postprocessing.summary_sha256` 分别核对按句快照、尝试日志和筛选汇总。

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

第一条命令用 `--validate-only` 检查配置、输入与模板，不创建运行目录，也不验证在线模型权限。第二条命令只读检查已有运行，请将 `skill-annotations` 替换为实际 Run ID，并使用与该运行聚合设置一致的配置。`valid` 表示文件和记录之间一致。评估标注质量时应使用独立的人工标注样本。

## 离线重聚合

离线重聚合只读取共识参数及其摘要符合当前配置、已经发布的在线运行。新建派生目录时写入 `run_kind="offline_reaggregation"`。程序用内存中解析结果的 JSONL 摘要核对 `parsed/samples.jsonl`，逐句聚合一次。发布前用本次内存结果核验共识和两份审计，再核对筛选结果、发布清单及来源引用。写入成功清单前后都会复核源目录。

提供当前格式的原始自标注目录，其中应有 `manifest.json`、`prompts/records.json`、`raw/sample_attempts.jsonl` 和 `raw/responses.jsonl`。状态为 `completed` 或 `completed_with_errors` 且所有选中句子都有五个采样位置时，可以离线重聚合。失败的采样保留原状态。需要补采时，请先对原运行使用 `-Resume`。

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId replay-qwen `
  -ConfigPath .\config\self_annotator_qwen.json `
  -ReaggregateFrom .\output\self_annotator\skill-annotations
```

派生运行写入 `output/self_annotator/replay-qwen/`，保留来源的数据集标识、输入摘要和记录数。`raw/source_reference.json` 记录来源路径与摘要，原始响应和提示词快照仍在来源目录中。若要再次重聚合，仍需指定原始目录。字段不符的清单和派生目录均不能作为来源。


已发布的派生运行缺少聚合或筛选文件时，可用 `.\scripts\self_annotator\run.ps1 -RunId replay-qwen -RepairDerived`（Python 参数 `--repair-derived`）。程序在本地核对来源引用及 `parsed/samples.jsonl`，只补缺失文件，并按原摘要核对确定性产物。即使重建 `selected/summary.json`，原清单也保持不变。必要证据损坏会报错，不打开原在线目录。独立验证和修复每次都会从本地解析文件逐句重新聚合一次，不依赖发布时的内存结果。
