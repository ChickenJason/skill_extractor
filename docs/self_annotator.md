# 自我标注器（Self-annotator）

## 总体流程结构

```text
-InputPath <JSON> 或 --input <JSON>            指定输入句子文件
        │
        ▼
scripts/self_annotator/run.ps1 → runner.py     加载配置，建立或恢复运行
        │
        ▼
generate_prompts.py → prompts/records.json     每句一份固定提示词
        │
        ▼
ask_qwen.py → raw/responses.jsonl              句间可并发，句内依次请求 5 次
        │
        ▼
parse_answers.py → parsed/samples.jsonl        逐次还原原句上的字符区间
        │
        ▼
consensus.py + hard_span_matcher.py            存在性投票 → 精确跨度投票 → 家族硬匹配
        │
        ▼
aggregated/consensus.jsonl                     每句一条共识
        │
        ▼
selection.py ───── selected/annotations.json   正式标注
        ├───────── selected/decisions.jsonl    全部决策
        │
        ▼
validator.py → manifest.json                   核对结果，由主流程保存摘要和验证结果
```

## 1. 自我标注主流程

### 1.1 运行入口与全局参数

**[scripts/self_annotator/run.ps1](../scripts/self_annotator/run.ps1)**

#### Input

每次自我标注都必须指定输入文件。下文以含 326 句的 [skill_sentences.json](../data/raw/skill_sentences.json) 为例。各模型配置共用 [annotation_defaults.json](../config/annotation_defaults.json)，使用 `-ConfigPath` 切换。下表列出配置文件和 `code/self_annotator/prompt_template/` 下的对应模板。

| 配置                                                                                  | 模型                        | 模板                                                                                               | 响应格式             |
| ------------------------------------------------------------------------------------- | --------------------------- | -------------------------------------------------------------------------------------------------- | -------------------- |
| [self_annotator_qwen.json](../config/self_annotator_qwen.json)（默认）                 | `qwen3.7-plus`            | [skill_annotation_qwen.txt](../code/self_annotator/prompt_template/skill_annotation_qwen.txt)       | `json_object`      |
| [self_annotator_qwen_20260526.json](../config/self_annotator_qwen_20260526.json)（快照） | `qwen3.7-plus-2026-05-26` | [skill_annotation_qwen.txt](../code/self_annotator/prompt_template/skill_annotation_qwen.txt)       | `json_object`      |
| [self_annotator_gpt6_luna.json](../config/self_annotator_gpt6_luna.json)               | `gpt-6-luna`              | [skill_annotation_gpt.txt](../code/self_annotator/prompt_template/skill_annotation_gpt.txt)         | 严格 `json_schema` |
| [self_annotator_gpt6_sol.json](../config/self_annotator_gpt6_sol.json)                 | `gpt-6-sol`               | [skill_annotation_gpt.txt](../code/self_annotator/prompt_template/skill_annotation_gpt.txt)         | 严格 `json_schema` |


Qwen 读取 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。GPT 读取 `OPENAI_API_KEY`，可选的 `OPENAI_BASE_URL` 默认为 `https://api.openai.com/v1`。
- `-RunId` 必填，以英文字母或数字开头，其余字符可用英文字母、数字、点、下划线或连字符。
- `-InputPath` 指定待标注的 JSON 文件，对应 Python 参数 `--input`。新建、续跑和输入预检均必填。可用绝对路径或相对于项目根目录的路径。
- `-Limit N` 按输入顺序选取前 N 条，N 必须是非负整数，省略时处理全部数据。
- `-Resume` 继续原始运行，也可用于检查已完成运行并修复缺失的派生文件。
- `-Workers N` 控制同时处理的句数，必须为正整数，默认 1，续跑时可调整。
- `-FailFast` 在收到第一条采样不完整的结果时停止分配新句子，等在途句子完成并保存后报错。
- `-ConfigPath` 指定配置文件，默认使用 `config/self_annotator_qwen.json`。
- `-PythonExecutable` 指定解释器，默认使用 `python`。
- `-ReaggregateFrom` 指定已有运行目录，使用已保存的原始响应离线重聚合。

#### Process

- PowerShell 根据脚本位置确定项目根目录，默认调用 `code/self_annotator/runner.py`。
- 指定 `-ReaggregateFrom` 时改为调用 `code/self_annotator/reaggregate.py`，仅传入配置、来源目录和新 Run ID。`-InputPath`、`-Limit`、`-Workers`、`-Resume`、`-FailFast` 不参与此分支。

  ```powershell
  # 只检查配置、输入和模板，无需凭据，也不会创建运行目录
  python .\code\self_annotator\runner.py --run-id validation-only --input .\data\raw\skill_sentences.json --validate-only

  # 新建运行，处理输入文件的前 10 句
  .\scripts\self_annotator\run.ps1 -RunId self-demo -InputPath .\data\raw\skill_sentences.json -Limit 10 -Workers 4

  # 续跑时重新指定原数据文件，省略 -Limit 时沿用原运行的条数限制
  .\scripts\self_annotator\run.ps1 -RunId self-demo -InputPath .\data\raw\skill_sentences.json -Resume -Workers 2
  ```

#### Output

- 主流程将结果写入 `output/self_annotator/<run-id>/`。
- 离线重聚合使用新的 Run ID，创建独立的派生运行目录。

### 1.2 主流程调度与断点恢复

**[code/self_annotator/runner.py](../code/self_annotator/runner.py)**

#### Input

输入文件为 JSON 数组，每条记录至少包含 `idx` 和 `sentence`。

```json
[
  {
    "idx": 1,
    "sentence": "Work in a way that is patient-centred and inclusive ."
  }
]
```

- `idx` 必须是唯一整数。
- `sentence` 必须是非空字符串，不能全为空白。
- 原始句子不能包含保留标签 `<skill>` 或 `</skill>`。

续跑时还需保留原运行目录中的 `manifest.json`、`prompts/records.json` 和已保存的 `raw/responses.jsonl`。

#### Process

- 读取配置文件，明确采样个数，温度，超时时间，重试次数，模型等
- 按 `--limit` 截取数据。若目标目录已经存在则拒绝覆盖。有待采样句子时先检查凭据，再创建目录并写入 Prompt 快照。
- 续跑时直接读取 `prompts/records.json`，不加载当前模板。程序仍检查输入内容摘要、选中索引、条数限制、服务商、模型、响应格式、采样及聚合配置。迁移数据文件后，请通过 `--input` 指定新路径，文件内容须与原运行一致。省略 `--limit` 时沿用原值。
- 主流程在同一进程内依次调用 `ask_qwen.py`、`parse_answers.py`、`consensus.py` 和 `selection.py` 的处理函数。
- 续跑时，`postprocessing` 保存的逐句响应摘要决定哪些句子需要重新解析、聚合和筛选。缓存完整时只更新有变化的句子，按 `idx` 合并并替换各输出文件。若某阶段文件缺失或内容变化，则从上游重建该阶段。
- 若状态为 `completed`，解析器版本、投票依据、聚合输出版本、缓存文件记录和五项发布摘要均匹配，则直接返回上次验证结果。JSONL 和正式标注按内容摘要核对，`selected/summary.json` 按文件大小与修改时间核对。在配置兼容的前提下，若 `postprocessing.vote_basis` 和 `postprocessing.aggregation_output_version` 与当前值（`valid_votes`、`3`）不一致，程序会复用有效解析结果，重新聚合和筛选全部句子。

#### Output

```text
output/self_annotator/<run-id>/
├── prompts/
│   └── records.json                -- 生成326条完整提示词
├── raw/
│   └── responses.jsonl             -- 保存326组原始回答，每组5次采样
├── parsed/
│   └── samples.jsonl               -- 每次采样一条解析记录，326句共1630条
├── aggregated/
│   ├── consensus.jsonl             -- 保存每个句子经过存在性投票、精确跨度投票和跨度家族匹配后的最终共识结果
│   ├── aggregation_audit.jsonl     -- 保存从五次独立采样到最终共识结果的详细决策过程。
│   └── uncertainty_audit.jsonl     -- 有效采样编号及每次采样的跨度集合，供示例检索排序使用
├── selected/
│   ├── annotations.json            -- 正式标注，只收录 accepted 和 negative，技能跨度以文本列表保存
│   ├── decisions.jsonl             -- 保留四类决策，包括票数、接受的字符区间和未达成共识的原因
│   └── summary.json                -- 四类决策、正式正负例和技能跨度数量
├── manifest.json                   -- 保存运行配置和状态信息，包括运行ID，时间，模型，状态；输入的参数信息等等
└── run.log                         -- 保存运行日志
```

### 1.3 生成零样本 Prompt

**[code/self_annotator/generate_prompts.py](../code/self_annotator/generate_prompts.py)**

#### Input

使用选中的原句与 `prompt.template` 指定的模板。

#### Process

- 用目标句替换提示词模板 `<sentence_json>`占位符，整理成完整的提示词
- 模板要求模型只在原句中插入 `<skill>...</skill>` 标签，保持其余字符完全不变。没有技能时原样返回。

#### Output

`prompts/records.json` 中每条记录只含 `idx`、`sentence`、`prompt`。

同一条句子的 5 次请求复用同一份提示词。续跑时，待补采的句子使用快照中保存的 `prompt`。修改模板只影响新运行，已完成的句子不会重新采样。

### 1.4 五次独立采样与原始回答

**[code/self_annotator/ask_qwen.py](../code/self_annotator/ask_qwen.py)**

#### Input

主流程传入原始输入路径、`prompts/records.json` 中的记录及展开后的模型配置。Qwen 和 GPT 都由该脚本调用。默认 Qwen 使用以下模型与采样参数。

```text
model.name=qwen3.7-plus
generation.samples=5（固定，每句 5 次独立采样）
generation.temperature=0.7
generation.max_tokens=1024
generation.timeout_seconds=120
generation.max_retries=5（每次采样最多尝试 5 次，含首次）
model.enable_thinking=false
model.structured_output=true
model.strict_schema=false（两份 Qwen 配置均为 false，GPT-6 Luna 和 Sol 均为 true）
```

#### Process

- 对完整输入文件计算 `input_sha256`，用 `sentence-dataset-` 加摘要前 16 位生成 `dataset_id`。对实际选中的 `idx` 序列另算 `selected_indexes_sha256`，同时保存 `selected_count` 和 `limit`。
- `--workers` 限制同时处理的句子数。每句按 `sample_index=0..4` 顺序独立发送 5 条请求，每次只含一条用户消息。主线程按整句完成顺序追加到原始响应文件。
- 遇到可重试的错误时，客户端使用同一份 Prompt 重试。`max_retries` 限制单次采样的总尝试次数，重试不增加投票数。
- Qwen 发送 `max_tokens=1024`、`enable_thinking=false` 和 `response_format.type=json_object`。
- GPT-6 Luna 和 Sol 发送 `max_completion_tokens=1024`、`reasoning_effort="none"` 和严格的 `json_schema`。`skill_inline_annotation` 只允许必填字符串 `annotated_sentence`。接口拒绝该格式时不会退回 JSON 对象模式，模型拒答记为不可重试的失败样本。
- 每次请求记为 `ok` 或 `failed`。整句 5 次成功记为 `complete`，1～4 次成功记为 `partial_failed`，0 次成功记为 `failed`。请求成功与否和后续解析是否有效分别记录。
- 默认处理完全部句子后，有未完整采样的句子时清单状态为 `completed_with_errors`，否则为 `completed`。前者仍会执行后处理。启用 `-FailFast` 时遇到采样不完整的句子会在保存已分派的结果后报错，清单状态为 `failed`。
- `-Resume` 按每句最新记录跳过 `complete`。缺失、`partial_failed` 或 `failed` 的句子整句重新采样 5 次。重新采样后，只按最新一组的有效回答数计算该句的投票门槛，前后两组不合并。已经 `complete` 的句子即使解析失败，也不会自动重新请求模型。

#### Output

`raw/responses.jsonl` 每行保存一整句的 5 次回答。以下是归档示例 `idx=1` 中一次成功响应的 `content` 解码后的 JSON 对象，可与[正式标注](#18-生成正式标注与完整决策)对照。

```json
{"annotated_sentence":"Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

- 每行包含 `run_id`、`idx`、`sentence`、`prompt`、`model`、`status`、`created_at` 和 `samples`。
- `samples` 中每个采样位置包含请求状态、响应格式、正文、token 用量、延迟、尝试次数和错误信息。
- `manifest.json` 的 `summary` 按每个 `idx` 的最新一组响应汇总请求状态、采样次数和 Token 用量。`total_calls` 统计采样位置数，含失败样本。`attempts` 记录该次采样的实际尝试次数，含首次。最近一次在线采样的重试、耗时和用量见 `manifest.json` 的 `performance`，请求进度见 `run.log`。

### 1.5 解析回答并还原字符跨度

**[code/self_annotator/parse_answers.py](../code/self_annotator/parse_answers.py)**

#### Input

主流程直接传入本次采样后的最新记录（离线重聚合由 `reaggregate.py` 调用）。

#### Process

- 检查：
  - 运行 ID 一致、
  - idx 属于本次选中的句子集合
  - 原句与对应 idx 的输入一致
- `request_status` 记录每次采样最终的请求状态。请求失败时保留原编号，记为 `request_status=failed`、`parse_status=failed`、`annotation=null`。请求成功时记为 `request_status=ok`，再解析 JSON。
- 依次尝试直接解析 JSON 对象、提取代码块中唯一可解析的对象、提取正文中唯一可解析且括号平衡的对象。
- 扫描 `<skill>` 和 `</skill>`。空标签、标签嵌套、跨度重叠、缺少开标签或闭标签都会导致解析失败。
- 去掉标签后应逐字符还原原句。原文完全一致时，重复出现的同一技能可按位置分别标注。
- 每个跨度使用从零开始的左闭右开区间 `[start, end)`，必须满足 `sentence[start:end] == text`。用 `span:<idx>:<start>:<end>` 生成 `label_id`。

#### Output

`parsed/samples.jsonl` 每句保留 5 条记录。第 1.4 节的回答去掉标签后能逐字还原原句，下面展示第 0 次采样的关键字段。

```json
{
  "idx": 1,
  "sample_index": 0,
  "request_status": "ok",
  "parse_status": "ok",
  "annotation": {
    "has_skill": 1,
    "spans": [
      {"text": "patient-centred", "start": 22, "end": 37, "label_id": "span:1:22:37"},
      {"text": "inclusive", "start": 42, "end": 51, "label_id": "span:1:42:51"}
    ]
  }
}
```

### 1.6 存在性投票与跨度共识

**[code/self_annotator/consensus.py](../code/self_annotator/consensus.py)**、**[config/annotation_defaults.json](../config/annotation_defaults.json)**

#### Input

- `parsed/samples.jsonl`（采样解析结果）
- `manifest.json`（`settings.aggregation` 聚合配置）

#### Process

- 按照idx分组聚合，计算出有效回答次数V（请求成功且1.5部分解析成功）

- 复核：
  - 技能存在性与跨度一致
  - 字符位置正确
  - 字符位置未越界
  - 跨度没有重复和重叠

- 确定投票的门槛
  | 参数 | 基准票数 | 实际计算方式 |
  |---|---:|---|
  | 最少有效回答数 | 3 | 固定为 3 |
  | 有技能票数 | 3 | V × 60% |
  | 无技能票数 | 4 | V × 80% |
  | 精确跨度候选票数 | 3 | V × 60% |
  | 精确跨度接受票数 | 3 | V × 60% |
  | 跨度家族候选票数 | 3 | V × 60% |
  | 家族硬匹配支持票数 | 3 | V × 60% |


**第一层判断句中是否有技能。**

  按下表从上到下判断，命中第一项后停止本层判断。

  | 条件 | `existence_consensus.outcome` | 处理结果 |
  | --- | --- | --- |
  | `V < 3` | `abstained` | 有效回答不足，直接弃权。即使仅有的 2 份回答完全一致也不例外 |
  | 无技能票达到门槛 | `negative` | 判为正式负例，`has_skill=0`，`spans=[]` |
  | 有技能票未达到门槛 | `unsolved` | 存在性未达成共识，原因是 `has_skill_no_consensus` |
  | 有技能票达到门槛 | `positive` | 进入跨度聚合，整句最终可能为 `accepted` 或 `unsolved` |

**第二层确定每个技能的字符边界。**

1. **按精确区间计票。** 每个 `(start, end)` 单独计票。同名技能出现在不同位置时分别统计。`exact_labels` 记录每个区间的票数。达到 `V × 60%` 时，`is_candidate` 和 `is_accepted` 均为 `true`，该区间以 `exact_vote` 通过。
2. **排除已解释的边界变体。** 与已通过区间重叠的低票跨度记入 `explained_variants`，不再参与家族匹配。例如，`Python` 已通过时，与它重叠的低票跨度 `Python programming` 只记录其 `label_id` 和解释它的 `explained_by_label_ids`。
3. **合并其余低票跨度。** 直接或间接重叠的区间组成一个家族，首尾相接不算重叠。`families[].members` 保存家族成员的跨度标识。`sample_indexes` 是对家族内所有支持票去重后的采样编号，数量即 `support`。支持度低于 `V × 60%` 时记为 `audit_noise`，达到门槛时进行[硬匹配](#17-跨度家族硬匹配)。
4. **检查整句。** 至少接受一个跨度、没有未解决家族且接受的跨度互不重叠时，整句为 `accepted`。否则记为 `unsolved`，`has_skill=null`、`spans=[]`。

#### Output

同一运行的三个文件均按句保存，每句各有一条记录，**通过 `idx` 关联**。原句和最终状态只在 `consensus.jsonl` 中保存。

| 文件 | 核心内容 |
| -------------------------------------- | ------------------------------------------------------------------ |
| `aggregated/consensus.jsonl` | 最终标注、最终状态、投票摘要和决策原因。`sentence` 为原句，`has_skill`、`spans` 和 `accepted_span_details` 给出最终标注，`status` 和 `reasons` 说明整句结论，`existence_consensus` 汇总票数与存在性判断 |
| `aggregated/aggregation_audit.jsonl` | 投票门槛、跨度过滤、家族匹配、候选排序和冲突检查。`min_valid_samples` 是有效回答数下限，`vote_thresholds` 记录六项投票门槛，`invalid_samples` 记录无效采样及原因，`accepted_span_conflicts` 列出冲突的跨度标识对 |
| `aggregated/uncertainty_audit.jsonl` | 每次有效采样的跨度集合和有效采样编号。仅保存 `idx`、`valid_sample_indexes` 和 `sample_label_ids` |

### 1.7 跨度家族硬匹配

**[code/self_annotator/hard_span_matcher.py](../code/self_annotator/hard_span_matcher.py)**

#### Input

- `parsed/samples.jsonl`（采样解析结果，第 1.6 节据此构建跨度家族并统计票数）
- `manifest.json`（`settings.aggregation` 中的投票门槛和 `settings.aggregation.hard_match` 中的硬匹配参数）

#### Process

**1. 检查家族内是否存在拆分与合并冲突。** 只处理第 1.6 节中支持度达标的家族。设整句有效回答数为 `V`，支持该家族的采样次数为 `N_F`。如果同一次采样在该家族中标出多个独立跨度，记为 `family_split_merge_conflict`，停止匹配该家族。不同家族中的技能可以来自同一次采样。

**示例。** 对原句 `Experience with Python and SQL is required.` 采样 5 次，方括号表示技能边界。

| 采样次序 | 标注结果 |
| --- | --- |
| 第 1、2 次 | `[Python] and [SQL]` |
| 第 3、4 次 | `[Python and SQL]` |
| 第 5 次 | 无技能 |

`Python` 和 `SQL` 都与 `Python and SQL` 重叠，因此三个跨度属于同一家族。该家族获得 4 次采样支持，达到 3 票门槛。但第 1、2 次采样各自在家族内标出了两个跨度，触发 `family_split_merge_conflict`，该家族不再计算 IoU。

**2. 计算字符区间交并比（IoU）。** 将家族内每种实际出现的边界依次作为候选。按原句的半开字符区间计算重叠长度，包括区间中的空格。交换两个区间，IoU 保持不变。

```text
交集长度 = max(0, min(end₁, end₂) − max(start₁, start₂))
并集长度 = 区间长度₁ + 区间长度₂ − 交集长度
IoU = 交集长度 ÷ 并集长度
```

**示例。** 换用原句 `Strong project planning skills.`。`project planning` 的区间为 `[7, 23)`，含空格共 16 个字符。`planning` 的区间为 `[15, 23)`，共 8 个字符。两者交集长 8，并集长 16，因此 `IoU = 8 ÷ 16 = 0.5`，达到 0.4 的门槛。

**3. 按采样计算边界支持票数和平均 IoU。** 对每个候选，逐一比较该家族的 `N_F` 次标注。IoU 达到 **0.4** 就记 1 张边界支持票，每次采样最多贡献 1 票。完全相同的边界每次都计 1 票，IoU 为 1。低于 0.4 的比较仍计入平均值。

```text
边界支持票数 = IoU 达到门槛的采样次数
平均 IoU     = 与各次标注的 IoU 之和 ÷ N_F
最低支持票数 = ceil(V × 60%)
```

**示例。** 对第 2 步的原句采样 5 次，以 `planning` 为候选，逐一与每次标注比较。

| 采样次序 | 标注结果 | 与 `planning` 的 IoU | 边界支持票数 |
| --- | --- | ---: | ---: |
| 第 1 次 | `project planning` | 0.500 | 1 |
| 第 2 次 | `project planning` | 0.500 | 1 |
| 第 3 次 | `planning` | 1.000 | 1 |
| 第 4 次 | `planning` | 1.000 | 1 |
| 第 5 次 | `project planning skills` | 0.348 | 0 |

`planning` 获得 4 张边界支持票。第 5 次标注的 IoU 为 `8/23 ≈ 0.348`，低于 0.4，仍计入平均值。平均 IoU 为 `(0.5 + 0.5 + 1 + 1 + 8/23) ÷ 5 ≈ 0.6696`。

**4. 选择代表边界。** 候选至少要获得 `ceil(V × 60%)` 张边界支持票。按以下顺序比较，上一项相同才比较下一项。

1. 边界支持票数（`overlap_votes`）更高。
2. 平均 IoU（`average_iou`）更高。
3. 精确票数（`exact_votes`）更高。

只有唯一胜出的候选才以 `family_hard_match` 接受。三项完全相同时保留分歧，长度、起止位置和采样顺序都不参与决胜。比较使用精确分数。

**示例。** 沿用第 3 步的 5 次采样，分别计算三个候选的指标。

| 候选跨度 | 边界支持票数 | 平均 IoU | 精确票数 |
| --- | ---: | ---: | ---: |
| `project planning` | 5 | 0.7391 | 2 |
| `planning` | 4 | 0.6696 | 2 |
| `project planning skills` | 3 | 0.6174 | 1 |

最低支持票数为 `ceil(5 × 60%) = 3`，三个候选均达标。`project planning` 以 5 张边界支持票单独排名第一，无需再比较平均 IoU 和精确票数，最终以 `family_hard_match` 接受。

#### Output

硬匹配在第 1.6 节的聚合过程中完成。每个家族的匹配结果先返回给 [consensus.py](../code/self_annotator/consensus.py)，整句检查完成后再按 `idx` 写入以下文件。硬匹配不单独生成文件。

| 文件 | 写入内容 |
| --- | --- |
| `aggregated/aggregation_audit.jsonl` | 在该句的 `families[]` 中记录每个家族的 `outcome` 和 `winner_label_id`。达到支持门槛的家族将匹配过程写入 `hard_match`，其中 `comparisons` 记录不同边界的交集、并集和 IoU，`candidate_rankings` 记录候选的票数、平均 IoU 和是否达标。按 `label_id` 可在同句的 `exact_labels` 中查到原文和位置 |
| `aggregated/consensus.jsonl` | 写入整句的 `status`、`reasons` 和最终标注。整句通过时，将获选跨度的文本写入 `spans`，在对应的 `accepted_span_details[]` 中标记 `accepted_by="family_hard_match"`。若仍有未解决家族或跨度冲突，则写入 `status="unsolved"`、`has_skill=null`、`spans=[]` 和 `accepted_span_details=[]` |
| `aggregated/uncertainty_audit.jsonl` | 随聚合一起写入，仅保留 `idx`、有效采样编号和每次采样原有的跨度标识集合。获选边界不会替换各次采样的原始标注 |

**示例。** 第 4 步的 `project planning` 通过整句检查后，审计文件中该家族的 `outcome="accepted"`，`winner_label_id` 指向 `project planning`。共识文件中同一 `idx` 的 `status="accepted"`、`spans=["project planning"]`。`uncertainty_audit.jsonl` 中第 3、4 次采样的跨度标识仍指向 `planning`。

**匹配原因。** 在 `aggregated/aggregation_audit.jsonl` 中查看 `families[].hard_match.reason`。

| `reason` | 判定与处理 |
| --- | --- |
| `family_hard_match` | 唯一候选胜出，`winner_label_id` 记录获选边界，继续整句检查 |
| `family_split_merge_conflict` | 同一次采样贡献多个家族成员，`conflicting_sample_indexes` 记录冲突编号 |
| `family_insufficient_overlap_votes` | 没有候选达到 `required_overlap_votes`，即最低支持票数 |
| `family_boundary_tie` | 达标候选在三项指标上并列第一，`tied_label_ids` 记录并列边界 |

后三种情况均将该家族记为 `unresolved`，整句记为 `unsolved`，自我标注器不发布部分技能。

### 1.8 生成正式标注与完整决策

**[code/self_annotator/selection.py](../code/self_annotator/selection.py)**

#### Input

由主流程或离线重聚合传入共识结果与清单信息。

#### Process

- 检查 `idx` 唯一、原句为字符串、状态合法，且 `spans` 为字符串列表。
- `accepted` 必须满足 `has_skill=1` 且跨度非空。`negative` 必须满足 `has_skill=0` 且 `spans=[]`。这两类进入正式标注。
- `unsolved` 和 `abstained` 只保留在完整决策中，要求 `has_skill=null` 且 `spans=[]`。
- 两份结果都按 `idx` 排序，`record_id` 为 `str(idx)`。`dataset_id` 和 `source_sha256` 分别取自清单中的 `settings.dataset_id` 和 `settings.input_sha256`。

#### Output

| 文件                          | 内容                                                                                                                                                                         |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `selected/annotations.json` | `skill-annotation-record-v1` 格式的正式标注。`spans` 是按原句顺序排列的文本列表，不同位置的同名技能保留多次                                                              |
| `selected/decisions.jsonl`  | 保留共识文件中的逐句决策，并补充版本、数据集标识、记录编号和来源摘要。候选区间与未解决家族可按 `idx` 查询聚合审计中的 `exact_labels` 和 `families` |
| `selected/summary.json`     | 四类决策的句数、正式正负例数及正式正例的跨度总数                                                                                                                             |

归档示例 `idx=1` 中，`patient-centred` 和 `inclusive` 各得 5 票，均以 `exact_vote` 接受。下面是正式标注中的主要字段。要查回字符位置和票数，可在完整决策中查找同一 `idx` 的 `accepted_span_details`。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive .",
  "has_skill": 1,
  "spans": ["patient-centred", "inclusive"]
}
```

<a id="19-运行结果验证"></a>

#### 运行结果验证

主流程首次生成结果后，[validator.py](../code/self_annotator/validator.py) 自动执行以下检查。

1. 对照 `manifest.json` 中的文件摘要，核对采样解析结果、共识、不确定性审计、完整决策和正式标注的完整性。
2. 核对决策数和正式标注数，检查每条决策的句子编号、数据集标识和数据来源。
3. 根据共识重建完整决策，再从 `accepted` 和 `negative` 决策重建正式标注，逐条核对内容和顺序。

验证通过时返回 `status=valid`，失败时报告具体原因。验证只检查文件完整性和数据一致性，不评价技能抽取的准确性。
