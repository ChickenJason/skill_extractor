# 自我标注器（Self-annotator）

自我标注器对每句话独立采样 5 次，先判断句中有没有技能，再确定每个技能在原句中的字符范围。最终有两份结果可用。

- **使用正式标注**时，读取 `selected/annotations.json`，其中包含稳定的正例和高置信度负例。
- **复核投票结果**时，在 `selected/decisions.jsonl` 中按 `idx` 查找原句、判定原因和接受的字符区间。未入选的句子也保存在这里。

[配置与运行](#11-运行入口与全局参数) · [断点恢复](#12-主流程调度与断点恢复) · [投票规则](#16-存在性投票与跨度共识) · [硬匹配示例](#17-跨度家族硬匹配) · [结果验证](#19-运行结果验证) · [离线重聚合](#2-离线重聚合) · [历史统计](#3-历史运行示例)

## 总体流程结构

```text
data/raw/skill_sentences.json                  输入句子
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

以下命令在项目根目录执行。输出路径均相对于 `output/self_annotator/<run-id>/`。若已有原始回答，`-Resume` 在原目录补采或修复结果，`-ReaggregateFrom` 在新目录离线重算，保留原来失败的采样。

## 1. 自我标注主流程

### 1.1 运行入口与全局参数

**[scripts/self_annotator/run.ps1](../scripts/self_annotator/run.ps1)**

#### Input

默认读取 [skill_sentences.json](../data/raw/skill_sentences.json) 中的 326 句。四套配置都引用 [annotation_defaults.json](../config/annotation_defaults.json)，使用 `-ConfigPath` 切换。下表列出配置文件和 `code/self_annotator/prompt_template/` 下的对应模板。

| 配置                                                                                  | 模型                        | 模板                                                                                               | 响应格式             |
| ------------------------------------------------------------------------------------- | --------------------------- | -------------------------------------------------------------------------------------------------- | -------------------- |
| [self_annotator_qwen.json](../config/self_annotator_qwen.json)（默认）                 | `qwen3.7-plus-2026-05-26` | [skill_annotation_qwen.txt](../code/self_annotator/prompt_template/skill_annotation_qwen.txt)       | `json_object`      |
| [self_annotator_gpt6_luna.json](../config/self_annotator_gpt6_luna.json)               | `gpt-6-luna`              | [skill_annotation_gpt.txt](../code/self_annotator/prompt_template/skill_annotation_gpt.txt)         | 严格 `json_schema` |
| [self_annotator_gpt6_sol.json](../config/self_annotator_gpt6_sol.json)                 | `gpt-6-sol`               | [skill_annotation_gpt.txt](../code/self_annotator/prompt_template/skill_annotation_gpt.txt)         | 严格 `json_schema` |
| [self_annotator_gpt6_sol_minimal.json](../config/self_annotator_gpt6_sol_minimal.json) | `gpt-6-sol`               | [skill_annotation_minimal.txt](../code/self_annotator/prompt_template/skill_annotation_minimal.txt) | 严格 `json_schema` |

Qwen 读取 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。GPT 读取 `OPENAI_API_KEY`，可选的 `OPENAI_BASE_URL` 默认为 `https://api.openai.com/v1`。只有待采样的句子需要凭据。更多运行示例见[模块说明](../code/self_annotator/README.md)。

- `-RunId` 必填，以英文字母或数字开头，其余字符可用英文字母、数字、点、下划线或连字符。
- `-InputPath` 指定待标注的 JSON 文件，默认使用配置中的 `input`。对应 Python 参数为 `--input`。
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
- Python 进程返回非零退出码时，PowerShell 脚本抛出异常。

```powershell
# 只检查配置、输入和模板，无需凭据，也不会创建运行目录
python .\code\self_annotator\runner.py --run-id validation-only --validate-only

# 新建运行，处理输入文件的前 10 句
.\scripts\self_annotator\run.ps1 -RunId self-demo -InputPath .\data\raw\skill_sentences.json -Limit 10 -Workers 4

# 在原运行上续跑，保持输入和条数限制，调整并发数
.\scripts\self_annotator\run.ps1 -RunId self-demo -InputPath .\data\raw\skill_sentences.json -Limit 10 -Resume -Workers 2
```

#### Output

- 主流程将结果写入 `output/self_annotator/<run-id>/`。上例对应 `output/self_annotator/self-demo/`。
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

- [config.py](../code/self_annotator/config.py) 从所选配置文件的目录读取 `defaults` 指定的公共设置，再用所选配置覆盖相应字段。同一配置块内按字段合并。配置格式为 `schema_version=1`，标注协议为 `skill-inline-span-v1`，共识协议为 `span-xmlc-majority-anchor-overlap-v2`。
- 新建时先校验整个输入数组，再按 `--limit` 截取。若目标目录已经存在则拒绝覆盖。有待采样句子时先检查凭据，再创建目录并写入 Prompt 快照。
- 续跑时逐句核对模板渲染结果与冻结快照，检查输入路径和内容、选中索引、条数限制、服务商、模型、响应格式、采样及聚合配置。仅重命名模板时同步更新 `prompt.template` 即可，正文变化需新建运行。
- 主流程在同一进程内依次调用 `ask_qwen.py`、`parse_answers.py`、`consensus.py` 和 `selection.py` 的处理函数。初次发布前用 `validator.py` 校验结果，最后将文件摘要和验证结果写入清单。
- 续跑时，`postprocessing` 保存的逐句响应摘要决定哪些句子需要重新解析、聚合和筛选。缓存完整时只更新有变化的句子，按 `idx` 合并并原子替换各输出文件。若某阶段文件缺失或内容变化，则从上游重建该阶段。
- 若状态为 `completed`，解析器版本、缓存文件记录和五项发布摘要均匹配，则直接返回上次验证结果。JSONL 和正式标注按内容摘要核对，各 `summary.json` 按文件大小与修改时间核对。

#### Output

```text
output/self_annotator/<run-id>/
├── prompts/
│   └── records.json
├── raw/
│   ├── responses.jsonl
│   └── summary.json
├── parsed/
│   ├── samples.jsonl
│   └── summary.json
├── aggregated/
│   ├── consensus.jsonl
│   ├── aggregation_audit.jsonl
│   ├── uncertainty_audit.jsonl
│   └── summary.json
├── selected/
│   ├── annotations.json
│   ├── decisions.jsonl
│   └── summary.json
├── manifest.json
└── run.log
```

`manifest.json` 的运行格式为 `schema_version=5`、`mode=self_annotation`。`compatibility` 记录输入和实际运行参数，`performance` 记录最近一次在线采样统计，`postprocessing` 记录后处理缓存。只有实际发起采样时才会生成 `run.log`。

### 1.3 生成零样本 Prompt

**[code/self_annotator/generate_prompts.py](../code/self_annotator/generate_prompts.py)**

#### Input

使用选中的原句与 `prompt.template` 指定的模板。第 1.2 节的 `idx=1` 会贯穿以下采样、解析和筛选示例。

#### Process

- 以 UTF-8 读取模板并去掉末尾换行。正文必须非空且恰好含一个 `<sentence_json>` 占位符。
- 用 JSON 字符串编码原句，保留引号、空白和特殊字符，再替换占位符。
- 模板要求模型只在原句中插入 `<skill>...</skill>` 标签，保持其余字符完全不变。没有技能时原样返回。响应只能包含字符串字段 `annotated_sentence`。

#### Output

`prompts/records.json` 中每条记录只含 `idx`、`sentence`、`prompt`。下例省略了提示词正文。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive .",
  "prompt": "..."
}
```

主流程将模板正文摘要写入 `template_sha256`，将快照文件摘要写入 `prompts_sha256`。同一条句子的 5 次请求复用同一份提示词。

### 1.4 五次独立采样与原始回答

**[code/self_annotator/ask_qwen.py](../code/self_annotator/ask_qwen.py)**

#### Input

主流程传入原始输入路径、`prompts/records.json` 中的记录及展开后的模型配置。Qwen 和 GPT 都由该脚本调用。默认 Qwen 使用以下模型与采样参数。

```text
model.name=qwen3.7-plus-2026-05-26
generation.samples=5（固定，每句 5 次独立采样）
generation.temperature=0.7
generation.max_tokens=1024
generation.timeout_seconds=120
generation.max_retries=5（每次采样最多尝试 5 次，含首次）
model.enable_thinking=false
model.structured_output=true
model.strict_schema=false（默认 Qwen 使用 JSON 对象，三份 GPT 配置均为 true）
```

#### Process

- 对完整输入文件计算 `input_sha256`，用 `sentence-dataset-` 加摘要前 16 位生成 `dataset_id`。对实际选中的 `idx` 序列另算 `selected_indexes_sha256`，同时保存 `selected_count` 和 `limit`。
- `--workers` 限制同时处理的句子数。每句按 `sample_index=0..4` 顺序独立发送 5 条请求，每次只含一条用户消息。主线程按整句完成顺序追加到原始响应文件。
- 遇到可重试的错误时，客户端使用同一份 Prompt 重试。`max_retries` 限制单次采样的总尝试次数，重试不增加投票数。
- Qwen 发送 `max_tokens=1024`、`enable_thinking=false` 和 `response_format.type=json_object`。
- GPT-6 Luna 和 Sol 发送 `max_completion_tokens=1024`、`reasoning_effort="none"` 和严格的 `json_schema`。`skill_inline_annotation` 只允许必填字符串 `annotated_sentence`。接口拒绝该格式时不会退回 JSON 对象模式，模型拒答记为不可重试的失败样本。
- 每次请求记为 `ok` 或 `failed`。整句 5 次成功记为 `complete`，1～4 次成功记为 `partial_failed`，0 次成功记为 `failed`。请求成功与否和后续解析是否有效分别记录。
- 默认处理完全部句子后，有未完整采样的句子时清单状态为 `completed_with_errors`，否则为 `completed`。前者仍会执行后处理。启用 `-FailFast` 时遇到采样不完整的句子会在保存已分派的结果后报错，清单状态为 `failed`。
- `-Resume` 按每句最新记录跳过 `complete`。缺失、`partial_failed` 或 `failed` 的句子整句重新采样 5 次。已经 `complete` 的句子即使解析失败，也不会自动重新请求模型。

#### Output

`raw/responses.jsonl` 每行保存一整句的 5 次回答。以下是[归档示例](#3-历史运行示例) `idx=1` 中一次成功响应的 `content` 解码后的 JSON 对象。

```json
{"annotated_sentence":"Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

- 每行包含 `run_id`、`idx`、`sentence`、`prompt`、`model`、`status`、`created_at` 和 `samples`。
- `samples` 中每个采样位置包含请求状态、响应格式、正文、token 用量、延迟、尝试次数和错误信息。
- `raw/summary.json` 按每个 `idx` 的最新一组响应汇总。`total_calls` 统计采样位置数，含失败样本。`attempts` 记录该次采样的实际尝试次数，含首次。最近一次在线采样的重试、耗时和用量见 `manifest.json` 的 `performance`，请求进度见 `run.log`。

### 1.5 解析回答并还原字符跨度

**[code/self_annotator/parse_answers.py](../code/self_annotator/parse_answers.py)**

#### Input

主流程直接传入本次采样后的最新记录。独立解析时还需同一运行的 `manifest.json` 和 `prompts/records.json`。默认读取 `raw/responses.jsonl`。指定 `--input` 时，该文件的内容必须与本次运行的原始响应一致。

#### Process

- [records.py](../code/self_annotator/records.py) 先逐行核对运行 ID、模型、原句和 Prompt，检查 `sample_index=0..4` 各出现一次且整句状态与成功数一致。核对通过后才取每个 `idx` 最后一组回答。已完成运行还需覆盖全部选中句子。
- 请求失败的采样保留原编号并记为 `parse_status=failed`、`annotation=null`。请求成功的采样进入 JSON 解析。
- 依次尝试直接解析 JSON 对象、提取代码块中唯一可解析的对象（`json_code_fence`）、提取正文中唯一可解析且括号平衡的对象（`embedded_json_object`）。对象只能含字符串字段 `annotated_sentence`。
- 扫描 `<skill>` 和 `</skill>`。空标签、标签嵌套、跨度重叠、缺少开标签或闭标签都会导致解析失败。
- 去掉标签后应逐字符还原原句。原文完全一致时，重复出现的同一技能可按位置分别标注。
- 如果标签外的文字发生变化，只有全部技能文本能精确、按顺序且互不重叠地映射回原句，并且整组映射唯一时，才执行 `exact_tag_payload_projection`。定位有歧义或无标签的原句被改写时，解析失败。
- 每个跨度使用从零开始的左闭右开区间 `[start, end)`，必须满足 `sentence[start:end] == text`。用 `span:<idx>:<start>:<end>` 生成 `label_id`。

#### Output

`parsed/samples.jsonl` 每句保留 5 条记录。第 1.4 节的回答去掉标签后能逐字还原原句，下面展示第 0 次采样的关键字段。

```json
{
  "idx": 1,
  "sample_index": 0,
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

直接解析成功记为 `ok`，恢复成功记为 `recovered`，请求或解析失败记为 `failed`。`recovery_methods` 列出恢复步骤，`reconstruction_status` 区分 `exact` 和 `projected`，投影恢复时 `source_edit_summary` 记录原句与去标签文本的差异。

`parsed/summary.json` 汇总各状态数量、恢复方法和失败原因。

独立运行时，如果写回默认位置的解析结果有变化，程序先撤销旧的下游摘要和后处理缓存。此时需依次重新聚合、筛选，或通过主入口 `-Resume` 重建结果。

### 1.6 存在性投票与跨度共识

**[code/self_annotator/consensus.py](../code/self_annotator/consensus.py)**

#### Input

从 `parsed/samples.jsonl` 按 `idx` 分组。自我标注器要求 `aggregation` 中的以下七项门槛取固定整数值。

| 参数                           | 票数 | 用途                           |
| ------------------------------ | ---: | ------------------------------ |
| `min_valid_samples`          |    3 | 允许作出判断的最少有效样本数   |
| `min_has_skill_votes`        |    3 | 进入跨度聚合的有技能票数       |
| `min_no_skill_votes`         |    4 | 确认为正式负例的无技能票数     |
| `min_exact_candidate_votes`  |    3 | 精确跨度写入候选列表的门槛     |
| `min_exact_accept_votes`     |    3 | 直接接受精确跨度的门槛         |
| `min_family_candidate_votes` |    3 | 将跨度家族作为候选的最低支持度 |
| `hard_match_family_votes`    |    3 | 进入硬匹配的最低家族支持度     |

#### Process

每个 `idx` 下的原句必须一致，`sample_index=0..4` 各出现一次。缺号或重号会报错。结构完整后，只让 `ok` 或 `recovered` 且通过复核的样本参与投票。复核时检查 `has_skill` 与跨度列表是否一致、字符区间是否匹配原文，以及同一次采样内是否有重复或重叠跨度。

**第一层判断句中是否有技能。** 按表中先后顺序判断，满足一行就停止。

| 条件              | 结果                   | 5 个回答全部有效时 |
| ----------------- | ---------------------- | ------------------ |
| 有效样本少于 3 个 | `abstained`，弃权    | 不会出现           |
| 无技能票至少 4 票 | `negative`，正式负例 | 有技能 0～1 票     |
| 有技能票少于 3 票 | `unsolved`，未达共识 | 有技能 2 票        |
| 有技能票至少 3 票 | 进入第二层             | 有技能 3～5 票     |

失败样本不计入无技能票，门槛也不会降低。例如，3 个有效回答均无技能、另外 2 个失败时，有效数达到 3，但无技能票只有 3 票，结果为 `unsolved`。

**第二层确定每个技能的字符边界。**

1. 按 `(start, end)` 分别计票。文字相同、位置不同的技能单独统计。相同区间至少 3 票就直接接受，记为 `exact_vote`。
2. 与已接受跨度重叠的低票变体写入 `explained_variants`，记录能解释它的全部精确跨度，不再参与家族匹配。
3. 其余候选按直接或间接的字符重叠组成家族，首尾相接不算重叠。支持度按家族覆盖的不同采样编号计数。支持度 1～2 记为 `audit_noise`，达到 3 就做[硬匹配](#17-跨度家族硬匹配)。
4. 只有至少接受一个跨度、所有候选家族都已解决且接受的跨度互不重叠时，整句才是 `accepted`。否则整句为 `unsolved`。

**投票示例**

原句为 `Strong project planning skills.`。表格每列代表一组独立的 5 次回答。为方便比较，只列出标签内的文字。

| 采样编号 | A 组                    | B 组             | C 组             |
| -------: | ----------------------- | ---------------- | ---------------- |
|        0 | project planning        | project planning | project planning |
|        1 | project planning        | project planning | project planning |
|        2 | planning                | planning         | planning         |
|        3 | project planning skills | planning         | 无技能           |
|        4 | project planning        | 无技能           | 无技能           |

- **A 组直接接受。** `project planning` 的 `[7, 23)` 获得 3 票。`planning` 和 `project planning skills` 都与它重叠，记入 `explained_variants`。
- **B、C 组进入硬匹配。** `project planning` 的 `[7, 23)` 与 `planning` 的 `[15, 23)` 重叠。B 组覆盖 `{0, 1, 2, 3}`，支持度为 4。C 组覆盖 `{0, 1, 2}`，支持度恰好为 3。两组都没有任何精确跨度获得 3 票。

#### Output

| 文件                                   | 内容                                                               |
| -------------------------------------- | ------------------------------------------------------------------ |
| `aggregated/consensus.jsonl`         | 每句的最终状态、投票、候选及接受的跨度、未解决家族和原因           |
| `aggregated/aggregation_audit.jsonl` | 无效样本、精确票数、边界变体、家族成员、锚点选择和冲突检查         |
| `aggregated/uncertainty_audit.jsonl` | 有效回答两两之间的跨度集合 Jaccard、平均 Jaccard、标签熵和跨度数量 |
| `aggregated/summary.json`            | 四类状态的句数、接受的跨度总数和各接受方式的数量                   |

Jaccard 按 `label_id` 集合计算。两个空集的相似度为 1，没有可比较的样本对时均值为 `null`。标签熵取所有出现过的跨度在有效回答中出现与否的二元熵均值。跨度数量同时记录每次采样的值、均值、最小值和最大值。

单独执行 `consensus.py` 时先核对 `parsed_sha256`。若共识或不确定性审计发生变化，旧决策与正式标注的摘要会失效，需重新执行 `selection.py` 或通过主入口续跑。

### 1.7 跨度家族硬匹配

**[code/self_annotator/hard_span_matcher.py](../code/self_annotator/hard_span_matcher.py)**

#### Input

每个进入硬匹配的家族包含候选跨度、精确票数和来源采样编号。自我标注器在 `aggregation.hard_match` 中使用 `anchor_character_coverage`。这是以锚点长度为分母的单向覆盖率，和 TRF、Helpfulness 多次采样使用的字符 IoU 算法不同。

#### Process

依次把每个候选视为锚点，计算它与其余每个成员的覆盖率，再按以下顺序选出一个锚点。

```text
锚点覆盖率 = 锚点与另一跨度的重叠字符数 ÷ 锚点字符数
```

1. 精确票数更高。
2. 与其他成员的最小覆盖率更高。
3. 平均覆盖率更高。
4. `word_units` 更少。
5. 字符长度更短。
6. 起点更靠前，再比较终点。

计算 `word_units` 时先做 NFKC 规范化、转小写并合并空白。技术词按匹配到的词数计算，汉字数除以 2 后向上取整，两者相加且至少为 1。例如 `C++` 计 1 个单位，`项目管理` 计 2 个单位。原句的字符起止位置保持不变。 默认阈值随锚点的 `word_units` 增加而提高。

```text
threshold = min(0.85, 0.45 + 0.05 × (word_units - 1))
```

选定锚点后，逐一检查其与其他成员的覆盖率。所有比较均满足 `coverage + comparison_epsilon >= threshold` 时，接受锚点，标记为 `family_hard_match`。`comparison_epsilon` 默认为 `1e-12`。任一成员不达标时，家族记为 `family_anchor_overlap_failed`，不会改选第二名。

**回到第 1.6 节的两组分歧。**

| 组别 | 两个候选的精确票数                           | 如何选锚点                                                    | 覆盖率与阈值                         | 接受结果             |
| ---- | -------------------------------------------- | ------------------------------------------------------------- | ------------------------------------ | -------------------- |
| B 组 | `project planning` 2 票，`planning` 2 票 | 平票时，`planning` 的覆盖率 `8/8` 高于另一候选的 `8/16` | `1.0 ≥ 0.45`                      | `planning`         |
| C 组 | `project planning` 2 票，`planning` 1 票 | 先比较精确票数，选中 `project planning`                     | `8/16 = 0.5`，恰好达到阈值 `0.5` | `project planning` |

#### Output

该模块将结果返回给 `consensus.py`，由后者写入 `aggregated/aggregation_audit.jsonl`。其中包含候选排序、锚点、动态阈值、各成员覆盖率、是否通过和失败原因。

### 1.8 生成正式标注与完整决策

**[code/self_annotator/selection.py](../code/self_annotator/selection.py)**

#### Input

读取 `aggregated/consensus.jsonl` 和 `manifest.json`。单独执行 `selection.py` 时先核对解析、共识和不确定性审计文件的 SHA-256。

#### Process

- 检查 `idx` 唯一、原句为字符串、状态合法，且 `spans` 为字符串列表。
- `accepted` 必须满足 `has_skill=1` 且跨度非空。`negative` 必须满足 `has_skill=0` 且 `spans=[]`。这两类进入正式标注。
- `unsolved` 和 `abstained` 只保留在完整决策中，要求 `has_skill=null` 且 `spans=[]`。
- 两份结果都按 `idx` 排序，`record_id` 为 `str(idx)`。`dataset_id` 和 `source_sha256` 分别取自清单中的 `compatibility.dataset_id` 和 `compatibility.input_sha256`。

#### Output

| 文件                          | 内容                                                                                                                                                                         |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `selected/annotations.json` | `skill-annotation-record-v1` 格式的正式标注。`spans` 是按原句顺序排列的文本列表，不同位置的同名技能保留多次                                                              |
| `selected/decisions.jsonl`  | `demonstration-record-v1` 格式的完整决策，包含 `status`、`existence_consensus`、`accepted_span_details`、`candidate_spans`、`unresolved_families` 和 `reasons` |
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

### 1.9 运行结果验证

**[code/self_annotator/validator.py](../code/self_annotator/validator.py)**

#### Input

验证需要 `manifest.json`、`selected/summary.json` 和下表中的五份文件。独立验证时使用与运行的标注协议、共识协议和聚合设置一致的配置，默认读取 `config/self_annotator_qwen.json`。

| 清单中的 SHA-256 字段  | 对应文件                               |
| ---------------------- | -------------------------------------- |
| `parsed_sha256`      | `parsed/samples.jsonl`               |
| `consensus_sha256`   | `aggregated/consensus.jsonl`         |
| `audit_sha256`       | `aggregated/uncertainty_audit.jsonl` |
| `decisions_sha256`   | `selected/decisions.jsonl`           |
| `annotations_sha256` | `selected/annotations.json`          |

#### Process

1. 要求运行状态为 `completed` 或 `completed_with_errors`，逐项核对 [records.py](../code/self_annotator/records.py) 定义的五项文件摘要。
2. 核对决策数与 `selected_count`、正式标注数与 `formal_annotations`。检查每条决策的 `dataset_id`、`record_id` 和 `source_sha256`。
3. 将共识按 `idx` 排序并补齐身份字段，重建完整决策。再从 `accepted` 和 `negative` 决策重建正式标注，逐条核对字段类型、内容和顺序。

主流程首次生成结果时自动验证。也可对第 1.1 节的示例运行单独执行只读检查。

```powershell
python .\code\self_annotator\validator.py --run-id self-demo
```

#### Output

独立验证向终端输出结果，不改动运行文件。假设示例运行的 10 句中有 9 句进入正式标注，输出格式如下，决策文件的摘要已省略。

```json
{
  "run_id": "self-demo",
  "status": "valid",
  "records": 10,
  "formal": 9,
  "dataset_id": "sentence-dataset-0c426247d64c23db",
  "decisions_sha256": "..."
}
```

`valid` 表示清单、共识、决策和正式标注之间一致。评估抽取质量仍需独立的人工标注数据。自我标注阶段不计算 Gold Precision、Recall 或 F1，也不生成向量文件。

## 2. 离线重聚合

### 2.1 复用原始回答

**[code/self_annotator/reaggregate.py](../code/self_annotator/reaggregate.py)**

#### Input

使用 `-ReaggregateFrom` 指定当前格式的原始运行。来源须使用固定五次采样，状态为 `completed` 或 `completed_with_errors`。每个选中 `idx` 都要有完整的五个采样位置，其中可以包含请求失败的样本。

```text
<source-run>/
├── manifest.json
├── prompts/
│   └── records.json
└── raw/
    └── responses.jsonl
```

#### Process

1. 核对运行类型 `self_annotation`、标注协议、数据集标识、输入摘要及冻结提示词。逐行匹配运行 ID、模型、原句、提示词、采样编号与请求状态。每句采用最后一组回答。
2. 记录来源清单和原始响应文件的 SHA-256，使用新 Run ID 创建目录。目标目录已存在时拒绝覆盖。
3. 按当前配置依次重新执行解析、共识聚合和筛选。原有失败样本保持失败，不调用模型。
4. 再次核对两份来源文件的摘要。如果发生变化就报错，否则写入五项结果摘要与汇总。

下面复用第 1.1 节的 `self-demo`，将结果写入 `self-demo-replay`，然后单独验证派生结果。

```powershell
.\scripts\self_annotator\run.ps1 -RunId self-demo-replay -ReaggregateFrom .\output\self_annotator\self-demo
python .\code\self_annotator\validator.py --run-id self-demo-replay
```

#### Output

```text
output/self_annotator/<new-run-id>/
├── raw/
│   └── source_reference.json
├── parsed/
├── aggregated/
├── selected/
└── manifest.json
```

派生清单记录 `run_kind=offline_reaggregation`、`network_called=false` 和 `source_unchanged=true`（成功时）。`compatibility` 保存来源 Run ID、路径、哈希、数据集标识、输入摘要、选中条数及本次聚合设置。

`raw/source_reference.json` 保存来源引用。原始响应和 Prompt 快照仍保存在原运行中。若需补采失败句子，用原 Run ID 加 `-Resume`。若需再次重聚合，仍指定原始目录。

## 3. 历史运行示例

上文 `idx=1` 的示例来自 `output/self_annotator/self-annotator-0921/`。下表是这次归档运行的实际统计，与前面演示命令使用的 `self-demo` 分开。归档目录采用旧版清单，只供查阅，不能直接用于当前版本的恢复、验证或离线重聚合。

| 阶段 | 归档结果                                                                                                |
| ---- | ------------------------------------------------------------------------------------------------------- |
| 采样 | 326 句均为 `complete`，共 1,630 次采样                                                                |
| 解析 | 1,620 条 `ok`、10 条 `recovered`、0 条 `failed`。10 条恢复均使用 `exact_tag_payload_projection` |
| 共识 | 230 句 `accepted`、88 句 `negative`、8 句 `unsolved`、0 句 `abstained`                          |
| 跨度 | 共接受 505 个跨度，其中 504 个来自 `exact_vote`，1 个来自 `family_hard_match`                       |
| 筛选 | 230 个正例加 88 个负例，共 318 条正式标注。全部 326 条均保留在完整决策中                                |

唯一通过硬匹配的跨度来自 `idx=265`。`additional languages` 和 `additional languages to Danish & English` 各得 2 票，合计覆盖 4 次采样。前者作为锚点时，20 个字符全部被后者覆盖，最终接受 `additional languages`。
