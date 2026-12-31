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
ask_qwen.py → raw/sample_attempts.jsonl → raw/responses.jsonl    逐位置提交，按句生成快照
        │
        ▼
parse_answers.py → parsed/samples.jsonl        逐次还原原句上的字符区间
        │
        ▼
consensus.py → common/consensus                等权判断存在性 → 精确锁定 → 剩余边界裁决
        │
        ▼
aggregated/consensus.jsonl                     每句一条共识
        │
        ▼
selection.py ───── selected/annotations.json   正式标注
        ├───────── selected/decisions.jsonl    全部决策
        │
        ▼
validator.py → runner.py → manifest.json       校验通过后，主流程写入发布状态和文件摘要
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
- `-RepairDerived` 只用已发布派生运行内的解析样本重建缺失的聚合或筛选文件。程序按原摘要核对确定性产物，重建筛选汇总时也保留原清单。不能与在线续跑或新建重聚合混用。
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

续跑时保留整个运行目录，包括冻结提示词、清单、尝试日志、快照和已生成的派生结果。

清单按 `mode="self_annotation"` 和 `run_kind` 检查字段集合。`settings` 用 `input_sha256` 和选中索引、原文的摘要绑定数据，用 `aggregation_sha256` 绑定聚合参数。`config_sha256` 核对运行身份。`online` 记录输入和提示词来源路径，`offline_reaggregation` 改为记录来源运行、原始回答、尝试日志和清单的摘要等来源信息，不允许混用两套字段。

#### Process

- 读取配置文件，明确采样个数，温度，超时时间，重试次数，模型等
- 按 `--limit` 截取数据。若目标目录已经存在则拒绝覆盖。有待采样句子时先检查凭据，再创建目录并写入 Prompt 快照。
- 续跑时直接读取 `prompts/records.json`，不加载当前模板。程序仍检查输入内容摘要、选中索引、条数限制、服务商、模型、响应格式、采样及聚合配置。迁移数据文件后，请通过 `--input` 指定新路径，文件内容须与原运行一致。省略 `--limit` 时沿用原值。
- 主流程在同一进程内依次调用 `ask_qwen.py`、`parse_answers.py`、`consensus.py` 和 `selection.py` 的处理函数。
- `raw/sample_attempts.jsonl` 按每次请求结果追加，记录运行、轮次、原始位置 `sample_index=0..4` 和尝试序号。持久化后才更新内存。成功位置固定，请求成功但解析失败时也保留原记录。恢复只补请求失败和未提交的位置。
- `collecting` 阶段按本轮目标回放。若全部提交后才中断，恢复时直接后处理，即使最后一条是失败记录。未换行的完整末条通过校验后保留，未写完的片段只能在验证可信前缀后处理。已换行坏记录、回退或重复提交会终止恢复。
- `postprocessing` 阶段将每句五个位置按编号合并成 `raw/responses.jsonl`。增量处理只重算变化的句子。后处理若中断，通过原始证据重建，无需模型。最后提交 `published` 清单及文件摘要。
- 在线运行和离线重聚合都在清单顶层的 `results_sha256` 中按相对路径记录 6 份确定性发布产物的文件摘要，包括解析样本、共识、两份审计、完整决策和正式标注。
- 在线运行的后处理缓存 `postprocessing` 仅含 `vote_basis`、`responses` 和 `summary_sha256`。`responses` 按句子编号保存回答摘要。`selected/summary.json` 含动态时间戳 `updated_at`，其摘要单独记在 `postprocessing.summary_sha256`。按句快照和尝试日志的摘要分别记在 `raw_sha256` 和 `attempts_sha256`。
- 续跑已发布的在线运行时，程序先核对身份、日志、快照、缓存和文件摘要。已有文件摘要不符、缓存缺失或字段集合不符时拒绝恢复。没有待补采位置且 9 份文件均通过校验时，直接读取汇总并返回。仅缺派生文件时，重算受影响的阶段并核对确定性产物的原摘要。
- 对已有运行执行 `--validate-only`（可与 `--resume` 合用）时只读回放一次日志，不修复断尾、不补文件、不请求模型。对已发布运行还会从解析样本独立复算共识，核对两份审计、决策、正式标注与汇总。

#### Output

```text
output/self_annotator/<run-id>/
├── prompts/
│   └── records.json                -- 生成326条完整提示词
├── raw/
│   ├── sample_attempts.jsonl       -- 每个位置的历次尝试
│   └── responses.jsonl             -- 每句五个位置的最新快照
├── parsed/
│   └── samples.jsonl               -- 每次采样一条解析记录，326句共1630条
├── aggregated/
│   ├── consensus.jsonl             -- 每句的原始共识结果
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
model.strict_schema=false（Qwen 配置均为 false，GPT-6 Luna 和 Sol 均为 true）
```

#### Process

- 对完整输入文件计算 `input_sha256`，用 `sentence-dataset-` 加摘要前 16 位生成 `dataset_id`。对实际选中的 `idx` 序列另算 `selected_indexes_sha256`，同时保存 `selected_count` 和 `limit`。
- `--workers` 限制并发句数，句内按 0 到 4 的原始位置依次请求。主线程按返回顺序逐位置提交。若服务端已处理但本地尚未提交，中断后可能重发该位置。
- 遇到可重试的错误时，客户端使用同一份 Prompt 重试。`max_retries` 限制单次采样的总尝试次数，重试不增加投票数。
- Qwen 发送 `max_tokens=1024`、`enable_thinking=false` 和 `response_format.type=json_object`。
- GPT-6 Luna 和 Sol 发送 `max_completion_tokens=1024`、`reasoning_effort="none"` 和严格的 `json_schema`。`skill_inline_annotation` 只允许必填字符串 `annotated_sentence`。接口拒绝该格式时不会退回 JSON 对象模式，模型拒答记为不可重试的失败样本。
- 每次请求记为 `ok` 或 `failed`。整句 5 次成功记为 `complete`，1～4 次成功记为 `partial_failed`，0 次成功记为 `failed`。请求成功与否和后续解析是否有效分别记录。
- 默认处理完全部句子后，有未完整采样的句子时清单状态为 `completed_with_errors`，否则为 `completed`。前者仍会执行后处理。启用 `-FailFast` 时遇到采样不完整的句子会在保存已分派的结果后报错，清单状态为 `failed`。
- 例如首轮位置 1、3 请求失败，位置 2 只解析失败。次轮仅请求 1、3，若 3 再失败，第三轮只请求 3。三轮合计 8 条尝试，快照仍为五个位置，最终有效票数为 4。

#### Output

`raw/responses.jsonl` 每行保存一整句的 5 次回答。以下是归档示例 `idx=1` 中一次成功响应的 `content` 解码后的 JSON 对象，可与[正式标注](#18-生成正式标注与完整决策)对照。

```json
{"annotated_sentence":"Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

- 每行包含 `run_id`、`idx`、`sentence`、`prompt`、`model`、`status`、`created_at` 和 `samples`。
- `samples` 中每个采样位置包含请求状态、响应格式、正文、token 用量、延迟、尝试次数和错误信息。
- 清单 `summary.total_calls` 统计快照中的最新位置数，包括失败。`committed_calls`、`retry_calls` 和 `committed_tokens` 分别统计已提交总次数、补采次数和累计用量。客户端内部重试另记在单条响应的 `attempts`。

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

[自标注适配器](../code/self_annotator/consensus.py)和两条多次采样分支调用同一个[聚合函数](../code/common/consensus/aggregation.py)。聚合参数来自 [consensus.json](../config/consensus.json)，该文件顶层只有 `aggregation`。模型配置及命令行均不能覆盖门槛。

1. **按有效人数判定存在性。** 自标注使用五个原始位置，多次采样按实际设置的位置数计算。请求或解析失败的不计票，合法空回答计入 `V`。若 `V < 3` 则弃权。无技能票达到 `ceil(0.8V)` 时判负。正票达到 `q = ceil(0.6V)` 时继续筛选，其余未决。四份有效回答需要三票支持，六份需要四票。
2. **锁定精确区间。** 按原文半开区间 `[start,end)` 统计精确票。达到 q 票的跨度以 `exact_vote` 锁定。同名异位独立计票。与锁定区间有正长度交集的变体只记入 `explained_variants`，不会连接两个技能。保留所有正回答原貌用于后续赋权。
3. **筛选剩余簇。** [边界模块](../code/common/consensus/boundaries.py)连接字符 IoU ≥ 0.10 的区间，直接或间接相连的区间构成一个簇。每份回答在同一簇内只计一票。低于 q 票的簇只记噪声。达标簇中同一份回答给出多个成员时记拆分合并冲突。其余达标簇的所有实际边界都进入加权裁决。

存在可裁决的簇时，[赋权模块](../code/common/consensus/sample_weighting.py)对全部完整正回答计算一次一致性权重。按字符 IoU ≥ 0.10 匹配区间，用两两 Soft Span F1 的均值归一化。全部一致性为零时等权。各簇共用权重，簇内所有支持者的权重之和须达到 0.34。每个候选只累加精确标出该区间的回答权重，得分为正且唯一最高者以 `weighted_cluster` 胜出。比较使用精确分数，展示保留六位小数。

没有稳定跨度、重要簇未解决、精确权重平票或胜者重叠都会令整句 `unsolved`。此时不发布部分跨度。合法正负例分别为 `accepted` 和 `negative`。自标注不使用基线或完整答案投票。

| 文件 | 核验内容 |
| --- | --- |
| `aggregated/consensus.jsonl` | 每句状态、投票数、原因、正式坐标、真实 `exact_votes` 和 `accepted_by` |
| `aggregated/aggregation_audit.jsonl` | 对应 `results_sha256["aggregated/aggregation_audit.jsonl"]`，含精确锁定、变体、簇支持者、候选得分、冲突、赋权或跳过原因 |
| `aggregated/uncertainty_audit.jsonl` | 对应 `results_sha256["aggregated/uncertainty_audit.jsonl"]`，含原始有效位置及每份回答的标签集合，供两种跨度集合评分使用 |

完整审计的 `exact_labels` 每项仅含 `label_id`、`text`、`start`、`end`、`sample_indexes`、`exact_votes` 和 `is_accepted`。最后一项表示是否获得足够的精确票。未精确锁定的跨度仍可能经边界裁决入选。候选的 `direct_sample_indexes`、`direct_support` 和 `direct_weight` 只记录自身及直接相邻的采样、人数和权重，不决定参选资格或得分。

调用 `aggregate_consensus(..., include_audit=False)` 时，只要发现一个重叠的锁定区间就停止查找。家族和候选不生成展示用的编号、成员列表、淘汰详情或舍入值。两种模式都用精确分数判断支持度、最高分和领先幅度，每句至多计算一次采样权重。关闭审计不改变裁决和失败原因。

### 1.7 边界裁决示例

五份有效回答中，三份依次给出 `[0,4)`、`[1,5)`、`[2,6)`，其余两份为空。此时 q 为 3，三个区间同属一个簇，合计 3 票，簇权重为 1。两端区间的 IoU 为 1/3，中间区间与两端的 IoU 均为 3/5。全句赋权后，三个区间的精确权重依次为 0.304348、0.391304、0.304348。中间项以 `weighted_cluster` 胜出，精确票仍为 1。

若三份不同正回答都包含 A，另有两份空回答，A 可以先锁定。其他达标簇若出现拆分合并冲突，自标注仍然未决。多次采样会另行选完整答案，空答可凭两票胜出。审计保留正转负和丢失的锁定项数量。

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
| `selected/annotations.json` | 正式标注每条仅含 `dataset_id`、`record_id`、`source_sha256`、`idx`、`sentence`、`has_skill` 和 `spans`。`spans` 按原句顺序保留技能文本，不同位置的同名技能保留多次 |
| `selected/decisions.jsonl`  | 保留共识文件中的逐句决策，并补充数据集标识、记录编号和来源摘要。候选区间与未解决家族可按 `idx` 查询聚合审计中的 `exact_labels` 和 `families` |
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

主流程发布结果前，[validator.py](../code/self_annotator/validator.py) 自动执行以下检查。

1. 对照 `manifest.json` 顶层的 `results_sha256`，核对解析样本、共识、聚合审计、不确定性审计、完整决策和正式标注的文件摘要。
2. 核对决策总数，检查每条决策的句子编号、数据集标识和数据来源。
3. 根据共识重建完整决策，再从 `accepted` 和 `negative` 决策重建正式标注，逐条核对内容和顺序。
4. 在线运行按 `postprocessing.summary_sha256` 核对 `selected/summary.json` 的文件摘要。核对统计内容时，在线和离线运行都略去 `updated_at`，根据正式标注和完整决策复算各项计数。

独立运行 `validate()`、`validate_outputs()` 或 `repair_derived()` 时，从磁盘的 `parsed/samples.jsonl` 重新聚合一次，核对共识及两份审计。在线验证另查位置日志和快照，派生运行核对本地来源引用与清单中的来源摘要。

验证通过后，校验器返回 `run_id`、`status`（值为 `valid`）、`records`（决策数）、`formal`（正式标注数）和 `dataset_id`，失败时报告具体原因。验证只检查文件完整性和数据一致性，不评价技能抽取的准确性。

## 离线重聚合和历史数据

按[运行说明](../code/self_annotator/README.md#离线重聚合)选择通过校验且已发布的在线运行，指定新的 Run ID。派生目录以 `raw/source_reference.json` 引用来源，不能用于在线续跑。

新建派生运行时，先用内存解析记录计算 JSONL 摘要，核对 `parsed/samples.jsonl` 的实际字节。每句只聚合一次。发布前用本次内存中的共识、聚合审计和不确定性审计核验落盘结果，并重建决策和正式标注进行比对。程序还校验发布清单、来源引用及源目录中的文件摘要。任何一项不符都不能发布。内存结果仅供本次发布核验使用。

[历史消融结果](self_annotator_weighted_ablation.md)只说明当时两批实验的差异。
