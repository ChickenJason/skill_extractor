# Helpfulness 多次独立采样与多轮自我反思

`code/helpfulness_interaction/` 读取已有 Helpfulness 运行，支持两种模式：`multi_sample` 从空对话独立采样并投票；`self_reflection` 使用稳定前缀与各阶段最新结构化结果，追加多轮三阶段反思并取最后一轮答案。两者只支持 `scope=all`。省略 variant 仍默认为 `multi_sample`；第 1–5 节介绍采样，反思见第 6 节。

## 1. 输入与三阶段采样

新运行通过 `--helpfulness-run` 读取来源目录中的 `manifest.json`、`predictions.jsonl`、`statuses.jsonl` 和 `prompts/records.json`。来源须是当前格式的 Helpfulness 基线，并保留完整的示例、编号映射与三阶段模板。

新运行将所需输入冻结到自己的 `input_snapshot.json`：目标句、Stage 1/2 原提示词、Stage 3 模板、示例句及伪标注、示例编号、基线状态和预测。不读取来源的 assistant 回复、`process.jsonl` 或 `attempts.jsonl`，不重新检索或计算向量，也不校验未参与生成的检索评分元数据。输入快照仅保留示例的 idx、句子和伪标注。来源文件不改写。

读取来源时核对模板与快照的 SHA-256、示例文本及编号映射。Stage 1 和 Stage 2 复用冻结文本。Stage 3 根据每次采样得到的评分与理由重新生成。

每次 sample 都从空对话开始，三个请求的消息数依次为 1、3、5：

| 阶段 | 每个 sample 的行为 |
| --- | --- |
| Stage 1 | 重新初判目标句中的技能词；只保留原始回复作为后续上下文，不解析或校验内容，初判无技能也继续。 |
| Stage 2 | 对同一组示例重新给出 1–5 分和理由；所有示例必须恰好评分一次，格式错误停止本 sample。 |
| Stage 3 | 根据**当前 sample** 的评分和理由动态生成提示词，保留示例原顺序，再抽取最终跨度。 |

不同 sample 不共享新增对话或评分。Stage 3 的冻结文本是含占位符的预览模板，不会直接发送给模型；实际发送的文本使用本次 Stage 2 结果生成。理由按 JSON 字符串转义，重复出现的技能词保留，无示例时仍执行三阶段。不会借用来源运行的评分，也不会追加 TRF 专用边界说明。

Stage 3 使用公共单字段跨度解析器，输出 `has_skill` 与字符跨度；只有成功解析才形成有效票。请求失败或 Stage 2/3 格式失败记为当前 sample 的错误，继续尝试后续 sample。

## 2. 参数与投票

| Python 参数 | PowerShell 参数 | 默认或限制 |
| --- | --- | --- |
| `--run-id` | `-RunId` | 必填；新运行不覆盖已有目录 |
| `--helpfulness-run` | `-HelpfulnessRun` | 新运行必填，来源目录 |
| `--variant` | `-Variant` | 默认 `multi_sample`；`self_reflection` 见第 6 节 |
| `--scope` | `-Scope` | `all`，当前唯一范围 |
| `--samples` | `-Samples` | 仅采样：5，任意正整数 |
| `--workers` | `-Workers` | 多次采样和独立反思均可使用，正整数，默认 1，限制单进程并发请求数 |
| `--temperature` | `-Temperature` | 仅采样：0.7，允许显式设置 0，须为有限非负数 |
| `--iou-threshold` | `-IouThreshold` | 仅采样：0.5，须为有限数且在 `(0, 1]` 内 |
| `--reflection-rounds` | `-ReflectionRounds` | 仅反思：默认追加 1 轮，允许 0 |
| `--limit` | `-Limit` | 按 idx 升序取前 N 条查询，须为正整数 |
| `--model`、`--max-tokens` | `-Model`、`-MaxTokens` | 继承来源，可覆盖；token 上限须为正整数 |
| `--resume` | `-Resume` | 使用同一 run-id 恢复 |
| `--reaggregate-from` | `-ReaggregateFrom` | 从本模块的当前格式采样运行离线重新聚合到新 run-id |
| `--no-progress` | `-NoProgress` | 关闭 stderr 进度 |

PowerShell 额外支持 `-PythonExecutable` 指定解释器。模型的其他设置、请求超时及请求重试次数继承来源；配置在创建新运行时冻结。正常完成每句需要 `3 × N` 次逻辑请求，不含客户端网络重试。

采样调用 `trf_interaction.voting` 实现跨度共识与完整答案投票。

1. 先做跨度共识。最低有效采样数、有技能票、精确跨度票及家族支持票使用 `M=ceil(N/2)`，无技能共识要求 `ceil(0.8N)` 票。失败 sample 不投票，不缩小 N。
2. 精确跨度优先；剩余重叠家族按精确票数、最小及平均字符 IoU、最早支持样本和位置选边界，再检查 IoU 阈值。具体算法与 [TRF 多次采样](trf_interaction.md#9-多次独立采样与答案投票) 完全一致。
3. 共识不足、家族未解决或跨度冲突时，选择最高票完整答案。平票按与全部有效采样的平均跨度集合 Jaccard，再按最早 sample_id 确定；空跨度集合也是合法答案。
4. 全部新 sample 失败时，才使用状态为 complete 且跨度合法的来源基线。没有合法基线则输出 `null`、`technical_error`。基线不参与正常投票。

基线失败的句子只要输入快照完整，仍可重新采样。

## 3. 输出与恢复

正式输出位于 `output/helpfulness_interaction/<run-id>/`，离线预览位于 `output/helpfulness_interaction/.previews/<run-id>/`。

```text
<run-id>/
  manifest.json
  input_snapshot.json
  checkpoint_updates.jsonl    # 运行中保留，合并后清除
  multi_sample_all/
    checkpoints.jsonl
    predictions.jsonl
    statuses.jsonl
```

**复制中途停止的运行时，请保留整个目录。** 独立采样和自我反思共用[增量日志](../code/common/checkpoint_log.py)机制，分别在每个 sample、每个反思阶段返回后追加一行，随即执行 `flush` 和 `fsync`。实时进度可看终端和 `checkpoint_updates.jsonl`。完整结果文件和清单统计在执行中可能滞后。结束、可安全保存的 Ctrl+C 或恢复时，程序合并日志并刷新结果。

采样和反思都按运行、分支、冻结输入、提示词和相关配置核对正式断点及增量日志。即使句子和编号相同，也不能借用另一运行的断点。成功预测须有合法跨度，完整反思的预测还须与最后的 Stage 3 回复一致。

用原 `-RunId` 加 `-Resume` 恢复，允许调整 `-Workers`。程序按顺序读取换行结束的完整记录，忽略末尾未写完的一行。完整行的 JSON 无法解析时会报错。增量日志已合并时直接读取完整断点。独立反思和采样的 `performance.checkpoint_writes`、`checkpoint_seconds` 分别记录本次追加的条数和写入秒数，不含合并与结果刷新。

采样断点每条包含 `idx`、从 1 开始的 `sample_id`、`status`、`prediction`、`error` 和 `checkpoint_sha256`。错误仅保留阶段、类型和脱敏后的信息。示例和模板只在输入快照保存一份，断点不保存原始回复、评分、实际 Stage 3 提示词、尝试历史或逐条 token 用量。

并发时按 `(idx, sample_id)` 分派任务。同一句的不同采样也可以并行，各自独立执行三个阶段。主线程按原编号写回，全部待执行位置返回后再按 sample_id 投票。完成顺序不改变平票处理。按 Ctrl+C 时停止分派新任务，等待在途请求结束，已完成的整条对话会提交断点。遇到限流时可以调低 `-Workers` 恢复，省略时仍为 1。离线预览不会启动线程池，离线重新聚合不接受该参数。反思按阶段恢复，见[独立反思并发](#独立反思并发)。

运行速度、阶段延迟、已知重试次数及 token 用量汇总保存在 `manifest.json` 的 `performance` 中，字段见[并发推理](helpfulness_inference.md#并发推理)。每个 sample 计为一个任务。恢复时仅统计本次执行的任务，全部完成后再次恢复会保留上一次统计。

每个 sample 对应一条增量记录。句子的全部 N 个位置至少尝试一次后才聚合，整批刷新输出时发布预测。最终状态文件包含 `idx`、`status` 和 `has_errors`；即使凭有效票或基线得到了答案，只要存在失败 sample，整次运行仍为 `completed_with_errors`，CLI 返回非零退出码。

恢复使用本次运行的清单、输入快照、组断点和未合并的增量日志。如果来源清单仍在，还会核对服务提供方。成功 sample 不重发；失败或未执行的 sample 从 Stage 1 重跑，覆盖原位置而不追加票数。重试某句时，其最终预测暂置 `null`。断点已提交而预测未更新时，恢复可重建预测；远端已返回但断点尚未提交时，该 sample 可能重发。

新建采样时核对来源清单、提示词快照及预测和状态文件的内容摘要。在线恢复时用本次实际示例和固定的评分、理由占位符重建动态 Stage 3，连同前两阶段一起校验。离线重聚合只核对冻结记录、断点和投票结构，沿用原运行的提示词摘要。校验失败会在写入断点或调用模型前退出。

恢复还会核对解析及投票规则、示例映射、断点完整性和显式参数。失败时断点须保留阶段、错误类型与消息。缺少凭据的 prepared 运行可以恢复；全部采样已成功时无需凭据。预览不接受恢复或重新聚合，也不能升级为正式运行。离线重新聚合同时读取源快照和未合并日志，要求全部位置已尝试。源目录保持不变，禁止修改参数或继续在线采样。

Helpfulness 和 TRF 的采样目录不能互相恢复或作为对方重新聚合的来源。

## 4. 运行示例

以下命令在项目根目录执行。在线采样需要 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`；预览与离线聚合不需要凭据。

先离线预览一条输入：

```powershell
python -B .\code\helpfulness_interaction\preview.py `
    --run-id helpfulness-sampling-preview --limit 1 --samples 5 `
    --helpfulness-run output/helpfulness_inference/helpfulness-baseline
```

正式多次采样：

```powershell
.\scripts\helpfulness_interaction\run.ps1 `
    -RunId Helpfulness-sampling-n5 `
    -HelpfulnessRun output/helpfulness_inference/helpfulness-baseline `
    -Samples 5 -Temperature 0.7 -IouThreshold 0.5 -Workers 4
```

省略 `-Samples`、`-Temperature`、`-IouThreshold` 时与上述设置相同。小批量运行可加 `-Limit 1`。Python 在线入口为 `code/helpfulness_interaction/runner.py`，使用参数表中的对应参数。

恢复同一正式运行，不需要重复提供来源或配置：

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId Helpfulness-sampling-n5 -Resume -Workers 2
```

离线重新聚合到新运行，不修改原目录：

```powershell
.\scripts\helpfulness_interaction\run.ps1 `
    -RunId Helpfulness-sampling-n5-revoted `
    -ReaggregateFrom output/helpfulness_interaction/Helpfulness-sampling-n5
```

## 5. 离线验证

```powershell
python -B -m pytest -p no:cacheprovider tests/test_helpfulness_sampling.py tests/test_helpfulness_reflection.py tests/common/test_reflection_executor.py tests/test_demo_helpfulness.py tests/test_trf_sampling.py tests/test_trf_reflection.py tests/test_trf_consensus_voting.py tests/test_trf_iou.py -q
```

测试使用临时运行目录和模拟客户端，覆盖独立对话、动态评分与理由、解析失败、投票、基线回退、断点恢复、模板和参数冲突及 PowerShell 参数传递。

## 6. 多轮自我反思

新建反思只接受当前格式的 Helpfulness 基线。反思运行要求 `branch=helpfulness`、`mode=self_reflection` 和 `scope=all`。恢复前按冻结示例重建前缀与阶段任务，并核对工作区模板和消息结构。

两个反思分支共用[工作区和断点逻辑](../code/common/reflection_state.py)。恢复时检查服务提供方、冻结输入和当前断点。已提交的 Stage 3 任务须与冻结文本一致。错误断点的 `error` 必须包含 `stage`、`type`、`message`，其他状态须为 `null`。用量检查只要求 `usage_requests` 是列表，且 `usage_all_attempts` 的四个计数完整、有效。新用量直接追加，历史明细原样保留，不逐条复核或补齐。

当前实现为**稳定前缀 P + 程序提取的工作区 W + 当前阶段任务 T**，每次请求固定为 3 条消息。工作区最多保存三个阶段各一份最新可解析结果，不累积全部对话；目前没有模型蒸馏调用，也没有独立的工作区 token 上限。追加 R 轮完整反思需要 `3R` 次逻辑调用。

### 独立反思并发

在项目根目录执行以下命令，每题反思两轮，最多同时发送四个请求。新建运行需指定 `-Variant self_reflection`，否则默认进入多次采样。

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId Helpfulness-reflection-r2-w4 `
    -HelpfulnessRun output/helpfulness_inference/helpfulness-baseline `
    -Variant self_reflection -ReflectionRounds 2 -Workers 4

# 中断或失败后，降低并发数并从各题未成功的阶段继续
.\scripts\helpfulness_interaction\run.ps1 -RunId Helpfulness-reflection-r2-w4 -Resume -Workers 2
```

`-Workers`（Python 为 `--workers`）须为正整数，每次省略均按 1 串行执行。不同 `idx` 可以并行，每个句子独立维护工作区。每个工作线程复用自己的客户端。主线程按返回情况逐阶段更新断点，保存后才调度该句的下一阶段。即使请求乱序返回，断点、预测和状态仍按 `idx` 排列。离线预览、零轮和无待执行阶段的恢复不启动线程池，也不读取凭据。

并发反思按 Ctrl+C 会停止分派，取消尚未开始的任务，等待在途请求返回或超时并保存已返回的阶段。如果正在写断点，默认命令行会先完成本阶段的保存和用量更新。`Workers` 不参与恢复时的参数校验，可以从串行切换为并发。某题失败不阻塞其他题，恢复时该题从失败阶段继续。

`manifest.json` 中的 `performance` 统计最近一次有待执行阶段的调用，每句计一个任务。阶段数、请求速度、延迟和 token 的口径见[独立反思性能统计](trf_interaction.md#独立反思性能统计)。`usage_requests` 按提交顺序追加成功阶段，`usage_all_attempts` 跨次累计成功阶段用量。每个成功阶段的回复与用量一起写入增量日志。恢复时按阶段位置和用量序号分别去重。

### 完整流程图

下文用同一个构造例子说明全过程。目标句为 `Use SQL and Python.`，基线只识别出 `SQL`，追加 `R=2` 轮。示例回复仅用于说明数据流。

```mermaid
flowchart TD
    A["读取基线与固定示例<br/>冻结前缀 P"] --> B["用基线回复初始化工作区 W"]
    B --> S1
    subgraph ROUND["每轮反思：每阶段调用一次 Qwen"]
        S1["Stage 1：复核候选技能"] --> S2["Stage 2：重评示例帮助度"]
        S2 --> S3["Stage 3：重标目标句并解析跨度"]
    end
    S3 --> C{"已完成 R 轮？"}
    C -- 否 --> S1
    C -- 是 --> D["输出最后一轮答案"]
    ROUND -. 任一阶段失败 .-> E["保存错误与断点，继续其他题<br/>用户恢复时从失败阶段继续"]
```

调度时只判断是否有待执行阶段，实际请求时才组装 `system: P → user: W → user: 当前任务`。每次成功后更新工作区的对应行并保存断点。P 始终不变，为 Qwen 缓存复用提供机会。

图示为来源有效且 `R>0` 的流程。`R=0` 直接导出基线，不调用模型；来源无效则跳过。

### 第 1 步：读取并冻结反思输入

**输入：** 来源 `manifest.json` 的模型与生成配置，`predictions.jsonl` 的目标句与基线预测，`statuses.jsonl` 的来源状态。需要追加反思时，再读取 `prompts.jsonl` 和 `process.jsonl` 中的基线三阶段问答、固定示例及伪标注。

**提示词：** 无。这一步由程序读取文件，不调用模型。

**输出：** 本次运行的 `manifest.json` 和 `input_snapshot.json`，保存配置及反思所需输入。只对来源状态为 `complete` 的题目追加反思。

**例子：** 读取目标句、基线答案及两个示例；假设基线初判和标注均只识别出 SQL。

```json
{
  "sentence": "Use SQL and Python.",
  "baseline_prediction": {
    "has_skill": true,
    "spans": [{"start": 4, "end": 7, "text": "SQL"}]
  },
  "examples": [
    {"example_id": 1, "sentence": "Use SQL to query tables.", "skills": ["SQL"]},
    {"example_id": 2, "sentence": "Write scripts in Python.", "skills": ["Python"]}
  ]
}
```

### 第 2 步：构造本题不变的前缀 P

**输入：** 技能抽取规则、固定顺序的示例及伪标注、目标句。

**提示词／输出：** 以下文本保存为 `reflection_prefix`，作为每次请求的 `system` 消息。轮次、当前答案和评分不进入前缀。

**例子：** 本题实际模板生成的前缀为：

```text
Self-reflection. Update your judgments from the latest structured results in the workspace; do not review a full preceding conversation. Skill is the only label. The example answers are model pseudo-labels and may be wrong.
Example 1:
Sentence: "Use SQL to query tables."
Pseudo-label: ["SQL"]
Example 2:
Sentence: "Write scripts in Python."
Pseudo-label: ["Python"]
Target sentence: "Use SQL and Python."
```

### 第 3 步　初始化和更新工作区 W

**输入：** 基线三阶段及本题已成功保存的反思回复，只读取模型的 `assistant` 回复，不提取历史 `user` 提示词。

**提示词：** 无。程序提取结构化字段，不调用模型生成摘要。

**输出：** 最多三块内容：

| 工作区块 | 提取字段 | 内容 |
| --- | --- | --- |
| `stage1` | `has_skill`、`skills` | 是否存在技能、候选技能词列表 |
| `stage2` | `helpfulness` 中的 `example_id`、`score`、`reason` | 全部示例的帮助度评分及理由 |
| `stage3` | `annotated_sentence` | 插入技能标签后的完整目标句 |

新建时从基线初始化 W。运行中只更新当前阶段，其他行沿用内存中的结果。W 不单独落盘。恢复时只为待执行的题目重建一次 W，按阶段取最近可解析的回复，缺少时尝试基线。若下一步是 Stage 3，当轮已提交的评分必须有效。

**例子：** 第 1 轮 Stage 2 刚完成，初判与评分已更新，但 Stage 3 尚未执行，标注仍沿用基线：

```text
stage1: {"has_skill": true, "skills": ["SQL", "Python"]}
stage2: {"helpfulness": [{"example_id": 1, "reason": "示例展示了目标句中的 SQL 技能。", "score": 5}, {"example_id": 2, "reason": "示例展示了目标句中的 Python 技能。", "score": 5}]}
stage3: {"annotated_sentence": "Use <skill>SQL</skill> and Python."}
```

工作区不放完整对话、额外分析文字或 `start/end/text` 跨度数组；示例正文和目标句保留在固定前缀 P 中。

当每阶段都有可解析结果时，工作区随执行位置变化如下：

| 即将调用的阶段 | W 中的 Stage 1 | W 中的 Stage 2 | W 中的 Stage 3 |
| --- | --- | --- | --- |
| 第 1 轮 Stage 1 | 基线初判 | 基线评分 | 基线标注 |
| 第 1 轮 Stage 2 | 第 1 轮初判 | 基线评分 | 基线标注 |
| 第 1 轮 Stage 3 | 第 1 轮初判 | 第 1 轮评分 | 基线标注 |
| 第 2 轮 Stage 1 | 第 1 轮初判 | 第 1 轮评分 | 第 1 轮标注 |

工作区限制的是历史结果数量，单个结果的文本长度仍可变化。

### 第 4 步：组装请求并调用 Qwen

**输入：** 固定前缀 P、当前工作区 W、当前轮次与阶段的任务 T。T 的原文分别见第 5–7 步。

**提示词：** 每次都重新创建以下 3 条消息，Stage 1、2、3 的消息数均相同：
```
① system：固定前缀 P
规则：只抽取 Skill，示例伪标注可能有误。
示例 1：Use SQL to query tables. → ["SQL"]
示例 2：Write scripts in Python. → ["Python"]
目标句：Use SQL and Python.

② user：工作区 W
stage1：本轮初判 → ["SQL", "Python"]
stage2：本轮评分 → 示例 1 得 5 分、示例 2 得 5 分，以及各自理由
stage3：基线标注 → Use <skill>SQL</skill> and Python.

③ user：当前任务 T
现在是第 1 轮。
结合初判与示例评分，检查漏标、误标和边界。
只返回 annotated_sentence；保持原句不变，仅插入技能标签。
```

**输出：** 模型回复文本与 usage，其中包含 `prompt_tokens`、`completion_tokens`、`total_tokens`、`cached_tokens`。随后按对应阶段处理回复。

**例子：** 第 1 轮 Stage 1 发送“第 2 步的 P + 从基线提取的 W + 第 5 步的任务”；进入 Stage 2 时仅更新 W 和 T，P 不变。

固定内容始终置前，为 Qwen 隐式缓存复用提供机会；程序仍发送完整的这 3 条消息。缓存是否命中以返回的 `cached_tokens` 为依据。当前代码把缺失值记为 0，因此 0 无法区分“没有命中”和“没有返回统计”。成功阶段的用量写入 manifest；工作区负责减少历史内容，缓存负责复用重复前缀的计算。

### 第 5 步：Stage 1，重新检查候选技能

**输入：** P、当前 W；第 1 轮使用基线工作区，第 2 轮使用第 1 轮更新后的工作区。

**提示词 T：** 检查遗漏的技能和误收录的非技能文本。第 1 轮原文如下：

```text
Self-reflection round 1.
Reassess possible Skill terms in the target; check for omissions and non-skill text previously included.
Return only JSON with exactly has_skill (boolean) and skills (string array). has_skill must equal whether skills is nonempty; no skills: {"has_skill":false,"skills":[]}. No explanation.
```

**输出例子：** 模型发现之前漏掉了 Python：

```json
{"has_skill":true,"skills":["SQL","Python"]}
```

程序保存回复，用有效初判更新 `stage1`，保留 `stage2` 和 `stage3`。若初判无法解析，仍推进到下一阶段，W 保留此前有效的初判，没有则省略这一行。

### 第 6 步：Stage 2，重新评价全部示例

**输入：** P 中的全部固定示例，以及 W 中的新初判、旧评分和旧标注。本例的新初判为 `SQL`、`Python`。

**提示词 T：** 结合本轮初判，重新给每个示例打 1–5 分，并写一句理由。本例有两个示例：

```text
Self-reflection round 1.
Using this round's Stage 1 assessment, reassess how helpful each example is for extracting Skill spans from the target. Reconsider earlier scores and reasons.
Return only JSON with exactly helpfulness. Rate example IDs 1 through 2 exactly once, with items containing exactly example_id (integer), score (integer 1 to 5), and reason (one short sentence), e.g. {"helpfulness":[{"example_id":1,"score":4,"reason":"Relevant skill usage."}]}. No explanation outside reason.
```

**输出例子：** 重新判断第二个示例也与目标句直接相关：

```json
{
  "helpfulness": [
    {"example_id": 1, "score": 5, "reason": "The example shows SQL as a skill also present in the target."},
    {"example_id": 2, "score": 5, "reason": "The example shows Python as a skill also present in the target."}
  ]
}
```

程序调用 `helpfulness_inference.core.parse_stage2` 一次，检查示例编号、完整性、字段、1–5 的整数评分和非空理由。通过后，程序直接用解析结果更新 W 的 `stage2`，并保存回复与静态 Stage 3 任务。示例正文仍只在 P 中。没有示例时要求 `{"helpfulness":[]}`。

### 第 7 步：Stage 3，重新标注目标句并解析跨度

**输入：** P 中的目标句与固定示例，W 中的本轮初判、本轮评分与上一轮标注。本例初判为两个技能，两个示例均得 5 分，但旧标注仍只有 SQL。

**提示词 T：** 检查漏标、误标和边界，只在原句中插入标签；评分作为参考，不设置硬性筛选分数。

```text
Self-reflection round 1.
Using this round's Stage 1 assessment and the helpfulness scores in the workspace, recheck missing skills, incorrect labels and span boundaries. Use helpfulness as guidance without a hard score cutoff.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case; removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

**模型输出例子：**

```json
{"annotated_sentence":"Use <skill>SQL</skill> and <skill>Python</skill>."}
```

**程序解析输出：** 调用公共跨度与重建解析器，得到本轮预测；字符位置从 0 开始，`end` 不包含在跨度内。

```json
{
  "has_skill": true,
  "spans": [
    {"start": 4, "end": 7, "text": "SQL"},
    {"start": 12, "end": 18, "text": "Python"}
  ]
}
```

程序用同一次解析得到的 `annotated_sentence` 更新 W 的 `stage3`。若这是最后一轮，上述跨度对象成为正式预测，否则正式预测仍为 `null`。

### 第 8 步：保存断点，推进阶段或发布最终答案

**输入：** 本阶段成功回复；Stage 2 另带下一阶段任务，Stage 3 另带解析出的跨度。

**提示词：** 无。程序先追加本阶段的增量断点，Stage 2 的成功回复与冻结的 Stage 3 任务写在同一行。合并时依次更新组内断点、预测、状态和运行清单，最后清除日志。

**输出：** 已提交的阶段断点，以及下一个执行位置或最终预测。断点保存成功回复列表 `responses`、`stage3_prompts`、状态、错误和最终预测。下一阶段由成功回复数量确定。

**例子：** 设 `R=2`：

| 已保存成功回复数 | 刚完成的阶段 | 下一步 | 正式预测 |
| --- | --- | --- | --- |
| 1 | 第 1 轮 Stage 1 | 第 1 轮 Stage 2 | `null` |
| 2 | 第 1 轮 Stage 2 | 第 1 轮 Stage 3 | `null` |
| 3 | 第 1 轮 Stage 3 | 用更新后的 W 执行第 2 轮 Stage 1 | `null` |
| 6 | 第 2 轮 Stage 3 | 结束 | 第 2 轮解析出的跨度 |

第 2 轮任务仅将 `Self-reflection round 1.` 改为 `Self-reflection round 2.`，前缀 P 不变。即使答案相同或没有技能，也完成指定轮数。假设第 2 轮仍识别出 SQL 和 Python，最终 `self_reflection_all/predictions.jsonl` 中的一条记录为：

```json
{"idx":1,"sentence":"Use SQL and Python.","prediction":{"has_skill":true,"spans":[{"start":4,"end":7,"text":"SQL"},{"start":12,"end":18,"text":"Python"}]}}
```

### 第 9 步：失败时保存位置，恢复时重试该阶段

**输入：** 请求错误，或 Stage 2/3 的解析错误；恢复时读取本次运行的 manifest、输入快照和检查点，并检查冻结配置、提示词快照及模板内容。

**提示词：** 失败时不增加修复提示词。恢复时根据冻结输入和已成功回复重建相同的 P、W、T，重新执行未成功阶段。

**输出：** 失败题的正式预测为 `null`，保留错误与断点，继续其他题；恢复后跳过已提交的成功阶段。

**例子：** 第 1 轮 Stage 2 漏评了示例 2，程序记录 `format_error`。成功回复列表仍只有 Stage 1，Stage 3 不执行。之后用同一运行执行 `--resume`，直接重试第 1 轮 Stage 2，不重新调用 Stage 1。恢复不会自动发生；远端已返回但本地尚未提交断点的调用可能重发。
