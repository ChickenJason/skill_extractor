# TRF 证据交互、多轮自我反思与独立采样

本模块读取已有 TRF 三阶段结果，继续执行证据交互或多轮自我反思。初始三阶段来自保存的运行，不重新调用基线，也不重新检索示例。

另外提供独立的 `multi_sample` 模式：原样复用基线的三阶段提示词和示例，从空对话重新执行多次完整 TRF 三阶段，再投票选择最终答案。第 1–8 节描述原有交互与反思模式；新模式见第 9 节，不包含在原有 `--variant all` 中。

独立反思和混合运行中的反思组共用同一套提示词与断点结构。恢复前只校验本次运行涉及的模板。消息结构、反思任务或证据提示词改变时，须新建 Run ID。

## 1. 模式、次数和样本范围

| Variant | 输入给 TRF 的额外内容 | 每个入选句子的新增逻辑调用 |
| --- | --- | ---: |
| `evidence` | Helpfulness 示例伪标注、帮助度分数和理由 | 1 |
| `evidence_answer` | 同样的示例证据，再加 Helpfulness 初始 Stage 3 候选答案 | 1 |
| `self_reflection` | 固定示例及 TRF、目标句、三个阶段最新的可解析结果 | `3 × R` |

`R` 是 `--reflection-rounds` / `-ReflectionRounds`，表示在初始三个 Stage 之后额外执行的完整三阶段轮数，默认 `1`，允许非负整数。`0` 输出基线预测，不调用模型。该参数只适用于包含 `self_reflection` 的运行。

`--variant all` 包含以上三种模式；`--scope both` 包含全量和分歧范围，组合后仍为六个独立实验组。

| 组 | 样本资格与调用范围 |
| --- | --- |
| `evidence_all`、`evidence_answer_all` | 双方状态均为 complete 的共同有效句子 |
| `evidence_disagree`、`evidence_answer_disagree` | 共同有效且初始跨度预测不同的句子 |
| `self_reflection_all` | TRF 状态为 complete 的句子，不受 Helpfulness 逐句状态影响 |
| `self_reflection_disagree` | 共同有效且初始跨度预测不同的句子 |

单独选择 `self_reflection` 时，默认 `scope=all`，只需 TRF 来源。指定 `disagree`、`both`，或包含证据模式时必须提供 Helpfulness 来源。省略 variant 时仍默认为 `all`，默认 scope 为 `both`。

分歧按双方初始预测的 `(start, end, text)` 排序列表比较，始终冻结，不随反思结果更新。`--limit` 先按 idx 排序取前 N 条原始查询，随后按组筛选；它不代表有效调用数。独立反思只检查所选查询实际需要的输入；证据模式仍先检查完整来源。

独立全量反思不读取 Helpfulness。分歧反思读取 Helpfulness 的清单、预测、状态和原句以冻结初始分歧，不核对其检索评分或示例。证据模式仍检查两个来源的完整对齐。

### 独立反思并发

新建运行时指定 `-Variant self_reflection -Workers 4`（Python 为 `--variant self_reflection --workers 4`）。`Workers` 必须为正整数，省略时按 1 串行执行。`-Scope all`、`disagree` 和 `both` 均可使用。`both` 的两个组共用同一进程的并发上限，同一 `idx` 在两个组内有各自的工作区和断点。证据模式与 `-Variant all` 混合实验不接受 `-Workers`。

[公共调度器](../code/common/reflection_executor.py) 按 `(group, idx)` 分派任务。每个任务最多有一个在途请求，只有主线程保存当前阶段的结果后才会发出下一阶段请求。不同任务无需等待彼此完成同一轮。每个工作线程复用独立客户端，组内预测和断点按 `idx` 排列，成功阶段的用量按提交顺序追加。离线预览、零轮和没有待执行阶段的恢复都不启动线程池，也不读取凭据。

## 2. 来源与冻结输入

新建运行时，程序按上游清单中的 `results_sha256` 校验所需的预测、状态和过程文件。只使用已核对的记录，不额外读取与该模式无关的文件。

独立反思先读 TRF 的 `manifest.json`、`predictions.jsonl` 和 `statuses.jsonl`，按范围确定哪些句子需要反思。各来源必须是分支匹配、格式有效的基线。分歧筛选另读 Helpfulness 的预测和状态。零轮或没有入选句子时无需原始对话、示例和模型凭据。

有待执行的句子时，再从 TRF 的 `prompts/records.json` 和 `process.jsonl` 读取原始三阶段问答、示例及向量匹配的 TRF。按原顺序冻结示例和目标句。工作区只从模型回复提取字段。恢复使用本次 `input_snapshot.json` 和组断点，如原始 manifest 仍存在，还会核对模型服务提供方。

证据模式仍沿用 sources.py 的完整来源校验；混合 variant=all 因证据组需要而保留完整来源快照，但反思使用精简断点。multi_sample 读取模型配置、目标句、三个阶段的提示词、示例原句及匹配词、基线状态和预测。它不读取上游 process 或检索评分。

证据组从已校验的快照复用消息。每次请求结束后立即追加并同步 `attempts.jsonl`。每 32 次请求及退出时刷新有变化的组和汇总。恢复时先校验并回放日志，已提交的成功请求会被跳过。

## 3. 多轮反思的三条消息

每次请求都按 `system → user → user` 顺序发送。固定部分有机会命中模型服务的前缀缓存，命中量以服务返回的 `cached_tokens` 为准。每题的工作区 W 在内存中维护。阶段成功后只更新对应的一行，Stage 2 和 Stage 3 直接复用解析结果。调度时只判断是否还有待执行阶段，实际请求时才组装消息。

| 消息 | 内容 | 更新规则 |
| --- | --- | --- |
| system，固定前缀 P | 任务规则、固定顺序的示例句和各自的 TRF、目标句 | 同一题所有阶段和轮次保持相同 |
| user，工作区 W | 最多三项，分别为技能初判、目标 TRF、带标签目标句 | 基线初始化，每次只覆盖对应阶段的有效结果 |
| user，当前任务 T | 轮次、阶段指令、输出约束 | 运行前冻结，Stage 3 含一次边界说明 |

各题、各组的新增回复相互独立。分歧组只用 Helpfulness 判断样本是否入选。模型看不到对方的评分或预测。

| 阶段 | 任务与成功回复示例 | 处理规则 |
| --- | --- | --- |
| Stage 1 | 复核遗漏和误收的技能。`{"has_skill":true,"skills":["SQL"]}` | 要求布尔值与列表是否非空一致，技能名不能全为空白。格式无效的文本仍记入断点，W 保留此前有效初判，未曾有效则省略此项 |
| Stage 2 | 根据当前初判和固定示例复核目标 TRF。`{"trfs":["analysis"]}` | 只允许 `trfs` 字段，值为非空白字符串组成的数组，允许 `[]`。格式错误时停止本题。成功时把回复与本轮 Stage 3 任务一起提交 |
| Stage 3 | 参考当前初判和目标 TRF，复核漏标、误标与边界。`{"annotated_sentence":"Use <skill>SQL</skill> ."}` | 由公共跨度解析器校验并还原字符位置。格式错误时停止本题。成功后更新 W 中的带标签原句 |

Stage 3 使用 `common/skill_prompts.py` 的边界说明，要求区分技能概念与经验、熟练程度、任职要求等外围表达，保留限定对象、领域、工具、方法的必要词语。例如 `Experience in <skill>project planning</skill> is required.`。只允许插入平衡、非空、非嵌套、非重叠的标签。无技能时保留未标记原句。公共解析器只允许其白名单内的有限乱码投影，且不得改变标签内文本。

### 与 Helpfulness 的对照

| 项目 | Helpfulness | TRF |
| --- | --- | --- |
| 固定示例 | 原句与技能伪标注 | 原句与向量匹配的 TRF |
| 第二阶段 | 每个示例恰好一项评分，含编号、1–5 分和理由 | 为目标句生成一个 TRF 列表，条数与示例数无关 |
| 最终标注 | 评分只作参考，不按分数筛选 | 线索只作参考，另有 TRF 边界说明 |
| 反思范围 | `all` | `all`、`disagree`、`both` |

两个分支均按指定轮数执行。答案相同或没有技能时仍继续。最终预测只取第 R 轮 Stage 3。失败时正式预测为 `null`，不会发布上一轮答案。完整示例见[反思流程与提示词](trf_reflection_sampling_flow.md#2-自我反思流程)。

### 反思输入与断点格式

独立反思和混合反思都用 `trf_history` 中的三条 assistant 回复初始化工作区。新建运行和预览直接使用内存中的初始状态，写出断点后无需读回。工作区不单独落盘。

恢复时检查 `provider.resolved`、冻结任务和断点。失败断点的 `error` 必须含 `stage`、`type`、`message`，其他状态的 `error` 为 `null`。用量检查只要求 `usage_requests` 是列表，且 `usage_all_attempts` 的四个计数完整、有效。历史明细原样保留，新用量追加到列表，不逐条复核或补齐。

## 4. 证据模式

两个证据模式维持原有单次 Stage 4 行为：每次从原始六条 TRF 消息出发，增加一条 user 提示词。不会接上某个反思组的结果。

`evidence` 按保存顺序展示每个例句的带标签伪标注、帮助度分数与理由，不按分数过滤；说明伪标注可能错误，分数表示示例帮助度而非目标跨度置信度。

`evidence_answer` 在完全相同的证据后追加 Helpfulness 初始 Stage 3 候选答案，明确允许独立保留或修改 TRF 判断。两个模式均只返回单字段 annotated_sentence JSON，使用同一跨度解析器。

## 5. 输出

正式输出为 output/trf_interaction/<run-id>/，预览在其 .previews 子目录。

独立反思的运行根目录保存 `manifest.json` 和 `input_snapshot.json`。执行期间另有 `checkpoint_updates.jsonl`，由全部反思组按阶段提交顺序共用。每个反思组最终保留以下文件。

| 文件 | 内容 |
| --- | --- |
| checkpoints.jsonl | 每句的 idx、成功回复 responses、已提交的 stage3_prompts、status、当前 error、最终 prediction 和 checkpoint_sha256 |
| predictions.jsonl | idx、sentence、最终 prediction |
| statuses.jsonl | idx、status、当前 error |

成功回复数决定下一阶段。每个成功阶段的用量写入独立反思 manifest 的 `usage_requests` 和 `usage_all_attempts`，包括输入、输出、总 token 和缓存 token。混合运行单独写入 manifest 的 `reflection_usage`，证据统计仍在 summary 中。`scope=both` 时每条反思用量带有 `group` 字段。若服务未报告缓存用量则记 0。成功阶段的内容和用量写入同一行增量日志。合并中断后，恢复会分别检查各组的阶段位置和用量明细序号，避免漏计或重复累计。

跳过项沿用 TRF 基线，零轮合格项直接标为 `complete`。其余只有全部指定轮次完成才输出最终预测。不会对轮次投票，也不在失败时回退到上一轮答案。

证据组继续生成原有 attempts、process、prompts 与 summary。`variant=all` 时，根目录 cohort 和 summary 的组列表、调用及状态统计仅覆盖证据组。运行最终状态和 CLI 退出码同时考虑反思失败。反思结果见各组的 predictions 和 statuses 文件。

### 独立反思性能统计

TRF 和 Helpfulness 独立反思都在 `manifest.json` 的 `performance` 中记录最近一次有待执行阶段的调用。恢复时重新计时，全部完成后再次恢复会保留上次统计。终端显示任务数、已尝试阶段数、在途请求数、每分钟请求数、预计剩余时间、错误和重试数，`-NoProgress` 可关闭。

| 字段 | 含义 |
| --- | --- |
| `workers`、`elapsed_seconds` | 进程内并发上限和本次执行耗时 |
| `completed_tasks`、`failed_tasks`、`tasks_per_minute` | 成功完成全部轮次、因错误停止的任务数，以及每分钟结束的任务数。每个 `(group, idx)` 计一个任务 |
| `completed_stages`、`failed_stages`、`skipped_stages` | 已成功、已失败、因前序失败而留待恢复的后续阶段数。启动时跳过的无效样本不计入 |
| `requests_per_minute`、`stage_latency_ms` | 每分钟尝试的逻辑阶段数和各阶段平均请求毫秒数。客户端内部重试不另计阶段 |
| `retry_count`、`total_tokens` | 已知额外重试次数和接口报告的总 token，包含收到响应后发生格式错误的阶段。跨次成功阶段用量见 `usage_all_attempts` |
| `checkpoint_writes`、`checkpoint_seconds` | 本次执行追加的日志条数及写入秒数，含同步到磁盘的耗时，不含合并快照和刷新输出。多次采样使用相同口径 |

## 6. 中断、失败与恢复

**中途复制或迁移独立反思、混合反思和多次采样运行时，请保留根目录的 `checkpoint_updates.jsonl` 和各组的 `checkpoints.jsonl`。** 主线程每追加一行就执行 `flush` 和 `fsync`。执行中以终端进度和增量日志为准。预测、状态及清单统计可能滞后。正常结束、可安全保存的 Ctrl+C 或恢复时，程序合并已提交记录、刷新输出。合并完成后清除日志。增量日志已合并时直接读取完整断点。

完整断点和增量日志的 `checkpoint_sha256` 绑定运行、模式、组、冻结记录、提示词与配置。混合模式在内存中检查所有反思组和证据组的 `attempts.jsonl`，包括证据消息、回复、预测和用量字段。任一组异常时，其他组的文件、结果和日志均保持原样。校验全部通过后才合并、修复并继续执行。

`-Resume` 先按顺序重放完整行，忽略文件末尾未换行的残片。已换行的无效 JSON 会报错。反思将 Stage 2 回复和冻结的 Stage 3 任务一起保存。采样按原 `(idx, sample_id)` 恢复，每个位置最多贡献一票。详见[断点测试](../tests/common/test_interaction_checkpoints.py)。

并发反思按 Ctrl+C 后停止分派，取消尚未开始的任务，等待在途请求返回或超时并保存已返回的阶段。如果正在写断点，默认命令行会先完成本阶段的保存和用量更新。恢复时可以省略 `-Variant`，用 `-Resume -Workers 2` 降低并发。`Workers` 不参与恢复时的参数校验，每次省略均按 1 执行。

每个 Stage 返回后，主线程先追加该阶段的增量断点，再调度后续阶段。请求失败或 Stage 2、3 格式错误时记录当前错误，停止该句并继续其他句子。失败回复不进入工作区或成功回复列表。

同一 run-id 加 `--resume` 从首个未成功的阶段继续。恢复时核对模板与快照的 SHA-256、断点位置、查询对应关系和显式参数，沿用冻结的提示词。只有待执行的题目需要重建一次 W。程序按阶段读取最近有效回复，缺少时使用基线。若下一步是 Stage 3，当轮已提交的 Stage 2 必须有效。完整反思的最终预测必须与最后一条 Stage 3 回复解析出的跨度一致。零轮和跳过项必须与对应基线一致。

缺少凭据的 prepared 运行可以恢复；没有待执行阶段时不读取凭据。若远端已返回但断点尚未写入，该 Stage 可能重发；断点已提交但预测文件未更新时，恢复会重建预测文件而不重复调用。

每个已完成的 Stage 2 必须有一条与冻结任务一致的 `stage3_prompts` 记录。缺少断点或结构不符时，会在发起请求前报错。

## 7. PowerShell 运行示例

在项目根目录执行。在线调用需要 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。模型及生成参数默认继承 TRF 来源，可用 Model、MaxTokens 覆盖；NoProgress 关闭进度，PythonExecutable 指定解释器。

仅用 TRF 来源，最多四个请求并发，每题反思三轮。

```powershell
$reflect = @{
    RunId = "TRF-reflection-r3"
    Variant = "self_reflection"
    TrfRun = "output/trf_inference/trf-baseline"
    ReflectionRounds = 3
}
.\scripts\trf_interaction\run.ps1 @reflect -Workers 4
```

零轮导出基线（不需要凭据）：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-reflection-r0 `
    -Variant self_reflection -TrfRun output/trf_inference/trf-baseline -ReflectionRounds 0
```

仅原始分歧样本，反思两轮：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-reflection-disagree-r2 `
    -Variant self_reflection -Scope disagree -ReflectionRounds 2 `
    -TrfRun output/trf_inference/trf-baseline `
    -HelpfulnessRun output/helpfulness_inference/helpfulness-baseline
```

全部模式及范围（反思两轮）：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-interaction-all-r2 `
    -Variant all -Scope both -ReflectionRounds 2 `
    -TrfRun output/trf_inference/trf-baseline `
    -HelpfulnessRun output/helpfulness_inference/helpfulness-baseline
```

单独证据加答案模式（不传 ReflectionRounds）：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-evidence-answer `
    -Variant evidence_answer -Scope all `
    -TrfRun output/trf_inference/trf-baseline `
    -HelpfulnessRun output/helpfulness_inference/helpfulness-baseline
```

离线预览两轮反思，只取前一条原始查询：

```powershell
python .\code\trf_interaction\preview.py --run-id reflection-preview-r2 `
    --variant self_reflection --reflection-rounds 2 --limit 1 `
    --trf-run output/trf_inference/trf-baseline
```

反思预览在 input_snapshot 中生成全部轮次提示词，checkpoints 的成功回复为空，不调用模型或生成统计。预览不接受 resume，也不升级为正式运行。

恢复正式运行：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-reflection-r3 -Resume -Workers 2
```

Python 在线入口为 `code/trf_interaction/runner.py`，参数与 preview 相同；PowerShell 的 ReflectionRounds 对应 `--reflection-rounds`。

## 8. 离线测试

```powershell
python -B -m pytest -p no:cacheprovider tests/test_trf_interaction.py tests/test_trf_reflection.py tests/common/test_reflection_executor.py -q
python -B -m pytest -p no:cacheprovider tests -q
```

测试使用临时来源与模拟客户端，覆盖稳定前缀、按阶段覆盖工作区、异常输出、逐阶段恢复、断点中断、拒绝归档实验、混合模式、零轮、预览及 PowerShell 参数传递。

[并发反思测试](../tests/common/test_reflection_executor.py) 强制不同句子乱序返回，对比两个分支串行与并发的三份输出文件，并检查并发上限、主线程写入、失败隔离、中断时的用量和变更并发数后的恢复。

## 9. 多次独立采样与答案投票

使用 `--variant multi_sample` / `-Variant multi_sample`，只需 TRF 来源，范围仅支持 `all`；原有 `--variant all` 仍运行证据交互与反思的六个组。

### 采样与聚合

- `-Workers 4` / `--workers 4` 使最多 4 条采样对话并行执行。每个 `(idx, sample_id)` 是一条独立对话，同一句的不同采样可以并行。并发数须为正整数，默认 1。离线预览不会启动线程池，离线重新聚合不接受该参数。反思的并发单位与恢复方式见[独立反思并发](#独立反思并发)。
- N 由 `--samples` / `-Samples` 指定，允许任意正整数，默认 5。每个 sample 从空对话依次执行 Stage 1、2、3，使用同一份冻结提示词；不混入其他 sample 或来源的 assistant 回复。
- 新建采样时核对基线清单和提示词哈希，把三个阶段的原文直接保存到 `input_snapshot.json`。边界说明已写入基线模板，采样不修改来源文件或提示词。
- 模型与生成参数继承来源；温度默认 0.7，可用 `--temperature` 覆盖，包括 0。模型、token 上限也可覆盖，所有设置在创建运行时冻结。
- `--limit` 按 idx 排序选择目标句。来源未完成也可采样，只需目标句和原始三个提示词可用。来源预测只在全部新采样失败时作为备选答案。
- Stage 1、2 回复仅用于本 sample 后续上下文；Stage 3 解析一次得到 `has_skill + spans`。每个完整 sample 返回后保存其当前状态、预测或错误，原始回复不落盘。

程序按以下规则投票。

1. 先做跨度共识。令 `M = ceil(N/2)`（整数实现为 `(N + 1) // 2`），最低有效采样数、有技能票数、精确跨度接受票数与家族支持票数均为 M，无技能共识要求 `ceil(0.8N)` 票。失败 sample 不投票，也不缩小 N。
2. 先接受精确票数达标的跨度，再对剩余重叠跨度家族匹配边界。与已接受跨度重叠的变体不再参与家族匹配。家族支持按不同 sample 计数。家族内按精确票数、最小字符区间 IoU、平均 IoU 降序，再按最早支持样本、起止位置升序选择边界；不再按词单元数或字符长度排序。最小值和平均值按其他不同边界各计一次，不按票数加权。先选一个候选，再检查 `minimum_iou + 1e-12 >= iou_threshold`，不通过即标记未解决，不再尝试次选候选。
3. 共识不足、家族未解决或最终跨度冲突时，选择最高票完整答案。完整答案以排序后的 `(start, end, text)` 集合识别；无技能空集合也是合法答案。仅在最高票并列时计算与全部有效采样的平均集合 Jaccard，仍并列则选最早 sample_id。重复答案按实际出现次数计权，空集对空集为 1。
4. 全部 sample 失败时使用来源中已完成且合法的基线；没有合法基线则输出 null 和 `technical_error`，不会把失败当作无技能。

共识可以组合不同 sample 的跨度，不要求组合曾完整出现。只有一次合法采样时也可通过完整答案投票输出。句子的全部 N 个位置至少尝试过一次后才聚合，预测文件在整批输出刷新时更新。每个句子的采样循环结束后聚合一次，其他句子的结果直接复用。恢复启动时根据当前断点重建输出。

仍沿用半数支持门槛：例如 N=4 时 M=2、N=6 时 M=3、N=5 时 M=3。无技能门槛和完整答案平票规则保持不变；本次只调整家族内边界度量、排序和接受门槛。若两个相互重叠的精确跨度各获 N/2 票，它们都会先通过精确门槛，随后因跨度冲突回退到完整答案投票，不改为重新做家族匹配。互不重叠的半数支持跨度则可同时接受。

字符区间 IoU 使用原句的 Python 半开字符偏移：`intersection=max(0,min(a_end,b_end)-max(a_start,b_start))`，`union=(a_end-a_start)+(b_end-b_start)-intersection`，`IoU=intersection/union`。不按字符去重，区间间的空隙不计入并集。门槛由 `--iou-threshold` / `-IouThreshold` 独立配置，允许有限数值 `(0,1]`，默认 **0.5**；这是待验证的初始值，不是旧门槛的等价换算或已验证最优值。

`project planning` 与其内部 `planning` 的 IoU 双向均为 0.5；只有这两个同票边界时按最早支持样本选择，不承诺选长或选短。IoU 衡量边界一致性，不判断语义完整性；它也不同于完整答案平票所用的跨度集合 Jaccard。共享自我标注器继续使用原覆盖率、长度排序和动态门槛配置。

计票、家族支持与平票计算属于决策逻辑，继续保留；半数标记、票数导出、候选排名导出、熵和两两 Jaccard 审计已删除。共享自我标注器仍保留其原有审计输出，采样调用不生成审计明细。

### 保存、失败与恢复

正式输出位于 `output/trf_interaction/<run-id>/`，离线预览位于 `output/trf_interaction/.previews/<run-id>/`。运行中的增量日志位于根目录，合并后保留以下五个文件。

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 运行标识、模板与快照校验值、模型／生成／投票设置、来源路径和运行状态 |
| `input_snapshot.json` | 每句 idx、sentence、实际使用的三个 prompts（Stage 3 已补充说明）、baseline_status、baseline_prediction |
| `multi_sample_all/checkpoints.jsonl` | 每个 idx + sample_id 的当前 status、prediction、error 和 checkpoint_sha256 |
| `multi_sample_all/predictions.jsonl` | 每句 idx、sentence、最终 prediction |
| `multi_sample_all/statuses.jsonl` | 每句 idx、status、has_errors |

采样断点只保存当前结果，错误仅保留阶段、类型和脱敏后的消息。运行速度、各阶段延迟、重试次数和 token 用量汇总在 `manifest.json` 的 `performance`，字段见[并发推理](trf_inference.md#并发推理)。每个 sample 计为一个任务。原始回复和逐条用量不写入断点。

并发数不参与恢复设置的匹配。使用 `-Resume` 时可以省略 `-Variant` 并调整 `-Workers`，未指定并发数时按 1 执行。重试时该句的预测暂置为 `null`，主线程按原编号提交断点，等该句本次所有任务返回后再投票。完成顺序不影响平票处理。按 Ctrl+C 后停止分派新任务，等待在途请求结束并保存已完成的采样。

恢复单位是**完整的三阶段 sample**。每个 sample 成功或失败返回后追加一条[增量断点](#6-中断失败与恢复)。恢复跳过成功 sample，失败或未执行 sample 从 Stage 1 重跑。同一个 sample_id 只贡献一票，尚未提交断点的 sample 可能重发。失败不阻止其他 sample 和句子。

`complete` 表示已有合法最终预测，不保证全部 sample 成功；存在失败 sample 时，逐句 `has_errors=true`，运行状态为 `completed_with_errors`，CLI 返回 1。即使基线可用也保留失败退出状态。无合法答案时为 `technical_error`。

恢复使用本次运行的冻结输入和已保存的预测，无需重新解析历史模型文本。如果上游清单仍在，还会核对服务提供方。输入和恢复断点各做必要的边界检查，包括样本位置、状态和已保存跨度；聚合中不重复校验这些结果。显式修改 N、IoU 门槛、温度、模型、token 上限、limit 或来源路径会报错。新 run-id 不覆盖已有目录。预览不调用模型、不读取凭据，不支持 resume。

恢复前会校验运行类型、分支、模板内容、冻结快照、投票设置及断点完整性。历史目录只供归档查看。

### 对已有采样离线重新聚合

使用 `--reaggregate-from <采样运行目录>` / `-ReaggregateFrom`，配合新的 RunId。读取当前格式运行的完整断点和未合并日志。所有位置都尝试过后，按同一投票规则生成上述五个文件。重聚合继承冻结的提示词摘要，无需加载当前模板。源目录保持不变，不需要凭据或模型调用。归档来源直接拒绝，不生成目标目录。

全部 sample 位置必须至少尝试过一次，允许有失败；尚有未执行位置时应先恢复原运行。此入口不能修改 N、IoU 门槛、温度、模型或 limit；沿用来源运行冻结的门槛与提示词。目标标记 `offline_reaggregation=true`，不能 Resume 启动采样；补跑失败 sample 应恢复原运行，再新建离线聚合结果。

### 运行示例

以下命令在项目根目录运行；在线调用需要 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。

```powershell
# 每句完整采样 6 次；新运行使用跨度共识及完整答案兜底。
.\scripts\trf_interaction\run.ps1 -RunId TRF-sampling-iou-n6 `
    -Variant multi_sample -Samples 6 -Temperature 0.7 -IouThreshold 0.5 -Workers 4 `
    -TrfRun output/trf_inference/trf-baseline

# 恢复时自动识别 multi_sample 模式，沿用冻结的采样次数和温度。
.\scripts\trf_interaction\run.ps1 -RunId TRF-sampling-iou-n6 -Resume -Workers 2

# 采样离线重新聚合，不调用模型、不覆盖源运行。
.\scripts\trf_interaction\run.ps1 -RunId TRF-sampling-iou-n6-revoted `
    -ReaggregateFrom output/trf_interaction/TRF-sampling-iou-n6

# 离线预览一条句子、4 次采样，计划 12 次逻辑调用。
python -B .\code\trf_interaction\preview.py --run-id sampling-iou-preview-n4 `
    --variant multi_sample --samples 4 --temperature 0.7 --limit 1 `
    --trf-run output/trf_inference/trf-baseline

# 在线 Python 入口使用相同参数。
python -B .\code\trf_interaction\runner.py --run-id TRF-sampling-iou-n5 `
    --variant multi_sample --samples 5 `
    --trf-run output/trf_inference/trf-baseline

# 离线回归测试，不调用真实模型。
python -B -m pytest -p no:cacheprovider tests/test_trf_sampling.py tests/test_trf_consensus_voting.py `
    tests/test_trf_interaction.py tests/test_trf_reflection.py -q
```
