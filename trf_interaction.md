# TRF 证据交互、多轮自我反思与独立采样

本模块读取已有 TRF 三阶段结果，继续执行证据交互或多轮自我反思。初始三阶段来自保存的运行，不重新调用基线，也不重新检索示例。

另外提供独立的 `multi_sample` 模式：复用来源提示词和示例，创建新运行时仅给 Stage 3 补充一次共用边界说明，从空对话重新执行多次完整 TRF 三阶段，再投票选择最终答案。第 1–8 节描述原有交互与反思模式；新模式见第 9 节，不包含在原有 `--variant all` 中。

独立自我反思已使用精简断点格式 `reflection_version=1`，不再生成逐轮审计和成本统计；每轮 Stage 3 新增共用边界说明。当前交互提示词版本为 `skill-trf-interaction-v6-boundary-guidance`，证据／混合模式的快照结构版本仍为 `2`。旧单轮自检模式已移除，旧参数不再接受。历史输出保留原样；反思恢复同时检查当前提示词版本和新格式断点，缺少版本或使用旧提示词／日志的运行需新建 run-id。此限制不要求上游 TRF、Helpfulness 的提示词或解析版本标签与当前版本相同。

## 1. 模式、次数和样本范围

| Variant | 输入给 TRF 的额外内容 | 每个入选句子的新增逻辑调用 |
| --- | --- | ---: |
| `evidence` | Helpfulness 示例伪标注、帮助度分数和理由 | 1 |
| `evidence_answer` | 同样的示例证据，再加 Helpfulness 初始 Stage 3 候选答案 | 1 |
| `self_reflection` | 自身完整对话、原始目标句与原有 TRF 示例 | `3 × R` |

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

独立全量反思不读取 Helpfulness。分歧反思只读取 Helpfulness 的预测、状态和原句以冻结初始分歧，不核对其检索评分或示例。证据模式仍检查两个来源的完整对齐。

## 2. 来源与冻结输入

独立反思读取 TRF 的 manifest（模型与生成设置）、predictions、statuses、process（成功回复及示例/TRF）和 prompts/records（原始 user 提示词）。只检查目标句、所需字段和原始对话，不核对未参与反思的评分公式、排序版本或重复的检索快照。来源预测沿用上游结果，不重新解析。

运行设置保存在 manifest；目标句、基线、样本资格、初始成功历史与全部反思提示词只保存在 input_snapshot 一份。scope=disagree/both 另外读取 Helpfulness 的 predictions 和 statuses。恢复不访问来源文件。

证据模式仍沿用 sources.py 的完整来源校验；混合 variant=all 因证据组需要而保留完整来源快照，但反思使用精简断点。multi_sample 只读取模型配置、目标句、原始三个提示词和基线状态／预测，不读取上游 process 或核对检索评分与示例元数据。

## 3. 多轮反思提示词与对话

```text
初始：Stage 1 → Stage 2 → Stage 3              已保存的六条消息
第 1 轮反思：Stage 1 → Stage 2 → Stage 3       累计十二条消息
第 2 轮反思：Stage 1 → Stage 2 → Stage 3       累计十八条消息
……
第 R 轮反思：Stage 1 → Stage 2 → Stage 3       累计 6 + 6R 条消息
```

各轮每个 Stage 都是独立的一次请求，携带该句、该组所有此前成功的对话。不同句子、不同组之间不共享新增历史。每个成功回复会加入历史，即使该轮结果与上一轮相同，也继续完成设定轮数。

每个新增提示词仅保留简短轮次说明、该阶段的反思指令、一次输出格式要求和末尾的一次目标原句，不再拼接原始阶段提示词。Stage 2 从冻结的 TRF demonstrations 逐条展示同样的示例句和 TRF，保持内容与顺序，不新增检索。原始三阶段提示词和回复仍完整保留在对话历史中。

共同指令仅要求查看此前对话，并根据判断保留或修正答案。各阶段均明确要求完整 JSON、字段类型及无技能时的输出，不增加解释或置信度。

| 阶段 | 本轮任务 | 输出 |
| --- | --- | --- |
| Stage 1 | 检查遗漏候选技能，以及被误判为技能的普通描述 | `{"has_skill":true,"skills":["SQL"]}`；无技能为 false 和空列表 |
| Stage 2 | 参考本轮 Stage 1，检查目标 TRF 的相关性、遗漏与无关示例线索 | `{"trfs":["analysis"]}`；允许空列表 |
| Stage 3 | 参考本轮前两个阶段，检查漏标、误标及跨度边界，重标完整原句 | `{"annotated_sentence":"Use <skill>SQL</skill> ."}` |

Stage 3 还使用 `common/skill_prompts.py` 的共用说明：结合上下文及 TRF 线索，区分技能概念与经验、熟练程度、任职要求等外围表达；保留限定技能对象、领域、工具、方法的必要词语，不使用固定词语黑名单。例如 `Experience in <skill>project planning</skill> is required.`。TRF 是辅助线索，不是已验证边界；原始对话历史保持原样。

Stage 3 只允许插入 `<skill>` 和 `</skill>`，保留原句空格、标点、大小写及其他字符；标签不得为空、嵌套或重叠。无技能时输出完整未标记原句。

解析策略与 TRF 基线一致：Stage 1、2 仅保留原始回复，不生成 parsed 字段；Stage 3 使用 `common/skill_spans.py`。去标签后须与原句一致，仅允许该公共解析器已规定的有限乱码投影，且不得改变技能标签内文本。保留有限乱码修复行为，但不单独保存 reconstruction 审计记录。

最终预测取指定第 R 轮 Stage 3；不进行投票或择优选轮。R 为 0 时取初始 Stage 3。中途失败时最终预测为 null；已成功回复仅作为后续对话与断点保存，不再导出各轮预测。


### 当前精简提示词

以下为第 1 轮模板；运行时替换轮次和目标句，`{examples_and_trfs}` 按冻结顺序展开全部示例，零示例时为 `No examples are available.`。每个代码块是该阶段完整的新 user 提示词，历史通过 messages 另行携带。

**Stage 1**

```text
Self-reflection round 1. Review the preceding conversation; retain or revise earlier judgments as warranted.
Reassess possible Skill terms in the target; check for omissions and non-skill text previously included. Skill is the only label.
Return only JSON with exactly has_skill (boolean) and skills (string array). has_skill must equal whether skills is nonempty; no skills: {"has_skill":false,"skills":[]}. No explanation.
Target sentence: "{target_sentence}"
```

**Stage 2**

```text
Self-reflection round 1. Review the preceding conversation; retain or revise earlier judgments as warranted.
Using this round's Stage 1 assessment and the examples below, reassess relevant TRFs; remove irrelevant cues and check for omissions. TRFs are retrieval cues, not verified Skill spans.
{examples_and_trfs}
Return only JSON with exactly trfs (string array), e.g. {"trfs":["term"]}; use {"trfs":[]} if none. No explanation.
Target sentence: "{target_sentence}"
```

**Stage 3**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience, proficiency, and job requirements. Use these cues together with the sentence context to distinguish peripheral wording from the skill concept itself. Retain words needed to specify the skill's object, domain, tool, or method; exclude wording that only describes experience, degree of proficiency, or requirements. For example, in experience in project planning, mark project planning. TRFs are auxiliary cues, not verified skill boundaries.
Self-reflection round 1. Review the preceding conversation; retain or revise earlier judgments as warranted.
Using this round's Stage 1 assessment and Stage 2 TRFs, recheck missing skills, incorrect labels and span boundaries. Skill is the only label.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case; removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
Target sentence: "{target_sentence}"
```

## 4. 证据模式

两个证据模式维持原有单次 Stage 4 行为：每次从原始六条 TRF 消息出发，增加一条 user 提示词。不会接上某个反思组的结果。

`evidence` 按保存顺序展示每个例句的带标签伪标注、帮助度分数与理由，不按分数过滤；说明伪标注可能错误，分数表示示例帮助度而非目标跨度置信度。

`evidence_answer` 在完全相同的证据后追加 Helpfulness 初始 Stage 3 候选答案，明确允许独立保留或修改 TRF 判断。两个模式均只返回单字段 annotated_sentence JSON，使用同一跨度解析器。

## 5. 输出

正式输出为 output/trf_interaction/<run-id>/，预览在其 .previews 子目录。

独立反思根目录只保存 manifest.json 和 input_snapshot.json；每个反思组只保存：

| 文件 | 内容 |
| --- | --- |
| checkpoints.jsonl | 每句当前状态：idx、按阶段顺序排列的成功回复 responses、status、当前 error、最终 prediction |
| predictions.jsonl | idx、sentence、最终 prediction |
| statuses.jsonl | idx、status、当前 error |

不再生成 attempts、rounds、process、重复 prompts、cohort 或 summary 文件；不保存历史失败回复、逐轮变化、token 和耗时统计。成功回复数量确定下一步位置，原始历史和冻结提示词用于恢复完整对话。

跳过项沿用 TRF 基线；零轮合格项直接 complete。其余只有全部指定轮次完成才输出最终预测。不会对轮次投票，也不在失败时回退到上一轮答案。

证据组继续生成原有 attempts、process、prompts 与 summary。在 variant=all 中，根目录 cohort 和 summary 的组列表、调用及状态统计仅覆盖证据组；运行最终状态和 CLI 退出码同时考虑反思失败。反思结果查看其 predictions/statuses 文件。

## 6. 中断、失败与恢复

每个 Stage 返回后，原子替换当前 checkpoints.jsonl，再更新最终预测和状态文件。请求失败或 Stage 3 格式失败只记录当前错误，停止该句后续步骤并继续其他句子；失败回复不进入历史。

同一 run-id 加 --resume 从冻结输入与当前断点继续首个未成功的 Stage。恢复检查提示词版本、必要的断点位置、查询对应关系及显式传入的执行参数；直接使用已冻结提示词，不重新拼接说明；不重新解析成功的 Stage 3，不核对审计元数据和重复输出文件。

缺少凭据的 prepared 运行可以恢复；没有待执行阶段时不读取凭据。若远端已返回但断点尚未写入，该 Stage 可能重发；断点已提交但预测文件未更新时，恢复会重建预测文件而不重复调用。

反思只恢复当前提示词版本的新格式断点：独立运行要求 reflection_version=1，混合运行要求 reflection_checkpoint_version=1，两者均校验当前 prompt_version，且反思组必须存在 checkpoints.jsonl。缺失新断点时直接报错，不读取旧 attempts 或旧提示词文件进行转换。v5 旧日志运行需新建 run-id。

## 7. PowerShell 运行示例

在项目根目录执行。在线调用需要 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。模型及生成参数默认继承 TRF 来源，可用 Model、MaxTokens 覆盖；NoProgress 关闭进度，PythonExecutable 指定解释器。

仅 TRF，反思三轮：

```powershell
$reflect = @{
    RunId = "TRF-reflection-r3"
    Variant = "self_reflection"
    TrfRun = "output/trf_inference/TRF-f1-1114"
    ReflectionRounds = 3
}
.\scripts\trf_interaction\run.ps1 @reflect
```

零轮导出基线（不需要凭据）：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-reflection-r0 `
    -Variant self_reflection -TrfRun output/trf_inference/TRF-f1-1114 -ReflectionRounds 0
```

仅原始分歧样本，反思两轮：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-reflection-disagree-r2 `
    -Variant self_reflection -Scope disagree -ReflectionRounds 2 `
    -TrfRun output/trf_inference/TRF-f1-1114 `
    -HelpfulnessRun output/helpfulness_inference/Helpfulness-1115-f1
```

全部模式及范围（反思两轮）：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-interaction-v6-all-r2 `
    -Variant all -Scope both -ReflectionRounds 2 `
    -TrfRun output/trf_inference/TRF-f1-1114 `
    -HelpfulnessRun output/helpfulness_inference/Helpfulness-1115-f1
```

单独证据加答案模式（不传 ReflectionRounds）：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-evidence-answer-v6 `
    -Variant evidence_answer -Scope all `
    -TrfRun output/trf_inference/TRF-f1-1114 `
    -HelpfulnessRun output/helpfulness_inference/Helpfulness-1115-f1
```

离线预览两轮反思，只取前一条原始查询：

```powershell
python .\code\trf_interaction\preview.py --run-id reflection-preview-r2 `
    --variant self_reflection --reflection-rounds 2 --limit 1 `
    --trf-run output/trf_inference/TRF-f1-1114
```

反思预览在 input_snapshot 中生成全部轮次提示词，checkpoints 的成功回复为空，不调用模型或生成统计。预览不接受 resume，也不升级为正式运行。

恢复正式运行：

```powershell
.\scripts\trf_interaction\run.ps1 -RunId TRF-reflection-r3 -Resume
```

Python 在线入口为 `code/trf_interaction/runner.py`，参数与 preview 相同；PowerShell 的 ReflectionRounds 对应 `--reflection-rounds`。

## 8. 离线测试

```powershell
python -B -m pytest -p no:cacheprovider tests/test_trf_interaction.py tests/test_trf_reflection.py -q
python -B -m pytest -p no:cacheprovider tests -q
```

测试使用临时来源及 fake client，覆盖证据模式回归、多轮完整历史、逐阶段失败和恢复、断点提交前后中断、拒绝旧格式及旧日志回退、精简产物、零轮与预览、必要参数冲突及 PowerShell 参数传递。不调用真实模型。

## 9. 多次独立采样与答案投票

使用 `--variant multi_sample` / `-Variant multi_sample`，只需 TRF 来源，范围仅支持 `all`；原有 `--variant all` 仍运行证据交互与反思的六个组。

### 采样与聚合

- N 由 `--samples` / `-Samples` 指定，允许任意正整数，默认 5。每个 sample 从空对话依次执行 Stage 1、2、3，使用同一份冻结提示词；不混入其他 sample 或来源的 assistant 回复。
- 新运行读取来源三个提示词，Stage 1、2 原样保留；Stage 3 若缺少共用边界说明则补充一次，已有说明不重复。不改写来源文件，将实际文本保存在当前 input_snapshot；恢复直接使用冻结文本。
- 模型与生成参数继承来源；温度默认 0.7，可用 `--temperature` 覆盖，包括 0。模型、token 上限也可覆盖，所有设置在创建运行时冻结。
- `--limit` 按 idx 排序选择目标句。来源未完成也可采样，只需目标句和原始三个提示词可用。来源预测只在全部新采样失败时作为备选答案。
- Stage 1、2 回复仅用于本 sample 后续上下文；Stage 3 解析一次得到 `has_skill + spans`。每个完整 sample 返回后保存其当前状态、预测或错误，原始回复不落盘。

当前投票版本为 `skill-trf-half-consensus-fallback-v4-iou`，仅支持此版本：

1. 先做跨度共识。令 `M = ceil(N/2)`（整数实现为 `(N + 1) // 2`），最低有效采样数、有技能票数、精确跨度接受票数与家族支持票数均为 M，无技能共识要求 `ceil(0.8N)` 票。失败 sample 不投票，也不缩小 N。
2. 先接受精确票数达标的跨度，再对剩余重叠跨度家族匹配边界。与已接受跨度重叠的变体不再参与家族匹配。家族支持按不同 sample 计数。家族内按精确票数、最小字符区间 IoU、平均 IoU 降序，再按最早支持样本、起止位置升序选择边界；不再按词单元数或字符长度排序。最小值和平均值按其他不同边界各计一次，不按票数加权。先选一个候选，再检查 `minimum_iou + 1e-12 >= iou_threshold`，不通过即标记未解决，不再尝试次选候选。
3. 共识不足、家族未解决或最终跨度冲突时，选择最高票完整答案。完整答案以排序后的 `(start, end, text)` 集合识别；无技能空集合也是合法答案。仅在最高票并列时计算与全部有效采样的平均集合 Jaccard，仍并列则选最早 sample_id。重复答案按实际出现次数计权，空集对空集为 1。
4. 全部 sample 失败时使用来源中已完成且合法的基线；没有合法基线则输出 null 和 `technical_error`，不会把失败当作无技能。

共识可以组合不同 sample 的跨度，不要求组合曾完整出现。只有一次合法采样时也可通过完整答案投票输出。句子的全部 N 个位置至少尝试过一次后才聚合并发布最终结果；此前 prediction 为 null。每个句子的采样循环结束后聚合一次，其他句子的结果直接复用。恢复启动时根据当前断点重建输出。

仍沿用半数支持门槛：例如 N=4 时 M=2、N=6 时 M=3、N=5 时 M=3。无技能门槛和完整答案平票规则保持不变；本次只调整家族内边界度量、排序和接受门槛。若两个相互重叠的精确跨度各获 N/2 票，它们都会先通过精确门槛，随后因跨度冲突回退到完整答案投票，不改为重新做家族匹配。互不重叠的半数支持跨度则可同时接受。

字符区间 IoU 使用原句的 Python 半开字符偏移：`intersection=max(0,min(a_end,b_end)-max(a_start,b_start))`，`union=(a_end-a_start)+(b_end-b_start)-intersection`，`IoU=intersection/union`。不按字符去重，区间间的空隙不计入并集。门槛由 `--iou-threshold` / `-IouThreshold` 独立配置，允许有限数值 `(0,1]`，默认 **0.5**；这是待验证的初始值，不是旧门槛的等价换算或已验证最优值。

`project planning` 与其内部 `planning` 的 IoU 双向均为 0.5；只有这两个同票边界时按最早支持样本选择，不承诺选长或选短。IoU 衡量边界一致性，不判断语义完整性；它也不同于完整答案平票所用的跨度集合 Jaccard。共享自我标注器继续使用原覆盖率、长度排序和动态门槛配置。

计票、家族支持与平票计算属于决策逻辑，继续保留；半数标记、票数导出、候选排名导出、熵和两两 Jaccard 审计已删除。共享自我标注器仍保留其原有审计输出，采样调用不生成审计明细。

### 保存、失败与恢复

正式输出位于 `output/trf_interaction/<run-id>/`，离线预览位于 `output/trf_interaction/.previews/<run-id>/`。新运行使用 `schema_version=2`，只生成以下五个文件：

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 运行标识、版本、模型／生成／投票设置、来源路径和运行状态 |
| `input_snapshot.json` | 每句 idx、sentence、实际使用的三个 prompts（Stage 3 已补充说明）、baseline_status、baseline_prediction |
| `multi_sample_all/checkpoints.jsonl` | 每个 idx + sample_id 的当前 status、prediction、error；只保留最新状态 |
| `multi_sample_all/predictions.jsonl` | 每句 idx、sentence、最终 prediction |
| `multi_sample_all/statuses.jsonl` | 每句 idx、status、has_errors |

不再新建或更新 cohort、summary、attempts、samples、votes 和重复的 prompts 文件。原始回复、重建审计、token、耗时、调用数及历史失败记录均不保存。错误仅保留阶段、类型和消息，便于定位和重试。

恢复单位是**完整的三阶段 sample**。每个 sample 成功或失败返回后原子替换当前断点；恢复跳过成功 sample，失败或未执行 sample 从 Stage 1 重跑。同一个 sample_id 只贡献一票，尚未提交断点的 sample 可能重发。失败不阻止其他 sample 和句子。

`complete` 表示已有合法最终预测，不保证全部 sample 成功；存在失败 sample 时，逐句 `has_errors=true`，运行状态为 `completed_with_errors`，CLI 返回 1。即使基线可用也保留失败退出状态。无合法答案时为 `technical_error`。

恢复只读取当前运行目录，不访问上游来源，也不重新解析历史模型文本。输入和恢复断点各做必要的边界检查，包括样本位置、状态和已保存跨度；聚合中不重复校验这些结果。显式修改 N、IoU 门槛、温度、模型、token 上限、limit 或来源路径会报错。新 run-id 不覆盖已有目录。预览不调用模型、不读取凭据，不支持 resume。

恢复仅接受 `schema_version=2`、`skill-trf-multi-sample-v2-stage3-boundaries`、当前投票版本和完整的 checkpoints。旧整句投票 v1、旧严格多数共识 v2、旧覆盖率聚合 v3、旧采样提示词版本、schema_version=1 快照及 attempts 日志均不再兼容，也不自动转换；旧采样运行需要新建 run-id。历史目录保留原样。

### 对已有采样离线重新聚合

使用 `--reaggregate-from <采样运行目录>` / `-ReaggregateFrom`，配合新的 RunId。只读取当前版本运行的 checkpoints 中已保存的预测，按同一投票规则生成上述五个文件；源目录保持不变，不需要凭据或模型调用。旧版本来源直接拒绝，不生成目标目录。

全部 sample 位置必须至少尝试过一次，允许有失败；尚有未执行位置时应先恢复原运行。此入口不能修改 N、IoU 门槛、温度、模型或 limit；沿用来源运行冻结的门槛与提示词。目标标记 `offline_reaggregation=true`，不能 Resume 启动采样；补跑失败 sample 应恢复原运行，再新建离线聚合结果。

### 运行示例

以下命令在项目根目录运行；在线调用需要 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。

```powershell
# 每句完整采样 6 次；新运行使用跨度共识及完整答案兜底。
.\scripts\trf_interaction\run.ps1 -RunId TRF-sampling-iou-v4-n6 `
    -Variant multi_sample -Samples 6 -Temperature 0.7 -IouThreshold 0.5 `
    -TrfRun output/trf_inference/TRF-f1-1114

# 恢复时自动识别 multi_sample 模式，沿用冻结的采样次数和温度。
.\scripts\trf_interaction\run.ps1 -RunId TRF-sampling-iou-v4-n6 -Resume

# 当前版本采样离线重新聚合，不调用模型、不覆盖源运行。
.\scripts\trf_interaction\run.ps1 -RunId TRF-sampling-iou-v4-n6-revoted `
    -ReaggregateFrom output/trf_interaction/TRF-sampling-iou-v4-n6

# 离线预览一条句子、4 次采样，计划 12 次逻辑调用。
python -B .\code\trf_interaction\preview.py --run-id sampling-iou-v4-preview-n4 `
    --variant multi_sample --samples 4 --temperature 0.7 --limit 1 `
    --trf-run output/trf_inference/TRF-f1-1114

# 在线 Python 入口使用相同参数。
python -B .\code\trf_interaction\runner.py --run-id TRF-sampling-iou-v4-n5 `
    --variant multi_sample --samples 5 `
    --trf-run output/trf_inference/TRF-f1-1114

# 离线回归测试，不调用真实模型。
python -B -m pytest -p no:cacheprovider tests/test_trf_sampling.py tests/test_trf_consensus_voting.py `
    tests/test_trf_interaction.py tests/test_trf_reflection.py -q
```
