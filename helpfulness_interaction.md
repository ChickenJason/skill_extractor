# Helpfulness 多次独立采样与多轮自我反思

`code/helpfulness_interaction/` 读取已有 Helpfulness 运行，支持两种模式：`multi_sample` 从空对话独立采样并投票；`self_reflection` 承接基线完整对话，追加多轮三阶段反思并取最后一轮答案。两者只支持 `scope=all`。省略 variant 仍默认为 `multi_sample`；第 1–5 节介绍采样，反思见第 6 节。

## 1. 输入与三阶段采样

新运行通过 `--helpfulness-run` 读取来源目录中的 `manifest.json`、`predictions.jsonl`、`statuses.jsonl` 和 `prompts/records.json`。要求来源使用当前 `skill-helpfulness-three-stage-v7-output-check-target-last` 提示词，且保存完整的示例、编号映射和三阶段模板。旧版或缺失提示词快照会明确报错，不自动升级。

新运行将所需输入冻结到自己的 `input_snapshot.json`：目标句、Stage 1/2 原提示词、Stage 3 模板、示例句及伪标注、示例编号、基线状态和预测。不读取来源的 assistant 回复、`process.jsonl` 或 `attempts.jsonl`，不重新检索或计算向量，也不校验未参与生成的检索评分元数据。输入快照仅保留示例的 idx、句子和伪标注。来源文件不改写。

来源检查只覆盖执行需要的字段：原提示词非空、示例句与技能词文本可用、编号映射与示例顺序一致。不重新生成提示词进行全文比对，也不复审示例的 `has_skill`、跨度坐标或跨度与例句的文本一致性。Stage 1/2 使用冻结文本；Stage 3 仍由当前生成器结合本次评分生成。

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
| `--temperature` | `-Temperature` | 仅采样：0.7，允许显式设置 0，须为有限非负数 |
| `--iou-threshold` | `-IouThreshold` | 仅采样：0.5，须为有限数且在 `(0, 1]` 内 |
| `--reflection-rounds` | `-ReflectionRounds` | 仅反思：默认追加 1 轮，允许 0 |
| `--limit` | `-Limit` | 按 idx 升序取前 N 条查询，须为正整数 |
| `--model`、`--max-tokens` | `-Model`、`-MaxTokens` | 继承来源，可覆盖；token 上限须为正整数 |
| `--resume` | `-Resume` | 使用同一 run-id 恢复 |
| `--reaggregate-from` | `-ReaggregateFrom` | 从本模块的当前版本采样运行离线重新聚合到新 run-id |
| `--no-progress` | `-NoProgress` | 关闭 stderr 进度 |

PowerShell 额外支持 `-PythonExecutable` 指定解释器。模型的其他设置、请求超时及请求重试次数继承来源；配置在创建新运行时冻结。正常完成每句需要 `3 × N` 次逻辑请求，不含客户端网络重试。

直接调用 `trf_interaction.voting`，使用版本 `skill-trf-half-consensus-fallback-v4-iou`：

1. 先做跨度共识。最低有效采样数、有技能票、精确跨度票及家族支持票使用 `M=ceil(N/2)`，无技能共识要求 `ceil(0.8N)` 票。失败 sample 不投票，不缩小 N。
2. 精确跨度优先；剩余重叠家族按精确票数、最小及平均字符 IoU、最早支持样本和位置选边界，再检查 IoU 阈值。具体算法与 [TRF 多次采样](trf_interaction.md#9-多次独立采样与答案投票) 完全一致。
3. 共识不足、家族未解决或跨度冲突时，选择最高票完整答案。平票按与全部有效采样的平均跨度集合 Jaccard，再按最早 sample_id 确定；空跨度集合也是合法答案。
4. 全部新 sample 失败时，才使用状态为 complete 且跨度合法的来源基线。没有合法基线则输出 `null`、`technical_error`。基线不参与正常投票。

来源基线失败的句子仍可重新采样，只要输入快照完整。本地 `Helpfulness-1115-f1` 的 326 条查询均可作为来源，包括原有 2 条格式失败查询。

## 3. 输出与恢复

正式输出位于 `output/helpfulness_interaction/<run-id>/`，离线预览位于 `output/helpfulness_interaction/.previews/<run-id>/`。

```text
<run-id>/
  manifest.json
  input_snapshot.json
  multi_sample_all/
    checkpoints.jsonl
    predictions.jsonl
    statuses.jsonl
```

断点每条仅含 `idx`、从 1 开始的 `sample_id`、`status`、`prediction` 和 `error`。错误仅保留阶段、类型和脱敏后的信息。不保存原始回复、评分结果、实际 Stage 3 提示词、尝试历史或 token 统计；示例、模板等固定输入只在快照保存一份。

每个 sample 返回后原子替换断点文件。句子的全部 N 个位置至少尝试一次后才聚合并发布预测，此前预测为 `null`。最终状态文件包含 `idx`、`status` 和 `has_errors`；即使凭有效票或基线得到了答案，只要存在失败 sample，整次运行仍为 `completed_with_errors`，CLI 返回非零退出码。

恢复只读取本次运行自己的 manifest、输入快照和断点，不再访问来源。成功 sample 不重发；失败或未执行的 sample 从 Stage 1 重跑，覆盖原位置而不追加票数。重试某句时，其最终预测暂置 `null`。断点已提交而预测未更新时，恢复可重建预测；远端已返回但断点尚未提交时，该 sample 可能重发。

提示词版本在运行入口依据 manifest 检查：新建时检查来源 manifest，恢复或重新聚合时检查本次运行的 manifest。逐句版本字段只作为来源信息，不在每个 sample、逐句快照或 Stage 3 构造时重复核对。原 Helpfulness 基线的审计模式仍保留 Stage 1 解析和版本兼容性检查。

恢复保留采样、解析及投票版本检查，以及示例映射、断点完整性和显式参数一致性检查；不比较冻结模板与当前生成器的全文。错误详情按 TRF 的方式读取已有字段，缺失或不完整不会阻断重试；成功或未执行 sample 的旧错误信息忽略。缺少凭据的 prepared 运行可以恢复；全部采样已成功时无需凭据。预览不接受恢复或重新聚合，也不能升级为正式运行。离线重新聚合要求全部位置已尝试，禁止修改参数或继续在线采样。

当前采样版本为 `skill-helpfulness-multi-sample-v1`。本模块与 TRF 采样目录不能互相恢复或作为重新聚合来源。

## 4. 运行示例

以下命令在项目根目录执行。在线采样需要 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`；预览与离线聚合不需要凭据。

先离线预览一条输入：

```powershell
python -B .\code\helpfulness_interaction\preview.py `
    --run-id helpfulness-sampling-preview --limit 1 --samples 5 `
    --helpfulness-run output/helpfulness_inference/Helpfulness-1115-f1
```

正式多次采样：

```powershell
.\scripts\helpfulness_interaction\run.ps1 `
    -RunId Helpfulness-sampling-n5 `
    -HelpfulnessRun output/helpfulness_inference/Helpfulness-1115-f1 `
    -Samples 5 -Temperature 0.7 -IouThreshold 0.5
```

省略 `-Samples`、`-Temperature`、`-IouThreshold` 时与上述设置相同。小批量运行可加 `-Limit 1`。Python 在线入口为 `code/helpfulness_interaction/runner.py`，使用参数表中的对应参数。

恢复同一正式运行，不需要重复提供来源或配置：

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId Helpfulness-sampling-n5 -Resume
```

离线重新聚合到新运行，不修改原目录：

```powershell
.\scripts\helpfulness_interaction\run.ps1 `
    -RunId Helpfulness-sampling-n5-revoted `
    -ReaggregateFrom output/helpfulness_interaction/Helpfulness-sampling-n5
```

## 5. 离线验证

```powershell
python -B -m pytest -p no:cacheprovider tests/test_helpfulness_sampling.py tests/test_helpfulness_reflection.py tests/test_demo_helpfulness.py tests/test_trf_sampling.py tests/test_trf_reflection.py tests/test_trf_consensus_voting.py tests/test_trf_iou.py -q
```

测试使用临时运行目录与 fake client，覆盖独立对话、动态评分与理由、解析失败、共识投票、基线回退、断点中断和恢复、来源冻结、版本与参数冲突、PowerShell 参数传递及原基线回归；同时验证采样不解析 Stage 1、不全文比对模板、不复审示例坐标，且缺失错误详情时可恢复。不调用真实模型。

## 6. 多轮自我反思

使用 `--variant self_reflection` / `-Variant self_reflection`。`--reflection-rounds R` / `-ReflectionRounds R` 表示在原始三阶段基线之后额外执行 R 轮完整三阶段，默认 1，允许非负整数。反思的温度、模型及请求配置继承来源；可以覆盖 `Model`、`MaxTokens`。`Samples`、`Temperature`、`IouThreshold` 和 `ReaggregateFrom` 只适用于多次采样，不用于反思。

### 来源与每轮行为

新运行读取来源 manifest、predictions 和 statuses。R 大于 0 且选中已完成查询时，另外读取 `prompts.jsonl` 中的**实际提示词**与 `process.jsonl` 中的成功回复和示例。尤其是初始 Stage 3，必须使用来源实际发送的评分提示词，不能使用 `prompts/records.json` 中的占位模板。多次采样输出未保存原始对话，不能作为反思来源。

自我反思不限制来源提示词版本；旧版本或没有版本标签的来源，只要所需对话和示例字段完整即可使用，不进行旧数据格式转换。多次采样仍要求当前 v7 来源，版本检查和投票规则保持不变。

`--limit` 先按 idx 升序取前 N 条，再依据来源状态决定是否反思。只对 complete 查询追加调用；其他查询标记 `skipped_source_invalid`，保留其来源预测。缺少已完成查询所需的原始对话会报错，不重新请求基线。本地 `Helpfulness-1115-f1` 中 324 条可反思，另外 2 条格式失败查询跳过。

```text
初始：Stage 1 → Stage 2 → Stage 3       来源的六条实际消息
第 1 轮：Stage 1 → Stage 2 → Stage 3    携带初始历史，累积到十二条消息
第 2 轮：Stage 1 → Stage 2 → Stage 3    携带全部成功历史，累积到十八条消息
……
```

每句的请求消息长度依次为 7、9、11、13……；不同句子不共享对话。每个新增提示词只保留轮次说明、阶段复核任务、必要示例、一次输出格式要求和目标句，不拼接原始长提示词，也不加入 TRF 专用边界说明。

| 阶段 | 本轮任务与处理 |
| --- | --- |
| Stage 1 | 复核遗漏和误判的技能词；仅保存回复文本，不解析 JSON。 |
| Stage 2 | 根据本轮初判，对原有全部示例重新给出 1–5 分和简短理由；使用现有评分解析器，无示例时要求空数组。 |
| Stage 3 | 将本轮评分和理由写入对应示例，复核技能和跨度边界；用公共跨度解析器处理单字段 `annotated_sentence`。 |

示例顺序及伪标注固定，不重新检索或按分数过滤；重复技能词保留，理由使用 JSON 转义。Stage 2 和 Stage 3 仅在新回复到达时解析一次，原始基线及已成功阶段的回复不重复解析。

最终预测只取第 R 轮 Stage 3，即使中间答案相同也继续指定轮数。不投票或选择最佳轮次。中途请求失败、评分格式错误或跨度错误时，停止该句后续阶段，最终预测为 `null`，不回退到基线或上一轮；其他句子继续执行。R=0 直接导出基线，不读取对话或示例、不请求模型。

### 反思断点

根目录仍只保存 `manifest.json` 和 `input_snapshot.json`，组目录为 `self_reflection_all/`，其中只保存 `checkpoints.jsonl`、`predictions.jsonl` 和 `statuses.jsonl`。

输入快照保存初始六条消息、目标句、基线、示例句及技能词、各轮静态反思提示词。Stage 3 保存静态前后文，待本轮 Stage 2 成功后插入评分示例。

每句断点只包含 `idx`、成功回复列表 `responses`、已生成的实际 `stage3_prompts`、当前 `status`、`error` 和最终 `prediction`。Stage 2 成功时，将其回复和生成后的 Stage 3 提示词一起原子提交；这些实际提示词用于重建完整历史，恢复时无需重新解析评分或重建已生成的 Stage 3。

每个阶段先提交断点，再更新预测及状态文件。失败回复不进入历史。恢复时以成功回复数量确定下一个阶段，跳过已提交阶段；断点已写入但预测未更新时直接重建输出。远端已返回但断点未写入时，该阶段可能重发。恢复只读取本次运行产物，来源删除后仍可继续。

自我反思新运行不再记录格式、提示词、解析器版本标签，恢复时也不检查这些版本；已有 manifest 中的版本字段忽略，直接使用冻结输入和断点所需字段，不进行版本迁移。运行编号、禁止预览恢复及显式模式冲突由公共入口处理一次，运行器检查其余显式执行参数是否冲突。断点只核对查询及阶段位置对应、恢复所需文本存在；不再重复检查初始历史是否恰好六条，不全文比对提示词，不复审示例坐标、上游预测或错误详情。缺失、不完整的错误详情不阻断重试。不生成逐轮预测、尝试历史、审核统计或成本文件。

存在反思失败时状态为 `completed_with_errors`，CLI 返回非零；全部成功、仅跳过来源无效项或零轮运行可正常结束。零轮、无待执行阶段及离线预览不读取凭据。预览入口不接受 `--resume`；正式恢复只读取正式目录，不再额外根据 manifest 的 `preview` 状态拒绝执行。

### 反思命令

在项目根目录执行，正式运行仍使用现有凭据环境变量：

```powershell
.\scripts\helpfulness_interaction\run.ps1 `
    -RunId Helpfulness-reflection-r3 -Variant self_reflection `
    -HelpfulnessRun output/helpfulness_inference/Helpfulness-1115-f1 `
    -ReflectionRounds 3
```

离线预览一条、两轮反思：

```powershell
python -B .\code\helpfulness_interaction\preview.py `
    --run-id helpfulness-reflection-preview --variant self_reflection `
    --helpfulness-run output/helpfulness_inference/Helpfulness-1115-f1 `
    --reflection-rounds 2 --limit 1
```

恢复时自动识别模式，无需重复 variant 或来源；零轮导出不需要凭据：

```powershell
.\scripts\helpfulness_interaction\run.ps1 -RunId Helpfulness-reflection-r3 -Resume

.\scripts\helpfulness_interaction\run.ps1 `
    -RunId Helpfulness-reflection-r0 -Variant self_reflection `
    -HelpfulnessRun output/helpfulness_inference/Helpfulness-1115-f1 -ReflectionRounds 0
```
