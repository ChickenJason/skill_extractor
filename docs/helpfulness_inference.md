# Helpfulness 辅助 Skill 跨度抽取流程

当前格式的 Helpfulness 基线可作为 [Helpfulness 多次采样与多轮自我反思](helpfulness_interaction.md) 的来源。`scripts/helpfulness_interaction/run.ps1` 默认从空对话独立执行 5 次三阶段，温度 0.7，复用 TRF 投票。使用 `-Variant self_reflection -ReflectionRounds R` 时，每题固定示例、伪标注和目标句，从基线回复提取最新结构化结果。每轮依次复核候选技能、重评示例、重新标注，取最后一轮结果。两种模式均支持离线预览和恢复，反思按阶段恢复，采样按 sample 恢复。离线重新聚合仅用于采样。

本分支已保存的 Stage 2 示例/伪标注/评分/理由和 Stage 3 最终标注可作为 [TRF 证据交互](trf_interaction.md) 的输入。证据组读取并冻结双方已完成的共同样本，不重新调用基线。该模块同时提供可配置次数的 `self_reflection`：全量反思只需 TRF，选择分歧范围时需要本分支的初始预测进行筛选，反思提示词不包含本分支的内容。

本文说明 `code/helpfulness_inference/` 的三阶段提示词。任务是从目标原句抽取零基、右端不包含的 Skill 字符跨度。示例答案来自自标注决策，是模型伪标注，不是人工真值。

## 阶段 0：检索示例

入口为 `code/helpfulness_inference/runner.py`，检索由 `code/demo_retrieval/` 提供。原始输入模式只需显式给出示例集和测试集两个文件。程序在 `output/context_embeddings/` 中按 JSON 文件名查找同名 `.pkl`；从 `output/self_annotator/*/` 中选择状态为 `completed`、决策的全部 idx 和句子与示例集一致、完成时间最新的一次运行。完成时间相同时按运行目录名确定顺序。`span_f1`、`span_jaccard` 的审计文件从所选运行的 `aggregated/uncertainty_audit.jsonl` 读取。找不到匹配文件时明确报错；可分别用 `-Decisions`、`-DemoEmbeddings`、`-QueryEmbeddings`、`-UncertaintyAudit` 显式覆盖。也可以读取公共检索快照。只有 `accepted` 和 `negative` 决策进入示例池；`unsolved`、`abstained` 不参与检索。

每个目标句先按向量余弦相似度取前 `--neighbors` 条（默认 50），再按自标注一致性分数、相似度和 idx 排序取前 `--examples` 条（默认 16）。一致性分数的规则由 `--ranking-rule` 指定，默认 `exact_votes`。这一步的分数只负责**检索排序**，不是模型在阶段 2 给出的 helpfulness 评分。Helpfulness 与 TRF 可读取同一份检索快照，但 Helpfulness 不使用 TRF 词表或向量。

## 阶段 1：初步识别目标句的 Skill 词

模型只看到目标句和返回格式要求。Stage 1 与 TRF 使用完全相同的技能词初判提示词，回答是 `has_skill` 和 `skills` 列表，此轮不要求复制原句或插入标签：

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List each possible skill term, or represent None with has_skill=false and skills=[]. Return only a JSON object with boolean has_skill and string-list skills. If has_skill=true, skills must be nonempty.
Target sentence: "<目标句>"
```

正例可回答 `{"has_skill":true,"skills":["SQL"]}`；无技能时回答 `{"has_skill":false,"skills":[]}`。程序检查布尔值、字符串列表及两者是否一致。若第一轮格式无效，`parsed.stage1` 保存 `validation_status=invalid` 和错误，原始回复保留，仍继续后两轮；请求失败则停止。即使本轮返回 `has_skill=false`，后两轮也继续。初判只作参考，不写最终预测。

## 阶段 2：给检索示例评帮助度

阶段 2 与阶段 1 位于同一对话，因而能看到前一轮的目标句及技能词初判。阶段 2 的新消息**不重复目标句**，也不展示示例的原始 `demo_idx`。每条例句只给句子和技能词数组：数组按接受跨度的顺序列出技能词，重复出现的词保留；负例为 `[]`。

```text
Assess how helpful each example is for extracting Skill spans from the target sentence. Use the earlier preliminary Skill-term assessment. The example answers below are model pseudo-labels and may be wrong. Score each example exactly once from 1 (least helpful) to 5 (most helpful), and give a short reason. Do not treat retrieval consistency as a helpfulness score.
Example 1:
Sentence: "SQL and SQL"
Pseudo-label: ["SQL", "SQL"]
Example 2:
Sentence: "No explicit skill"
Pseudo-label: []
Output check: Return only a JSON object with exactly one key, helpfulness. Rate example IDs 1 through 2 exactly once. Every item must have exactly these three keys in this order: {"example_id":1,"score":4,"reason":"One short sentence."}. score must be an integer from 1 to 5; reason must be one short sentence of at most 12 words. Put all explanation text inside reason, never in a key. Check the keys and IDs silently before sending.
```

实际运行按入选示例数生成编号范围，默认通常为 1–16；没有示例时提示词只要求 `{"helpfulness":[]}`。`parse_stage2()` 要求每个 `example_id` 恰好出现一次，`score` 是 1–5 的整数，`reason` 是非空字符串，且每条对象只有这三个字段。提示词把固定字段模板和自检放在示例之后，不列举禁止的字段名。格式错误会保留原始回复、记录 `format_error`，且不调用阶段 3。

## 阶段 3：把评分写在每条示例旁并抽取跨度

阶段 3 必须等待阶段 2 成功解析后才能生成。运行器保留原来的示例及顺序，根据 `example_id` 把解析后的分数和理由写进相应示例。理由作为 JSON 字符串写入，内部引号等字符会被转义。以下为动态生成的示意片段：

```text
Task: make the final Skill-span judgment for the target sentence. The Stage 1 Skill-term answer is only a preliminary reference. Reconsider it in light of the full conversation, the examples, and their helpfulness scores and reasons; make your own final judgment about which Skill spans, if any, appear in the original target sentence. The example answers are model pseudo-labels and may be wrong. Use helpfulness as guidance without a hard score cutoff. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Copy the target sentence character for character; only insert <skill> immediately before and </skill> immediately after each Skill span. Do not add, delete, repeat, normalize, or change any original word, space, letter case, or punctuation mark. The earlier Skill-term list may include an implied or expanded phrase; in slash or coordinated phrases, never repeat a shared word to complete an implied skill. Every tagged span must be exact contiguous text already present in the target sentence. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Positive format: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative format: {"annotated_sentence":"No skill here ."}. Slash example: target "Planning / Project Management skills" -> {"annotated_sentence":"<skill>Planning</skill> / <skill>Project Management</skill> skills"}. Do not output "Planning Management" because that text is absent. Spacing example: target "supervision of Ph.D ." -> {"annotated_sentence":"<skill>supervision of Ph.D</skill> ."}.
Example 1 (helpfulness=5):
Sentence: "SQL and SQL"
Pseudo-label: ["SQL", "SQL"]
Reason: "Shows SQL"
Example 2 (helpfulness=2):
Sentence: "No explicit skill"
Pseudo-label: []
Reason: "Less relevant"
Target sentence: "Use SQL"
Final check: Treat the target sentence above as immutable. Construct annotated_sentence only by inserting tags into it. Keep every original character in the same position after removing tags, including spaces before punctuation. Remove all tags and compare the result with the target sentence character for character. Return only a JSON object with exactly one field, annotated_sentence.
```

第三阶段的 1–5 分只是模型判断的参考，没有硬阈值，也不会重新筛选示例。模型可以修正 Stage 1 的判断，须返回恰好包含 `annotated_sentence` 的 JSON 对象。Helpfulness 与 TRF 共用同一单字段跨度解析器：去标签后核对原句，再由标签生成 `{"has_skill":true,"spans":[{"text":"SQL","start":4,"end":7}]}`。只有阶段 3 成功解析才产生最终 `prediction`；失败时预测为 `null`。新运行不再接受 Stage 3 的双字段回答。

## 预览、恢复与输出

在项目根目录用 PowerShell 脚本运行 `span_f1` 时，文件参数只需示例集和测试集：

```powershell
Set-Location E:\research\extractor\extractor-1030
$helpfulnessParams = @{
    RunId = "Helpfulness-self-f1-$(Get-Date -Format yyyyMMdd-HHmmss)"
    ExampleSet = "data/raw/skill_sentences.json"
    TestSet = "data/raw/skill_sentences.json"
    RankingRule = "span_f1"
}
.\scripts\helpfulness_inference\run.ps1 @helpfulnessParams
```

### 并发推理

默认一次执行一条对话。在上面的 PowerShell 命令末尾加 `-Workers 4`（Python 为 `--workers 4`）即可同时推理最多 4 条句子。参数须为正整数。每条对话仍按 Stage 1 → Stage 2 → Stage 3 执行，工作线程各自复用客户端。并发上限按单个进程计算，同时启动多个脚本时会叠加。若出现接口限流，可中断后降低并发数恢复。

```powershell
# 仅需指定原有 RunId 与 -Resume（无需重传数据路径），已完成的句子会跳过
.\scripts\helpfulness_inference\run.ps1 -RunId $helpfulnessParams.RunId -Resume -Workers 2
```

并发数不参与恢复时的参数校验，每次省略时均按 1 执行。离线预览不会启动线程池。主线程按完成顺序将每句尝试追加到 `attempts.jsonl` 并同步到磁盘。按 Ctrl+C 后停止分派新任务，并发中的请求可能要等到响应或超时。正常结束或安全中断时才按 idx 排序生成四份逐句结果和汇总，运行中请看终端或日志。使用 `-Resume` 跳过已保存的成功句子，其余句子从 Stage 1 重试。同一 Run ID 省略 `-Resume` 时会报错并保留原目录。详见[基线断点恢复](../README.md#trf-和-helpfulness-基线断点恢复)。

在线执行时，`manifest.json` 的 `performance` 记录最近一次有待执行任务的调用。包含并发上限 `workers`、在线耗时 `elapsed_seconds`、成功与失败任务数 `completed_tasks`、`failed_tasks`、每分钟处理的任务数 `tasks_per_minute`、分阶段平均请求毫秒数 `stage_latency_ms`、已知额外重试次数 `retry_count`、接口报告的 `total_tokens`。结束或安全中断时写入已提交任务的统计，恢复时单独计时，全部已完成时保留上次统计。跨次用量仍见 `summary.json` 的 `usage_all_attempts`。运行进度包含处理速度和预计剩余时间，使用 `-NoProgress` 可关闭。

### 输入与恢复

示例集和测试集路径相同时，检索会排除目标句自身。使用默认数据集时，程序选择当前格式中最新完成且完全匹配的自标注决策及其审计，并对两边使用 `skill_sentences.pkl`。终端进度和运行的 `manifest.json` 可核对实际使用的路径。固定复现实验时，建议显式指定决策或先生成公共检索快照，因为以后新增且完成的自标注运行可能成为自动选择结果。在线运行会调用 Qwen；离线检查提示词可用 `python .\code\helpfulness_inference\preview.py`，传入同样的 `--run-id`、`--example-set`、`--test-set` 和 `--ranking-rule span_f1`。

更换测试集时，需先为该文件生成同名向量；更换示例集时，还需有覆盖其全部 idx、句子的已完成自标注决策。检索入口只读取已有产物，不会自动调用向量模型或自标注模型。向量 PKL 只含 idx 和向量，当前无法核对它是否来自同名 JSON 的最新句子内容；同名文件内容改变后必须重新生成向量。自标注产物若写到 `output/self_annotator/` 以外的根目录，需显式传 `-Decisions`。

离线 `preview.py` 和新运行目录内的 `prompts/records.json` 保存阶段 1、2 的固定提示词，以及阶段 3 含 `<score from Stage 2>`、`<reason from Stage 2>` 占位符的**模板**。这份快照用于预览和 `--resume` 一致性检查，不能当作阶段 3 实际发送的提示词。恢复时还校验使用本次评分和理由渲染的模板。正文或快照变化需要新 Run ID。恢复比较允许检索浮点分数约 `1e-12` 内的数值漂移，仍严格核对示例顺序、句子、伪标注及提示词内容。

恢复时，根据本次实际示例和固定评分占位符校验动态提示词的拼接方式。对于已执行到第三阶段的请求，还会从保存的第二阶段回答重建评分和理由，核对当时发送的完整提示词。仅修改本次没有使用的无示例文案，不会阻止包含示例的运行继续。

在线运行时，`attempts.jsonl` 每次尝试会记录 `stage3_prompt`；只有到达阶段 3 时它才有实际文本。`prompts.jsonl` 的 `prompts.stage3` 取当前尝试中实际发送的文本；尚未到达阶段 3（包括阶段 1、2 失败或尚未执行）时为 `null`。`process.jsonl` 保存三轮原始响应和解析结果，`predictions.jsonl` 保存最终跨度或 `null`，`statuses.jsonl` 保存状态与错误，`summary.json` 和 `manifest.json` 保存整次运行信息。按 `--resume` 重试失败查询时，从阶段 1 重走三轮，并以最新尝试更新这些逐句结果。

[公共导出逻辑](../code/common/inference_outputs.py)在 `manifest.json` 的 `results_sha256` 中记录每份逐句结果的摘要。下游核对所用文件，并按 `published_prompt_hashes` 检查选中句子的实际提示词。若导出中断，请从原运行的 `attempts.jsonl` 恢复后再启动下游。
