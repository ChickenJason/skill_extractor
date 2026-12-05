# Skill Sentence Self-Annotator

本项目包含技能句子自我标注器，以及基于其决策的 TRF 与 Helpfulness 辅助 Skill 跨度抽取。自我标注器对每条句子进行五次独立模型采样，解析 `<skill>...</skill>` 字符跨度并聚合共识。

```text
句子、向量、自标注决策 → 公共示例检索（50 条近邻 → 16 条示例）
                                      ├─ TRF：示例匹配 TRF → 三轮 Skill 抽取
                                      └─ Helpfulness：示例伪标注与帮助度 → 三轮 Skill 抽取
```

公共检索可先离线保存一次快照，再由两个分支读取同一批示例。详见 [公共检索](demo_retrieval.md)、[TRF 流程](TRF.md) 和 [Helpfulness 流程](helpfulness.md)。

已有结果可继续用于 [TRF 证据交互与多轮自我反思](trf_interaction.md)：`evidence` 接收 Helpfulness 示例证据，`evidence_answer` 额外接收其候选答案，`self_reflection` 携带完整 TRF 历史重复执行三个 Stage。`--reflection-rounds` 控制额外反思轮数（默认 1，允许 0），每个 Stage 保存最小当前断点，支持逐 Stage 恢复；只输出最终预测和状态，不再生成逐轮审计或成本统计。反思提示词保留阶段复核指令、明确输出要求和一次目标句，Stage 2 继续使用原有示例及 TRF。单独全量反思只需 TRF 来源；证据模式和分歧范围需要 Helpfulness。在线入口为 `scripts/trf_interaction/run.ps1`，离线入口为 `code/trf_interaction/preview.py`。反思当前提示词版本为 `skill-trf-interaction-v6-boundary-guidance`，每轮 Stage 3 使用同一边界说明。恢复检查提示词版本并沿用冻结文本，只支持当前版本的 checkpoints.jsonl；旧运行需要新建 run-id。

同一入口提供 `-Variant multi_sample -Samples N`：每条句子独立执行 N 次完整 TRF 三阶段流程。N 为任意正整数，默认 5；温度默认 0.7，可用 `-Temperature` 调整。最终采用跨度共识，相关支持门槛统一为 `M=ceil(N/2)`；家族边界改用对称字符区间 IoU，固定门槛由 `-IouThreshold` / `--iou-threshold` 配置，默认 0.5。候选按精确票数、最小 IoU、平均 IoU 降序，最早支持样本和起止位置升序选择，不再按长度偏向短跨度。共识不足或跨度冲突时使用最高票完整答案，平票按平均跨度集合 Jaccard、最早 sample_id 决胜。全部采样失败时使用合法 TRF 基线。运行只保存冻结输入、配置、每个 sample 的当前断点及最终预测和状态，不再导出尝试历史、票数明细、半数标记和成本统计。恢复跳过成功 sample，失败或未执行 sample 从 Stage 1 重跑。仅支持当前 `skill-trf-half-consensus-fallback-v4-iou` 运行的恢复；`-ReaggregateFrom <当前版本采样运行目录> -RunId <新ID>` 可离线重新聚合。新采样版本为 `skill-trf-multi-sample-v2-stage3-boundaries`：创建运行时给来源 Stage 3 补充一次共用说明，实际提示词冻结到当前快照，来源文件不变，恢复不再拼接说明。旧采样版本（含 v3 覆盖率聚合）、旧快照和 attempts 日志均不兼容，需新建运行。原有 `-Variant all` 仍仅运行原来的六个实验组。完整说明见 [多次独立采样与答案投票](trf_interaction.md#9-多次独立采样与答案投票)。

Helpfulness 也可从已有结果启动 [多次采样与多轮自我反思](helpfulness_interaction.md)。`scripts/helpfulness_interaction/run.ps1 -RunId <新ID> -HelpfulnessRun <来源目录>` 默认执行 5 次独立三阶段对话、温度 0.7，复用 TRF 投票，采样来源仍须为当前 v7；增加 `-Variant self_reflection -ReflectionRounds R` 则承接基线完整历史，追加 R 轮三阶段反思并取最后一轮结果。每轮重新评分和动态生成 Stage 3，反思不限制来源版本、不检查运行版本标签，支持逐阶段恢复；采样保留原有版本约束、sample 级恢复及离线重新聚合。

## 目录

- `code/self_annotator/`：标注、解析、聚合、选择、验证与离线重聚合。
- `code/embedding/`：单条文本、句子数据集和 TRF 词的向量化。
- `code/demo_retrieval/`：独立的示例加载、评分、50→16 检索与快照。
- `code/trf_inference/`、`code/helpfulness_inference/`：两个 Skill 跨度推理分支及离线提示词预览。
- `code/helpfulness_interaction/`：固定示例的 Helpfulness 多次采样、多轮反思、断点恢复及采样离线重新聚合。
- `code/common/`：标注器所需的文件、哈希和 Qwen 聊天客户端。
- `config/`：Qwen、GPT-6 Luna、GPT-6 Sol 三份自我标注配置，温度均为 0.7；默认使用 `self_annotator_qwen.json`。通过 `scripts/self_annotator/run.ps1` 的 `-ConfigPath` 切换，详见 [自我标注器说明](code/self_annotator/README.md)。
- `data/raw/skill_sentences.json`：默认输入，326 条句子。
- `data/raw/synthetic_jd_sentences_100.json`：可选输入，100 条句子。
- `data/raw/synthetic_jd_sentences_100_subtle.json`：另一个独立的 100 条英文岗位句子测试集，表达更含蓄，仅含 `idx` 和 `sentence`，没有人工标签。
- `output/self_annotator/self-annotator-0921/`：已完成的 326 条历史运行，包含原始响应、审计、标注、日志和 manifest。

按“总体流程—全局参数—各阶段输入、处理、输出”整理的说明见 [自我标注流程梳理](自我标注.md)；更细的算法说明见 [自我标注器流程](自我标注器流程.md) 和 [模块说明](code/self_annotator/README.md)。

## 环境与运行

使用 Python 3.10；在线调用需要 `openai>=2,<3`。可创建本地环境：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "openai>=2,<3"
```

在线运行前设置 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL` 环境变量。以 100 条输入为例：

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId synthetic100-self-v1 `
  -Input .\data\raw\synthetic_jd_sentences_100.json `
  -PythonExecutable .\.venv\Scripts\python.exe
```

新的运行 ID 不得覆盖现有目录。中断后可用同一 ID 加 `-Resume`。不调用模型的历史重聚合使用 `-ReaggregateFrom`，详见模块说明。

离线检查、测试和已有运行验证：

```powershell
.\scripts\run-tests.ps1 -PythonExecutable .\.venv\Scripts\python.exe
```

历史运行的 `manifest.json` 记录了当时原项目的绝对路径。这些路径作为来源记录原样保留；副本的只读验证和离线重聚合读取本目录中的运行文件。

## 句子向量化

`code/embedding/context_embedding.py` 提供 `embed_text(text)` 和 `embed_texts(texts)`，调用 `qwen3.7-text-embedding` 生成 1536 维向量。批量输入每次最多 20 条。使用已有的 `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL` 环境变量和 `openai` 依赖。

运行以下命令，将 `idx`、`sentence` JSON 数组转换为按 `idx` 升序插入的向量 PKL：

```powershell
python .\code\embedding\embed_sentences.py --input .\data\raw\skill_sentences.json
```

默认输出为 `output/context_embeddings/skill_sentences.pkl`，可用 `--output` 指定其他 `.pkl` 路径。文件内容是按 `idx` 升序插入的 `{idx: embedding}` 字典，不含原句。输入不完整或接口调用失败时不会写入部分结果。此前生成的 JSONL 文件保留原样。

较含蓄的岗位句子目前只有原始 JSON。将其用于 TRF 推理前，需先生成同名向量文件：

```powershell
python .\code\embedding\embed_sentences.py --input .\data\raw\synthetic_jd_sentences_100_subtle.json
```

该命令会在线调用 embedding 模型，默认写入 `output/context_embeddings/synthetic_jd_sentences_100_subtle.pkl`。

TRF 词向量化默认读取 `output/TRF/self-annotator-0921/trf.json`：

```powershell
python .\code\embedding\embed_trfs.py --input .\output\TRF\self-annotator-0921\trf.json
```

默认输出为 `output/context_embeddings/self-annotator-0921_trf.pkl`，文件内容是按 TRF 排名插入的 `{word: embedding}` 字典。两个批量脚本都只写入 PKL；读取自己生成的文件可使用 `pickle.load()`。

## 技能词 TRF 提取

`code/extract_trf.py` 使用自我标注器 `selected/decisions.jsonl` 中的已接受技能跨度，计算候选词的词频比例、与技能标签的互信息，以及正向提升率 `lift = P(含技能|词出现) / P(含技能)`。仅保留 `lift > 1` 且至少出现在 2 个含技能句子中的候选词，再按互信息排序。未解决和弃权的句子不参与计算。默认保留 40 个词；不额外过滤停用词。

```powershell
python .\code\extract_trf.py
```

默认读取 `data/raw/skill_sentences.json` 和历史运行 `self-annotator-0921` 的决策，写入 `output/TRF/self-annotator-0921/trf.json`。可用 `--run-id`、`--input`、`--rho`、`--num-per-domain`、`--min-positive-documents`、`--output` 修改运行和参数。词按空格切分，统一小写并去除两端标点后统计。

## 一次检索，两个分支复用

以下命令均在项目根目录执行。检索和预览完全离线；`--retrieval-input` 模式只需另给测试集，TRF 还需词表与 TRF 向量。快照对完整测试集的 idx 和句子逐条校验；显式传入冲突的检索参数会报错。

Helpfulness 原始输入现在只需示例集和测试集两个文件路径。向量按 JSON 文件名在 `output/context_embeddings/` 下查找；决策自动取与示例集全部 idx、句子匹配的最新完成自标注运行，跨度审计取该运行的 `aggregated/uncertainty_audit.jsonl`。可显式覆盖这些路径。PowerShell 示例及选择规则见 [Helpfulness 流程](helpfulness.md)。TRF 原始输入参数保持原约定。

Helpfulness 新运行的 Stage 1 与 TRF 共用技能词初判提示词，回答如 `{"has_skill":true,"skills":["SQL"]}`；Stage 2 仍逐条评估示例帮助度，TRF 的 Stage 2 仍推断目标 TRF。Helpfulness 的 Stage 2 在示例之后给出固定字段模板与编号自检，Stage 3 在示例之后重列目标原句和字符核对要求。Helpfulness 与 TRF 的 Stage 3 都只返回 `{"annotated_sentence":"Use <skill>SQL</skill> ."}`，共用单字段跨度解析。Stage 1 只作参考，最终预测只来自 Stage 3。新运行的 Helpfulness 提示词版本为 v7，TRF 为 v4；旧运行均不支持 `--resume`，须使用新 run-id。旧版本在 `output/` 下的独立提示词文件已清除，旧 Helpfulness 尝试记录中的 Stage 3 提示词字段也已移除；其他结果和原始响应保留。

```powershell
python .\code\demo_retrieval\runner.py --retrieval-id skill-shared-1106 `
  --example-set data/raw/skill_sentences.json `
  --test-set data/raw/synthetic_jd_sentences_100.json `
  --decisions output/self_annotator/extractor-1031/selected/decisions.jsonl

$shared = @("--retrieval-input", "output/demo_retrieval/skill-shared-1106", `
  "--test-set", "data/raw/synthetic_jd_sentences_100.json")
python .\code\helpfulness_inference\preview.py --run-id helpfulness-preview @shared --limit 1
python .\code\trf_inference\preview.py --run-id trf-preview @shared `
  --trf-input output/TRF/extractor-1031/trf.json `
  --trf-embeddings output/context_embeddings/extractor-1031_trf.pkl --limit 1
```

在线单条验证需设置 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`，分别运行两个分支的 `runner.py --run-id <新 ID> @shared --limit 1`；TRF 同时传上面的 `--trf-input`、`--trf-embeddings`。不要将无人工真值数据上的预测数或与伪标签的一致率称为准确率或 F1。

## TRF 辅助技能跨度抽取

各阶段的输入、处理与输出及计算例子见 [TRF 处理流程](TRF.md)。

`code/trf_inference/runner.py` 将相近的 TRF 推理机制适配到 **Skill** 跨度抽取；这不是对原论文 WikiGold 指标的复现。`runner.py` 负责输入、检索、进度与落盘，`code/trf_inference/AskQwen_trf.py` 负责三轮模型对话；后者是供运行器导入的模块，不单独作为 CLI 使用。原始输入模式**不预设数据路径**：必须提供示例集 `--example-set`、测试集 `--test-set`、自我标注决策 `--decisions`、TRF 词表 `--trf-input` 和 TRF 向量 `--trf-embeddings`；快照模式改为 `--retrieval-input`、`--test-set` 和两项 TRF 文件。示例集只使用 `accepted` 与 `negative` 决策；查询文件中的人工标签即使存在也会在加载时丢弃。

示例集和测试集的句子向量会自动从项目的 `output/context_embeddings/` 查找：输入 `.../skill_sentences.json` 对应 `output/context_embeddings/skill_sentences.pkl`，不受 JSON 所在目录影响。找不到同名 `.pkl` 时会报出预期路径；特殊文件名可分别用 `--demo-embeddings`、`--query-embeddings` 显式覆盖。最终解析出的输入与向量文件路径会写入运行的 `manifest.json`；TRF 推理不计算或校验 SHA-256。

以下命令在项目根目录运行，使用当前已有文件。先设置公共输入参数：

```powershell
$trfInputs = @(
  "--example-set", "data/raw/skill_sentences.json",
  "--test-set", "data/raw/synthetic_jd_sentences_100.json",
  "--decisions", "output/self_annotator/extractor-1031/selected/decisions.jsonl",
  "--trf-input", "output/TRF/extractor-1031/trf.json",
  "--trf-embeddings", "output/context_embeddings/extractor-1031_trf.pkl"
)
```

在线冒烟测试需要先设置 `DASHSCOPE_API_KEY` 与 `DASHSCOPE_BASE_URL`，然后选择运行 ID：

```powershell
python .\code\trf_inference\runner.py --run-id "trf-inline-smoke-$(Get-Date -Format yyyyMMdd-HHmmss)" @trfInputs --limit 1
```

也可以使用 `scripts/trf_inference/run.ps1`，传入 `-ExampleSet`、`-TestSet`、`-Decisions`、`-TrfInput`、`-TrfEmbeddings` 和 `-RunId`。旧参数名 `--demo-input`/`--query-input`（PowerShell 中 `-DemoInput`/`-QueryInput`）仍是示例集/测试集参数的别名。`--neighbors`、`--examples`、`--trf-top-k` 默认分别为 50、16、5；还可指定 `--limit`、`--model` 和 `--resume`。不带 `--resume` 再次使用同一 run-id 会全量重跑并覆盖该运行的旧生成文件；带 `--resume` 则仅补跑未完成项。

运行时默认在 stderr 显示输入校验、提示词生成计数，以及在线推理每条查询的 Stage 1/2/3 和结果；最终 JSON 摘要仍输出到 stdout。自动化脚本可传 `--no-progress`（PowerShell 为 `-NoProgress`）关闭进度。

`code/demo_retrieval/ranking.py` 独立负责示例检索和评分，`code/trf_inference/ranking.py` 保留旧导入兼容：先按句子向量余弦相似度取前 `--neighbors` 条（默认 50），再按 `--ranking-rule` 的分数降序、相似度降序、idx 升序取 `--examples` 条（默认 16）。三种规则是：`exact_votes`（默认；正例取已接受跨度 `exact_votes` 的平均值，负例取 `no_skill_votes`）、`span_f1`（逐次标注的完整跨度集合与最终保留集合的 F1 平均值）、`span_jaccard`（对应的 Jaccard 平均值）。后两种把无效回答计 0，需读取自标注运行的 `aggregated/uncertainty_audit.jsonl`；默认从 `--decisions` 的同一运行目录自动寻找，也可用 `--uncertainty-audit` 指定，PowerShell 参数为 `-RankingRule`、`-UncertaintyAudit`。与查询属于同一数据集或 idx/句子完全相同的示例会被排除。每条入选示例再与全部 TRF 向量比较，选出最相近的 top-k TRF。Stage 2 仅向模型展示示例句子和 TRF，不提供任何示例的人工标签或自标注结果。

例如，使用 `extractor-1031` 决策时可在命令末尾加 `--ranking-rule span_f1` 或 `--ranking-rule span_jaccard`。评分方式、分数来源及审计文件路径会写入运行产物；旧排序版本的运行快照不能用新代码 `--resume`，可去掉 `--resume`，使用同一 run-id 全量重跑。

三个阶段在每条查询的独立对话中顺序执行，分别生成可能的技能词、目标 TRF 和最终 Skill 跨度。当前提示词版本为 `skill-trf-three-stage-v4-boundary-guidance`，旧版本推理需新建 run-id。Stage 3 共用说明要求结合上下文和 TRF 辅助线索，保留技能对象、领域、工具或方法的必要限定，排除仅描述经验、程度或任职要求的外围措辞；TRF 不是已验证的边界。Stage 3 要求模型只返回 `{"annotated_sentence":"Use <skill>SQL</skill> ."}`：复制完整原句，并仅在 Skill 两端插入标记；无技能时返回未加标记的完整原句。程序严格核对去掉标记后与原句逐字符一致，再生成最终 `prediction` 的 `has_skill` 和 `spans`；`start`、`end` 是 Python 字符串的零基半开偏移。输入原句含字面量 `<skill>` 或 `</skill>` 时会在调用前报错。标记格式错误、原句被删改以及请求失败会保留原始响应和错误状态，预测保持 `null`。

运行产物位于 `output/trf_inference/<run-id>/`。新运行的逐句结果分为四个 JSONL 文件，每行对应同一 `idx`，按 idx 升序排列：

| 文件 | 每行字段 |
| --- | --- |
| `predictions.jsonl` | `idx`、`sentence`、最终 `prediction` |
| `prompts.jsonl` | `idx`、三轮 `prompts` |
| `statuses.jsonl` | `idx`、`status`、`error` |
| `process.jsonl` | `idx`、`prompt_version`、`retrieval`、三轮原始 `responses`、`parsed`、调用 `created_at` |

尚未调用模型的查询状态为 `pending`、`prediction` 为 `null`；失败记录的预测也为 `null`，原始错误响应仍在 `process.jsonl`。新运行不生成综合 `results.jsonl`。内部 `prompts/records.json` 保留完整提示词与检索快照以便恢复运行，`attempts.jsonl` 追加每次在线尝试；`summary.json` 与 `manifest.json` 保存状态、输入路径、模型配置及所有尝试的用量。重新运行同一 run-id 时，程序会先准备输入、提示词和凭据，再清理该运行的旧生成文件并全量推理。`--resume` 只接受当前提示词版本，并比较提示词快照及影响推理的参数；匹配时跳过完成项，并从 Stage 1 重试失败项。旧版本报错时请用新的 run-id，保留旧产物供查看。历史预览目录不会被新运行使用或清理。

`TRF-1101` 已按此格式离线导出 100 条记录。下列命令可重复核验；它不调用模型，保留原始 `results.jsonl`、`attempts.jsonl` 和 manifest：

```powershell
python .\code\trf_inference\export_run.py --run-id TRF-1101
```
