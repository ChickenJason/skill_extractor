# Skill Sentence Self-Annotator

本项目包含技能句子自我标注器，以及基于其决策的 TRF 与 Helpfulness 辅助 Skill 跨度抽取。自我标注器对每条句子进行五次独立模型采样，解析 `<skill>...</skill>` 字符跨度并聚合共识。

```text
句子、向量、自标注决策 → 公共示例检索（50 条近邻 → 16 条示例）
                                      ├─ TRF：示例匹配 TRF → 三轮 Skill 抽取
                                      └─ Helpfulness：示例伪标注与帮助度 → 三轮 Skill 抽取
```

公共检索可先离线保存一次快照，再由两个分支读取同一批示例。详见 [公共检索](docs/demo_retrieval.md)、[TRF 流程](docs/trf_inference.md) 和 [Helpfulness 流程](docs/helpfulness_inference.md)。

## 文档导航

| 模块 | 说明文档 |
| --- | --- |
| 自我标注 | [自我标注器流程、投票规则与运行示例](docs/self_annotator.md) |
| 公共示例检索 | [示例排序、伪标注与检索快照](docs/demo_retrieval.md) |
| TRF | [基线推理](docs/trf_inference.md) · [自我反思与多次独立采样](docs/trf_interaction.md) · [证据交互与混合实验](docs/trf_interaction.md#证据交互与混合实验) |
| Helpfulness | [基线推理](docs/helpfulness_inference.md) · [自我反思与多次独立采样](docs/helpfulness_interaction.md) |
| 双向交互 | [TRF 与 Helpfulness 如何交换答案、逐轮复核和恢复运行](docs/bidirectional_interaction.md) |
| 交互流程图 | [自我反思、双向交互与多次采样](docs/interaction_flowcharts.md) |
| Fusion Agent | [双专家预测与最终技能边界](docs/fusion_agent.md) |

## 新建与恢复实验

历史实验（包括 1215）留在原目录归档。恢复运行仍要求当前格式的清单。历史自标注决策和审计满足[公共检索输入要求](docs/demo_retrieval.md#直接检索的输入与校验)时可重新用于检索。旧格式的 TRF 词表和检索快照需重新生成。原始句子和与输入完全匹配的向量 PKL 可以继续使用。

1. 用新 Run ID 和输入文件路径生成自标注决策。示例命令为 `.\scripts\self_annotator\run.ps1 -RunId skill-annotations -InputPath .\data\raw\skill_sentences.json`。
2. 需要 TRF 时，从这次决策提取词表。生成检索快照后，分别创建 `trf-baseline` 和 `helpfulness-baseline`，再启动采样、反思、双向交互或汇聚。示例中的运行名可以替换。
3. 使用原 Run ID 加 `-Resume` 继续运行。Helpfulness 基线和独立采样复用保存的三段提示词。若旧快照的第三段含评分占位符，待执行的对话改用当前精简提示词，已完成记录保持不变。双向交互进入新一轮时，根据上一轮双方的预测生成工作区。

`manifest.json` 通过 `mode` 标识运行类型，单分支推理和交互另有 `branch`。续跑时不重新生成提示词来核对模板，也不比较提示词摘要。详见[运行校验](code/common/run_contract.py)。自我标注的模板选择见[自标注配置](code/self_annotator/README.md#配置与提示词)。

### 断点与结果的完整性

- 当前运行格式要求清单和断点配套使用。缺少当前结构标识或必要摘要的旧运行只作归档。请用新 Run ID 重新生成需要的上游结果，不要手工补字段或从其他目录复制单个文件。
- `config_sha256` 涵盖运行身份、输入数据和相关配置。新运行的 `input_sha256` 只覆盖输入数据，不包含提示词文本。正式断点和增量日志中的 `checkpoint_sha256` 校验运行归属、分组和整条记录。执行耗时及并发数不影响归属。
- `checkpoint_progress` 记录上次发布时各组的进度。恢复时先在内存中回放已完整保存的增量记录，允许进度领先清单。若回放后仍有已完成的句子、采样位置或阶段丢失，程序会在修复文件和请求模型前停止。先检查同一运行的完整备份，无法恢复时请用新 Run ID。
- 下游直接读取基线保存的提示词，不比对其文本或当前模板。修改模板不会自动更新已保存的提示词。若希望整批数据使用同一套新模板，请新建运行。
- 交互、反思和采样按清单的 `results_sha256` 校验实际读取的预测、状态和过程文件。单个文件内容或记录顺序不符时，先在来源运行检查断点。若只有导出文件丢失或损坏，可在该运行用 `-Resume` 重新发布。若断点或冻结的输入数据不符，停止续跑，保留原目录，使用新 Run ID。
- Fusion Agent 新建和预览时直接读取上游清单、预测和状态，检查文件格式、编号对齐及跨度等内容，不核对上游的配置摘要和结果摘要。恢复时仍校验 Fusion 自己的配置、输入快照和断点。
- 离线重聚合沿用已保存的样本，写入新目录，不请求模型。离线采样结果不能作为在线采样断点。

### 并发与增量保存

TRF 和 Helpfulness 的基线推理、多次采样、独立自我反思、双向交互以及 Fusion 汇聚均支持 `-Workers 4`（Python 为 `--workers 4`）。此时每个进程最多同时发出 4 个模型请求，默认串行，恢复时可以调整并发数。运行速度和请求耗时见 `manifest.json` 的 `performance`。

交互脚本用 `-Variant self_reflection -Workers 4` 开启[TRF 并发反思](docs/trf_interaction.md#42-并发运行)或 [Helpfulness 并发反思](docs/helpfulness_interaction.md#42-并发运行)。不同句子可以并行，每个任务按轮次、阶段依次执行，每阶段保存断点。多次采样用 `-Variant multi_sample`，同一句的不同采样也可以并行。TRF 证据模式和 `-Variant all` 混合实验保持串行。

**中途迁移或备份实验时，请保留整个运行目录。** 自我反思每个阶段、独立采样每个 sample 返回后，都会把结果追加到运行根目录的 `checkpoint_updates.jsonl` 并同步到磁盘。使用原 `-RunId` 加 `-Resume` 先合并日志，再补未成功的任务。执行中可看终端或增量日志，完整结果在结束、可安全保存的中断或恢复时刷新。详见[断点恢复](docs/trf_interaction.md#5-保存与恢复)。

[TRF 自我反思与多次独立采样](docs/trf_interaction.md) 共用在线入口 `scripts/trf_interaction/run.ps1` 和离线预览入口 `code/trf_interaction/preview.py`。只用 TRF 基线时，明确指定 `-Variant self_reflection` 或 `-Variant multi_sample`。筛选分歧句还需提供 Helpfulness 基线。省略 `-Variant` 会启动[混合实验](docs/trf_interaction.md#证据交互与混合实验)，包含 `evidence`、`evidence_answer` 和 `self_reflection`。

两个分支的自我反思都按每题固定前缀、各阶段最新有效结果、当前任务发送三条消息。`--reflection-rounds` 默认追加 1 轮，设为 0 时沿用基线。每轮执行三个阶段，最终取最后一轮标注。初判格式无效时保留此前有效初判，Stage 2 或 3 格式错误时保存断点，`--resume` 从失败阶段继续。

使用 `-Variant multi_sample -Samples N` 时，每条句子独立执行 N 次完整 TRF 三阶段流程。N 为任意正整数，默认 5。温度默认 0.7，可用 `-Temperature` 调整。TRF、Helpfulness 和自我标注器使用同一套[共识规则](docs/self_annotator.md#16-存在性投票与跨度共识)。有效回答数 `V≥3` 时，有技能票、精确跨度、家族支持和边界支持均需 `ceil(0.6V)` 票，无技能共识需 `ceil(0.8V)` 票。边界支持按字符区间 IoU 计票，默认门槛 0.4，可用 `-IouThreshold` / `--iou-threshold` 调整。按边界支持票数、平均 IoU、精确票数排序。三项平票、拆分与合并冲突或支持票不足时，家族未解决。

多次采样在共识不足时保留完整答案投票，包括只有 1～2 份有效回答的情况。最高票平局按平均跨度集合 Jaccard、最早 `sample_id` 决胜。全部失败时检查基线。运行保存冻结输入、配置、各次采样断点、最终预测和状态，并在清单中汇总用量和耗时。恢复跳过成功采样，失败或未执行的采样从 Stage 1 重跑。TRF 采样逐字复用来源的三阶段提示词。用 `-ReaggregateFrom <采样运行目录> -RunId <新ID>` 可离线重新聚合。完整说明见[多次独立采样与答案投票](docs/trf_interaction.md#3-多次独立采样流程)。

[Helpfulness 交互](docs/helpfulness_interaction.md) 的 `scripts/helpfulness_interaction/run.ps1 -RunId <新ID> -HelpfulnessRun <来源目录>` 默认执行 5 次独立三阶段对话，温度 0.7，复用 TRF 投票，采样来源须为当前格式的 Helpfulness 基线。加上 `-Variant self_reflection -ReflectionRounds R` 可启动反思。每轮重新评估全部固定示例，分数与理由写入工作区。TRF 在相同位置推断目标句的 TRF 线索，并在 Stage 3 保留专用跨度边界说明。

[TRF 与 Helpfulness 双向交互](code/bidirectional_interaction/README.md) 使用独立入口 `scripts/bidirectional_interaction/run.ps1`。指定 `-TrfRun` 和 `-HelpfulnessRun` 两个基线目录，`-InteractionRounds K` 设置交互轮数，默认 1。每轮每侧只做一次标注，输入固定为本方原始六条消息、上一轮双方最终答案及轮次、五项复核任务，共 8 条消息。双方在调用前同时冻结工作区，完成 K 轮后分别输出最终预测。`-Preview` 可离线检查，`usage.jsonl` 和 `manifest.json` 记录按样本、分支和轮次统计的用量与缓存命中情况。参见[流程图和两轮示例](docs/interaction_flowcharts.md#双向交互示例)。

双向交互加上 [`-Workers 4`](code/bidirectional_interaction/README.md#并发请求) 后，所有句子的 TRF 和 Helpfulness 共用 4 个请求名额。同轮双方可以并发，每句只需等自己的两份结果都成功保存即可进入下一轮。每侧返回后追加一条[增量断点](code/bidirectional_interaction/README.md#文件与恢复)，结束时合并为完整快照。中途复制运行目录时请保留 `checkpoint_updates.jsonl`。可用 `-Resume -Workers 2` 降低并发数继续运行。

### 单阶段汇聚

[Fusion Agent](docs/fusion_agent.md) 从 TRF 和 Helpfulness 各读取一份最终预测。每位专家可独立选择基础推理、多次采样、自我反思或双向交互。模型只看到原句和按专家列出的最终技能跨度，具体策略记录在运行清单中。每句有一位专家给出有效结果就复核一次，双方都判断无技能时也会复核。

[来源清单](config/fusion_sources.example.json) 只填 `trf` 和 `helpfulness` 两个运行目录。可在项目根目录执行 `.\scripts\fusion_agent\run.ps1 -RunId fusion-preview-01 -SourcesConfig config/fusion_sources.example.json -Limit 5 -Preview` 离线检查三条消息。[运行与恢复说明](code/fusion_agent/README.md) 包含混合策略和共用双向交互目录的示例。

正式运行加上 [`-Workers 4`](code/fusion_agent/README.md#并发请求) 可同时裁决最多 4 句。每句结果立即追加到 `checkpoint_updates.jsonl`，结束时按 `idx` 排序导出。中断后保留整个目录，用原 Run ID 加 `-Resume -Workers 2` 即可调低并发数继续。

## 目录

- `code/self_annotator/`：标注、解析、聚合、选择、验证与离线重聚合。
- `code/embedding/`：单条文本、句子数据集和 TRF 词的向量化。
- `code/demo_retrieval/`：独立的示例加载、评分、50→16 检索与快照。
- `code/trf_inference/`、`code/helpfulness_inference/`：两个 Skill 跨度推理分支及离线提示词预览。
- `code/helpfulness_interaction/`：固定示例的 Helpfulness 多次采样、多轮反思、断点恢复及采样离线重新聚合。
- `code/bidirectional_interaction/` 负责双方同步交换最终答案、独立复核、断点恢复及用量统计。
- `code/fusion_agent/` 负责双专家最终预测对齐、单阶段裁决和断点恢复。
- `code/common/`：标注器所需的文件、哈希和 Qwen 聊天客户端。
- `config/` 中的四份自标注配置共用 [annotation_defaults.json](config/annotation_defaults.json)，默认温度为 0.7。入口默认使用 `self_annotator_qwen.json`。通过 `scripts/self_annotator/run.ps1` 的 `-ConfigPath` 切换，详见 [自我标注器说明](code/self_annotator/README.md)。
- `data/raw/skill_sentences.json` 含 326 条示例句子。自我标注没有默认输入文件。
- `output/` 保存各阶段运行目录，历史结果只供查阅。

从原句到正式标注的完整示例见[自我标注器说明](docs/self_annotator.md)。需要核对技能边界时，可直接查看[投票规则](docs/self_annotator.md#16-存在性投票与跨度共识)和[硬匹配示例](docs/self_annotator.md#17-跨度家族硬匹配)。

## 环境与运行

使用 Python 3.10；在线调用需要 `openai>=2,<3`。可创建本地环境：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "openai>=2,<3" "pytest>=8,<9"
```

在线运行前设置 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL` 环境变量。以下示例处理指定文件的前 100 条句子。

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId self-first-100 `
  -InputPath .\data\raw\skill_sentences.json `
  -Limit 100 `
  -PythonExecutable .\.venv\Scripts\python.exe
```

自我标注每次都要用 `-InputPath` 指定数据文件，默认串行。加上 [`-Workers 4`](code/self_annotator/README.md#句子级并发) 可同时处理最多 4 句，每句内部仍依次请求 5 次。新的运行 ID 不得覆盖现有目录。中断后保留原 ID 和 `-InputPath`，加 `-Resume -Workers 2` 调低并发数，跳过已完成的句子。当前格式的离线重聚合使用 `-ReaggregateFrom`，详见模块说明。

用以下命令校验测试样本 `data/raw/skill_sentences.json` 和模板，并在临时目录运行离线测试。

```powershell
.\scripts\run-tests.ps1 -PythonExecutable .\.venv\Scripts\python.exe
```

## 句子向量化

`code/embedding/context_embedding.py` 提供 `embed_text(text)` 和 `embed_texts(texts)`，调用 `qwen3.7-text-embedding` 生成 1536 维向量。批量输入每次最多 20 条。使用已有的 `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL` 环境变量和 `openai` 依赖。

运行以下命令，将 `idx`、`sentence` JSON 数组转换为按 `idx` 升序插入的向量 PKL：

```powershell
python .\code\embedding\embed_sentences.py --input .\data\raw\skill_sentences.json
```

默认输出为 `output/context_embeddings/skill_sentences.pkl`，可用 `--output` 指定其他 `.pkl` 路径。文件内容是按 `idx` 升序插入的 `{idx: embedding}` 字典，不含原句。输入不完整或接口调用失败时不会写入部分结果。此前生成的 JSONL 文件保留原样。

下文用同一份 `skill_sentences.json` 作示例集和查询集，只需生成一次句向量。若改用独立查询集，请对该 JSON 再运行一次 `embed_sentences.py`，并将其路径传给检索命令的 `--test-set`。

先按下节提取 TRF 词表，再将它转成向量。

```powershell
python .\code\embedding\embed_trfs.py --input .\output\TRF\skill-annotations\trf.json
```

默认输出为 `output/context_embeddings/skill-annotations_trf.pkl`，文件内容是按 TRF 排名插入的 `{word: embedding}` 字典。两个批量脚本都只写入 PKL；读取自己生成的文件可使用 `pickle.load()`。

## 技能词 TRF 提取

`code/extract_trf.py` 根据自我标注器的 `selected/decisions.jsonl` 从正例全文收集候选词，包括技能跨度外的上下文词。默认要求词至少出现在 2 句正例中，总词频与正例词频之比小于 3，且提升度 `lift = P(含技能|词出现) / P(含技能)` 大于 1。程序按词语出现与句子含技能之间的互信息降序取前 40 个词。未解决和弃权的句子不参与计算。

```powershell
python .\code\extract_trf.py --run-id skill-annotations
```

`--run-id` 指定已完成的自标注运行，`--input` 须与自标注数据一致。默认读取 `data/raw/skill_sentences.json`，写入 `output/TRF/<run-id>/trf.json`。已有目标文件时请用 `--output` 指定新文件。可用 `--rho`、`--num-per-domain`、`--min-positive-documents` 调整筛选条件。词按空格切分，统一小写并去除两端标点后统计。

## 一次检索，两个分支复用

以下命令均在项目根目录执行。检索和预览完全离线。使用 `--retrieval-input` 时还需提供测试集，TRF 另需词表与 TRF 向量。两个分支[复用快照](docs/demo_retrieval.md#复用快照时的校验)时核对完整测试集、入选示例、伪标注和单位向量，直接沿用保存的示例顺序。显式传入冲突的检索参数会报错。

Helpfulness、TRF 直接检索和新建公共检索快照时，必须用 `--decisions`（PowerShell 用 `-Decisions`）指定所选自标注运行的 `selected/decisions.jsonl`。运行状态须为 `completed` 或 `completed_with_errors`。句子向量仍可按示例集和测试集的文件名查找。

两分支直接检索和新建快照共用[输入校验](docs/demo_retrieval.md#直接检索的输入与校验)。程序检查运行状态、句子与决策对齐、跨度、向量以及当前排序所需的票数和采样数据，不比对自标注文件摘要、数据集标识或模型配置。使用 `span_f1` 或 `span_jaccard` 时，请确保审计文件与决策来自同一批采样。

Helpfulness 与 TRF 的 Stage 1 共用技能词初判提示词，回答如 `{"has_skill":true,"skills":["SQL"]}`。Stage 2 中，TRF 推断目标句的线索词，Helpfulness 逐条评估示例帮助度。评分校验通过后，Helpfulness 的 Stage 3 直接利用前两轮问答，仅追加标注要求、输出格式和目标原句。Helpfulness 与 TRF 的 Stage 3 都只返回 `{"annotated_sentence":"Use <skill>SQL</skill> ."}`，共用单字段跨度解析。Stage 1 只作参考，最终预测只来自 Stage 3。

新建 Helpfulness 基线、独立采样和反思时，Stage 2 的每条 `reason` 须为非空字符串，按空白分隔计 **1～16 词**。超长时保留原始回答，记为 `format_error`，不调用 Stage 3。词数上限随快照保存。缺少 `max_reason_words` 的旧实验续跑时仍按原规则校验，从旧基线新建采样或反思则对新回答执行 16 词上限。详见[基线评分](docs/helpfulness_inference.md#16-stage-2-逐条评估示例帮助度)和[交互说明](docs/helpfulness_interaction.md)。

```powershell
python .\code\demo_retrieval\runner.py --retrieval-id skill-shared `
  --example-set data/raw/skill_sentences.json `
  --test-set data/raw/skill_sentences.json `
  --decisions output/self_annotator/skill-annotations/selected/decisions.jsonl

$shared = @("--retrieval-input", "output/demo_retrieval/skill-shared", `
  "--test-set", "data/raw/skill_sentences.json")
python .\code\helpfulness_inference\preview.py --run-id helpfulness-preview @shared --limit 1
python .\code\trf_inference\preview.py --run-id trf-preview @shared `
  --trf-input output/TRF/skill-annotations/trf.json `
  --trf-embeddings output/context_embeddings/skill-annotations_trf.pkl --limit 1
```

在线单条验证需设置 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`，分别运行两个分支的 `runner.py --run-id <新 ID> @shared --limit 1`；TRF 同时传上面的 `--trf-input`、`--trf-embeddings`。不要将无人工真值数据上的预测数或与伪标签的一致率称为准确率或 F1。

## TRF 和 Helpfulness 基线断点恢复

两个分支共用[命令行与运行流程](code/common/inference_lifecycle.py)和[结果导出](code/common/inference_outputs.py)。两路均预先保存三段提示词。Helpfulness 的示例和伪标注在第二轮提问中，评分和理由在第二轮回答中。配置文件和调用参数保持原有用法。

两个基线都按**整句**保存断点。每次三阶段对话成功或失败后，主线程向运行目录的 `attempts.jsonl` 追加一行，并执行 `flush` 和 `fsync`。这份日志保留所有尝试。备份时请保留整个运行目录，包括 `manifest.json`、`prompts/records.json` 和 `attempts.jsonl`。

- 运行中可查看终端或 `attempts.jsonl`。正常结束或按 Ctrl+C 安全退出时，程序按每个 idx 的最后一次尝试生成四份逐句结果和 `summary.json`。在此之前，这些文件可能尚未生成或仍是上次的内容。
- 恢复时只需指定原 RunId 加 `-Resume`（Python 用 `--resume`），直接沿用冻结的 `prompts/records.json` 和配置，无需重新传入原始数据路径或重跑向量检索，可调整 `-Workers`（显式传入覆盖参数时仍会做一致性校验）。程序核对查询、检索证据和配置，再检查 `attempts.jsonl` 中每条记录的运行 ID、分支及记录摘要。同名实验之间不能互换日志。成功记录的跨度和解析结果必须与 Stage 3 原始回答一致。校验通过后才跳过已完成的句子。失败、未开始或中断时未完整保存的句子从 Stage 1 重试。省略 `-Resume` 时，已有目录会触发错误。
- 强制退出后，恢复时会截去日志末尾未写完的 JSON，完整但缺少末尾换行的记录会保留。已换行的记录若解析或校验失败，程序会报错。若全部成功记录已落盘，即使最后导出中断，也可用 `-Resume` 重建结果，无需再次请求模型。
- `summary.json` 的 `usage_all_attempts` 累计所有已记录尝试的用量，包括失败和重试。`manifest.json` 的 `performance.checkpoint_writes` 与 `checkpoint_seconds` 统计本次在线执行的日志追加次数和耗时，不含最终导出。

例如，分别恢复两个已有的基线运行，并将并发数调整为 2。请将示例中的运行 ID 换成原 ID。

```powershell
.\scripts\trf_inference\run.ps1 -RunId trf-demo -Resume -Workers 2
.\scripts\helpfulness_inference\run.ps1 -RunId helpfulness-demo -Resume -Workers 2
```

## TRF 辅助技能跨度抽取

各阶段的输入、处理与输出及计算例子见 [TRF 处理流程](docs/trf_inference.md)。

`code/trf_inference/runner.py` 将相近的 TRF 推理机制适配到 **Skill** 跨度抽取；这不是对原论文 WikiGold 指标的复现。`runner.py` 负责输入、检索、进度与落盘，`code/trf_inference/AskQwen_trf.py` 负责三轮模型对话；后者是供运行器导入的模块，不单独作为 CLI 使用。原始输入模式**不预设数据路径**：必须提供示例集 `--example-set`、测试集 `--test-set`、自我标注决策 `--decisions`、TRF 词表 `--trf-input` 和 TRF 向量 `--trf-embeddings`；快照模式改为 `--retrieval-input`、`--test-set` 和两项 TRF 文件。示例集只使用 `accepted` 与 `negative` 决策；查询文件中的人工标签即使存在也会在加载时丢弃。

示例集和测试集的句子向量会自动从项目的 `output/context_embeddings/` 查找：输入 `.../skill_sentences.json` 对应 `output/context_embeddings/skill_sentences.pkl`，不受 JSON 所在目录影响。找不到同名 `.pkl` 时会报出预期路径；特殊文件名可分别用 `--demo-embeddings`、`--query-embeddings` 显式覆盖。最终解析出的输入与向量文件路径会写入运行的 `manifest.json`。恢复时直接读取保存的提示词。

以下命令使用前面生成的自标注决策、TRF 词表与向量。先在项目根目录设置公共输入参数。

```powershell
$trfInputs = @(
  "--example-set", "data/raw/skill_sentences.json",
  "--test-set", "data/raw/skill_sentences.json",
  "--decisions", "output/self_annotator/skill-annotations/selected/decisions.jsonl",
  "--trf-input", "output/TRF/skill-annotations/trf.json",
  "--trf-embeddings", "output/context_embeddings/skill-annotations_trf.pkl"
)
```

在线冒烟测试需要先设置 `DASHSCOPE_API_KEY` 与 `DASHSCOPE_BASE_URL`，然后选择运行 ID：

```powershell
python .\code\trf_inference\runner.py --run-id "trf-inline-smoke-$(Get-Date -Format yyyyMMdd-HHmmss)" @trfInputs --limit 1
```

也可以使用 `scripts/trf_inference/run.ps1`，传入 `-ExampleSet`、`-TestSet`、`-Decisions`、`-TrfInput`、`-TrfEmbeddings` 和 `-RunId`。`--neighbors`、`--examples`、`--trf-top-k` 默认分别为 50、16、5；还可指定 `--limit`、`--model` 和 `--resume`。同一运行需加 `--resume` 才能续跑。

运行时默认在 stderr 显示输入校验、提示词生成计数，以及在线推理每条查询的 Stage 1/2/3 和结果；最终 JSON 摘要仍输出到 stdout。自动化脚本可传 `--no-progress`（PowerShell 为 `-NoProgress`）关闭进度。

TRF 与 Helpfulness 共用[示例检索和评分](docs/demo_retrieval.md#排序与伪标注)。同一数据集排除与查询同 `idx` 的示例，跨数据集排除 `idx` 和原句都相同的示例。先按余弦相似度降序、`idx` 升序取前 `--neighbors` 条（默认 50），再按 `--ranking-rule` 重排，取前 `--examples` 条（默认 16）。

- `exact_votes`（默认）对正例取保留跨度的精确票数均值，对负例取 `no_skill_votes`。按分数降序、相似度降序、`idx` 升序排列。
- `span_f1` 和 `span_jaccard` 在选近邻前排除有效回答不足 3 次的示例。将每次有效自标注与最终跨度集合比较，分别取 F1 或 Jaccard 均值。有效的无技能回答计入平均，无效回答仅供审计。按分数降序、有效回答数降序、相似度降序、`idx` 升序排列。

两种集合规则需要同一批自标注的 `aggregated/uncertainty_audit.jsonl`。默认从 `--decisions` 所在运行目录查找，也可用 `--uncertainty-audit` 指定。PowerShell 参数为 `-RankingRule`、`-UncertaintyAudit`。旧快照保留原得分和顺序，使用新规则时请直接检索或新建快照。

TRF 将每条入选示例与全部 TRF 向量比较，选出最相近的 top-k TRF。Stage 2 仅向模型展示示例句子和 TRF，不提供示例的人工标签或自标注结果。

例如，使用 `skill-annotations` 决策时可在命令末尾加 `--ranking-rule span_f1` 或 `--ranking-rule span_jaccard`。评分方式、分数来源及审计文件路径会写入运行产物。

三个阶段在每条查询的独立对话中顺序执行，分别生成可能的技能词、目标 TRF 和最终 Skill 跨度。Stage 3 共用说明要求结合上下文和 TRF 辅助线索，保留技能对象、领域、工具或方法的必要限定，排除仅描述经验、程度或任职要求的外围措辞；TRF 不是已验证的边界。Stage 3 要求模型只返回 `{"annotated_sentence":"Use <skill>SQL</skill> ."}`：复制完整原句，并仅在 Skill 两端插入标记；无技能时返回未加标记的完整原句。程序严格核对去掉标记后与原句逐字符一致，再生成最终 `prediction` 的 `has_skill` 和 `spans`；`start`、`end` 是 Python 字符串的零基半开偏移。输入原句含字面量 `<skill>` 或 `</skill>` 时会在调用前报错。标记格式错误、原句被删改以及请求失败会保留原始响应和错误状态，预测保持 `null`。

运行产物位于 `output/trf_inference/<run-id>/`。新运行的逐句结果分为四个 JSONL 文件，每行对应同一 `idx`，按 idx 升序排列：

| 文件 | 每行字段 |
| --- | --- |
| `predictions.jsonl` | `idx`、`sentence`、最终 `prediction` |
| `prompts.jsonl` | `idx`、三轮 `prompts` |
| `statuses.jsonl` | `idx`、`status`、`error` |
| `process.jsonl` | `idx`、`retrieval`、三轮原始 `responses`、`parsed`、调用 `created_at` |

尚未调用模型的查询状态为 `pending`、`prediction` 为 `null`；失败记录的预测也为 `null`，原始错误响应仍在 `process.jsonl`。内部 `prompts/records.json` 保留完整提示词与检索快照以便恢复运行，`attempts.jsonl` 追加每次在线尝试；`summary.json` 与 `manifest.json` 保存状态、输入路径、模型配置及所有尝试的用量。
