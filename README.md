# Skill Sentence Self-Annotator

本项目包含技能句子自我标注器，以及基于其决策的 TRF 与 Helpfulness 辅助 Skill 跨度抽取。自我标注器对每条句子进行五次独立模型采样，解析 `<skill>...</skill>` 字符跨度并聚合共识。

```text
目标句自标注决策 → 共享 Stage 1 初判 ─┐
句向量与示例决策 → 检索 50 条、选 16 条 ┴─┬─ TRF 推断线索词 → 标注跨度
                                       └─ Helpfulness 评估示例 → 标注跨度
```

公共检索可先离线保存一次快照，再由两个分支读取同一批示例。详见 [公共检索](docs/demo_retrieval.md)、[TRF 流程](docs/trf_inference.md) 和 [Helpfulness 流程](docs/helpfulness_inference.md)。

## 文档导航

| 模块 | 说明文档 |
| --- | --- |
| 自我标注 | [自我标注器流程、投票规则与运行示例](docs/self_annotator.md) |
| 公共共识与历史实验 | [精确锁定和加权裁决](docs/self_annotator.md#16-存在性投票与跨度共识) · [两批历史消融数据](docs/self_annotator_weighted_ablation.md) |
| 公共示例检索 | [示例排序、伪标注与检索快照](docs/demo_retrieval.md) |
| TRF | [基线推理](docs/trf_inference.md) · [自我反思与多次独立采样](docs/trf_interaction.md) · [证据交互与混合实验](docs/trf_interaction.md#证据交互与混合实验) |
| Helpfulness | [基线推理](docs/helpfulness_inference.md) · [自我反思与多次独立采样](docs/helpfulness_interaction.md) |
| 双向交互 | [TRF 与 Helpfulness 如何交换答案、修正各自的标注和恢复运行](docs/bidirectional_interaction.md) |
| 交互流程图 | [自我反思、双向交互与多次采样](docs/interaction_flowcharts.md) |
| Fusion Agent | [双专家预测与最终技能边界](docs/fusion_agent.md) |

## 新建与恢复实验

历史实验目录保留归档。新建实验依次生成自标注、TRF 词表及带元数据的向量、检索结果、基线和增强结果。自标注需要逐位置日志。缺少来源摘要或字段集合不符的产物不能用于当前流程。请使用新的运行 ID 和独立的产物路径。

1. 用新 Run ID 和输入文件路径生成自标注决策。示例命令为 `.\scripts\self_annotator\run.ps1 -RunId skill-annotations -InputPath .\data\raw\skill_sentences.json`。
2. 需要 TRF 时，从这次决策提取词表。生成检索快照后，分别创建 `trf-baseline` 和 `helpfulness-baseline`，再启动采样、反思、双向交互或汇聚。示例中的运行名可以替换。
3. 使用原 Run ID 加 `-Resume` 续跑。Helpfulness 基线和独立采样复用冻结任务，核对示例映射、16 词的理由上限、Stage 2 输出要求和 Stage 3 目标句位置。双向交互进入新一轮时，根据上一轮双方的预测生成工作区。

[运行校验](code/common/run_contract.py)按 `mode` 为 `manifest.json` 规定必需字段和可选字段。单分支推理、采样、反思和 TRF 交互用 `branch` 标明分支。自标注与多次采样另用 `run_kind` 区分在线运行和离线重聚合。读取时还会核对 `settings`、来源和快照的字段集合，缺少必需字段或出现额外字段都会报错。自我标注的模板选择见[自标注配置](code/self_annotator/README.md#配置与提示词)。

### 断点与结果的完整性

- 当前运行格式要求清单和断点配套使用。字段集合不符或缺少必要摘要的运行只作归档。请用新 Run ID 重新生成需要的上游结果，不要手工补字段或从其他目录复制单个文件。
- `config_sha256` 绑定[运行身份](code/common/run_contract.py)、服务商及该模式的配置和来源。推理和交互用 `input_sha256` 核对冻结输入，不把提示词正文计入输入摘要。自标注在 `settings.input_sha256` 记录原文件摘要。正式断点和增量日志中的 `checkpoint_sha256` 绑定运行、分组和整条记录。执行耗时及并发数不影响归属。
- `checkpoint_progress` 记录上次发布时各组的进度。恢复时先在内存中回放已完整保存的增量记录，允许进度领先清单。若回放后仍有已完成的句子、采样位置或阶段丢失，程序会在修复文件和请求模型前停止。先检查同一运行的完整备份，无法恢复时请用新 Run ID。
- 下游直接读取基线保存的提示词，不比对其文本或当前模板。修改模板不会自动更新已保存的提示词。若希望整批数据使用同一套新模板，请新建运行。
- 交互、反思和采样按基线清单的 `results_sha256` 校验实际读取的预测、状态和过程文件。该摘要表不登记 `prompts.jsonl`。离线检索快照用 `identity` 绑定稳定清单及内容摘要。
- 自标注清单顶层的 `results_sha256` 以运行目录下的相对路径为键，记录 6 份确定性发布产物的文件摘要。直接读取自标注产物时，程序对照清单核验文件摘要和数据集身份。跨阶段传递的自标注来源标识仅含 `run_id` 和 `dataset_id`。
- 对已发布的 TRF 和 Helpfulness 多次采样，`-Resume` 先从断点复算并核对汇总、预测、状态与投票审计。结果齐全且没有补采或待合并日志时，只读返回，文件修改时间保持不变。仅缺结果文件时按原摘要补齐。已有文件内容或记录顺序不符、缺少原摘要时停止，保留现场。
- Fusion 对多次采样来源额外检查发布状态、采样设置、配置身份和三份投影摘要。合法空回答提供否定证据，技术失败提供缺失原因。双方均无证据的句子跳过裁决。
- 离线重聚合使用新目录，保持源目录只读。自标注要求已发布的在线来源。多次采样还可读取已停写、本轮所有位置均已提交的 `running` 在线来源。两者都由 `run_kind="online"` 区分在线运行，派生运行写 `run_kind="offline_reaggregation"`，不能补采。仅离线多次采样清单带 `reaggregation_source`，自标注另存 `raw/source_reference.json`。

### 并发与增量保存

TRF 和 Helpfulness 的基线推理、多次采样、独立自我反思、双向交互以及 Fusion 汇聚均支持 `-Workers 4`（Python 为 `--workers 4`）。此时每个进程最多同时发出 4 个模型请求，默认串行，恢复时可以调整并发数。运行速度和请求耗时见 `manifest.json` 的 `performance`。

交互脚本用 `-Variant self_reflection -Workers 4` 开启[TRF 并发反思](docs/trf_interaction.md#42-并发运行)或 [Helpfulness 并发反思](docs/helpfulness_interaction.md#42-并发运行)。不同句子可以并行，每个任务按轮次、阶段依次执行，每阶段保存断点。多次采样用 `-Variant multi_sample`，同一句的不同采样也可以并行。TRF 证据模式和 `-Variant all` 混合实验保持串行。

**中途迁移或备份实验时，请保留整个运行目录。** 自我反思每个阶段、独立采样每个 sample 返回后，都会把结果追加到运行根目录的 `checkpoint_updates.jsonl` 并同步到磁盘。使用原 `-RunId` 加 `-Resume` 先合并日志，再补未成功的任务。执行中可看终端或增量日志，完整结果在结束、可安全保存的中断或恢复时刷新。详见[断点恢复](docs/trf_interaction.md#5-保存与恢复)。

[TRF 自我反思与多次独立采样](docs/trf_interaction.md) 共用在线入口 `scripts/trf_interaction/run.ps1` 和离线预览入口 `code/trf_interaction/preview.py`。只用 TRF 基线时，明确指定 `-Variant self_reflection` 或 `-Variant multi_sample`。筛选分歧句还需提供 Helpfulness 基线。省略 `-Variant` 会启动[混合实验](docs/trf_interaction.md#证据交互与混合实验)，包含 `evidence`、`evidence_answer` 和 `self_reflection`。

两个分支的自我反思都将目标句、固定示例和基线初判放进 `system` 消息。初判来自共识或共享裁决，只供参考。第一条 `user` 消息是工作区，默认仅含最新的 Stage 2 证据和 Stage 3 标注。第二条 `user` 消息指定当前任务。每轮先更新 TRF 线索或 Helpfulness 评分，再用新证据复核上次标注。模型可以纠错，也可以保留正确结果。`--reflection-rounds` 默认追加 1 轮，设为 0 时沿用基线。每轮 2 次调用，发布末轮 Stage 3 结果。`--resume` 从失败阶段继续。

**TRF 和 Helpfulness 的反思工作区默认使用 `latest`。** 新建运行时可用 `-Variant self_reflection -ReflectionRounds 3 -ReflectionWorkspace revision_focus` 复核近期标注变化。第 2 轮起可看到最近两次轮间变化，第 3 轮起可识别局部往返。每条请求最多增加 640 个 UTF-8 字节，调用次数不变。两路分别保留[最新 TRF 线索](docs/trf_interaction.md#revision-focus)和[全部示例的最新评分与理由](docs/helpfulness_interaction.md#revision-focus)。续跑沿用原策略，切换策略需要新 Run ID。

**反思的冻结字段**　TRF 和 Helpfulness 独立反思均在清单顶层保存 `groups`，与所选组逐项一致。独立反思和 TRF 混合模式 `all` 都必须显式保存 `settings.reflection_workspace`。`latest` 不带修订记忆或提示包。`revision_focus` 同时要求 `settings.revision_memory` 和快照顶层的 `revision_prompt_pack`。纯证据模式 `evidence`、`evidence_answer` 不带反思工作区。

TRF 使用 `-Variant multi_sample -Samples N`，Helpfulness 默认执行多次采样。每句独立调用同一套[基线预测](#基线共用目标句初判) N 次，默认 5 次、温度 0.7。每次都从新对话开始，重新分析示例并标注原句。正负共识直接进入 Stage 2，未决句按基线规则共享裁决，弃权句跳过。每条入选句共 `2 × N` 次请求，未决句在当前配置下缺少有效裁决时再增加 1 次。基线与采样温度不同会分别缓存裁决，重试另计。

自我标注器与两路多次采样共用 [config/consensus.json](config/consensus.json) 中的 `aggregation` 参数。有效票 `V` 包括合法空回答。少于 3 票时弃权，否则无技能共识需 `ceil(0.8V)` 票，存在性判正、精确跨度锁定与簇支持均需 `ceil(0.6V)` 票。剩余跨度按字符 IoU ≥ 0.10 成簇。达到人数要求且没有拆分合并冲突的簇进入加权裁决。簇权重须达到 0.34，簇内按精确边界的权重选出唯一胜者。详见[共识规则](docs/self_annotator.md#16-存在性投票与跨度共识)。

`aggregation_sha256` 由规范化的 `{"aggregation": …}` 计算。自标注发布完整聚合审计。多次采样只计算裁决所需的数据，沿用相同的精确分数和边界规则，另存逐句投票审计。

自标注按 `raw/sample_attempts.jsonl` 的原位置补采请求失败与尚未提交的回答。多次采样另有[完整答案投票](docs/trf_interaction.md#33-完整答案投票与基线回退)。没有有效采样时才检查合法基线。仍无答案则保留 `technical_error`、空值预测和缺失原因。每次发布一起校验预测、状态和 `voting_audit.jsonl`，清单报告覆盖率和未覆盖编号。用 `-ReaggregateFrom <采样运行目录> -RunId <新ID>` 离线重聚合。

[Helpfulness 交互](docs/helpfulness_interaction.md) 的 `scripts/helpfulness_interaction/run.ps1 -RunId <新ID> -HelpfulnessRun <来源目录>` 默认独立执行 5 次基线预测，温度 0.7，使用公共共识和完整答案投票，采样来源须为当前格式的 Helpfulness 基线。加上 `-Variant self_reflection -ReflectionRounds R` 可启动反思。每轮重新评估全部固定示例，分数与理由写入工作区。TRF 在相同位置推断目标句的 TRF 线索，并在 Stage 3 保留专用跨度边界说明。

[TRF 与 Helpfulness 双向交互](code/bidirectional_interaction/README.md) 使用独立入口 `scripts/bidirectional_interaction/run.ps1`。指定 `-TrfRun` 和 `-HelpfulnessRun` 两个基线目录，`-InteractionRounds K` 设置交互轮数，默认 1。每轮两位专家各标注一次，沿用本方基线对话中的分析方法，参考对方上一轮的答案，判断自己的标注是否需要修改。双方共用[基础交互任务 T](code/bidirectional_interaction/prompt_template/task.txt)，同一句的基础任务仅专家名称不同，无需达成一致。直接复用共识的句子共 6 条消息，经过共享裁决的句子共 8 条。双方在调用前同时冻结工作区，完成 K 轮后分别输出最终预测。`-Preview` 可离线检查，`usage.jsonl` 和 `manifest.json` 记录按样本、分支和轮次统计的用量与缓存命中情况。参见[流程图和两轮示例](docs/interaction_flowcharts.md#双向交互示例)。

`-InteractionWorkspace`（`--interaction-workspace`）默认 `latest`，清单必须显式记录 `settings.interaction_workspace`。`latest` 的 `settings` 仅含 `interaction_workspace`、`interaction_rounds`、`limit`、`branches`，`input_snapshot.json` 顶层仅含 `records`。选 `revision_focus` 时，清单另存 `settings.revision_memory`，快照另存 `revision_prompt_pack`，默认策略禁止这两项。每次请求可复核最近两次轮间的标注变化，最多 6 条、其中往返最多 4 条，工作区与任务合计最多增加 **1280 个 UTF-8 字节**，不增加调用。`-Resume` 沿用原策略，切换须换用新 Run ID。

双向交互加上 [`-Workers 4`](code/bidirectional_interaction/README.md#并发请求) 后，所有句子的 TRF 和 Helpfulness 共用 4 个请求名额。同轮双方可以并发，每句只需等自己的两份结果都成功保存即可进入下一轮。每侧返回后追加一条[增量断点](code/bidirectional_interaction/README.md#文件与恢复)，结束时合并为完整快照。中途复制运行目录时请保留 `checkpoint_updates.jsonl`。可用 `-Resume -Workers 2` 降低并发数继续运行。

### 单阶段汇聚

[Fusion Agent](docs/fusion_agent.md) 从 TRF 和 Helpfulness 各读取一份最终预测。每位专家可独立选择基础推理、多次采样、自我反思或双向交互。模型只看到原句和按专家列出的最终技能跨度，具体策略记录在运行清单中。每句只要有一份可用预测，Fusion 就依据原句独立裁决，在[一次调用](docs/fusion_agent.md#23-组装三条消息)中验证候选技能、补充漏标并确定跨度边界。双方都判断无技能时也会检查原句。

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
- 自标注模型配置共用 [annotation_defaults.json](config/annotation_defaults.json)，入口默认读取 `self_annotator_qwen.json`。聚合参数只来自 [consensus.json](config/consensus.json)。详见[自我标注器说明](code/self_annotator/README.md)。
- `data/raw/skill_sentences.json` 含 326 条示例句子。自我标注没有默认输入文件。
- `output/` 保存各阶段运行目录，历史结果只供查阅。

从原句到正式标注的完整示例见[自我标注器说明](docs/self_annotator.md)。可对照[边界裁决示例](docs/self_annotator.md#17-边界裁决示例)检查区间和审计。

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

默认输出为 `output/context_embeddings/skill-annotations_trf.pkl`，文件内容是按 TRF 排名插入的 `{word: embedding}` 字典。TRF 向量脚本同时写入 `.pkl.meta.json`，记录词表摘要、模型、维度、`preprocessing="literal_word"` 和向量文件摘要。请一并保留两个文件。

## 技能词 TRF 提取

`code/extract_trf.py` 根据自我标注器的 `selected/decisions.jsonl` 从正例全文收集候选词，包括技能跨度外的上下文词。默认要求词至少出现在 2 句正例中，总词频与正例词频之比小于 3，且提升度 `lift = P(含技能|词出现) / P(含技能)` 大于 1。程序按词语出现与句子含技能之间的互信息降序取前 40 个词。未解决和弃权的句子不参与计算。

```powershell
python .\code\extract_trf.py --run-id skill-annotations
```

`--run-id` 指定已完成的自标注运行，`--input` 须与自标注数据一致。默认读取 `data/raw/skill_sentences.json`，写入 `output/TRF/<run-id>/trf.json`。落盘文件为 `mode="trf"`，另含 `parameters`、`corpus`、`trfs`、`annotation` 和 `inputs`。已有目标文件时请用 `--output` 指定新文件。可用 `--rho`、`--num-per-domain`、`--min-positive-documents` 调整筛选条件。词按空格切分，统一小写并去除两端标点后统计。

## 一次检索，两个分支复用

以下命令均在项目根目录执行。检索和预览完全离线。使用 `--retrieval-input` 时还需提供测试集，TRF 另需词表与 TRF 向量。两个分支[复用快照](docs/demo_retrieval.md#复用快照时的校验)时核对完整测试集、入选示例、伪标注和单位向量，直接沿用保存的示例顺序。显式传入冲突的检索参数会报错。

Helpfulness、TRF 直接检索和新建公共检索快照时，必须用 `--decisions`（PowerShell 用 `-Decisions`）指定所选自标注运行的 `selected/decisions.jsonl`。运行状态须为 `completed` 或 `completed_with_errors`。句子向量仍可按示例集和测试集的文件名查找。

两分支直接检索和新建快照共用[输入校验](docs/demo_retrieval.md#直接检索的输入与校验)，核对发布状态、来源身份、决策摘要、原句与索引。两种集合评分会校验当前运行的审计摘要，包括指定其他路径时。TRF 词向量的配套 `.meta.json` 必须随向量文件一起保存。

### 基线共用目标句初判

两路基线按 `idx` 和原句逐字匹配目标句的[自标注决策](code/common/initial_assessment.py)。同一份语料或其子集可以直接使用示例集的决策。测试句未被覆盖时，先对测试集运行自标注，再给两路基线传入同一份 `--query-decisions <测试集运行目录>/selected/decisions.jsonl`（PowerShell 用 `-QueryDecisions`）。直接检索、快照检索和离线预览均支持此参数。新建运行时，显式指定的文件须覆盖本次所有目标句，缺行或原文不匹配会在推理前报错。

| 目标句决策 | Stage 1 处理 | 两路合计模型请求 |
| --- | --- | ---: |
| `accepted` | 按原文位置保留每处技能，如 `{"has_skill":true,"skills":["SQL","SQL"]}` | 4 |
| `negative` | `{"has_skill":false,"skills":[]}` | 4 |
| `unsolved` | 结合五次自标注结果共享一次裁决 | 首次 5，已有裁决时 4 |
| `abstained` | 跳过整句并标为 `skipped_abstained`，预测为 `null` | 0 |

已有共识时，程序把[初步标注](code/common/prompt_template/stage1.txt)与 Stage 2 任务拼成一条用户消息，模型第一次回答就分析示例。只有 `unsolved` 单独发送[裁决任务](code/common/prompt_template/adjudicate_stage1.txt)。程序校验同一发布目录的 `parsed/samples.jsonl`，按采样序号提供五次结果、原文跨度与偏移。无效回答标为 `unavailable`，有效负例保留空跨度。存在性已有共识时，裁决重点是边界。裁决的问答保留在后续对话中。

上表按成功路径计算，自标注和重试另计。有效裁决写入 `output/shared_stage1/`。两路可并发启动，同一来源、目标句、五次证据、模型、服务端、裁决提示词和生成参数共享一份结果。裁决的输出 token 上限取配置的 `generation.max_tokens`，Helpfulness 的 `-MaxTokens` 只调整基线 Stage 2 和 3。预览不调用模型。

Stage 2 中，TRF 推断目标句的线索词，Helpfulness 逐条评估示例帮助度。两路都可以修正初判，包括从空列表补出遗漏技能。Stage 3 只返回 `{"annotated_sentence":"Use <skill>SQL</skill> ."}`，最终预测只来自这一步。多次采样重复执行这套流程。反思固定初判，每轮只更新 Stage 2、3。

新建基线请使用直接检索或包含未决句五次采样证据的新检索快照。基线清单的 `mode` 为 `inference`，`branch` 为 `trf` 或 `helpfulness`。读取时校验 `settings.stage1_max_tokens`、`settings.upstream` 和分支对应的检索参数。还原已完成的对话时，`responses.stage1` 的 `source` 和 `decision_status` 必须符合下表。缺失或冲突时停止读取。

| 初判状态 | 来源 | 基线对话 |
| --- | --- | --- |
| `accepted`、`negative` | `self_annotation` | 4 条消息，初标合入 Stage 2 |
| `unsolved` | `adjudication`、`shared_adjudication` | 6 条消息，保留裁决问答 |
| `abstained` | 暂无初判 | 不生成对话，补齐五次有效回答后按最终状态续跑 |

新建 Helpfulness 基线、独立采样和反思时，Stage 2 的每条 `reason` 须为非空字符串，按空白分隔计 **1～16 词**。超长时保留原始回答，记为 `format_error`，不调用 Stage 3。词数上限随快照保存。基线与多次采样读取时核对 `max_reason_words=16`。详见[基线评分](docs/helpfulness_inference.md#16-stage-2-逐条评估示例帮助度)和[交互说明](docs/helpfulness_interaction.md)。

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

两个分支共用[命令行与运行流程](code/common/inference_lifecycle.py)和[结果导出](code/common/inference_outputs.py)。Helpfulness 的示例和伪标注在 Stage 2 的用户消息中，评分和理由在该阶段的模型回答中。

两个基线都按**整句**保存断点。每次整句推理成功或失败后，主线程向运行目录的 `attempts.jsonl` 追加一行，并执行 `flush` 和 `fsync`。这份日志保留所有尝试。备份时请保留整个运行目录，包括 `manifest.json`、`prompts/records.json` 和 `attempts.jsonl`。

- 运行中可查看终端或 `attempts.jsonl`。正常结束或按 Ctrl+C 安全退出时，程序按每个 idx 的最后一次尝试生成四份逐句结果和 `summary.json`。在此之前，这些文件可能尚未生成或仍是上次的内容。
- 恢复时指定原 RunId 加 `-Resume`（Python 用 `--resume`），可调整 `-Workers`。已完成句不再请求。失败句复用共识或有效裁决，从 Stage 2 开始。未决句缺少有效裁决时先请求裁决。
- **补跑弃权句**时，先在自标注端补齐并发布。基线续跑默认读取最初的目标句决策路径，包括检索快照记录的原始路径。若补标发布到新目录，给两路的续跑命令分别追加 `-QueryDecisions <补标运行目录>/selected/decisions.jsonl`，可只覆盖待补句。程序按编号、原句和采样序号检查，必须收齐 **5 次有效回答**，重新聚合与发布决策一致后才处理。3 或 4 次有效回答即使已有共识也继续跳过。补齐后按新状态走上表流程。
- 跳过的句子在四份逐句文件中保留位置，不写入 `attempts.jsonl`，也不计为请求失败。原始检索示例和 `prompts/records.json` 保持冻结。补标来源、决策和更新后的 Stage 1 保存在 `manifest.json` 的 `query_updates`，本次生效的提示词见 `prompts.jsonl`。
- 强制退出后，恢复时会截去日志末尾未写完的 JSON，完整但缺少末尾换行的记录会保留。已换行的记录若解析或校验失败，程序会报错。若全部成功记录已落盘，即使最后导出中断，也可用 `-Resume` 重建结果，无需再次请求模型。
- `process.jsonl` 的 `responses.stage1.source` 标记 `self_annotation`（本地初标记录）、`adjudication`（本次请求裁决）或 `shared_adjudication`（复用裁决）。跳过时 `responses.stage1` 为 `null`。`summary.json` 的 `successful_stage_calls` 和 `usage_all_attempts` 只统计本运行已记录的实际响应和用量，含重试。`manifest.json` 的 `performance.checkpoint_writes` 与 `checkpoint_seconds` 统计本次在线执行的日志追加次数和耗时，不含最终导出。

例如，分别恢复两个已有的基线运行，并将并发数调整为 2。请将示例中的运行 ID 换成原 ID。

```powershell
.\scripts\trf_inference\run.ps1 -RunId trf-demo -Resume -Workers 2
.\scripts\helpfulness_inference\run.ps1 -RunId helpfulness-demo -Resume -Workers 2
```

## TRF 辅助技能跨度抽取

各阶段的输入、处理与输出及计算例子见 [TRF 处理流程](docs/trf_inference.md)。

`code/trf_inference/runner.py` 将相近的 TRF 推理机制适配到 **Skill** 跨度抽取；这不是对原论文 WikiGold 指标的复现。`runner.py` 负责输入、检索、进度与落盘，`code/trf_inference/AskQwen_trf.py` 负责衔接共享初判、线索推断和跨度标注；后者是供运行器导入的模块，不单独作为 CLI 使用。原始输入模式**不预设数据路径**：必须提供示例集 `--example-set`、测试集 `--test-set`、自我标注决策 `--decisions`、TRF 词表 `--trf-input` 和 TRF 向量 `--trf-embeddings`；快照模式改为 `--retrieval-input`、`--test-set` 和两项 TRF 文件。示例集只使用 `accepted` 与 `negative` 决策；查询文件中的人工标签即使存在也会在加载时丢弃。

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

运行时默认在 stderr 显示输入校验、提示词生成计数，以及每条查询实际请求的阶段和结果；最终 JSON 摘要仍输出到 stdout。自动化脚本可传 `--no-progress`（PowerShell 为 `-NoProgress`）关闭进度。

TRF 与 Helpfulness 共用[示例检索和评分](docs/demo_retrieval.md#排序与伪标注)。同一数据集排除与查询同 `idx` 的示例，跨数据集排除 `idx` 和原句都相同的示例。先按余弦相似度降序、`idx` 升序取前 `--neighbors` 条（默认 50），再按 `--ranking-rule` 重排，取前 `--examples` 条（默认 16）。

- `exact_votes`（默认）对正例取保留跨度的精确票数均值，对负例取 `no_skill_votes`。按分数降序、相似度降序、`idx` 升序排列。
- `span_f1` 和 `span_jaccard` 在选近邻前排除有效回答不足 3 次的示例。将每次有效自标注与最终跨度集合比较，分别取 F1 或 Jaccard 均值。有效的无技能回答计入平均，无效回答仅供审计。按分数降序、有效回答数降序、相似度降序、`idx` 升序排列。

两种集合规则需要同一批自标注的 `aggregated/uncertainty_audit.jsonl`。默认从 `--decisions` 所在运行目录查找，也可用 `--uncertainty-audit` 指定。PowerShell 参数为 `-RankingRule`、`-UncertaintyAudit`。快照的 `ranking_rule` 与 `tie_break` 必须匹配上述排序规则。若要换用其他规则，请重新检索。

TRF 将每条入选示例与全部 TRF 向量比较，选出最相近的 top-k TRF。Stage 2 仅向模型展示示例句子和 TRF，不提供示例的人工标签或自标注结果。

例如，使用 `skill-annotations` 决策时可在命令末尾加 `--ranking-rule span_f1` 或 `--ranking-rule span_jaccard`。评分方式、分数来源及审计文件路径会写入运行产物。

每条查询以共享初判开始，再生成目标 TRF 和最终 Skill 跨度。Stage 3 共用说明要求结合上下文和 TRF 辅助线索，保留技能对象、领域、工具或方法的必要限定，排除仅描述经验、程度或任职要求的外围措辞。TRF 仅提供参考线索。Stage 3 要求模型只返回标注对象，例如  `{"annotated_sentence":"Use <skill>SQL</skill> ."}`。请复制完整原句，并仅在 Skill 两端插入标记。无技能时返回未加标记的完整原句。去掉标记后的文本须与原句一致。仅在至少标出一个技能时允许标签外指定的等长乱码修复，且每个标记区间的原文切片仍须与标记文本逐字相同。程序按原坐标生成最终 `prediction` 的 `has_skill` 和 `spans`。`start`、`end` 是 Python 字符串的零基半开偏移。输入原句含字面量 `<skill>` 或 `</skill>` 时会在调用前报错。标记格式错误、原句被删改以及请求失败会保留原始响应和错误状态，预测保持 `null`。

运行产物位于 `output/trf_inference/<run-id>/`。新运行的逐句结果分为四个 JSONL 文件，每行对应同一 `idx`，按 idx 升序排列：

| 文件 | 每行字段 |
| --- | --- |
| `predictions.jsonl` | `idx`、`sentence`、最终 `prediction` |
| `prompts.jsonl` | `idx`、各阶段 `prompts` |
| `statuses.jsonl` | `idx`、`status`、`error` |
| `process.jsonl` | `idx`、`retrieval`、初判与后续响应 `responses`、`parsed`、调用 `created_at` |

待执行句的状态为 `pending`，弃权句为 `skipped_abstained`。这两类与失败记录的 `prediction` 均为 `null`，原始错误响应保存在 `process.jsonl`。内部 `prompts/records.json` 保留完整提示词与检索快照以便恢复运行，`attempts.jsonl` 追加每次在线尝试；`summary.json` 与 `manifest.json` 保存状态、输入路径、模型配置及所有尝试的用量。
