# Skill Sentence Self-Annotator

本项目仅保留技能句子的自我标注器。它对每条句子进行五次独立模型采样，解析 `<skill>...</skill>` 字符跨度，聚合共识，并输出正式标注和完整决策。

## 目录

- `code/self_annotator/`：标注、解析、聚合、选择、验证与离线重聚合。
- `code/embedding/`：单条文本、句子数据集和 TRF 词的向量化。
- `code/common/`：标注器所需的文件、哈希和 Qwen 聊天客户端。
- `config/self_annotator.json` 与 `scripts/self_annotator/run.ps1`：配置和运行入口。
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

## TRF 辅助技能跨度抽取

各阶段的输入、处理与输出及计算例子见 [TRF 处理流程](TRF.md)。

`code/trf_inference/runner.py` 将相近的 TRF 推理机制适配到 **Skill** 跨度抽取；这不是对原论文 WikiGold 指标的复现。`runner.py` 负责输入、检索、进度与落盘，`code/trf_inference/AskQwen_trf.py` 负责凭据检查、QwenClient 创建、三轮模型对话与响应处理；后者是供运行器导入的模块，不单独作为 CLI 使用。推理入口**不预设输入数据文件路径**：必须提供示例集 `--example-set`、测试集 `--test-set`、自我标注决策 `--decisions`、TRF 词表 `--trf-input` 和 TRF 向量 `--trf-embeddings`。示例集只使用 `accepted` 与 `negative` 决策；查询文件中的人工标签即使存在也会在加载时丢弃。

示例集和测试集的句子向量会自动从项目的 `output/context_embeddings/` 查找：输入 `.../skill_sentences.json` 对应 `output/context_embeddings/skill_sentences.pkl`，不受 JSON 所在目录影响。找不到同名 `.pkl` 时会报出预期路径；特殊文件名可分别用 `--demo-embeddings`、`--query-embeddings` 显式覆盖。最终解析出的输入与向量文件路径及 SHA-256 都写入运行的 `manifest.json`。

以下命令在项目根目录运行，使用当前已有文件。先设置公共输入参数：

```powershell
$trfInputs = @(
  "--example-set", "data/raw/skill_sentences.json",
  "--test-set", "data/raw/synthetic_jd_sentences_100.json",
  "--decisions", "output/self_annotator/self-annotator-0921/selected/decisions.jsonl",
  "--trf-input", "output/TRF/trf.json",
  "--trf-embeddings", "output/context_embeddings/TRF_trf.pkl"
)
```

完整 dry-run 只生成提示词与检索证据，不需要 API 凭据或网络调用：

```powershell
python .\code\trf_inference\runner.py --run-id "trf-inline-dry-$(Get-Date -Format yyyyMMdd-HHmmss)" @trfInputs --dry-run
```

在线冒烟测试需要先设置 `DASHSCOPE_API_KEY` 与 `DASHSCOPE_BASE_URL`，然后使用新的运行 ID：

```powershell
python .\code\trf_inference\runner.py --run-id "trf-inline-smoke-$(Get-Date -Format yyyyMMdd-HHmmss)" @trfInputs --limit 1
```

也可以使用 `scripts/trf_inference/run.ps1`，传入 `-ExampleSet`、`-TestSet`、`-Decisions`、`-TrfInput`、`-TrfEmbeddings` 和 `-RunId`。旧参数名 `--demo-input`/`--query-input`（PowerShell 中 `-DemoInput`/`-QueryInput`）仍是示例集/测试集参数的别名。`--neighbors`、`--examples`、`--trf-top-k` 默认分别为 50、16、5；还可指定 `--limit`、`--model` 和 `--resume`。恢复运行时须重传相同的输入参数和排序规则。

运行时默认在 stderr 显示输入校验、提示词生成计数，以及在线推理每条查询的 Stage 1/2/3 和结果；最终 JSON 摘要仍输出到 stdout。自动化脚本可传 `--no-progress`（PowerShell 为 `-NoProgress`）关闭进度。

`code/trf_inference/ranking.py` 独立负责示例检索和评分：先按句子向量余弦相似度取前 `--neighbors` 条（默认 50），再按 `--ranking-rule` 的分数降序、相似度降序、idx 升序取 `--examples` 条（默认 16）。三种规则是：`exact_votes`（默认；正例取已接受跨度 `exact_votes` 的平均值，负例取 `no_skill_votes`）、`span_f1`（逐次标注的完整跨度集合与最终保留集合的 F1 平均值）、`span_jaccard`（对应的 Jaccard 平均值）。后两种把无效回答计 0，需读取自标注运行的 `aggregated/uncertainty_audit.jsonl`；默认从 `--decisions` 的同一运行目录自动寻找，也可用 `--uncertainty-audit` 指定，PowerShell 参数为 `-RankingRule`、`-UncertaintyAudit`。与查询属于同一数据集或 idx/句子完全相同的示例会被排除。每条入选示例再与全部 TRF 向量比较，选出最相近的 top-k TRF。Stage 2 仅向模型展示示例句子和 TRF，不提供任何示例的人工标签或自标注结果。

例如，使用 `extractor-1031` 决策时可在命令末尾加 `--ranking-rule span_f1` 或 `--ranking-rule span_jaccard`。评分方式、分数来源及审计文件哈希会写入运行产物；旧排序版本的运行快照不能用新代码 `--resume`，请使用新 run-id。

三个阶段在每条查询的独立对话中顺序执行，分别生成可能的技能词、目标 TRF 和最终 Skill 跨度。Stage 3 要求模型只返回 `{"annotated_sentence":"Use <skill>SQL</skill> ."}`：复制完整原句，并仅在 Skill 两端插入标记；无技能时返回未加标记的完整原句。程序严格核对去掉标记后与原句逐字符一致，再生成最终 `prediction` 的 `has_skill` 和 `spans`；`start`、`end` 是 Python 字符串的零基半开偏移。输入原句含字面量 `<skill>` 或 `</skill>` 时会在调用前报错。标记格式错误、原句被删改以及请求失败会保留原始响应和错误状态，预测保持 `null`。

运行产物位于 `output/trf_inference/<run-id>/`。新运行的逐句结果分为四个 JSONL 文件，每行对应同一 `idx`，按 idx 升序排列：

| 文件 | 每行字段 |
| --- | --- |
| `predictions.jsonl` | `idx`、`sentence`、最终 `prediction` |
| `prompts.jsonl` | `idx`、三轮 `prompts` |
| `statuses.jsonl` | `idx`、`status`、`error` |
| `process.jsonl` | `idx`、`prompt_version`、`retrieval`、三轮原始 `responses`、`parsed`、调用 `created_at` |

dry-run 或失败记录的 `prediction` 为 `null`；原始错误响应仍在 `process.jsonl`。新运行不生成综合 `results.jsonl`。内部 `prompts/records.json` 保留完整提示词与检索快照以便恢复运行，`attempts.jsonl` 追加每次在线尝试；`summary.json` 与 `manifest.json` 保存状态、输入 SHA-256、模型配置及所有尝试的用量。已有目录不会被新运行覆盖。`--resume` 会核对输入、提示词版本和快照，跳过完成项并从 Stage 1 重试失败项；新版标记格式须使用新 run-id，不能恢复旧版数字偏移快照。新版 dry-run 后可以用同一 run-id 加 `--resume` 进行在线调用。

`TRF-1101` 已按此格式离线导出 100 条记录。下列命令可重复核验；它不调用模型，保留原始 `results.jsonl`、`attempts.jsonl` 和 manifest：

```powershell
python .\code\trf_inference\export_run.py --run-id TRF-1101
```
