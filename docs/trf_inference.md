# TRF 辅助技能跨度抽取（TRF Inference）

## 总体流程结构

```text
示例句子 + 自我标注器的 selected/decisions.jsonl
        │
        ├─ extract_trf.py → trf.json → embed_trfs.py       TRF 词表和词向量
        │
        └─ 示例句子、目标句子 → embed_sentences.py         句子向量
                    │
                    ▼
demo_retrieval/     直接检索或复用快照，默认 50 条近邻 → 16 条示例
        │
        ▼
trf_inference/core.py + TRF 向量 → 每条入选示例匹配前 5 个 TRF
        │
        ▼
prompts/records.json     固定目标句、示例、匹配结果和三段提示词
        │
        ├─ preview.py    离线预览到此结束
        ▼
AskQwen_trf.py           Stage 1 复用自标注或共享裁决 → Stage 2 推断 TRF → Stage 3 标注原句
        │
        ▼
skill_spans.py           校验标签和原文，生成零基字符区间
        │
        ▼
attempts.jsonl           每句每次尝试追加一行，保留失败和重试
        │
        ▼
inference_outputs.py     按 idx 导出预测、提示词、状态、过程和汇总
```

下文命令在项目根目录执行，各节 **Input** 中的文件路径均相对于项目根目录。示例使用自标注运行 ID `skill-annotations`、检索快照 ID `skill-f1-demo` 和推理运行 ID `trf-demo`。使用自己的运行时，请同步替换路径中的 ID。只接收内存数据的步骤列出 Python 变量名。

初次使用先按第 1.2～1.3 节准备输入。已有兼容的词表、向量和检索快照时，可直接[离线预览](demo_retrieval.md#一次生成两分支读取)或[在线运行](../README.md#trf-辅助技能跨度抽取)。

直接检索和快照检索保留相同的自标注来源字段，基线将其写入 `settings.upstream`。新建、预览和续跑均检查来源，续跑复用冻结提示词。当前模板的文字变动仅影响新运行。

TRF 提取将上游自标注身份写入 `trf.json`。完整文件仅含 `mode`（值为 `trf`）、`parameters`、`corpus`、`trfs`、`annotation`、`inputs`。`extract_trfs()` 的内存结果只有前四项。嵌入阶段与推理阶段均核对该身份。词向量 PKL 的配套 `.meta.json` 记录词集合、模型、维度、预处理方式（`preprocessing="literal_word"`）及向量摘要。复用前验证这些证据，允许相同词集合与嵌入配置复用向量，排名以本次词表为准。运行身份还包括实际 TRF、向量及元数据摘要。缺少元数据的向量需要重建。

## 1. TRF 推理主流程

### 1.1 运行入口与全局参数

**[scripts/trf_inference/run.ps1](../scripts/trf_inference/run.ps1)**、**[code/trf_inference/runner.py](../code/trf_inference/runner.py)**、**[code/common/inference_lifecycle.py](../code/common/inference_lifecycle.py)**

#### Input

| 用途              | PowerShell 参数               | Python 参数                     | 输入路径示例或参数说明                                                                                                                                                       |
| ----------------- | ----------------------------- | ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 本次推理          | `-RunId`                    | `--run-id`                    | 必填，如 `trf-demo`。新运行使用未占用的名称                                                                                                                                |
| 目标句子          | `-TestSet`                  | `--test-set`                  | `data/raw/skill_sentences.json`                                                                                                                                            |
| TRF 词表          | `-TrfInput`                 | `--trf-input`                 | `output/TRF/skill-annotations/trf.json`                                                                                                                                    |
| TRF 词向量        | `-TrfEmbeddings`            | `--trf-embeddings`            | `output/context_embeddings/skill-annotations_trf.pkl`                                                                                                                      |
| 示例句子          | `-ExampleSet`               | `--example-set`               | 直接检索必填，示例为 `data/raw/skill_sentences.json`                                                                                                                       |
| 自标注决策        | `-Decisions`                | `--decisions`                 | 直接检索必填，示例为 `output/self_annotator/skill-annotations/selected/decisions.jsonl`                                                                                    |
| 目标句决策 | `-QueryDecisions` | `--query-decisions` | 示例集决策未覆盖目标句时必填，两种检索模式均可指定 |
| 示例句向量        | `-DemoEmbeddings`           | `--demo-embeddings`           | 直接检索时根据示例集文件名查找 `output/context_embeddings/skill_sentences.pkl`                                                                                             |
| 目标句向量        | `-QueryEmbeddings`          | `--query-embeddings`          | 直接检索时根据测试集文件名查找，本例也用 `output/context_embeddings/skill_sentences.pkl`                                                                                   |
| 跨度审计          | `-UncertaintyAudit`         | `--uncertainty-audit`         | 直接检索按跨度集合评分时自动查找 `output/self_annotator/skill-annotations/aggregated/uncertainty_audit.jsonl`                                                              |
| 复用快照          | `-RetrievalInput`           | `--retrieval-input`           | 快照检索必填，传入目录 `output/demo_retrieval/skill-f1-demo/`                                                                                                              |
| 模型配置          | `-Config`                   | `--config`                    | 在线入口默认读取 [`config/self_annotator_qwen.json`](../config/self_annotator_qwen.json)，其中引用 [`config/annotation_defaults.json`](../config/annotation_defaults.json) |
| 模型名            | `-Model`                    | `--model`                     | `args.model` 可覆盖配置中的 `config["model"]["name"]`                                                                                                                    |
| 近邻数、示例数    | `-Neighbors`、`-Examples` | `--neighbors`、`--examples` | 直接检索默认 50、16。快照模式沿用保存值                                                                                                                                      |
| 示例排序          | `-RankingRule`              | `--ranking-rule`              | 默认 `exact_votes`，另可选 `span_f1`、`span_jaccard`                                                                                                                   |
| 每条示例的 TRF 数 | `-TrfTopK`                  | `--trf-top-k`                 | 默认 5，独立于公共检索参数                                                                                                                                                   |
| 推理句数          | `-Limit`                    | `--limit`                     | 按 `idx` 升序取前 N 句，省略时处理全部                                                                                                                                     |
| 并发与恢复        | `-Workers`、`-Resume`     | `--workers`、`--resume`     | 默认串行，用原 Run ID 恢复时可以调整并发数                                                                                                                                   |
| 关闭进度          | `-NoProgress`               | `--no-progress`               | 隐藏标准错误流中的进度，标准输出保留 JSON 摘要                                                                                                                               |

新建运行与预览都要指定目标句子、TRF 词表和词向量，再从直接检索和快照检索中选一种。直接检索时可显式指定句向量和审计文件的路径。恢复时可省略上述数据路径，所需运行文件见[基线断点恢复](../README.md#trf-和-helpfulness-基线断点恢复)。

`-PythonExecutable` 可指定 PowerShell 脚本调用的解释器，默认为 `python`。在线运行的近邻数、示例数、每例 TRF 数、并发数和指定的句数限制均使用正整数。

#### Process

- PowerShell 将参数转发给 `runner.py`。公共流程读取配置，解析服务商，调用 TRF 分支加载数据、生成提示词，再按句调度模型请求。
- 基线复用自标注配置中的模型和部分生成参数。Stage 1 直接使用目标句的自标注共识。未决句共享一次裁决，弃权句跳过。其余句子的 Stage 2、3 分别请求一次，温度固定为 `0.0`。默认配置展开后的主要参数如下。

  ```text
  model.name=qwen3.7-plus
  model.enable_thinking=false
  model.structured_output=true
  response_format.type=json_object
  generation.temperature=0.0
  generation.max_tokens=1024
  generation.timeout_seconds=120
  generation.max_retries=5
  ```
- 每阶段的输出上限、超时与尝试次数来自 `generation`。默认每阶段最多尝试 5 次，含首次。基线使用 JSON 对象模式，选择 GPT 配置也不会套用自标注器的单字段严格 Schema。
- 服务商由配置决定。Qwen 读取 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。OpenAI 读取 `OPENAI_API_KEY`，可选的 `OPENAI_BASE_URL` 默认是 `https://api.openai.com/v1`。仅改 `-Model` 不会切换服务商。离线预览不读取模型凭据。

#### Output

正式运行写入 `output/trf_inference/<run-id>/`，预览单独写入 `output/trf_inference/.previews/<run-id>/`。已有目录不会被新运行覆盖。下文推理阶段使用的输出短路径均相对于对应运行目录。

### 1.2 从自标注决策提取 TRF 词表

**[code/extract_trf.py](../code/extract_trf.py)**

#### Input

- [`data/raw/skill_sentences.json`](../data/raw/skill_sentences.json)（示例句子，`--input` 的默认路径，读取 326 句的 `idx` 和 `sentence`）
- `output/self_annotator/skill-annotations/selected/decisions.jsonl`（完整自标注决策，由 `--run-id skill-annotations` 定位，读取 `idx`、`sentence`、`status` 和 `accepted_span_details`）
- `output/self_annotator/skill-annotations/manifest.json`（发布状态、协议、配置与输入摘要、选中范围和决策摘要）

提取词表时只做三类数据校验。

1. **运行已完成。** [自我标注器](self_annotator.md)的运行状态须为 `completed` 或 `completed_with_errors`。
2. **编号与原句一致。** 示例集和决策的 `idx` 必须一一对应，每个编号的 `sentence` 须逐字符一致。只标了前 10 句的运行无法覆盖 326 句的完整示例集。
3. **技能跨度合法。** `accepted` 决策须包含至少一个跨度。每个跨度的整数边界须满足 `0 <= start < end <= len(sentence)`，且 `sentence[start:end] == text`，各跨度不能重叠。

#### Process

1. **确定统计语料。** `accepted` 为正例，`negative` 为负例。`unsolved`、`abstained` 等其余状态只计入排除数量，不参与词频、句频和互信息计算。
2. **收集候选词。** 按字面空格切分，保留原始字符区间。执行 Unicode `casefold` 并去掉词两端的 Unicode 标点，跳过空词。
3. **统计整句中的出现情况。** 对已纳入的正负例和其中的正例分别计数。词频计算每次出现，句频按每句至多一次计算。
4. **筛选正相关词。** 设纳入统计的 $N$ 个句子中有 $N_+$ 个正例。对候选词 $w$，$f(w)$ 为总出现次数，$n(w)$ 为含该词的句数。只统计正例时，对应的词频和句数分别记为 $f_+(w)$ 和 $n_+(w)$。

   默认要求 $n_+(w) \geq 2$。词频比 $R(w)$ 须严格小于 $\rho$（默认 `--rho 3.0`），提升度 $\mathrm{lift}(w)$ 须严格大于 1。

   $$
   R(w)=\frac{f(w)}{f_+(w)}<\rho,
   \qquad
   \mathrm{lift}(w)=\frac{n_+(w)/n(w)}{N_+/N}>1
   $$
5. **排序。** 用二元变量 $X_w$ 表示句中是否出现词 $w$，用 $Y$ 表示句子是否为正例。根据两者的 $2\times 2$ 列联表计算联合概率 $p(x,y)$ 和边缘概率 $p(x)$、$p(y)$。互信息使用自然对数，只对计数非零的格子求和。

   $$
   \mathrm{MI}(w)=\sum_{p(x,y)>0} p(x,y)\ln\frac{p(x,y)}{p(x)\,p(y)}
   $$

   按互信息降序排列，互信息相同时按词的字典序升序排列。默认最多保留 40 个词。

#### Output

- `output/TRF/skill-annotations/trf.json`（`--run-id skill-annotations` 对应的默认输出路径，可用 `--output` 指定其他路径。第 1.3 节从 `trfs` 数组读取 `rank` 和 `word`）

`run()` 将结果字典 `result` 写入上述文件并返回。以下是归档文件 `output/TRF/annotator-1215/trf.json` 中的第一条词表记录，对应 `result["trfs"][0]`。

```json
{
  "rank": 1,
  "word": "english",
  "mutual_information": 0.015090490638922477,
  "token_count_skill_group": 17,
  "token_count_all_groups": 17,
  "frequency_ratio": 1.0,
  "lift": 1.3593073593073595,
  "document_count_skill_group": 15,
  "document_count_all_groups": 15
}
```

| 字段                           | 含义                                               | 对应公式中的符号     |
| ------------------------------ | -------------------------------------------------- | -------------------- |
| `rank`                       | 该词在最终词表中的排名，从 1 开始                  | —                   |
| `word`                       | 规范化后的词                                       | $w$                |
| `mutual_information`         | 句中是否出现该词与句子是否为正例之间的互信息       | $\mathrm{MI}(w)$   |
| `token_count_skill_group`    | 该词在正例句中的总出现次数                         | $f_+(w)$           |
| `token_count_all_groups`     | 该词在正负例句中的总出现次数                       | $f(w)$             |
| `frequency_ratio`            | 该词在正负例中的总出现次数除以它在正例中的出现次数 | $R(w)$             |
| `lift`                       | 含该词的句子中，正例占比是整体正例占比的多少倍     | $\mathrm{lift}(w)$ |
| `document_count_skill_group` | 含该词的正例句数，每句至多计一次                   | $n_+(w)$           |
| `document_count_all_groups`  | 含该词的正负例总句数，每句至多计一次               | $n(w)$             |

### 1.3 句子与 TRF 向量化

**[embed_sentences.py](../code/embedding/embed_sentences.py)**、**[embed_trfs.py](../code/embedding/embed_trfs.py)**、**[context_embedding.py](../code/embedding/context_embedding.py)**

#### Input

- `data/raw/skill_sentences.json`（本例示例集和测试集共用的句子文件，读取 `idx` 和 `sentence`）
- `output/TRF/skill-annotations/trf.json`（第 1.2 节生成的 TRF 词表，读取 `trfs` 中的 `rank` 和 `word`）

#### Process

- 句子按唯一整数 `idx` 升序排列。TRF 按 `rank` 升序排列，排名从 1 开始且连续，`word` 必须非空、互不重复。
- 向量化脚本使用 `qwen3.7-text-embedding`，每批最多 20 条，每条返回 1,536 维向量。按响应中的索引还原顺序，检查数量、索引、维度和数值，全部成功后写入 PKL。
- PKL 只保存键和向量，改过句子但沿用相同文件名与 `idx` 时，应重新生成。需要保留旧文件时用 `--output` 指定新路径。

#### Output

- `output/context_embeddings/skill_sentences.pkl`（句子向量，以整数 `idx` 为键）
- `output/context_embeddings/skill-annotations_trf.pkl`（TRF 词向量，以字符串 `word` 为键）

### 1.4 加载与对齐推理输入

**[trf_inference/runner.py](../code/trf_inference/runner.py)**、**[demo_retrieval/runtime.py](../code/demo_retrieval/runtime.py)**、**[demo_retrieval/core.py](../code/demo_retrieval/core.py)**、**[snapshot.py](../code/demo_retrieval/snapshot.py)**

#### Input

**两种检索方式共用**

- `data/raw/skill_sentences.json`（测试集，使用 `--test-set` 指定）
- `output/TRF/skill-annotations/trf.json`（TRF 词表，使用 `--trf-input` 指定）
- `output/context_embeddings/skill-annotations_trf.pkl`（TRF 词向量，使用 `--trf-embeddings` 指定）

**直接检索时另需**

- `data/raw/skill_sentences.json`（示例集，使用 `--example-set` 指定，本例与测试集共用）
- `output/self_annotator/skill-annotations/selected/decisions.jsonl`（自标注决策，须用 `--decisions` 显式指定）
- `output/context_embeddings/skill_sentences.pkl`
- `output/self_annotator/skill-annotations/aggregated/uncertainty_audit.jsonl`（仅 `span_f1` 和 `span_jaccard` 需要）

**复用[公共检索快照](demo_retrieval.md)时另需**

- `output/demo_retrieval/skill-f1-demo/manifest.json`（检索参数与来源）
- `output/demo_retrieval/skill-f1-demo/records.json`（目标句、近邻与入选示例）
- `output/demo_retrieval/skill-f1-demo/selected_vectors.json`（入选示例的单位向量）

将快照目录 `output/demo_retrieval/skill-f1-demo/` 传给 `--retrieval-input`，不能同时传入直接检索专用参数。

#### Process

- **共同检查。** 测试集按 `idx` 排序，只保留 `idx` 与 `sentence`，丢弃其他字段。词向量的键必须与 TRF 词表完全一致，维度与句向量一致。
- **直接检索的来源。** TRF 须显式指定决策文件。
- **直接检索的数据。** 决策与示例集的 `idx` 必须一一对应，原句逐字符一致。只让 `accepted` 和 `negative` 进入示例池。所有向量按 L2 范数归一化。
- **快照检索。** 公共模块检查快照格式和类型、完整测试集的数量、`idx` 和原句。每条查询的入选示例不能重复或包含自身，伪标注和技能跨度须合法。单位向量须覆盖全部入选示例，维度与清单一致。
- **查询范围。** `--limit N` 选取按 `idx` 排序的前 N 句。

#### Output

`load_inputs()` 返回内存字典 `inputs`，本步不写文件。

- `inputs["queries"]`（按 `idx` 升序排列的全部目标句）
- `inputs["by_idx"]`（按目标句 `idx` 索引的近邻与入选示例，直接检索时按第 1.5 节计算，复用快照时直接读取）
- `inputs["demo_vectors"]`（示例句单位向量，以整数 `idx` 为键）
- `inputs["trf_words"]`（按 `rank` 升序排列的 TRF 词名列表）
- `inputs["trf_vectors"]`（TRF 单位向量，以字符串 `word` 为键）
- `inputs["dimension"]`（句向量与 TRF 词向量的共同维度）
- `inputs["eligible_examples"]`（合格示例总数，读取快照时取自清单）
- `inputs["parameters"]`（实际使用的近邻数、示例数和排序规则）
- `inputs["ranking_metadata"]`（仅含与排序规则配套的 `tie_break`）
- `inputs["paths"]`（各输入文件或目录的绝对路径）
- `inputs["source"]`（检索方式及快照目录，直接检索时目录为 `None`）

### 1.5 检索近邻与重排示例

**[demo_retrieval/ranking.py](../code/demo_retrieval/ranking.py)**、**[demo_retrieval/cli.py](../code/demo_retrieval/cli.py)**

#### Input

**直接检索使用的文件**

- `data/raw/skill_sentences.json`（本例示例集和测试集共用的句子文件）
- `output/context_embeddings/skill_sentences.pkl`（本例示例句和目标句共用的句向量）
- `output/self_annotator/skill-annotations/selected/decisions.jsonl`（自标注决策，用于筛选合格示例并计算一致性分数）
- `output/self_annotator/skill-annotations/manifest.json`（核对发布身份及所消费的决策和审计）
- `output/self_annotator/skill-annotations/aggregated/uncertainty_audit.jsonl`（仅 `span_f1` 和 `span_jaccard` 需要，可用 `--uncertainty-audit` 指定同一批采样的审计文件）

**`rank_examples()` 使用的内存变量**

- `query`（当前目标句的 `idx` 和 `sentence`）
- `inputs["demos"]`（合格示例列表，每条示例的 `demo["score_source"]` 保存所选排序规则的一致性分数及依据）
- `inputs["same_dataset"]`（示例集与测试集按 `idx` 排序后的编号和原句是否完全相同）
- `inputs["query_vectors"]`（目标句单位向量，以目标句的 `idx` 为键）
- `inputs["demo_vectors"]`（示例句单位向量，以示例句的 `idx` 为键）
- `neighbors`（按相似度选取的近邻数，默认 50）
- `examples`（重排后保留的示例数，默认 16）

审计记录按 `idx` 与全部决策一一对应，行顺序可不同。`exact_votes` 不接受额外的审计文件。各规则所需字段和校验条件见[公共检索说明](demo_retrieval.md#排序与伪标注)。

#### Process

**第一轮按语义相似度取近邻。** 仅使用 `accepted` 和 `negative` 示例。选择 `span_f1` 或 `span_jaccard` 时，先排除有效回答不足 3 次的示例，再计算相似度。若两个数据集排序后的 `idx` 和原句完全相同，排除与目标句同 `idx` 的示例。不同数据集只排除 `idx` 和原句都相同的示例。对剩余示例计算单位向量点积，即余弦相似度。按相似度降序、`idx` 升序取前 `neighbors` 条，默认 50 条。

**第二轮按自标注一致性重排。** 只在上述近邻中取前 `examples` 条，默认 16 条。候选不足时保留实际数量。只有前一项相同才比较下一项。

| 排序规则 | 第一项 | 第二项 | 第三项 | 第四项 |
| --- | --- | --- | --- | --- |
| `span_f1`、`span_jaccard` | 一致性分数降序 | 有效回答数降序 | 余弦相似度降序 | `idx` 升序 |
| `exact_votes` | 一致性分数降序 | 余弦相似度降序 | `idx` 升序 | — |

每次重排只选用一种规则。三种规则都以最终自标注决策为参照，衡量多次回答的一致性。

**1. `exact_votes`（默认）侧重每个保留跨度获得的支持票数**

- **正例。** 从 `accepted_span_details` 读取每个保留跨度的精确匹配票数 `exact_votes`。若最终保留 $m$ 个跨度，第 $j$ 个跨度获得 $v_j$ 票，则取这 $m$ 个票数的算术平均值。

  $$
  S_{\mathrm{votes}}=\frac{1}{m}\sum_{j=1}^{m}v_j
  $$

- **负例。** 直接取 `existence_consensus.no_skill_votes`，即回答“无技能”的次数。

分数以票数为单位。只要保留跨度的票数不变，回答中额外标出的跨度就不会降低正例得分。

**2. `span_f1` 侧重每次回答的精确率与召回率**

这里的回答来自[自我标注器](self_annotator.md#16-存在性投票与跨度共识)对同一句示例的独立采样。$V$ 为通过解析和跨度校验的回答数（`valid_votes`），包括明确判断无技能的空集合。多标、漏标或与最终决策不同的回答，只要通过校验也计入 $V$。请求失败或解析、校验失败计入 `invalid_votes`，仅用于审计。

1. 读取第 $i$ 次有效回答的跨度集合 $A_i$，从最终决策中取得保留集合 $F$。负例的 $F$ 为空集。
2. 统计匹配的跨度数 $|A_i\cap F|$，计算单次 F1。精确率衡量本次标出的跨度中有多大比例被最终保留，召回率衡量最终保留的跨度中有多大比例被本次标出。
3. 将这 $V$ 次回答的 F1 相加，再除以 $V$。

$$
f_{F1}(A_i,F)=\frac{2|A_i\cap F|}{|A_i|+|F|},
\qquad
S_{F1}=\frac{\sum_{i=1}^{V} f_{F1}(A_i,F)}{V}
$$

**3. `span_jaccard` 侧重两组跨度的整体重合程度**

1. 对同一组 $A_i$ 和 $F$，分别统计双方都标出的跨度数（交集）和任一方标出的不同跨度总数（并集）。
2. 用交集大小除以并集大小，得到单次交并比。多标和漏标的跨度都只计入并集。
3. 将有效回答的交并比相加，同样除以 $V$。

$$
f_J(A_i,F)=\frac{|A_i\cap F|}{|A_i\cup F|},
\qquad
S_J=\frac{\sum_{i=1}^{V} f_J(A_i,F)}{V}
$$

#### Output

- `inputs["by_idx"][idx]["nearest"]`（按余弦相似度排序的近邻，对应 `rank_examples()` 返回的 `nearest`）
- `inputs["by_idx"][idx]["demonstrations"]`（按一致性分数重排后入选的示例，对应 `rank_examples()` 返回的 `selected`，供第 1.6 节匹配 TRF）

### 1.6 为示例匹配 TRF

**[code/trf_inference/core.py](../code/trf_inference/core.py)**

#### Input

`attach_trfs(evidence, inputs, trf_top_k=top_k)` 直接使用第 1.4～1.5 节准备的内存变量，无需再读文件。

- `evidence`（当前目标句的检索结果，取自 `inputs["by_idx"][idx]`，其中 `idx = query["idx"]`）
- `evidence["nearest"]`（按相似度排序的近邻列表，保留供查询）
- `evidence["demonstrations"]`（重排后入选的示例列表，循环变量 `demo` 表示其中一条示例）
- `inputs["demo_vectors"][demo["idx"]]`（当前示例的句子单位向量，按示例自身的 `idx` 取出）
- `inputs["trf_words"]`（按词表排名升序排列的 TRF 词名列表）
- `inputs["trf_vectors"][word]`（词名 `word` 对应的 TRF 单位向量）
- `trf_top_k`（每条示例最多保留的 TRF 数，调用方用 `args.trf_top_k` 设置 `top_k`，未指定时取 5）

#### Process

1. 对每条入选示例，逐词计算示例向量与 TRF 向量的余弦相似度。
2. 按相似度降序、原词表排名升序、词名升序排列，取前 `trf_top_k` 个，默认 5 个。词表不足时取全部可用词。
3. 从公共检索结果复制示例编号、原句、决策状态、相似度和一致性信息，去掉伪标注。只给 `demonstrations` 添加 `trfs`，不改写共享快照。

#### Output

`attach_trfs()` 返回的字典由调用方保存为 `retrieval`，本步不单独写文件。

- `retrieval["nearest"]`（近邻列表，保留原排序，不附加 TRF）
- `retrieval["demonstrations"]`（入选示例列表，传给第 1.7 节的 `build_prompts(query, retrieval)`）
- `retrieval["demonstrations"][i]["trfs"]`（第 `i` 条示例匹配的 TRF 列表，`i` 从 0 开始，每项包含词名 `word` 和余弦相似度 `similarity`）

生成提示词后，程序将 `retrieval` 存入每条目标句记录的同名字段。

- `output/trf_inference/trf-demo/prompts/records.json`（正式运行，按目标句 `idx` 查找对应记录）
- `output/trf_inference/.previews/<run-id>/prompts/records.json`（离线预览，`<run-id>` 为预览运行 ID）

### 1.7 三阶段对话

**[core.py](../code/trf_inference/core.py)**、**[AskQwen_trf.py](../code/trf_inference/AskQwen_trf.py)**、**[skill_prompts.py](../code/common/skill_prompts.py)**

#### Input

**新建运行时生成提示词**

`build_prompts(query, evidence)` 使用两个内存变量，一次生成三段用户提示词。

- `query`（当前目标句，`query["sentence"]` 提供三段提示词共用的原句）
- `evidence`（调用方传入第 1.6 节返回的 `retrieval`。Stage 2 从 `evidence["demonstrations"]` 读取入选示例的 `sentence` 和 `trfs` 中的 `word`）

**恢复运行时读取的文件**

- `output/trf_inference/trf-demo/prompts/records.json`（已保存的目标句、目标句决策、检索结果和三段提示词，恢复时直接复用）
- `output/trf_inference/trf-demo/manifest.json`（运行清单，从 `manifest["settings"]["model"]` 和 `manifest["settings"]["generation"]` 读取模型与生成参数）
- `output/trf_inference/trf-demo/attempts.jsonl`（整句尝试日志，用于跳过已完成的目标句。尚无提交记录时可不存在）

**`run_conversation(client, prompt_record, generation)` 使用的内存变量**

- `client`（模型客户端，通过 `client.chat()` 发出请求）
- `prompt_record`（当前目标句的记录，包含 `idx`、`sentence`、`query_decision`、`retrieval` 和 `prompts`）
- `generation`（取自 `manifest["settings"]["generation"]`，每次请求读取 `temperature` 和 `max_tokens`）
- `messages`（函数为每句新建的对话列表，按阶段依次追加用户提示词和模型回答）

**确定初判。** [公共模块](../code/common/initial_assessment.py)从 `query_decision` 读取目标句的状态和已校验的跨度。正例按位置保留技能词及重复项，负例传入空列表。两者都将[初步标注](../code/common/prompt_template/stage1.txt)放在 Stage 2 用户消息开头。只有未决句发送[五次采样裁决任务](../code/common/prompt_template/adjudicate_stage1.txt)，两路共用裁决结果。弃权句整句跳过，补齐五次有效回答后可[续跑](../README.md#trf-和-helpfulness-基线断点恢复)。

以下示例沿用[自我标注器说明](self_annotator.md)中的同一句话，展示 `prompt_record` 的 `idx` 和 `sentence`。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive ."
}
```

#### Process

| 阶段 | 已有共识 | 未决句 |
| --- | --- | --- |
| Stage 1 | 无模型请求 | 首次发送 1 条消息，其他分支复用裁决 |
| Stage 2 | 1 条消息，包含初标和 TRF 任务 | 3 条消息，包含裁决问答和 TRF 任务 |
| Stage 3 | 3 条消息，结合初标、TRF 线索和标注任务 | 5 条消息，另含裁决问答 |

已有共识时，Stage 2 用户消息中的初标部分如下。

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "Work in a way that is patient-centred and inclusive ."
Preliminary annotation: {"has_skill": true, "skills": ["patient-centred", "inclusive"]}
Use it as a reference. It may omit Skills or contain incorrect spans.
```

<details>
<summary>查看归档示例的三段提示词（为阅读换行，Stage 2 只展示第一条例句）</summary>

**Stage 1**

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List
each possible skill term, or represent None with has_skill=false and skills=[]. Return only a
JSON object with boolean has_skill and string-list skills. If has_skill=true, skills must be
nonempty.
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

**Stage 2**

```text
TRFs are corpus-level terms related to Skill extraction. Based on the example sentences and
their vector-matched TRFs, infer relevant TRFs for the target sentence. These TRFs are
retrieval cues, not verified Skill spans or ground-truth annotations. Return only a JSON
object: {"trfs": ["term", ...]}. An empty list is allowed.
Target sentence: "Work in a way that is patient-centred and inclusive ."
Example 1: "You enjoy providing the best possible service demonstrating persistence patience and attentiveness ."
TRFs: ["responsibilities", "skills", "requirements", "leadership", "agile"]
```

**Stage 3**

```text
TRFs can also provide cues to peripheral wording, such as expressions of experience,
proficiency, and job requirements. Use these cues together with the sentence context to
distinguish peripheral wording from the skill concept itself. Retain words needed to specify
the skill's object, domain, tool, or method; exclude wording that only describes experience,
degree of proficiency, or requirements. For example, in experience in project planning, mark
project planning. TRFs are auxiliary cues, not verified skill boundaries.
Using the earlier Skill-term assessment and inferred TRFs, mark only Skill spans in the
target sentence. Copy the target sentence character for character and only insert <skill>
immediately before each Skill span and </skill> immediately after it. Preserve every space,
punctuation mark, letter case, and other character exactly; do not rewrite or infer text.
Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no
Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and
confirm the result is identical to the target sentence. Return only a JSON object with
exactly one field, annotated_sentence, and no explanation. Positive example:
{"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example:
{"annotated_sentence":"No explicit skill ."}.
Target sentence: "Work in a way that is patient-centred and inclusive ."
```

</details>

#### Output

**内存中的提示词和回答**

- `prompt_record["prompts"]`（`build_prompts()` 返回的字典，键为 `stage1`、`stage2` 和 `stage3`）
- `result`（`run_conversation()` 返回的整句尝试记录，包含 `idx`、`created_at`、`status`、`error`、`responses`、`parsed` 和 `prediction`）
- `result["responses"]`（对应 `responses`，保存初判来源及内容、后续原始响应，未收到响应的阶段为 `None`。收到 Stage 3 回答后，函数先按第 1.8 节完成校验，再返回 `result`）

**正式运行保存的文件**

- `output/trf_inference/trf-demo/prompts/records.json`
- `output/trf_inference/trf-demo/attempts.jsonl`
- `output/trf_inference/trf-demo/process.jsonl`

以下三段回答取自归档文件 `output/trf_inference/TRF-f1-1215/process.jsonl` 中 `idx=1` 的记录，展示各阶段 `content` 字符串解码后的 JSON。

- `responses["stage1"]["content"]`（Stage 1 历史中的候选技能词）

```json
{"has_skill":true,"skills":["patient-centred","inclusive"]}
```

- `responses["stage2"]["content"]`（Stage 2 推断的目标句 TRF 线索）

```json
{"trfs":["skills","responsibilities","leadership","management","communication"]}
```

- `responses["stage3"]["content"]`（Stage 3 返回的带标签原句，供第 1.8 节解析）

```json
{"annotated_sentence":"Work in a way that is <skill>patient-centred</skill> and <skill>inclusive</skill> ."}
```

本例中，Stage 2 给出的 `leadership` 等词没有出现在原句里。最终保留的是原句里的 `patient-centred` 和 `inclusive`。这也说明 TRF 可以帮助判断语境，但不能直接当作技能跨度。

### 1.8 校验技能标签与字符跨度

**[code/common/skill_spans.py](../code/common/skill_spans.py)**、**[code/self_annotator/parse_answers.py](../code/self_annotator/parse_answers.py)**

#### Input

`run_conversation()` 收到 Stage 3 回答后，直接把以下两个内存变量传给 `parse_response_with_reconstruction(content, sentence)`，无需再读文件。

- `content`（取自 `raw.get("content")`，即第 1.7 节的 `responses["stage3"]["content"]`，包含带标签原句的原始 JSON 字符串）
- `sentence`（取自 `prompt_record["sentence"]`，即未加标签的目标句，用于核对原文和计算字符区间）

基线清单以 `mode="inference"`、`branch="trf"` 标识分支。`settings` 仅含 `config_path`、`model`、`generation`、`stage1_max_tokens`、`limit`、`upstream`、`inputs`、`retrieval`。`upstream` 必含 `annotation`、`query_annotation` 和 `trf`。其中 `trf` 仅含 `trf_sha256`、`vectors_sha256`、`metadata_sha256` 和 `annotation`。`retrieval` 在通用排序参数外还须提供 `trf_top_k`。使用检索快照时，`upstream` 另存 `snapshot` 身份摘要，`inputs` 改用相应的快照路径集合。

新建运行以 `config_sha256` 绑定检查点身份，以 `input_sha256` 绑定冻结输入。发布的 `results_sha256` 用于核验结果文件，不含 `prompts.jsonl`。

续跑和下游读取共用[来源校验](../code/common/run_contract.py)。`responses.stage1` 保存初判内容、`decision_status` 和 `source`，缺少[初判来源标记](../README.md#基线共用目标句初判)的旧对话无法复用。`parsed.stage1` 保存通过校验的 `has_skill`、`skills` 和 `validation_status`。`parsed.stage2` 为 `null`。模型可以在 Stage 3 增删技能、调整边界。

#### Process

1. 直接解析完整 JSON。
2. 扫描 `<skill>` 和 `</skill>`，拒绝空白跨度、标签嵌套、重叠、未配对或未闭合的标签。
3. 去掉标签后若与原句逐字符一致，记为 `exact`。每个跨度按 Python 字符串的零基半开区间 `[start, end)` 定位，满足 `sentence[start:end] == text`。
4. 若文本不一致，只允许代码列出的少数等长乱码替换，例如原句的 `\u0095` 被模型写成 `•`。差异必须位于标签外，回答必须标出至少一个技能，且各跨度都与原句同坐标的切片完全相同。即使同名技能多次出现，也保留实际标记的位置。通过后记为 `projected`，保存替换位置及前后字符。
5. 普通改写、增删字符、改动标签内的文字、坐标不符或改写无技能句都会触发 `format_error`。

#### Output

- `output/trf_inference/trf-demo/predictions.jsonl`（按 `idx` 查看原句和最终 `prediction`）
- `output/trf_inference/trf-demo/process.jsonl`（按 `idx` 对照 Stage 3 的原始回答和 `parsed["stage3"]["reconstruction"]`）
- `output/trf_inference/trf-demo/statuses.jsonl`（按 `idx` 查看 `status` 和 `error`，区分无技能与解析失败）

第 1.7 节的归档样本在 `output/trf_inference/TRF-f1-1215/predictions.jsonl` 中对应以下记录，文件中实际占一行。

```json
{
  "idx": 1,
  "sentence": "Work in a way that is patient-centred and inclusive .",
  "prediction": {
    "has_skill": true,
    "spans": [
      {"text": "patient-centred", "start": 22, "end": 37},
      {"text": "inclusive", "start": 42, "end": 51}
    ]
  }
}
```

### 1.9 导出逐句结果与汇总

**[inference_outputs.py](../code/common/inference_outputs.py)**、**[run_contract.py](../code/common/run_contract.py)**

#### Input

- `output/trf_inference/trf-demo/prompts/records.json`
- `output/trf_inference/trf-demo/attempts.jsonl`
- `output/trf_inference/trf-demo/manifest.json`

#### Process

主线程在正常结束或安全中断时按 `idx` 升序生成四份对齐的 JSONL。每个选中的查询在四份文件中都各有一行。运行中这些文件可能尚未生成或仍是上一次的内容，应查看终端或 `attempts.jsonl`。

| `statuses.jsonl` 中的状态 | 含义                                             | `prediction`             | 续跑行为        |
| --------------------------- | ------------------------------------------------ | -------------------------- | --------------- |
| `complete`                | 初判可用，Stage 2 请求成功，Stage 3 解析通过                   | 含跨度的正例或空跨度的负例 | 校验后跳过      |
| `request_error`           | 某阶段请求失败，保留此前已返回的响应             | `null`                   | 复用有效初判，缺失时裁决，再从 Stage 2 重试 |
| `format_error`            | 裁决格式有误，或 Stage 3 的 JSON、标签或原文校验失败 | `null`                   | 复用有效初判，缺失时裁决，再从 Stage 2 重试 |
| `skipped_abstained` | 弃权，整句未调用模型 | `null` | 补齐五次有效回答后按新决策执行 |
| `pending`                 | 没有已提交的整句尝试                             | `null`                   | 读取目标句决策，按需裁决 |

若正常结束时所有查询均为 `complete` 或 `skipped_abstained`，清单状态为 `completed`。仍有失败时为 `completed_with_errors`，Python 入口返回非零退出码，PowerShell 随之报错。先查逐句状态与错误信息，再决定是否恢复。

#### Output

- `output/trf_inference/trf-demo/predictions.jsonl`
- `output/trf_inference/trf-demo/prompts.jsonl`
- `output/trf_inference/trf-demo/statuses.jsonl`
- `output/trf_inference/trf-demo/process.jsonl`
- `output/trf_inference/trf-demo/summary.json`
- `output/trf_inference/trf-demo/manifest.json`
