# 公共示例检索与快照

[公共检索模块](../code/demo_retrieval/) 为每条目标句选择一组有序示例。TRF 读取示例原文并另配关联词，Helpfulness 读取示例原文和伪标注。两路复用同一份快照时，入选示例及其顺序相同。

## 直接检索的输入与校验

[排序元数据](../code/common/provenance.py)为每条[评分规则](../code/demo_retrieval/ranking.py)指定唯一的同分顺序。检索快照、基线和交互都核对 `ranking_rule` 与 `tie_break` 是否对应。

| 规则 | `tie_break` | 分数相同时的排序 |
| --- | --- | --- |
| `exact_votes` | `score_desc, similarity_desc, idx_asc` | 相似度降序，再按 `idx` 升序 |
| `span_f1`、`span_jaccard` | `score_desc, valid_votes_desc, similarity_desc, idx_asc` | 有效票数降序、相似度降序，再按 `idx` 升序 |

在项目根目录运行。创建快照和两个分支直接检索都需要显式指定以下三项。

| 参数 | 输入 | 校验要点 |
| --- | --- | --- |
| `--example-set` | 示例集 JSON 数组 | 每句有唯一的整数 `idx` 和原文 `sentence` |
| `--test-set` | 查询集 JSON 数组 | 按 `idx` 升序处理，原文不能含保留的技能标签 |
| `--decisions` | 自标注运行的 `selected/decisions.jsonl` | 运行状态为 `completed` 或 `completed_with_errors`，编号与示例集一一对应，原文逐字相同 |

程序按两个 JSON 的文件名在 `output/context_embeddings/` 查找同名 PKL，也可用 `--demo-embeddings` 和 `--query-embeddings` 指定。向量键须覆盖各自数据集的全部编号且无多余项，向量维度须一致。PKL 不含原句，修改原文后应重新生成向量。参见[句子向量化](../README.md#句子向量化)。

只有 `accepted` 和 `negative` 进入示例池。[输入校验](../code/demo_retrieval/core.py)要求 `mode="self_annotation"` 且 `publication_status="published"`。程序核对 `config_sha256` 和 `settings.aggregation_sha256`，按清单核验示例集文件、选中索引及原文，并用 `results_sha256["selected/decisions.jsonl"]` 核对决策文件摘要。

`span_f1` 和 `span_jaccard` 还会用 `results_sha256["aggregated/uncertainty_audit.jsonl"]` 核对实际读取的审计文件摘要，并检查原始采样位置及跨度标签证据。指定其他路径时也执行相同检查。`valid_votes`、`has_skill_votes`、`no_skill_votes` 及跨度的 `exact_votes` 都须为非负整数，票数必须与证据相符。

## 排序与伪标注

1. **选近邻。** 同一数据集排除与查询同 `idx` 的示例，跨数据集排除 `idx` 和原句都相同的示例。按余弦相似度降序取前 50 条，同分时编号小的优先。
2. **按一致性重排。** 按下表的分数降序取前 16 条，数量不足时全部保留。可用 `--neighbors`、`--examples` 和 `--ranking-rule` 调整。

| 规则 | 一致性分数 | 同分时依次比较 |
| --- | --- | --- |
| `exact_votes`（默认） | 正例取保留跨度的精确票数均值，负例取无技能票数 | 相似度高、编号小 |
| `span_f1` | 每次有效回答与最终跨度集合的 F1 均值 | 有效回答多、相似度高、编号小 |
| `span_jaccard` | 每次有效回答与最终跨度集合的 Jaccard 均值 | 有效回答多、相似度高、编号小 |

两种集合规则在选近邻前排除有效回答不足 3 次的示例。两边均为空集时记 1 分，无效回答不计入平均。默认读取决策所属运行的 `aggregated/uncertainty_audit.jsonl`，可用 `--uncertainty-audit` 指定同一批次的审计文件。审计与决策按 `idx` 一一对应。`exact_votes` 不接受该参数。详见[评分实现](../code/demo_retrieval/ranking.py)。

每条示例的 `pseudo_annotation` 来自第一层自标注。正例取 `accepted_span_details` 中互不重叠的连续跨度，满足 `sentence[start:end] == text`。负例的 `spans` 为空列表。

检索仍排除目标句自身。快照的 `records.json` 另存 `query_decision`，由编号和原句完全匹配的自标注决策生成，包含状态和按位置排序的跨度。未决和弃权句不参与示例排序。未决目标另存五个采样位置的有效跨度和存在性共识，来自同次发布的 `parsed/samples.jsonl`。弃权目标保留原状态，供基线续跑时核对补标。示例集未覆盖的测试句对应 `null`，两路基线通过 `--query-decisions` 指定测试集决策。目标句决策和示例伪标注分别使用，详见[基线共用目标句初判](../README.md#基线共用目标句初判)。

## 一次生成，两分支读取

以下离线示例假设已经生成 `skill-annotations` 的自标注结果和[句向量、TRF 词表及词向量](trf_inference.md)。本例的示例集和查询集共用同一份句向量。创建快照时使用尚未占用的检索 ID。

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

## 复用快照时的校验

[快照加载器](../code/demo_retrieval/snapshot.py)读取 `output/demo_retrieval/<retrieval-id>/` 下的三个文件。

| 文件 | 复用时检查的内容 |
| --- | --- |
| `manifest.json` | 运行类型、检索参数、来源、查询与示例数量、向量维度、文件摘要和快照身份 |
| `records.json` | 完整查询集的数量、编号及原文，入选示例是否重复、包含自身或有非法伪标注 |
| `selected_vectors.json` | 向量键与入选示例编号的并集一致，每个向量维度正确、数值有限且已归一化 |

使用 `--retrieval-input` 时仍需提供 `--test-set`，不能混传示例集、决策、句向量或审计文件。省略的检索参数沿用快照值，显式传入冲突值会报错。程序先核对完整查询集，再应用 `--limit`。复用时直接沿用入选顺序，若要重新评分或更换示例，请新建快照。

快照清单顶层只允许 `mode`（值为 `retrieval`）、`annotation`、`queries_sha256`、`parameters`、`sources`、`query_count`、`eligible_examples`、`vector_dimension`、`same_dataset`、`contents`、`created_at` 和 `identity`。`parameters` 仅含 `neighbors`、`examples`、`ranking_rule`、`tie_break`。`contents` 绑定 `records.json` 与 `selected_vectors.json` 的文件摘要，`identity` 由除自身和 `created_at` 外的清单字段计算。

直接检索核验自标注文件和示例集身份，复用快照时核验快照身份、文件摘要和完整查询集。校验不通过时，程序拒绝加载。

快照清单的 `annotation` 只含 `run_id` 和 `dataset_id`。两种检索方式都将这两个来源字段传给基线。基线在 `settings.upstream` 中用 `annotation` 记录示例集来源，用 `query_annotation` 记录目标句来源。另传 `--query-decisions` 时，程序会直接核验指定的自标注清单和决策文件。

下游各阶段核对各自直接输入的摘要，仅读取来源标识时不再重复加载或校验上游共识配置。新建、预览和续跑均检查来源，续跑复用冻结提示词。当前模板的文字变动仅影响新运行。
