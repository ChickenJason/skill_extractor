# 公共示例检索与快照

`code/demo_retrieval/` 不依赖 TRF 词表、TRF 向量或聊天客户端。它读取 `idx`、`sentence` JSON 数组、`{idx: embedding}` PKL 和 `selected/decisions.jsonl`，只让 `accepted`、`negative` 进入示例池。查询集中的其他字段一律丢弃。`span_f1`、`span_jaccard` 还读取同一自标注运行的 `aggregated/uncertainty_audit.jsonl`。

原始输入模式只需 `--example-set` 与 `--test-set` 两个文件路径。向量从 `output/context_embeddings/<JSON 文件名>.pkl` 自动查找。决策从 `output/self_annotator/*/selected/decisions.jsonl` 中选择：只考虑当前格式的自标注运行，状态须为 `completed`，全部决策 idx 和句子须与示例集一致，然后选完成时间最新者；同一时间按运行目录名确定顺序。没有匹配运行时报错。可用 `--decisions`、`--demo-embeddings`、`--query-embeddings` 显式指定路径。自动选择和显式指定的决策都要通过文件摘要、数据集标识及记录编号校验。跨度规则默认使用同一运行中的审计文件。通过 `--uncertainty-audit` 指定副本时，文件内容必须与清单中记录的 SHA-256 一致。离线入口的 JSON 输出和快照 `manifest.json` 都记录实际路径。

自动查找不会生成缺失产物。句子向量程序 `code/embedding/embed_sentences.py --input <JSON>` 默认写到上述目录，也支持 `--output <PKL>`。自标注脚本 `scripts/self_annotator/run.ps1 -InputPath <JSON> -RunId <ID>` 默认写入 `output/self_annotator/<ID>/`；改变其配置里的 `output.runs_root` 后，公共检索不会自动扫描新根目录，需显式指定 `--decisions`。PKL 不保存原句，无法识别同名 JSON 内容变化造成的旧向量；修改句子后应重新生成向量。

## 排序与伪标注

句子向量先校验、归一化，再以点积计算余弦。每条查询先按相似度降序、idx 升序取前 50 条；再按一致性分数降序、相似度降序、idx 升序取前 16 条。数量不足时使用实际数量。`exact_votes` 用正例已接受跨度的 `exact_votes` 均值、负例的 `no_skill_votes`；`span_f1` 和 `span_jaccard` 用自标注审计中的完整跨度集合，缺效回答计零。同一数据集排除同 idx；不同数据集仅在 idx 和句子都相同的情况下排除。

每条近邻及入选示例保存 `idx`、`sentence`、`decision_status`、`similarity`、含规则、公式和分数的 `consistency`，以及 `pseudo_annotation`。跨度只取自决策中的 `accepted_span_details`，`has_skill` 由示例状态确定，不核对决策文件中同名字段。格式为 `{"has_skill":true,"spans":[{"start":0,"end":3,"text":"SQL"}]}`；`end` 是零基半开字符偏移。程序校验跨度与原句对应，保留同一词在不同位置的独立跨度。它不会把伪标注视为人工真值。

## 一次生成，两分支读取

在项目根目录执行以下完全离线的命令。默认 `--neighbors 50 --examples 16 --ranking-rule exact_votes`；需要跨度集合评分时加 `--ranking-rule span_f1` 或 `span_jaccard`，审计文件可用 `--uncertainty-audit` 显式覆盖。

```powershell
python .\code\demo_retrieval\runner.py --retrieval-id skill-shared `
  --example-set data/raw/skill_sentences.json `
  --test-set data/raw/synthetic_jd_sentences_100.json `
  --decisions output/self_annotator/skill-annotations/selected/decisions.jsonl

$shared = @("--retrieval-input", "output/demo_retrieval/skill-shared", `
  "--test-set", "data/raw/synthetic_jd_sentences_100.json")
python .\code\helpfulness_inference\preview.py --run-id helpfulness-preview @shared --limit 1
python .\code\trf_inference\preview.py --run-id trf-preview @shared `
  --trf-input output/TRF/skill-annotations/trf.json `
  --trf-embeddings output/context_embeddings/skill-annotations_trf.pkl --limit 1
```

快照目录含 `manifest.json`（数据结构与排序规则、参数、输入来源、查询数、向量维度）、`records.json`（完整查询集和两层检索结果）、`selected_vectors.json`（每个入选示例的一份归一化向量）。创建时须指定新检索 ID。当前格式的快照通过 `--retrieval-input` 复用。旧结构的快照保留归档，请用新检索 ID 从当前格式的自标注决策重新生成。入选示例的句子、伪标注和向量都随快照固定。快照模式不重新加载决策或句子向量，也不混传原始检索输入参数；仍须提供 `--test-set`，程序逐条比较全部查询的 idx 和句子。省略的检索参数继承快照值，显式冲突、结构错误、示例关系不一致或向量异常都会报错。`--limit` 在完整查询校验后用于分支预览或推理。

Python 接口：`demo_retrieval.core.load_inputs(paths, ranking_rule=...)`、`retrieve(query, inputs, neighbors=50, examples=16)`、`demo_retrieval.snapshot.save_snapshot(...)`、`load_snapshot(snapshot_dir, test_set, ...)`。`demo_retrieval.runtime.resolve_retrieval(project_root, args)` 为两个运行器提供统一的原始/快照视图。TRF 只在公共结果的副本上匹配 TRF 词；Helpfulness 使用其中的伪标注构造示例答案。
