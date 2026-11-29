# self_annotator

对每条句子请求五个独立结构化响应，解析 Skill 字符跨度，执行存在性投票、跨度家族聚合和 hard span match，最后导出正式标注与完整决策。

## 输入与输出

输入是 JSON 数组，每项至少包含唯一整数 `idx` 和非空 `sentence`。默认输入为 `data/raw/skill_sentences.json`。运行时根据输入哈希生成 `dataset_id`；输出记录包含 `schema_version`、`dataset_id`、`record_id`、`source_sha256` 和 `idx`。

运行目录为 `output/self_annotator/<run-id>/`，主要文件包括：

- `prompts/records.json`：Prompt 快照；
- `raw/responses.jsonl`：五次采样的原始响应；
- `parsed/samples.jsonl`：严格解析结果；
- `aggregated/consensus.jsonl`：跨度共识；
- `selected/annotations.json`：正式标注；
- `selected/decisions.jsonl`：完整决策；
- `manifest.json`：输入、配置和状态合同。

## 运行与验证

在项目根目录、Python 3.10 环境下运行：

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId synthetic100-self-v1 `
  -Input .\data\raw\synthetic_jd_sentences_100.json `
  -PythonExecutable .\.venv\Scripts\python.exe

.\.venv\Scripts\python.exe .\code\self_annotator\validator.py `
  --config .\config\self_annotator.json `
  --run-id self-annotator-0921
```

可加 `-Limit 3` 做小规模运行；中断后加 `-Resume`；若需在首条不完整响应时停止，加 `-FailFast`。在线调用需要 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。

## 离线重聚合

`self-annotator-0921` 保留了 `manifest.json` 和 `raw/responses.jsonl`，可以不调用模型而重新解析和聚合。使用新的运行 ID：

```powershell
.\scripts\self_annotator\run.ps1 `
  -RunId replay-v1 `
  -ReaggregateFrom .\output\self_annotator\self-annotator-0921 `
  -PythonExecutable .\.venv\Scripts\python.exe
```

原 manifest 中的绝对路径保留为历史来源记录。离线重聚合读取 `-ReaggregateFrom` 指向的本地文件，并将新结果写入本项目的 `output/self_annotator/`。
