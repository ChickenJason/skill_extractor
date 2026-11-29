# TRF / Helpfulness 双向交互

这是独立入口，不需要改动或重新执行已有 inference，也不经过 `trf_interaction` 的旧实验模式。

每条句子先读取两个 inference 运行的 Stage 3 预测，记为 T₀、H₀，然后执行 n 轮交互（默认 1，必须为正整数）。每轮双方各调用一次模型：TRF 使用 Tᵣ₋₁、Hᵣ₋₁，Helpfulness 使用 Hᵣ₋₁、Tᵣ₋₁。同一轮两次调用使用冻结的上一轮答案；即使 TRF 先完成，其新答案也不会进入本轮 Helpfulness 的请求。

双方保留各自原始 Stage 1–3 的完整问答，并累计自己的全部交互历史。每轮新增 user 消息都强调以最初三阶段的任务理解、示例依据和分析路径为主线，添加上一轮自己的预测和对方的预测；对方的三阶段上下文、示例和评分不会跨分支传递。收到本方回答后，作为 assistant 消息保存。旧轮次交换过的答案仍保留在本方历史中。中途答案相同也继续执行到 n 轮。

在对方预测之后，每轮都明确提醒该预测可能不正确，要求结合本方完整对话历史与对方预测作为参考，对原句重新进行技能词提取，独立判断技能词及其精确边界。当前提示词版本为 `skill-bidirectional-v2-peer-review`；v1 运行的冻结提示词不受修改，使用新模板需新建 run-id，不能用 v2 恢复 v1 运行。

模型只返回 `{"annotated_sentence":"Use <skill>SQL</skill> ."}`。复用 `common.skill_spans` 的既有解析契约（含有限的乱码重建支持），最终输出 `has_skill` 和 `spans`。每条有效句子计划新增 2n 次逻辑调用，不含请求重试。完整历史随轮数增长；上下文超限会记为请求错误，不会自动截断三阶段或交互历史。

## 输入

两个来源必须具有相同的 idx 集合及逐字符相同的原句，各自内部文件也必须按 idx 对齐。允许两分支的示例、模型和生成参数不同；模型与参数分别从对应来源 `manifest.json` 的 `compatibility` 继承。

- 公共必需文件：`manifest.json`、`predictions.jsonl`、`statuses.jsonl`、`process.jsonl`。
- TRF 历史提示词：`prompts/records.json`。
- Helpfulness 历史提示词：`prompts.jsonl`，这里包含根据 Stage 2 实际评分生成的 Stage 3 提示词。不能使用含占位符的预览模板。
- 完整的历史回答从各自 `process.jsonl` 的 `responses` 读取，已有预测只在校验跨度结构后用于交换。
- 任一来源非 complete 的句子标记 `skipped_source_invalid`，不调用模型，交互最终预测为 null；不会把基线冒充交互结果。
- 缺失必需文件、缺少已完成样本的三阶段上下文或句子不一致会在创建运行之前报错。

## 运行

在项目根目录执行；在线调用沿用 `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL`。

```powershell
.\scripts\bidirectional_interaction\run.ps1 `
  -RunId bidirectional-1129-n3 `
  -TrfRun output/trf_inference/TRF-f1-1114 `
  -HelpfulnessRun output/helpfulness_inference/Helpfulness-1115-f1 `
  -InteractionRounds 3
```

首次可增加 `-Limit 1 -Preview` 离线检查来源和第一轮完整提示词，不需要凭据，不调用模型。预览保存在 `output/bidirectional_interaction/.previews/<run-id>/`，实际运行使用独立目录。

Python 入口等价于：

```powershell
python .\code\bidirectional_interaction\runner.py `
  --run-id bidirectional-1129-n3 `
  --trf-run output/trf_inference/TRF-f1-1114 `
  --helpfulness-run output/helpfulness_inference/Helpfulness-1115-f1 `
  --interaction-rounds 3
```

离线入口为同目录 `preview.py`。独立入口无需 `--variant`。默认处理全部样本；`--limit` / `-Limit` 按 idx 升序选择前若干条。

上面的两个来源已通过单句离线预览校验。历史 `Helpfulness-f1-1114` 缺少提示词文件，不能用于还原完整上下文；不要与保留完整产物的 `Helpfulness-1115-f1` 混淆。

## 结果与恢复

运行写入 `output/bidirectional_interaction/<run-id>/`：

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 轮数、双方模型配置、来源路径、版本和运行状态 |
| `input_snapshot.json` | 双方原始三阶段历史及初始预测 |
| `checkpoints.jsonl` | 每句每轮双方的冻结交互提示词、响应、预测和状态 |
| `rounds.jsonl` | 双方均完成的各轮预测及是否一致 |
| `trf/predictions.jsonl` | TRF 第 n 轮最终预测 |
| `helpfulness/predictions.jsonl` | Helpfulness 第 n 轮最终预测 |
| `statuses.jsonl` | 每句已完成轮数、当前轮次、双方状态和错误 |

完整请求可由 `input_snapshot.json` 中本方的六条原始消息、`checkpoints.jsonl` 中本方此前成功轮次的 user/assistant 消息，以及本轮 user 消息重建。失败回答仅作为错误记录保留，不追加到对话历史。

每次分支返回后先原子保存 checkpoint，再更新结果投影。若本轮只有一边成功，保留该结果，暂停该句子的后续轮次并继续其他句子。恢复只调用未成功的分支，并继续使用原先冻结的上一轮答案。

```powershell
.\scripts\bidirectional_interaction\run.ps1 -RunId bidirectional-1129-n3 -Resume
```

恢复只读取本次运行的冻结文件，无需原始来源仍存在。已完成的分支不会重复调用，已完成的整个运行无需凭据。显式提供与冻结设置冲突的轮数、来源或 limit 会报错。改变轮数或提示词版本需新建 run-id；已有运行不会被覆盖。

只有完成全部 n 轮的句子才发布双方最终预测；部分完成结果可在 `rounds.jsonl` 和 checkpoint 查看。任一失败、未完成或来源无效会使在线入口返回非零退出码。预览成功返回 0。最终保留两份预测，不额外合并或强制一致。

## 离线验证

```powershell
python -m pytest tests/test_bidirectional_interaction.py -q
```

测试使用伪客户端，检查历史隔离及累积、轮内同步、真实 Helpfulness Stage 3 提示词、来源校验、配置继承、中断恢复和 PowerShell 参数传递，不调用真实模型。
