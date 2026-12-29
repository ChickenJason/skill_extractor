# 自我标注与多次采样共识筛选改造计划

> 本页记录 v1 的设计与验收结果。现行 v2 按簇检查人数和权重，取消了候选边界的直接支持门槛，详见[当前共识规则](self_annotator.md#16-存在性投票与跨度共识)。

**目标**　自我标注器、TRF 多次采样和 Helpfulness 多次采样共用一个共识入口和一份配置。先按有效票数判断技能存在性，再锁定精确跨度。只在仍有候选可能胜出时，才对完整正回答赋权。多次采样在共识之后单独兜底，保留每句的证据来源与失败记录。

**范围**　下文保留方案设计及改造前的审查记录。三个入口已经切换到同一协议。历史运行只读归档，不用于本版续跑或重聚合。实施结果见[离线验收记录](#offline-results)。

**快速定位**　[已确认决策](#decisions) · [筛选流程](#flow) · [示例与数据](#example) · [采样兜底](#fallback) · [异常处理](#failures) · [代码改造](#implementation) · [发布与恢复](#recovery) · [旧版清理](#cleanup) · [下游校验](#downstream) · [回归验收](#acceptance)

<a id="decisions"></a>

## 已确认决策

五项选择均已确认。下表规定实施和回归预期，不增加运行时策略开关。

| 编号 | 方案 | 确认的行为 | 关联用例 |
| --- | --- | --- | --- |
| D1 | B | 全部采样失败且同句基线不可用时，保留 `technical_error` 与 `prediction=null`，列出未覆盖行。每个选中的 `idx` 均须有记录 | T01、T11、T15、T16、T29 |
| D2 | A | 整句未决或弃权且有有效回答时，按整份答案投票。允许空答案胜出，单列正转负和丢失的锁定跨度 | T11、T22、T29 |
| D3 | A | Fusion 把无证据的一侧视为缺失。保留合法空答案，双方均无证据时跳过请求，独立采样结果保持不变 | T14、T23、T30 |
| D4 | B | 自标注按原始位置补采请求失败项，保留成功项。中断后还要补齐未提交的位置，按位置校验进度并合并各次结果 | T18、T19、T28、T33 |
| D5 | A | 两个多次采样分支在最后一次提交后、发布前中断时，可只读验证同版本来源并在新目录离线恢复。记录中断来源，不补采 | T12、T24 |

**D1 与 D3 的衔接**　D1-B 不生成强制负例，D3-A 的缺失证据规则直接作用于经核验的 `technical_error` 行。合法的 `spans=[]` 仍是明确的无技能回答。数据缺失、记录损坏或程序异常须报错，不得解释为缺失证据。

<a id="flow"></a>

## 一、流程上如何修改

### 1.1 三个入口统一执行顺序

| 环节 | 改造前行为 | 目标行为 |
| --- | --- | --- |
| 策略选择 | 自标注默认使用 v3，可选动态加权。两个多次采样分支使用 v3 | 三个入口固定使用同一套规则，删除策略选择开关 |
| 技能存在性 | 有效回答等权投票 | 保持等权，合法空回答计入分母 |
| 精确跨度 | v3 看精确人数。旧加权版还要求累计权重严格大于 0.50 | 只看精确人数。达到 60% 即锁定，任何权重都不能撤销 |
| 计算权重 | 旧加权版对每个通过存在性判断的正句计算权重 | 先排除已解释变体、低支持簇、拆分合并冲突和直接支持人数不足的候选。每次聚合每句最多赋权一次 |
| 赋权证据 | 旧加权版使用完整正回答 | 继续使用所有完整正回答，包含已锁定跨度、已解释变体及其他技能 |
| 应用权重 | 旧加权版同时影响精确接受和边界裁决 | 只参与剩余分歧簇的支持检查和边界选择 |
| 结果输出 | 自标注保留四类决策。多次采样全部失败且基线不可用时可能输出 `null` | 共用四类原始决策。多次采样分别记录共识、完整答案投票、基线及无预测原因，统计实际覆盖率 |

**一致性要求**　同一句、同一组规范化采样、同一份配置必须产生相同的有效票数、原始决策、原因、跨度坐标、精确票数和接受方式。审计开关、调用入口、并发顺序、基线答案均不得影响共识。只有多次采样的最终预测可以来自兜底。

```mermaid
flowchart TD
    A["自我标注器"] --> D{"输入、协议和采样位置是否完整合法"}
    B["TRF 多次采样"] --> D
    C["Helpfulness 多次采样"] --> D
    D -->|"数据损坏或程序异常"| X["报错并停止发布"]
    D -->|"仍有待处理位置或重试未返回"| Y["保持 pending，等待完成"]
    D -->|"已取得全部终态"| E{"平权判断技能存在性"}
    E -->|"有效不足、无技能或存在性未决"| R["公共共识决策"]
    E -->|"有技能票达标"| F["平权锁定精确跨度"]
    F --> G["排除已解释变体，按簇支持、拆分合并和直接支持人数预筛"]
    G --> H{"还有可能胜出的候选吗"}
    H -->|"没有"| L["合并结果，检查未决簇和重叠"]
    H -->|"有"| I["对完整正回答计算一次权重"]
    I --> J["仅为分歧簇筛选实际出现的边界"]
    J --> L
    L --> R
    R --> S["自标注保留全部决策，正式集只收正负例"]
    R --> T{"多次采样已得到正负结论吗"}
    T -->|"是"| U["直接输出共识预测"]
    T -->|"否"| V{"至少有一份有效回答吗"}
    V -->|"是"| W["完整答案投票，允许空答案胜出"]
    V -->|"否"| B0{"同句基线有合法预测吗"}
    B0 -->|"是"| B1["采用基线预测"]
    B0 -->|"否"| B2["technical_error，预测为 null"]
    U --> P["核对逐句记录和预测覆盖率，发布状态与审计"]
    W --> P
    B1 --> P
    B2 --> P
```

### 1.2 先统一什么算一票

- 自标注每句固定 5 个采样位置（`sample_index=0..4`），两个多次采样分支保留任意正整数 `N`（`sample_id=1..N`）。公共模块使用从 0 开始的原始位置。每个位置只用最新可信终态，重试不增加票数，失败位置保留，禁止对成功样本重新编号。
- `idx`、采样位置、`N`、`start`、`end` 必须为真正的整数，拒绝布尔值、浮点数和数字字符串。自标注只接收整数 `has_skill=0/1`，推理只接收布尔值。先验证原类型，再统一表示。标记与跨度列表是否为空必须一致。
- 自标注接受请求成功且解析状态为 `ok` 或 `recovered` 的合法回答，多次采样接受 `complete` 的合法预测。每个跨度满足 `0 ≤ start < end ≤ len(sentence)` 和 `text == sentence[start:end]`。拒绝空串、纯空白、重复坐标及回答内正长度重叠。区间左闭右开，首尾相接合法。禁止用裁剪、偏移或强制类型转换修正非法证据。
- 合法空回答计一张无技能票。可归因于本次模型请求或输出的失败保留位置与原因，不计票。缺失、重复、越界位置及损坏的已完成记录必须报错。尚有 `pending` 或本轮补采未全部返回的句子不进入共识或兜底，详见[异常处理](#failures)。

| 记号 | 含义 |
| --- | --- |
| `N` | 计划采样位置数，补采不改变 `N` |
| `V` | 有效回答数，包含合法空回答 |
| `K` | 有技能的有效回答数，即完整正回答数 |
| `q = ceil(0.60 × V)` | 有技能、精确跨度、簇支持和直接边界支持的最少人数 |
| `r = ceil(0.80 × V)` | 无技能的最少人数 |

票数门槛由有效回答数计算，不受计划采样次数或正回答数量影响。例如 `N=5、V=4、K=3` 时，`q=3、r=4`。一条精确跨度获得 2 票仍不达标。

### 1.3 第一阶段 · 平权判断技能存在性

按表中顺序判断，命中前三行即结束公共筛选，不进入跨度计算。

| 顺序 | 条件 | 原始结果 | 原因 |
| --- | --- | --- | --- |
| 1 | `V < 3` | `abstained` | 有效回答不足，包含全部失败 |
| 2 | `V - K ≥ r` | `negative` | 无技能达到共识，预测为合法空跨度 |
| 3 | `K < q` | `unsolved` | 有技能与无技能均未达标 |
| 4 | `K ≥ q` | 继续筛选 | 存在性为正，尚需确定边界 |

五份有效回答中，至少 3 票有技能才进入第二阶段，至少 4 票无技能才判负。2 票有技能、3 票无技能时为未决。

### 1.4 第二阶段 · 平权锁定精确跨度

1. 按原文坐标 `(start, end)` 建立候选。相同文字位于不同位置时分别计票。每个采样位置对同一候选最多贡献一票。
2. 将 `exact_votes ≥ q` 的候选直接锁定，记为 `accepted_by = exact_vote`。删除旧加权版的 `exact_majority` 权重门槛。即使这些支持者后续的合计权重很低，也不得撤销该跨度或改写其边界。
3. 将其他与锁定跨度有正长度重叠的候选记为已解释变体，退出后续竞争。一条长变体覆盖两个已锁定技能时，同时记录两个关联，不允许它把两个技能连成一个簇。
4. 分开保存两份视图。原始正回答保留全部跨度，供第三阶段计算权重。剩余候选只用于聚类、筛选与边界裁决。任何过滤操作都不得原地删改原始回答。

**锁定范围**　精确跨度在公共筛选内部受到保护。若另一个重要分歧簇最终未决，仍按现有整句规则返回 `unsolved`，将锁定结果留在审计中。自标注不发布部分正例，多次采样再按整份答案兜底。

### 1.5 第三阶段 · 先找分歧，再按完整回答赋权

#### A. 不计算权重即可处理的情况

把剩余的不同坐标视为节点。两个区间的字符 IoU 达到 `0.10` 时连边，连通分量组成一个簇。下文的支持人数均指给出支持的独立回答数，按原始采样位置去重。同一份回答提出多个边界时不能增加票数。

| 条件 | 处理 | 是否触发赋权 |
| --- | --- | --- |
| 没有剩余候选 | 进入整句检查 | 否 |
| 簇支持人数小于 `q` | 记为 `audit_noise`，不阻断其他稳定跨度。剩余单一坐标必属此类 | 否 |
| 簇支持达标，但同一回答在簇内贡献多个跨度 | 记为 `family_split_merge_conflict`，整句存在未决簇 | 否 |
| 无上述冲突，所有候选的直接支持人数均小于 `q` | 记为 `family_insufficient_overlap_votes`，保留各候选直接支持人数，整句存在未决簇 | 否 |
| 至少两种边界，且至少一项通过直接支持人数检查 | 保存原簇及通过人数检查的候选，加入待裁决集合 | 是 |

**预筛顺序**　从上到下命中即停止处理该簇。对候选 `c`，用原簇中与它字符 IoU ≥ `0.40` 的所有坐标（含自身）求支持者并集 `D(c)`。一次性算出各集合，再将 `|D(c)| < q` 的候选标记为 `insufficient_direct_votes`。淘汰仅取消参选资格，不改变原簇支持者、其他候选的直接支持集合或完整正回答。即使只剩一项符合人数条件，仍须检查其权重。

待裁决集合为空时跳过整句赋权。若同句还有其他可裁决簇，保留先前的未决原因，继续处理其他簇。已因人数或冲突退出的簇不再被权重原因覆盖。

#### B. 每句只对完整正回答计算一次权重

1. 取所有 `K` 份原始正回答。某份回答即使没有提出当前簇的候选，也参与整句一致性计算。合法空回答参与前两阶段的分母，不参与正回答之间的配对。
2. 对每对完整正回答，沿用现有 Soft Span F1。只保留字符 IoU 至少为 `0.10` 的配对，按 IoU 降序、左右坐标升序进行一对一贪心匹配。未匹配跨度仍计入分母。
3. 两份回答的一致性为 `2 × 已匹配区间的 IoU 之和 ÷ 两份回答的跨度总数`。每份回答与其余正回答的平均一致性记为 `aᵢ`，权重为 `wᵢ = aᵢ / Σaⱼ`。若所有一致性均为 0，则每份正回答权重为 `1/K`，记录 `zero_agreement`。
4. 每个待裁决簇复用同一组权重。不得只对簇内投票者重新归一化，也不得从完整回答中剔除已锁定、已解释、低支持或未通过直接支持人数检查的跨度。

**调用次数**　以单次 `aggregate_consensus()` 调用为单位，待裁决集合为空时赋权 0 次，非空时 1 次。独立验证复算、离线重聚合和补采后的重新投影分别计次。统计生产运行的赋权句数时只按最终投影的 `idx` 去重。

#### C. 权重只作用于待裁决的边界

| 检查顺序 | 规则 | 不满足时的处理 |
| --- | --- | --- |
| 簇支持权重 | 对原簇全部支持者去重求和，至少为 `0.34` | 记为 `family_insufficient_weighted_support` |
| 直接支持权重 | 仅对已过人数门槛的候选，累加预筛所存 `D(c)` 的权重，至少为 `0.34` | 以 `insufficient_direct_weight` 淘汰该候选 |
| 精确边界得分 | 仅累加选择完全相同坐标的回答权重，得分须大于 0 | 以 `zero_exact_weight` 淘汰该候选 |
| 确定胜者 | 在合格候选中取精确得分唯一最高者，记为 `weighted_cluster` | 无合格候选记为 `family_insufficient_overlap_votes`，最高分并列记为 `family_boundary_tie` |

只选回答中实际出现过的完整区间，禁止拼接不同回答的左右边界。人数、IoU 和权重门槛均包含等号。计算过程保留精确分数，展示时才保留六位小数。采样顺序不能打破公共共识中的平局。

<a id="example"></a>

### 1.6 完整示例 · 为什么必须保留整份回答

以 1223 批次第 55 句为例，五份回答全部有效且为正，`q=3`。下表列出原文坐标。旧加权审计中的权重仅用于演示第三阶段。

| 原始位置 | 完整回答中的区间 | 整句权重 |
| --- | --- | ---: |
| 0 | `[44,70)`、`[78,90)` | 0.102041 |
| 1 | `[44,51)`、`[56,63)` | 0.219728 |
| 2 | `[44,51)`、`[56,70)` | 0.227211 |
| 3 | `[44,51)`、`[56,70)`、`[78,90)` | 0.231293 |
| 4 | `[44,51)`、`[56,63)` | 0.219728 |

1. `picking [44,51)` 得 4 票，直接锁定。`[44,70)` 与它重叠，退出边界竞争。`[78,90)` 只有 2 票且没有其他支持变体，记为噪声。
2. `packing [56,63)` 和 `packing orders [56,70)` 各得 2 票，组成一个有 4 人支持的分歧簇。二者 IoU 为 0.50，直接支持均达标。
3. 使用表中五份完整回答计算权重。两个边界的精确得分约为 0.439456 和 0.458503，选择后者。最终输出 `picking` 和 `packing orders`。

如果只保留该簇的四个局部回答，两个候选各得两份相同的局部支持，会再次平票。保留完整回答可以给边界裁决提供额外证据。

**第 306 句的独立测试数据**　[1223 第 306 句审计](../output/self_annotator/span-weighted-1223-v1/aggregated/aggregation_audit.jsonl#L306)中，五份回答均含 `[47,64)`、`[163,169)`、`[185,191)`、`[346,395)`、`[396,436)`。在此基础上按下表添加区间。测试使用足够长的本地合成句，从原文切片生成 `text`，不读取历史目录。

| 原始位置 | 额外区间 |
| --- | --- |
| 0、2 | `[98,148)`、`[207,291)` |
| 1 | `[98,148)`、`[207,243)` |
| 3 | `[98,148)` |
| 4 | `[98,118)`、`[119,148)`、`[207,243)` |

锁定 6 项，包含 4 票的 `[98,148)`。位置 4 提出的两个短变体均已解释。争议边界各有 2 票，完整回答得分约为 0.410075 和 0.389177，选中 `[207,291)`。最终发布 7 项，胜者的 `exact_votes` 仍为 2。

### 1.7 两个批次的改造前核对

| 批次 | 句数 | 存在性为正 | 达到精确人数门槛的候选 | 被旧权重门槛挡住 | 仅按簇人数与冲突预筛后需赋权的句数 | 再检查直接支持人数后需赋权的句数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1222 | 326 | 235 | 507 | 0 | 6 | 6 |
| 1223 | 326 | 230 | 503 | 0 | 6 | 5 |

数据来自本地 [1222 聚合审计](../output/self_annotator/span-weighted-1222-v1/aggregated/aggregation_audit.jsonl)和 [1223 聚合审计](../output/self_annotator/span-weighted-1223-v1/aggregated/aggregation_audit.jsonl)。两批是同一批句子的两次采样。按精确票数重新锁定，排除重叠变体，对剩余坐标按 1.5 节 A 的条件逐簇预筛。最后两列均按句去重，只要仍有一个待裁决簇就计入。

- [1223 第 202 句](../output/self_annotator/span-weighted-1223-v1/aggregated/aggregation_audit.jsonl#L202)的 `[0,16)` 有 2 票，`[10,16)` 有 1 票。两者 IoU 为 0.375，可以成簇，直接支持人数分别为 2 和 1，均低于 `q=3`。该句无需赋权，整句仍未决。复现时，位置 0、3 选长边界，位置 2 选短边界，这三份回答还都含 `[17,28)` 和 `[33,41)` 两个锁定项。位置 1、4 各只含 `[0,41)`，其长变体退出竞争。
- [1222 第 282 句](../output/self_annotator/span-weighted-1222-v1/aggregated/aggregation_audit.jsonl#L282)的第一簇 `[114,137)` 和 `[123,131)` 的 IoU 为 `8/23`，同样没有合格候选。第二簇 `[148,168)` 和 `[156,168)` 的 IoU 为 0.60，各有 3 人直接支持。位置 0、4 均给出 `[57,102)` 和两簇的长边界，位置 2 给出两簇的短边界，位置 1、3 是合法空回答。保留第一簇未决原因，第二簇仍须赋权，因此本批赋权句数不变。
- [1223 第 42 句](../output/self_annotator/span-weighted-1223-v1/aggregated/aggregation_audit.jsonl#L42)中，位置 0、1 各含 `[2,46)` 和 `[63,101)`，位置 2、3 各含 `[63,85)`，位置 4 为空。两个争议边界得分各为 0.5，保留未决。

两个批次都没有出现精确票数达标但被旧权重门槛拦截的案例。用 T04 的合成反例补测该条件，按旧规则复算 A 的合计权重为 0.30。

上述批次数据来自旧审计的离线复算。候选数包含最终未决句中的中间结果，不能用作正式收录跨度数。赋权次数是对拟议流程的估算，不代表新版端到端结果、准确率变化或实测耗时。新版程序不提供历史目录导入功能。

<a id="fallback"></a>

### 1.8 整句决策与多次采样兜底

公共模块合并锁定跨度和加权胜者，按坐标排序。至少有一个稳定跨度、没有未决簇且最终区间互不重叠时，返回 `accepted`。存在性为正却没有稳定跨度、存在未决簇或区间冲突时，返回 `unsolved`。第一阶段的 `negative`、`abstained` 和存在性未决保持原样。

**自我标注器**　在 `selected/decisions.jsonl` 中保留所有输入及四种决策，只将 `accepted` 和 `negative` 写入 `selected/annotations.json`。未决、弃权不进入正式样本集。

**TRF 与 Helpfulness 多次采样**　在所有采样位置均有合法终态且本轮补采已结束后，按下表从上至下取第一个适用结果。保留公共原始决策，另存最终预测、状态和来源，执行[已确认的 D1-B 与 D2-A](#decisions)。

| 条件 | 最终输出 | 审计来源 `final_source` |
| --- | --- | --- |
| `accepted` 或 `negative` | 直接采用公共共识，后者输出合法无技能答案 | `consensus` |
| `unsolved` 或 `abstained`，且 `V ≥ 1` | 在有效完整答案中投票，只有一份时直接采用该份（D2-A） | `answer_vote` |
| `V = 0`，同句基线状态为 `complete` 且预测合法 | 使用基线，基线不加入共识投票 | `baseline` |
| `V = 0`，全部为允许兜底的失败且同句基线没有可用预测 | 保留 `status=technical_error`、`prediction=null` 和失败原因（D1-B） | `null` |

**完整答案投票（D2-A）**　以排序后的区间集合为键，所有有效回答都参与，合法空答案可以胜出。先比较整份答案票数，再比较与全部有效回答的平均集合 Jaccard，保留重复回答的票数，两个空集合的相似度取 1。仍同分时选最早的原始 `sample_id`。这一步不用动态权重，不优先包含锁定跨度的答案，也不把锁定跨度补入胜出的答案。

**D2 对最终答案的影响**　用 `A=[0,1)`、`B=[2,4)`、`C=[5,7)`、`BC=[2,7)`、`BC′=[2,6)` 表示五个原文区间。五份答案按顺序为 `{A,B,C}`、`{A,BC}`、`{A,BC′}`、`∅`、`∅`。A 得 3 票锁定，B、C 因拆分合并冲突令整句未决。三份正回答各得 1 票，空回答得 2 票。D2-A 下最终来源为 `answer_vote`，预测为合法的无技能答案，存在性仍为正。审计同时记录正转负和锁定跨度丢失。五份回答都有效时 `has_errors=false`。

**覆盖与错误语义（D1-B）**　每个选中输入均保留预测、状态和审计行。有合法预测时写 `status=complete`，含无技能答案。无可用证据时写 `technical_error`，列出未覆盖的 `idx` 和原因，不计为负例。覆盖率以全部选中输入为分母，评估时同时报告有效预测数与未覆盖数。Fusion 按 [2.8 节](#downstream)处理缺失证据。

**失败标记**　只要本句当前仍有失败位置，就写 `has_errors=true`，即使通过投票或基线取得了预测也保留失败断点。此类运行标为 `completed_with_errors`，正式命令返回非零退出码。正常的未决、弃权或使用 `answer_vote` 本身不代表请求失败。技术失败是本轮终态，仍在等待采样的 `pending` 不得作为终态发布。

**补采**　两个多次采样分支沿用请求重试与显式 `--resume`，仅调度失败和未执行位置。补采期间保持该句 `pending`，不提前沿用旧预测或技术失败结论。全部返回后重新投影，替换该句的来源、无预测原因和错误标识，按最新断点重算汇总。自标注按 [D4-B 的位置规则](#recovery)补采。离线操作不请求模型。

<a id="failures"></a>

### 1.9 哪些失败可以兜底

只有能归因到特定采样位置的预期请求或回答错误才记为该位置失败。判定失败类型必须先于写断点和执行兜底。

| 情况 | 处理 | 允许进入采样兜底 |
| --- | --- | --- |
| 已识别的超时、连接中断、限流等请求错误，重试后仍失败 | 记录 `request_error`、阶段和已脱敏原因 | 是 |
| 本次模型输出无法解析、评分不合规、生成的跨度非法 | 在解析边界记录 `format_error`，自标注保留既有解析失败字段 | 是 |
| 配置、认证、客户端初始化错误，或未预期的内部异常 | 终止运行，保留最近可信断点，返回非零退出码 | 否 |
| 已声明 `complete` 的预测非法、断点损坏、缺行或重复、状态与内容不符、版本或摘要不符 | 报告对象和原因，拒绝消费或发布 | 否 |
| 仍有未完成位置、正在补采、用户中断 | 保留已提交进度，禁止发布完成结果 | 否 |

**基线与采样分开判定**　基线中有完整行、状态为 `pending`、`request_error` 或 `format_error` 且 `prediction=null` 时，允许启动新采样，但该基线不能兜底。缺少行或字段、声称完成却含非法预测均视为数据损坏。基线的 `pending` 不等于本次采样还有 `pending` 位置。

<a id="implementation"></a>

## 二、代码上如何修改

### 2.1 确定公共模块边界

当前两个多次采样分支都从 `trf_interaction` 导入投票和采样编排，投票再从 `self_annotator` 导入聚合函数和私有校验函数。现有共识核心已经部分共享。改造时迁出这部分逻辑，收敛为一个公共入口，去掉依赖业务目录的导入链。

建议的目标结构如下。文件名代表计划中的职责，实施时统一更新所有调用方，不留旧路径转发。

```text
config/
  consensus.json                         唯一的共识协议与参数
  annotation_defaults.json               自标注模型、生成和输出默认项
code/
  common/
    consensus/
      __init__.py                         公开聚合入口、类型和配置读取函数
      config.py                           严格校验参数和生成配置摘要
      samples.py                          规范化输入、校验、标签证据
      intervals.py                        正长度重叠、字符 IoU、连通分量
      aggregation.py                      存在性、精确投票、整句裁决
      sample_weighting.py                 完整正回答匹配和动态权重
      boundaries.py                       簇预筛、直接支持者集合与加权边界裁决
    inline_spans.py                       两套解析器共用的标签扫描、文本提取与区间投影
    sampling.py                           两分支共用的采样准备、续跑与重聚合
    sampling_fallback.py                  整份答案投票、基线校验和无预测原因
    sampling_lifecycle.py                 执行、断点、结果投影与发布
    run_contract.py                       校验运行身份和协议
  self_annotator/
    ask_qwen.py                           按采样位置调度请求和提交结果
    records.py                            回放各位置尝试记录，生成每句五个位置的快照
    consensus.py                          采样分组、格式适配和审计落盘
    selection.py                          正式标注与完整决策导出
  trf_interaction/sampling_runner.py       TRF 输入与三阶段调用
  helpfulness_interaction/sampling_runner.py
                                          Helpfulness 输入与三阶段调用
```

公共共识包只能依赖标准库及无业务反向依赖的公共工具。禁止从 `self_annotator`、`trf_interaction` 或 `helpfulness_interaction` 导入算法。它不读取基线、不写运行目录、不调用模型，也不决定是否兜底。

### 2.2 建立唯一的配置来源

新增 `config/consensus.json`，以下为建议采用的完整生效配置。正例、精确跨度、簇支持和直接支持共用一个人数比例，人数门槛直接按 `V` 计算。IoU 和权重阈值分别用于区间比较与归一化权重求和，不乘以 `V`。

```json
{
  "consensus_schema": "skill-span-exact-first-v1",
  "aggregation": {
    "min_valid_samples": 3,
    "min_support_ratio": 0.60,
    "min_no_skill_ratio": 0.80,
    "pair_iou": 0.10,
    "cluster_iou": 0.10,
    "direct_iou": 0.40,
    "min_weighted_support": 0.34
  }
}
```

1. 在 `common/consensus/config.py` 实现 `load_consensus_config()`、`validate_consensus_config()` 和 `aggregation_digest()`。只接受当前协议和完整字段集，拒绝重复键、未知字段、缺项、布尔数值、非有限值、越界比率以及 `cluster_iou > direct_iou`。最低有效票数为整数 3，比例在 `(0,1]` 内。人数门槛与协议一致。计算使用精确分数，摘要使用规范化、可稳定序列化的配置。
2. 从 [annotation_defaults.json](../config/annotation_defaults.json) 移除旧的 `consensus_schema` 与 `aggregation`。在展开模型默认项之前分别检查原始配置和引用的默认文件，禁止通过任一层覆盖共识参数。完成模型配置合并后注入公共配置。保留 Qwen、GPT 和日期命名配置的模型与模板选择。
3. 自标注和多次采样在 `manifest.settings` 保存 `consensus_schema`、`aggregation`、`aggregation_sha256`。后者由协议名与完整参数共同生成。加载时从清单重新计算，同时与当前公共配置核对。多次采样额外冻结 `voting_version`，删除旧的 `settings.iou_threshold` 与 `settings.voting`。如保留缓存中的聚合摘要，必须与清单相符。
4. 建议将自标注聚合输出版本从 `3` 升为 `4`，新增自标注 `settings.sampling_schema=slot-attempts-v1`，明确采用 D4-B 的原始记录和进度格式。多次采样的 `VOTING_VERSION` 改为 `skill-span-exact-first-fallback-v1`，包含 D1-B、D2-A 的投影规则和 D5-A 所需的提交信息。按模式登记必需字段、允许的版本字段和参与身份计算的字段。独立模式的全局 `RUN_SCHEMA` 保持不变。

#### 运行身份如何计算

当前[在线自标注](../code/self_annotator/ask_qwen.py)计算身份时排除了两个路径字段，[公共校验函数](../code/common/run_contract.py)使用完整设置。应在 [run_contract.py](../code/common/run_contract.py) 中集中定义各模式的规范化规则。创建、预检、恢复、重聚合、验证和下游读取都复用同一函数，禁止校验失败后尝试另一套计算方式。

| 运行类型 | 绑定内容与验证要求 |
| --- | --- |
| 在线自标注 | 使用 `settings.input_sha256`、数据集身份、选中数量与索引摘要、模型与生成配置、采样记录协议、解析及聚合协议。仅从参与身份计算的设置中排除 `input_path`、`prompt_input_path`，仍校验实际输入内容、选中顺序和冻结句子 |
| 离线自标注 | 将 `run_kind=offline_reaggregation` 纳入身份。保存源 Run ID、源清单、采样尝试日志与按句快照摘要、数据集身份、实际采样模型和生成设置、源采样记录协议、解析及聚合协议。路径用于定位，不能替代摘要。独立验证使用本地解析结果，不要求派生目录有在线采样日志或提示词快照 |
| TRF / Helpfulness 多次采样 | 绑定分支、Run ID、计划次数、输入及基线证据、提示词结构标识、公共配置和兜底版本。离线派生还须绑定来源运行身份、实际使用的断点及增量记录摘要、来源状态与派生类型 |

三类运行均以不可变字段生成 `config_sha256`。进度、当前运行状态、发布阶段、并发数、耗时、输出摘要不参与该计算。断点另按运行身份、分组及行内容校验。自标注原始日志按运行、句子、采样位置、提交进度与已提交内容摘要核对。对同一批输入，运行身份可以因 Run ID 不同而不同，公共配置摘要必须相同。

### 2.3 统一接口与执行顺序

公共模块对外只提供一条决策路径。以下为接口示意，类型和字段在实施时一并补齐。

```python
def aggregate_consensus(
    *,
    idx: int,
    sentence: str,
    samples: Sequence[Sample],
    total_samples: int,
    config: ConsensusConfig,
    include_audit: bool = False,
) -> ConsensusResult:
    ...
```

| 对象 | 最小字段与约束 |
| --- | --- |
| `Sample` | 原始 `sample_index`，以及合法预测或经过分类的失败原因，二者只能有一个。调用时必须具有完整的 `0..N-1` 终态，重复、越界或缺失直接报错 |
| `ConsensusResult` | `idx`、`status`、`has_skill`、`existence_consensus`、`accepted_span_details`、`reasons`。未决与弃权的 `has_skill` 为空，正式跨度为空。存在性证据始终包含有效、无效、正负票数、门槛和阶段结论 |
| 内部投影证据 | `valid_sample_indexes`、锁定坐标集合、`weighting_applied`、`weighting_skip_reason`。关闭详细审计时仍可据此选择有效完整答案、统计锁定项丢失，不将内部证据混入正式跨度 |
| 跨度详情 | `label_id`、`text`、`start`、`end`、`exact_votes`、`accepted_by`。精确票数始终为真实人数，接受方式仅允许 `exact_vote` 和 `weighted_cluster` |
| 可选审计 | 精确候选、解释关系、簇、权重状态、决胜证据、失败原因，以及示例检索所需的原始样本标签集合 |

以下伪代码强调数据流。只有 `pending_families` 非空时才调用赋权函数。

```python
valid, invalid = validate_samples(samples, sentence, total_samples)
votes = count_existence(valid, config)
if votes.outcome != "positive":
    return finish_existence(votes, invalid)

labels = collect_exact_evidence(valid)
locked = [label for label in labels if label.exact_votes >= votes.q]
residual = exclude_explained_variants(labels, locked)
# 逐簇核对支持人数和拆分合并冲突，再从原簇计算各候选的直接支持者
pending_families, reasons = screen_families(residual, votes.q, config)

winners = []
if pending_families:
    positive = {s.sample_index: s.spans for s in valid if s.has_skill}
    weights, evidence = compute_sample_weights(
        positive, config.pair_iou, include_audit=include_audit
    )
    for family in pending_families:
        resolve_boundary(family, weights, votes.q, config, winners, reasons)

return finalize_sentence(
    votes, locked, winners, reasons, invalid,
    weighting_applied=bool(pending_families),
)
```

审计开关只控制是否构造详细证据。禁止为“仅预测”再实现另一个决策分支。所有出口按原始位置生成有效索引，按坐标排序跨度，按稳定顺序去重原因。未通过存在性时也返回完整计票结果。公共结果保留原始状态与原因，输出时分别转换为自标注的整数标签和多次采样的布尔预测。

### 2.4 迁移共识算法

| 当前文件或函数 | 具体改动 |
| --- | --- |
| `self_annotator/consensus.py` 的 `_validated_annotation`、`_label_evidence` | 将区间校验、标签生成、按位置去重迁到 `samples.py`。自标注在入口严格检查整数 0/1，多次采样严格检查布尔值。拒绝伪造的类型转换。统一按原始位置排序 |
| `_valid_vote_thresholds` 和 `_aggregate_validated` | 迁到 `aggregation.py`。门槛使用精确比例向上取整，移除依赖固定五次的比例换算。统一生成四种状态及原因 |
| `_resolve_v3` 与旧加权函数中的精确接受逻辑 | 只保留一份精确计票、锁定和变体解释逻辑。删除 `exact_weight > exact_majority`、`weighted_exact` 和 v3 边界决胜路径 |
| `self_annotator/hard_span_matcher.py` | 将 `positive_overlap`、`character_iou` 等基础区间运算迁到 `intervals.py`。删除 `hard_match_family`、平均 IoU 排序和整套旧硬匹配实现 |
| `self_annotator/sample_weighting.py` | 迁到 `common/consensus/sample_weighting.py`。保留确定性一对一匹配、Soft Span F1、分数精度与全零等权处理。移除对业务目录的导入 |
| `self_annotator/weighted_span_consensus.py` | 将 `_components`、`_resolve_family` 拆成簇预筛和边界裁决两步。预筛保存原簇支持者、每项直接支持者和淘汰原因。裁决复用预筛结果，禁止在剩余候选上重新计算支持关系 |

不再从多次采样调用自标注器私有函数。将 [skill_spans.py](../code/common/skill_spans.py) 与 [parse_answers.py](../code/self_annotator/parse_answers.py) 共用的标签扫描、文本提取及区间投影等纯函数下沉到 `common/inline_spans.py`。保留各入口对模型原文的既有解析和恢复规则，解析后的预测统一执行 1.2 节校验，不重复解析原文。特别覆盖当前[自标注校验](../code/self_annotator/consensus.py)与[示例检索](../code/demo_retrieval/core.py)对纯空白跨度的差异。

### 2.5 自我标注器接入点

| 文件 | 计划改动 |
| --- | --- |
| [config.py](../code/self_annotator/config.py) | 保留模型和生成参数校验，调用公共配置读取器。删除双协议识别、旧策略缺省分支及加权专用合并规则 |
| [consensus.py](../code/self_annotator/consensus.py) | 仅负责按 `idx` 分组、核对五个采样位置、适配解析记录、调用公共入口、生成业务文件。移除对外的 `aggregate_predictions` 旧路径和旧算法入口 |
| [selection.py](../code/self_annotator/selection.py) | 保持正式正负例筛选、完整决策及输出字段。只导出整句通过的跨度，不引入多次采样的兜底或技术失败状态 |
| [ask_qwen.py](../code/self_annotator/ask_qwen.py)、[runner.py](../code/self_annotator/runner.py) | 新建、预检和续跑复用配置校验，按位置安排补采、按句增量后处理。若预检同时指向已有运行，先验证运行身份，禁止通过 `--validate-only` 提前返回绕过检查。移除旧提示元数据转换、忽略历史报告戳和旧缓存自动升级 |
| [records.py](../code/self_annotator/records.py)、[validator.py](../code/self_annotator/validator.py) | 校验并回放尝试日志，核对每句快照、进度与发布摘要。两份审计均为发布必需项。发布前可复用已合并的聚合结果。独立验证只读已发布运行，从已核验的解析样本逐句复算，比较决策、正式标注、跨度、两份审计及汇总 |
| [reaggregate.py](../code/self_annotator/reaggregate.py) | 只读校验已发布在线来源的协议、配置、身份与进度，核对日志回放结果和每句五个位置的快照。通过后才创建新 Run ID。使用来源的真实模型和生成参数，不能以重聚合时选择的模型配置替换。发布前后核对源清单、日志与快照摘要 |

保持 `aggregated/consensus.jsonl`、`aggregated/aggregation_audit.jsonl`、`aggregated/uncertainty_audit.jsonl` 和 `selected/` 的文件名。保留 `exact_votes`、`valid_sample_indexes`、`sample_label_ids` 的原有含义。聚合审计新增以下信息。

- `weighting_applied=true` 时 `weighting_skip_reason=null`。跳过时按存在性未通过、无剩余跨度、仅噪声、无可裁决簇区分。混合噪声与冲突归为无可裁决簇，详细原因留在对应簇。未赋权时不写虚构权重或零分。
- 锁定项记录精确人数、支持者和解释关系。预筛过的候选可记录直接支持人数、位置及淘汰原因。实际赋权才记录完整正回答编号、配对证据和归一化权重，仅为进入相应检查的簇与候选写权重、得分和分差。
- `audit_sha256` 绑定不确定性审计，`aggregation_audit_sha256` 绑定聚合审计。两者分开校验。审计字段变更同步更新缓存版本与输出验证。

<a id="recovery"></a>

#### 自标注按位置补采（D4-B）

当前[调度器](../code/self_annotator/ask_qwen.py)按整句状态判断是否重采，[原始记录读取器](../code/self_annotator/records.py)按 `idx` 取最后一整行。两处一起改造。以下采用逐位置追加日志和按句生成快照的设计，仍向后处理提供每句五个位置的记录。

1. **冻结任务。** 首轮每句安排 `sample_index=0..4`。显式 `--resume` 只调度最新请求为 `failed` 的位置及中断后尚未提交的位置，沿用原句、提示词、模型和生成设置。请求 `ok` 后即固定原回答，即使后续解析或复核失败，也不再发起付费请求。每轮每个位置最多调度一次。
2. **按位置提交。** 继续用 `--workers` 限制并发句数，同句按待处理位置升序串行请求。主线程逐位置追加 `raw/sample_attempts.jsonl`，先持久化再推进内存进度。每条绑定运行身份、原句、轮次、`idx`、`sample_index`、该位置从 1 递增的 `attempt_no`、提交时间、请求结果及内容摘要。保留 `ok/failed`、用量和脱敏错误。客户端内部重试仍记在 `attempts` 中。
3. **校验并合并。** 发请求前保存本轮目标位置及起始尝试号。进度记录已提交前缀的条数和摘要，以及按冻结顺序排列的每个位置的最新尝试号和成功标志。允许完整日志领先清单，拒绝进度回退、越界、重复、跳号、非目标位置提交、跨运行串写及覆盖成功回答。只用每个位置最近一次合法提交，历史失败不增加票数。旧失败不能充当本轮已提交结果。
4. **生成快照。** 本轮目标全部提交后，从日志生成 `raw/responses.jsonl`，按 `idx` 排序且每句一行，`samples` 固定按 0 至 4 排序。保留现有业务字段，`created_at` 取该句最后一次提交的时间，反复回放不得刷新时间戳。以五个最新请求结果重算 `complete / partial_failed / failed`，另按解析结果计算 `V`。快照原子替换，不从快照倒推日志。按合并结果的指纹定位变化句，仅对受影响句重新解析、聚合和选择。发布时分别记录日志与快照摘要。
5. **分开计数。** 现有 `summary.total_calls`、`total_tokens` 沿用最新快照口径。另按日志报告历次已提交的逻辑请求数、补采数和返回的用量。若模型已响应而结果尚未持久化就中断，该位置可能再次请求，日志不能保证精确还原实际计费。

例如首次位置 1、3 请求失败，位置 2 请求成功但解析失败。续跑只请求 1、3。若 1 成功、3 再失败，下次仅请求 3。最终五个请求都成功时，位置 2 仍不计票，其余回答均合法则 `V=4`，整个过程有 8 条尝试记录。

#### 发布与恢复

当前 [sample_run()](../code/self_annotator/ask_qwen.py) 在原始采样结束时就写入完成状态，[后处理缓存](../code/self_annotator/runner.py)随后才发布。为区分首次中断与已发布证据损坏，建议增加 `publication_status`，只在最后一次原子写入清单时宣布完成。

| 阶段或异常 | 恢复与读取行为 |
| --- | --- |
| `collecting` | 已保存不可变身份、本轮目标与初始进度。核验断点后才可修复允许的断尾。本轮尚未齐备时，按 D4-B 恢复失败和未提交位置。若最后一条已经持久化且本轮已齐，直接转后处理，不因清单更新滞后再次补采 |
| `postprocessing` | 已提交本轮全部位置，允许有明确失败。保存本轮日志与快照摘要、数量和进度，再解析、聚合、选择、验证。首次无缓存或发布中断时，从可信记录恢复本轮发布，零模型请求，禁止把上轮结果当作本轮已发布结果 |
| `published` | 全部校验通过后一次提交清单、产物摘要及适用的缓存，运行状态为 `completed` 或 `completed_with_errors`。只有这一阶段能作为自标注下游来源。完整且无需补采的运行重复恢复时只读返回 |
| 新版派生文件缺失 | 在协议、身份、原始断点和已发布摘要可信时，仅重建受影响阶段，重建内容核对已发布摘要。派生目录从本地可验证证据恢复，缺少必要输入则明确报错。验证器和下游读取器本身不修复文件 |
| 旧协议、旧缓存、已发布运行缺失必需身份或摘要、已提交原始证据损坏 | 拒绝读取、修复或重签。不得将异常缓存清空后伪装为首次运行。禁止调用模型 |

已发布在线运行显式补采时，先核验原发布和请求条件，再写入新一轮 `collecting`，旧发布摘要不再对外生效。保留[现有并发约定](../code/self_annotator/README.md)，`--fail-fast` 在发现失败句后停止分配新句，收齐已分配句子的结果再报错。写入中断时不得越过坏尾继续追加。恢复未完成的采集时，根据已提交结果重建剩余任务并记录新轮次，保证已提交的成功位置不会再次调度。

首次中断、恢复补采后发布失败、已发布文件丢失应分别构造测试。保留[增量运行测试](../tests/self_annotator/test_incremental_run.py)中的零请求恢复能力，将“从已完成清单删除缓存”改为在真实发布阶段注入中断。

### 2.6 两个多次采样分支接入点

1. 将 `code/trf_interaction/sampling.py` 的 `SamplingBranch`、运行准备、续跑及重聚合迁到 `code/common/sampling.py`。删除分支注入自选投票器的能力。分支只提供输入准备、业务校验、模型调用与凭证获取。
2. 将 `code/trf_interaction/voting.py` 中整份答案选取和合法基线检查迁入 `common/sampling_fallback.py`。集合键及排序使用公共的区间工具，去掉对 `trf_interaction.core.span_keys` 的依赖。保留其他业务对该函数的正常使用。
3. 在 [sampling_lifecycle.py](../code/common/sampling_lifecycle.py) 的 `project()` 统一调用公共共识。即使 `V=0` 也先取得原始 `abstained`。只按公共结果中的有效索引取对应完整回答，保留原始 `sample_id` 供平局裁决。按 1.8 节生成预测、状态和投票审计三项结果。在线提交、恢复和 `write_reaggregated_run()` 共用这一投影。
4. 更新 [TRF 采样入口](../code/trf_interaction/sampling_runner.py) 与 [Helpfulness 采样入口](../code/helpfulness_interaction/sampling_runner.py)，两者直连公共编排。保留各自示例、提示词和三阶段会话。两套 Python `runner.py` 和 PowerShell `run.ps1` 同步删除旧 IoU 参数、导入、互斥项、续跑比较及帮助文本。

#### 错误分类与提交顺序

- 同时检查 [QwenClient 的重试逻辑](../code/common/qwen_client.py)、[TRF 会话](../code/trf_inference/AskQwen_trf.py)与 [Helpfulness 会话](../code/helpfulness_inference/AskQwen_helpfulness.py)。当前三处会捕获范围过宽的异常。保留真实请求错误的类型和阶段，只把 1.9 节允许的错误转换为失败记录。禁止按错误消息文本猜测类型，也不能把所有已包装的 `QwenRequestError` 都当作可兜底失败。
- 在模型响应解析处区分输入格式错误和内部逻辑错误。未预期的 `AssertionError`、编程错误等向上传播，停止调度新任务，保留可信增量记录，不写虚假失败位置或完成清单。日志及异常信息继续脱敏，不在投票审计复制模型原文。
- 在 [commit()](../code/common/sampling_lifecycle.py) 写失败日志和增量断点之前核对任务归属、位置、阶段、状态、预测、错误对象。与 [load_checkpoints()](../code/common/sampling_lifecycle.py) 共用结构和跨度校验。只有合法终态可进入断点，先持久化，再更新内存并触发逐句投影。恢复时禁止覆盖已成功采样。

#### 两级覆盖检查

1. **建目录前校验来源。** [sampling_inputs()](../code/common/sampling_lifecycle.py) 当前从预测文件枚举 `idx`，可能静默漏句。以冻结提示词快照为输入依据，先验证来源协议、摘要及全量 `idx` 唯一性，要求 `提示词集合 = 基线预测集合 = 基线状态集合`，逐句核对原文、预测和状态。通过后才按 `idx` 升序应用 `limit`。记录 `source_count`、`selected_count` 和选中索引摘要，冻结实际采样输入。
2. **完成前校验结果。** 对照冻结的选中索引，逐句核对恰好 `N` 个合法终态，无待处理任务或未返回的补采。建立字典前检查重复，随后要求 `选中输入集合 = 预测集合 = 状态集合 = 投票审计集合`。核对原句、来源、票数与错误标记。`complete` 必须有合法预测和唯一来源，合法 `spans=[]` 计入覆盖。只有符合 D1-B 的 `technical_error` 才能以 `prediction=null`、`final_source=null` 发布，仍须保留该行。
3. **最后提交清单。** 临时投影可以含 `pending`，完成投影先通过上述检查，再按固定顺序发布文件和摘要，最后原子提交正式清单。需要重新发布时，先完成恢复校验和必要的请求准备，再将运行标记为未完成并替换派生文件。中途失败不得将新旧文件混合作为已完成结果。

#### 离线重聚合与中断恢复（D5-A）

普通 `--reaggregate-from` 读取同协议、已发布的 `completed` 或 `completed_with_errors` 采样运行。先验证清单、冻结输入、断点身份、进度及当前协议增量记录。只在内存回放完整提交，逐句重新投影，验证通过后用新 Run ID 写入派生结果。不得修复、压缩或覆盖来源，禁止请求模型、读取在线凭证或将派生运行用于在线补采。

**补采中断的判据**　[现有调度器](../code/common/sampling_lifecycle.py)在重试期间暂存上轮失败断点。首次启动和每轮补采前，持久化轮次、待处理位置集合及初始进度。每次提交绑定轮次与位置。压缩增量日志时，将本轮已提交位置及进度一并写入断点，确保压缩前后均能核验本轮任务。上轮失败不能证明本轮重试已完成。若断点已更新但旧增量日志仍在，只有轮次、位置和内容完全相同的重复回放才可去重，冲突记录必须拒绝。

**发布前中断**　同一命令允许从清单仍为 `running` 的同版本在线采样目录恢复。仅适用于 TRF 和 Helpfulness 多次采样，按以下步骤执行。

1. 用与在线写入方互斥的只读访问方式确认来源已停止写入，验证清单身份、冻结输入、完整断点和增量记录。无法排除并发写入时拒绝恢复。不得依赖可能过时或尚未写完的预测文件。
2. 内存回放后，每句 `N` 个位置均有可验证终态，本轮待处理集合与本轮已提交集合相等，进度无回退。请求或格式失败可以是终态。按 D1-B 重新投影，必要时仍保留 `technical_error`。缺位、实际 `pending`、本轮重试未提交、预览、混合协议或已提交记录损坏均拒绝。
3. 通过检查后使用新 Run ID 和新目录，记录源 Run ID、`source_status=running`、中断恢复标识和所用文件的摘要。发布前复核来源未变化，若有变化则中止发布。全过程不补采、不写源目录、不读取在线凭证。Fusion 只能消费通过校验并正式发布的派生结果，不能直接使用中断目录。

#### 输出与审计

保留 `multi_sample_all/checkpoints.jsonl`、`predictions.jsonl` 和 `statuses.jsonl` 的业务字段。同目录新增 `voting_audit.jsonl`，按 `idx` 与预测和状态一同排序发布，三份投影均纳入 `results_sha256`。断点继续独立校验。每条终态审计记录的字段含义如下。

| 分组 | 内容 |
| --- | --- |
| 原始共识 | `idx`、`valid_votes`、`invalid_votes`、`has_skill_votes`、`no_skill_votes`、`required_support`、`existence_outcome`、`consensus_status` 和 `reasons`。正式接受的跨度保留坐标、`exact_votes` 和 `accepted_by`，未决或弃权时正式跨度为空 |
| 裁决证据 | `weighting_applied`、`weighting_skip_reason`、`locked_span_count`。以公共锁定坐标与最终区间集合比较，记录 `lost_locked_span_count` 和 `positive_to_negative`，不依赖详细配对审计 |
| 最终状态 | `final_status` 与 `statuses.jsonl` 的 `status` 一致。终态为 `complete` 时 `no_prediction_reason=null`，为 `technical_error` 时 `no_prediction_reason=no_valid_sample_or_baseline` 并保留具体失败断点 |
| 最终来源 | 有预测时 `final_source` 取 `consensus`、`answer_vote`、`baseline` 之一，无预测时为 `null`。仅 `answer_vote` 和 `baseline` 令 `fallback_used=true`。`baseline_eligible` 表示同句基线是否为合法完成预测。只有 `V=0` 才可使用基线 |
| 完整答案投票 | `winner_sample_id` 是胜出完整答案最早出现的原始 `sample_id`（从 1 开始）。`answer_votes` 是该答案票数。`tie_break` 取 `single_valid`、`votes`、`jaccard` 或 `sample_id`，记录实际决胜步骤。其他来源三项均为 `null` |

下例有两个相同的合法空回答，来自原始 `sample_id=2、5`，其余三次请求失败。基线没有可用预测。共识弃权，投票选出 `{"has_skill": false, "spans": []}`。该行有预测且 `has_errors=true`。

```json
{
  "idx": 116,
  "valid_votes": 2,
  "invalid_votes": 3,
  "has_skill_votes": 0,
  "no_skill_votes": 2,
  "required_support": 2,
  "existence_outcome": "abstained",
  "consensus_status": "abstained",
  "reasons": ["insufficient_valid_samples"],
  "accepted_span_details": [],
  "weighting_applied": false,
  "weighting_skip_reason": "existence_not_positive",
  "locked_span_count": 0,
  "lost_locked_span_count": 0,
  "positive_to_negative": false,
  "final_status": "complete",
  "final_source": "answer_vote",
  "no_prediction_reason": null,
  "fallback_used": true,
  "baseline_eligible": false,
  "winner_sample_id": 2,
  "answer_votes": 2,
  "tie_break": "votes"
}
```

如果示例中的位置 2 和 5 也请求失败，五个位置均失败且无可用基线。此时 `valid_votes=0`，原始共识仍为 `abstained`，最终为 `technical_error`。预测、来源和三项投票字段均为 `null`，`fallback_used=false`，记录 `no_valid_sample_or_baseline`。这行计入未覆盖清单，Fusion 收到缺失证据。

**汇总口径**　每次从最新投影重算。预览和执行中单列 `pending`，未完成行不计为技术失败。正式发布至少满足以下约束。

- 逐句 `valid_votes + invalid_votes = N`，`has_skill_votes + no_skill_votes = valid_votes`。四类原始共识状态计数之和等于 `selected_count`。
- `consensus`、`answer_vote`、`baseline` 三类来源计数之和等于 `complete_count`。`complete_count + technical_error_count = selected_count`，`pending_count=0`。未覆盖 `idx` 清单与技术失败行一一对应。
- `prediction_coverage = complete_count / selected_count`。例如选中 3 句，1 句正答、1 句合法空答、1 句技术失败，三份文件各有 3 行，预测覆盖率为 2/3。空输入不计算覆盖率。
- 单列使用动态权重的句数、有失败位置的句数、请求与格式失败位置数、各类兜底句数。逐句 `has_errors`、运行状态及退出码与最新失败位置一致。
- `positive_to_negative` 表示存在性为正且最终得到合法空答案。统计该类句数、丢失至少一项锁定跨度的句数和丢失跨度总数。分别报告共识负例、完整答案投票产生的空答案及基线空答案，技术失败不计入上述负例或正转负。

<a id="cleanup"></a>

### 2.7 删除旧版兼容的完整清单

**切换原则**　自标注、共识聚合和多次采样只认当前协议。新建、预览、续跑、离线重聚合、验证及读取结果时执行同一套版本检查。遇到旧输入，明确报告对象、实际版本、要求版本和重建入口，在任何新建目录、修复日志、改写清单或调用模型前退出。禁止按缺失字段推断旧版、自动升级、静默回退或改版本号冒充新结果。

| 范围 | 要删除的实现或兼容行为 | 新版行为 |
| --- | --- | --- |
| 旧算法 | v3 硬匹配、旧加权精确门槛、双策略分发、按五票计划折算、为旧实验注入等权算法的生产入口 | 只允许第 1 节的三阶段流程。保留全零一致性时的数学等权处理 |
| 旧配置 | `span-xmlc-majority-iou-v3`、`span-weighted-consensus-v1`、`strategy`、`hard_match`、旧票数参数、`weighted_span` 嵌套块、`exact_majority` 及加权专用配置文件 `config/self_annotator_qwen_weighted.json` | 显式传入旧字段、旧配置或旧协议即失败。新公共配置不接受别名 |
| 命令行 | 两个分支的 `--iou-threshold`、`-IouThreshold`、`DEFAULT_IOU_THRESHOLD`、预览透传和旧版参数组合判断 | 三种 IoU 分别由唯一配置描述。旧选项直接报未知参数，不映射到 `direct_iou` |
| 旧模块和导入 | 迁完后删除 `self_annotator/hard_span_matcher.py`、`sample_weighting.py`、`weighted_span_consensus.py` 的旧文件，以及 `trf_interaction/voting.py`、`trf_interaction/sampling.py` | 一次改完生产、测试和脚本的所有导入。不得留下旧函数别名、转发模块或双写逻辑 |
| 旧消融 | `code/self_annotator/ablation.py` 中依赖 v3、旧加权、三组旧运行对照的命令和调用关系 | 删除该旧入口，使用新版固定用例和审计指标验证。历史研究结果保留并标为历史资料 |
| 自标注运行 | 允许缺失身份摘要、剥离旧提示字段再重签、跳过旧进度检查、按整句取末条重采、忽略旧报告戳和重算旧版缓存的路径 | 只读新版位置日志及其派生快照，拒绝以旧整句记录猜测尝试历史。旧协议、旧缓存和缺少必需身份的运行全部拒绝。合法新版首次中断尚未生成缓存时可从已验证的新断点继续 |
| 多次采样运行 | `skill-span-consensus-fallback-v6-iou` 及更早清单、旧 `settings.voting`、无输入摘要的历史快照、旧尝试日志替代断点、旧预测文件反推采样 | 严格验证新协议、配置摘要、输入摘要、断点身份和位置进度。只接受新版 `checkpoints.jsonl` 与同版本增量记录 |
| 旧基线适配 | [Helpfulness 采样](../code/helpfulness_interaction/sources.py)中的 Stage 2 字符串替换，以及 [Stage 3](../code/helpfulness_inference/core.py) 识别评分占位并重建提示的分支 | 按 2.8 节验证结构和冻结字段，在消费旧格式前明确拒绝。同步检查直接推理续跑，保留正常回答解析修复 |
| 旧测试与说明 | 将接受旧基线、复用旧缓存、旧配置切换、旧版重新聚合当作成功的测试和可执行示例 | 改成明确拒绝旧输入的测试。旧标识只可出现在拒绝用例、历史说明和本清理清单中 |

**兼容删除与故障恢复分开处理。** 同版本的在线恢复遵循各日志的提交规则。自标注 `raw/sample_attempts.jsonl` 使用[延迟修复](../code/common/io_utils.py)，完整但缺换行的末条记录先校验再补分隔符，只能截断未提交的损坏尾部。按句快照不执行日志断尾修复。多次采样的[增量日志](../code/common/checkpoint_log.py)只回放以换行结束的完整记录。已提交的损坏行一律报错。先校验版本、身份、进度和已有提交，再执行允许的修复。离线读取不修改源文件。历史 `output/` 不属于清理范围。反思、双向交互和独立检索排序不随此次改造改版。

<a id="downstream"></a>

### 2.8 下游读取与版本检查

#### 从决策到基线

每一步都验证实际消费的文件，并把来源身份传给下一步。共识配置摘要相同只能说明规则相同。不同采样批次可能使用相同规则和数据集，仍须核对决策及证据的内容摘要。

| 消费入口 | 具体检查 |
| --- | --- |
| [extract_trf.py](../code/extract_trf.py)、[demo_retrieval/core.py](../code/demo_retrieval/core.py) | 共用 `self_annotator.records` 的新版发布读取器。核对发布阶段、运行身份、共识协议、配置摘要、决策摘要、数据集身份、选中范围及原句。保持原正负例筛选与三种评分规则 |
| [demo_retrieval/cli.py](../code/demo_retrieval/cli.py)、[ranking.py](../code/demo_retrieval/ranking.py) | `span_f1` 和 `span_jaccard` 对实际使用的不确定性审计校验同一决策清单的 `audit_sha256`，包括 `--uncertainty-audit` 指向的文件。核对有效采样位置、原始标签集合与决策，拒绝同 `idx`、同票数但来自另一批的证据。`exact_votes` 继续使用真实精确票数 |
| [extract_trf.py](../code/extract_trf.py) → [embed_trfs.py](../code/embedding/embed_trfs.py) → [trf_inference/core.py](../code/trf_inference/core.py) | 在 `trf.json` 保留现有词表与排名，并记录上游 Run ID、数据集身份、共识协议、配置摘要及 `decisions_sha256`。生成词向量和读入推理前都检查这些信息。TRF 基线同时记录实际 TRF 文件摘要与向量来源，禁止新版示例混入旧协议特征 |
| [demo_retrieval/snapshot.py](../code/demo_retrieval/snapshot.py)、[runtime.py](../code/demo_retrieval/runtime.py) | 直接检索与快照路径都返回同一组上游身份。快照记录并校验 `records.json` 和 `selected_vectors.json` 内容摘要、查询身份、排序版本与平局规则。排序版本和共识版本分别校验，保留排序算法 |
| [common/inference_lifecycle.py](../code/common/inference_lifecycle.py)、[inference_outputs.py](../code/common/inference_outputs.py) | 新建、显式传入来源的续跑和仅使用冻结快照的续跑均保留并核对来源身份。先校验输入，再建立客户端和发起请求。不得用当前公共配置给旧来源补写新版标识 |
| [common/run_contract.py](../code/common/run_contract.py)、[sampling.py](../code/common/sampling.py) | 新版采样加载基线、输入快照及派生运行时强制校验所需的 `input_sha256` 和上游身份。新建时将基线 Run ID、配置及所消费结果的摘要写入冻结身份。已验证的新版采样恢复可脱离原目录，禁止因源目录缺失跳过自身校验 |

**TRF 向量复用**　保留现有词到向量的映射接口，在配套元数据中记录词集合摘要、嵌入模型、维度、预处理参数和向量文件摘要。词集合与嵌入设置一致且来源可验证时允许复用向量，排名仍来自本次通过校验的 `trf.json`。无法验证的旧映射不得自动认作新版。重建特征与真实向量请求另行安排，离线验收只用本地测试数据。

#### 冻结提示词

[现有输入摘要](../code/common/run_contract.py)有意排除提示词正文。继续遵守[项目的冻结规则](../README.md#L39)，模板文件变化不会重写已保存提示词。单独在受影响基线和采样快照中记录分支对应的 `prompt_schema`，纳入运行身份并校验实际结构。

- 三段提示词必须完整、类型正确。Helpfulness 还须校验示例映射、当前结构要求的 `max_reason_words`（由 `MAX_REASON_WORDS` 确定，当前为 16）和 Stage 3 任务，拒绝旧评分占位符、缺失限制或与结构不符的历史输出要求。检查任务区段，避免将示例正文里的相似字样误判为旧格式。
- [Helpfulness 基线会话](../code/helpfulness_inference/AskQwen_helpfulness.py)和采样共用 Stage 3 读取逻辑。删除兼容分支时同时覆盖基线恢复、采样预览、新建、补采和离线读取，不允许运行到 Stage 3 才发现旧输入。
- 结构标识不证明提示词正文逐字未变。验收只检查约定的结构和实际复用既有快照，不引入与当前模板全文比较的要求。共享读取函数按用途执行严格校验，避免影响无关模式。

#### Fusion 的新建、预览与恢复（D3-A）

1. [sources.py](../code/fusion_agent/sources.py) 对 `multi_sample` 来源验证当前协议、配置、已发布状态和三份投影的内容摘要。接受 `completed` 及符合 D1-B 的 `completed_with_errors`。逐来源核对选中索引、预测、状态、审计和原句，再按两分支并集对齐，最后应用 Fusion 自身的 `limit`。来源内缺行、未发布、`pending`、状态与证据不符均报错。
2. [预测读取器](../code/fusion_agent/sources.py)将经核验的 `technical_error` 行保留为 `null`，在 `source_statuses` 中保留原状态，另存缺失原因。某个 `idx` 不在另一分支的选中范围时，该侧仍记 `missing`。`complete` 的合法跨度全部保留，包括 `[]` 和带 `has_errors=true` 的可用预测。不得改写上游采样文件。
3. 沿用 [has_prediction()](../code/fusion_agent/aggregation.py) 的判断。任一侧有证据即可安排一次逻辑裁决，单侧缺失只使用另一侧。两侧均为 `null` 时记 [skipped_source_invalid](../code/fusion_agent/checkpoints.py)，不发请求。两侧均为 `[]` 时仍有两份明确否定证据。`partial_inputs` 计入任一侧缺失的句子，包含双方均缺失的句子。
4. [runner.py](../code/fusion_agent/runner.py) 将各采样来源的协议、运行及结果摘要、逐句来源、状态和缺失原因绑定到清单与输入快照。恢复时校验冻结信息和消息计划，禁止通过旧 Fusion 快照绕过采样版本检查。核对 `planned_logical_calls`、`missing_sources`、`partial_inputs` 与实际请求数。无需重新打开已归档的父目录。未使用多次采样的 Fusion 运行沿用各自规则。

**切换影响**　旧自标注与旧采样运行不能执行 `--resume` 或 `--reaggregate-from`。依赖旧决策的 TRF 特征、检索快照、基线、采样结果以及使用旧采样的 Fusion 快照按依赖顺序用新 Run ID 或新产物路径重建。正常离线重聚合只消费同版本已发布来源，中断恢复例外仅按 D5 执行。历史文件保持只读，任何需要真实模型或嵌入请求的实验与本次离线验收分开。

<a id="acceptance"></a>

## 三、实施顺序与验收

### 3.1 建议实施顺序

| 顺序 | 任务 | 阶段完成条件 |
| --- | --- | --- |
| 1 | 按[已确认决策](#decisions)建立第 42、55、202、282、306 句及低权重多数票、程序异常、全部失败等独立样本 | 样本使用本地合成数据，无历史目录、密钥或模型依赖。每项有预期状态、理由及必要证据 |
| 2 | 建立唯一配置、样本规范化、直接人数预筛和公共共识模块 | 三阶段单测通过，每次聚合每句只赋权 0 或 1 次 |
| 3 | 统一各模式的身份计算，迁移自标注采样日志、位置补采、发布阶段、审计、缓存和验证器 | 只请求失败及未提交位置，成功位置保持不变。中断后能恢复，损坏证据被拒绝。按句快照、正式样本、完整决策与两份审计一致 |
| 4 | 贯通决策、TRF 特征、三种检索评分、快照和基线来源检查 | 直接检索与快照路径均可追溯，混用另一批次审计或旧协议特征会失败 |
| 5 | 迁移两条采样分支，加入错误分类、两级覆盖检查、独立兜底、投票审计和中断后离线恢复，再接入 Fusion | 三入口原始共识一致。合法空答案与无预测分开统计，离线恢复零请求，Fusion 仅在双方无证据时跳过裁决 |
| 6 | 同次切换生产入口、下游读取器与协议，清理旧实现、配置、参数、迁移分支和转发路径 | 所有旧输入在产生副作用前失败。保留同版本恢复能力，不发布双版本过渡实现 |
| 7 | 运行离线回归和文档检查 | 按用例编号记录通过情况、差异、赋权与兜底次数、请求计数及未验证事项 |

### 3.2 必须覆盖的回归用例

T01–T14 保留原有编号，T15–T26 对应审查发现，T27–T33 补充跨模块检查。以下预期按 D1-B、D2-A、D3-A、D4-B、D5-A 固定。涉及两条采样分支的用例均在 TRF 和 Helpfulness 上执行。

#### 共识与原有入口

| 编号 | 输入或操作 | 预期结果 |
| --- | --- | --- |
| T01 | `V=0、1、2`，含两份完全相同的回答 | 公共结果均为 `abstained`，赋权调用 0 次。多次采样有 1 或 2 票时用 `answer_vote`，0 票时有合法基线则用 `baseline`，否则为 `technical_error` |
| T02 | `V=5`，分别有 4、3、2 票无技能 | 依次为 `negative`、`unsolved`、进入跨度筛选。空回答参与分母 |
| T03 | `V=4` 时有 2 或 3 票精确支持，`V=6` 时有 3 或 4 票精确支持 | 精确锁定门槛分别为 3 和 4。验证分母随有效票变化 |
| T04 | 五份正回答中，前三份均含 A 且各有 6 个互不重叠、互不相同的附加跨度，后两份仅含 B。所有不同坐标彼此分离 | A 获 3 票，直接锁定。即使按完整回答推算 A 的旧权重只有 0.30，也不得撤销。其他候选均为噪声，实际赋权调用 0 次 |
| T05 | 两个已锁定技能被一个长变体同时覆盖，另有重复文本位于不同位置 | 长变体不连接两个技能，坐标独立计票，原始正回答仍保留长变体 |
| T06 | 第 55 句与第 306 句的分歧均为 2 票对 2 票 | 完整回答参与赋权，分别选中 `[56,70)` 和 `[207,291)`。已锁定跨度的位置和人数不变 |
| T07 | 同句两个可裁决簇，部分正回答不含当前簇，另有合法空回答 | 仅调用一次赋权，传入全部且仅有完整正回答，各簇共用原始权重，不局部归一化 |
| T08 | 仅有噪声、拆分合并冲突、直接支持不足、精确得分完全平票、两个胜者重叠 | 噪声不阻断已有稳定跨度。重要冲突和未解决簇阻止整句发布。共识中不按样本编号破平票 |
| T09 | IoU 恰等于 0.10 或 0.40，权重恰等于 0.34，以及未舍入分数不同但六位显示相同 | 相等时通过相应门槛，比较精确分数，四舍五入不改变胜者 |
| T10 | 同一组五次回答分别经过自标注、TRF 和 Helpfulness 适配器，再改变输入顺序、并发数和审计开关 | 原始状态、原因、投票数、坐标、接受方式完全一致，失败位置不被重新编号 |
| T11 | 完整答案最高票平局、Jaccard 再平局、仅一份有效回答、所有采样失败且基线为合法正答、合法空答或不可用 | 核对 `winner_sample_id`、票数与决胜步骤。有预测时来源唯一。无有效票且基线不可用时预测和来源均为 `null`，状态为 `technical_error`，有明确原因，`fallback_used=false`。全部失败的运行均带错误并非零退出 |
| T12 | 两个多次采样分支预览、中断、续跑、离线重聚合及重复投影 | 补采未全部返回时不兜底。按位置跳过成功采样，补采覆盖旧来源。离线零请求，产物内容可复现，源目录摘要不变。自标注另见 T28 |
| T13 | 旧协议、旧选项、缺失必需摘要、旧缓存、旧提示快照、混合版本、损坏断点 | 新建、预检、恢复、离线及读取各入口明确拒绝，不改源目录、不创建目标运行、不修复旧日志、不请求模型 |
| T14 | 将新版决策用于 TRF 提取、三种评分、直接检索和快照基线，再用多次采样结果进入 Fusion | 新版输入通过，旧产物在各消费入口被拒绝。精确票数与不确定性证据可追溯，最终预测区间合法 |

#### 审查新增用例

| 编号 | 输入或操作 | 预期结果 |
| --- | --- | --- |
| T15 | 分别在客户端初始化、重试包装内、两个会话及写断点前注入内部异常，另模拟真实超时和回答格式错误 | 内部异常及非法完成对象不得转成失败票或可发布的 `technical_error`，不提交坏位置，不发布完成清单。真实请求或格式错误按位置记录，保留错误退出语义 |
| T16 | 基线提示词、预测或状态文件分别漏行、重复、错句，含缺行在 `limit` 外的情况。另测有完整行且基线为 `pending`，以及在发布时删除技术失败行或交换 `null` 与空预测 | 集合不齐或错句须在建目录前拒绝。合法待定基线仍可发起采样。任一投影漏行、重复、`complete` 缺来源或预测、`technical_error` 有预测或仍有可用证据均拒绝发布 |
| T17 | 新检索快照配旧 `trf.json`，或替换词表、模型、向量内容、快照记录及所选向量 | 分别在嵌入、推理、快照读取前拒绝不匹配的来源，零外部请求。可验证的相同词集合及嵌入设置允许复用，使用本次合法排名 |
| T18 | 自标注最后一个位置提交后、首次聚合前、选择输出写到一半及补采后重新发布期间分别中断，含最后位置请求失败 | 下游拒绝未发布目录。日志表明本轮已齐时，只重建快照或完成后处理，零补采。无缓存首次中断与已发布旧缓存分别判定 |
| T19 | 已发布新版自标注分别丢失一个派生文件，另对照缺少身份摘要、聚合版本不符、尝试日志损坏、快照被替换 | 日志可信时可重建缺失的按句快照，按依赖重建派生文件，摘要与原发布一致，零请求。身份、原始证据损坏或现存快照与回放结果不符则拒绝，不重签 |
| T20 | 纯空白标签、`has_skill=1.0`、布尔坐标或索引、重复或重叠跨度、相邻区间 | 三入口对非法跨度均不计票，非法索引报错。已保存的非法完成预测直接拒绝。相邻区间通过，合法坐标保持原值 |
| T21 | 复现 1223 第 202 句和 1222 第 282 句，另构造人数不足与权重不足可能并存的簇 | 第 202 句赋权 0 次，第 282 句赋权 1 次且第二簇正常裁决。两句均保留直接支持人数不足的原因并整句未决 |
| T22 | 1.8 节的 3 份不同正回答都含 A，另有 2 份空回答，分歧簇发生拆分合并冲突 | D2-A 下原始存在性为正、整句 `unsolved`，空答案以 2 票胜出，来源为 `answer_vote`。不补回 A，正转负为真，丢失锁定项 1 个，五票有效且无采样错误 |
| T23 | Fusion 依次传入技术失败与正答、双侧技术失败、技术失败与合法空答、双侧合法空答。再测带失败位置但有合法预测和分支未选中该句 | 前四句计划逻辑调用数依次为 1、0、1、1，第二句为 `skipped_source_invalid`。前三句均计入 `partial_inputs`。合法空答和有预测的部分失败行均提供证据。区分 `technical_error` 与 `missing`，预览零请求，上游文件不变 |
| T24 | 最后一条更新已持久化但清单仍为 `running`，分别在压缩增量日志前后中断，含全部请求失败。另测真实缺位、上轮失败但本轮重试未提交、坏行、来源仍在写入或读取中发生变化 | D5-A 仅在本轮全部终态可验证且来源静止时离线恢复到新目录。核对新 Run ID、中断标记、原始来源摘要、覆盖率和技术失败行。全程不读凭证、不请求模型、不改源文件。其余情形拒绝发布，原中断目录不得直接用于 Fusion |
| T25 | 移动同一 Run ID 的在线自标注目录，另验证合法离线派生运行。再分别改变输入内容、模式和配置摘要 | 合法路径变化不造成身份误判。在线与离线各按其规则通过创建、恢复或验证。派生运行不可在线续跑，改动实质证据必须拒绝 |
| T26 | 在 `span_f1`、`span_jaccard` 中指定另一批同句、同票数但内容不同的不确定性审计 | 默认和显式路径均须核对当前清单的 `audit_sha256`。错配在评分前失败，正确证据及 `exact_votes` 路径正常 |

#### 跨模块与边界补充

| 编号 | 输入或操作 | 预期结果 |
| --- | --- | --- |
| T27 | 旧提示词结构、缺少 `max_reason_words`、旧评分占位符、仅示例含相似文字，以及快照生成后修改模板 | 真实旧结构在预览、新建、续跑或离线读取时被拒绝。合法示例不误判。模板变化后恢复仍用已保存三段提示词 |
| T28 | 自标注分别有 1、3 个请求失败，再测 2.5 节位置 1、3 失败、3 再失败、2 只解析失败，以及并发、故障中断、同轮重复提交、跳号与成功位置被覆盖。两个多次采样分支各有 1 个位置失败 | 自标注首次补采分别只发 1、3 次。2.5 节示例逐轮请求数为 5、2、1，8 条尝试合并为五个位置，成功项不变，最终 `V=4`。中断恢复只调度未提交及失败位置，非法记录直接拒绝。多次采样各重启 1 个位置的会话 |
| T29 | 无可用基线的一句由 `technical_error` 补采为 `answer_vote`，再补齐为 `consensus`。另测 2.6 节覆盖率为 2/3 的批次，以及不同来源的合法空答 | 该句从未覆盖清单移除，旧来源计数被替换。仍有失败位置则保留错误，全部补齐后清除。核对三份投影、摘要、原始状态数、预测来源数和实际覆盖率。技术失败不算负例，重复投影统计不累加 |
| T30 | 新建和恢复 Fusion 时分别混入旧采样清单、旧冻结来源、缺失或错配的投票审计、伪造的无预测原因、未发布目录，另测未使用采样的来源 | 非法来源在请求前拒绝。完整新版冻结快照可脱离父目录恢复，缺失状态、合法空答及请求计划保持一致。其他模式原有行为不变 |
| T31 | 五份有效回答中三份分别只含 `[0,4)`、`[1,5)`、`[2,6)`，另两份为空。另测噪声、冲突与可裁决簇同句共存 | 直接支持人数依次为 2、3、2。中间项仍保留两侧支持者，赋权 1 次并以 `weighted_cluster` 接受。混合场景保留冲突原因并照常裁决其他簇 |
| T32 | 配置重复键、额外或缺失字段、布尔数值、非有限值、越界参数、模型或默认配置覆盖共识参数，以及键顺序变化 | 非法输入在建目录或请求前失败。等价配置摘要稳定，协议或完整参数变更不能复用旧身份 |
| T33 | 多次采样增量日志末尾有未终止片段。自标注尝试日志末尾分别有完整未换行记录、损坏片段。再测试已换行坏记录和已提交位置回退 | 仅按各日志提交规则恢复可信前缀。自标注可验证的末条成功回答只计一次，不重复请求，快照不做断尾修复。正式坏行、进度回退或旧协议均在修复前失败。离线读取不改源文件 |

### 3.3 测试文件与执行范围

| 范围 | 需要新增或更新的文件及重点 |
| --- | --- |
| 公共共识 | 新增 `tests/common/test_consensus.py`、`tests/common/test_consensus_boundaries.py`、`tests/common/test_sampling_fallback.py`。迁移仍适用的区间用例。用调用计数验证每次聚合的赋权次数，单独测试全零等权、精确分数和直接支持集合 |
| 自标注 | 更新 `tests/self_annotator/` 下的 `test_weighted_span_consensus.py`、`test_pipeline.py`、[test_incremental_run.py](../tests/self_annotator/test_incremental_run.py)、`test_strict_schema.py`。替换旧权重门槛、旧消融、旧缓存自动升级断言。分别验证位置补采、按句增量重算、同版本恢复与已完成运行只读检查 |
| 公共测试数据与客户端 | 更新 [tests/run_fixtures.py](../tests/run_fixtures.py) 的清单、发布摘要和审计生成器，以及 [test_qwen_client.py](../tests/common/test_qwen_client.py) 的旧协议、硬匹配和异常分类断言。正常样本经新版生成器构造，拒绝用例在生成后仅破坏目标字段 |
| 采样与断点 | 更新 `tests/` 下的 `test_trf_consensus_voting.py`、`test_trf_iou.py`、[test_trf_sampling.py](../tests/test_trf_sampling.py)、[test_helpfulness_sampling.py](../tests/test_helpfulness_sampling.py)、[common/test_interaction_checkpoints.py](../tests/common/test_interaction_checkpoints.py)。保留全失败无可用基线时的 `technical_error` 断言，将“基线标为完成却给出非法预测”改为数据错误。覆盖不同 N、并发、补采、D5-A 和 Python / PowerShell 旧参数拒绝 |
| 推理与检索 | 回归 [test_inference_checkpoints.py](../tests/common/test_inference_checkpoints.py)、[test_context_embedding.py](../tests/test_context_embedding.py)、`tests/test_extract_trf.py`、`tests/test_demo_helpfulness.py` 和 `tests/test_trf_inference.py`。覆盖两条检索路径、词向量来源、显式审计路径及冻结提示词结构 |
| Fusion 与相邻模式 | 更新 `tests/test_fusion_agent.py`、`tests/test_fusion_concurrency.py`，回归反思、双向交互及其他并发测试。核对 D3 不改变非采样来源或上游文件 |

**基线测试数据**　[Helpfulness 测试数据](../tests/test_helpfulness_sampling.py)包含两个输入，原有全失败用例在 `limit=1` 时仅重写一行。调整用例时保留全部索引，只改目标行的状态、预测与相应错误字段，基线不可用时明确写 `prediction=null`。按 1.9 节模拟可识别的请求异常，普通 `RuntimeError` 用于验证内部异常会停止运行。另用 T16 独立验证漏行。

**自标注请求数对照**　[增量重算用例](../tests/self_annotator/test_incremental_run.py)首轮 3 句共 15 次请求，其中 3 个位置失败。续跑应只补 3 次，日志共 18 条，按句快照仍为 3 行，最新快照 `total_calls=15`。只重算变化的 1 句，结果与从合并快照全量处理一致。[串行 fail-fast 用例](../tests/self_annotator/test_incremental_run.py)中断前请求 10 次，续跑补 1 个失败位置和 5 个未执行位置，累计 16 次。同步更新[并发中断测试](../tests/self_annotator/test_incremental_run.py)，在尝试日志检查追加顺序和已提交前缀，在快照检查每句五个原始位置。

**执行顺序**　先跑公共算法与错误分类，再跑发布恢复、分支集成和下游回归，最后在项目指定的 Python 3.10 环境运行[完整离线测试脚本](../scripts/run-tests.ps1)。用临时测试目录和模拟客户端，不加载历史运行、真实凭证或远程服务。每个拒绝用例核对目标目录、来源文件摘要及请求次数。对中断恢复用例记录实际重试位置和调用数。

**文档同步**　实施时更新[项目说明](../README.md)、[自标注模块说明](../code/self_annotator/README.md)、[自标注流程](self_annotator.md)、[示例检索](demo_retrieval.md)、[TRF 推理](trf_inference.md)、[Helpfulness 推理](helpfulness_inference.md)、[TRF 交互](trf_interaction.md)、[Helpfulness 交互](helpfulness_interaction.md)、[流程图](interaction_flowcharts.md)、[Fusion 模块说明](../code/fusion_agent/README.md)与 [Fusion 来源说明](fusion_agent.md)。旧加权设计及消融文档标明历史范围，保留实验数据，移除作为现行入口的旧命令和即将失效的链接。

### 3.4 最终验收清单

- [x] 实现、协议、测试和实验说明与 D1-B、D2-A、D3-A、D4-B、D5-A 一致，生产代码无备选策略开关。
- [x] 三个入口共用一套配置与算法。合法票、失败位置、状态、原因、精确票数、坐标及接受方式与审计开关、并发顺序和入口无关。
- [x] 存在性和精确跨度只按人数判断。先检查直接支持人数，每次聚合每句赋权 0 或 1 次。完整正回答不被裁剪，独立验证复算另计。
- [x] 程序异常、非法已完成记录及数据损坏不会转为兜底。自标注只收共识正负例。首次中断和派生文件缺失可以按规则恢复，旧缓存与失效身份被拒绝。
- [x] 自标注只补采失败和中断后未提交的位置。已成功位置不覆盖，请求成功但解析失败不重采。回放、按句快照、增量与全量处理一致，历次请求数与最新五个位置分别核算。
- [x] 完整校验基线索引后再应用 `limit`。发布时选中输入、预测、状态和投票审计索引一致，无重复、漏句及非法跨度。只有符合 D1-B 的技术失败允许 `prediction=null`，逐句列出未覆盖原因，按实际结果报告覆盖率。
- [x] 核对原始共识、三类预测来源、技术失败、失败位置、正转负和锁定跨度丢失。完整答案投票允许空答案胜出。Fusion 保留合法空答，双方均无证据时零请求。
- [x] D5-A 仅对停止写入且本轮终态完整的同协议采样来源开放中断恢复。新目录可追溯，未完成补采、坏记录和变化中的来源均不得发布。
- [x] 自标注决策、两份审计、TRF 特征与向量、检索快照、基线、采样及 Fusion 冻结来源可追溯，旧产物及跨批次错配在产生副作用前被拒绝。
- [x] 删除旧配置、旧 API、旧命令行参数和自动转换路径。历史实验文件未变更。独立验证、离线恢复和离线重聚合均不请求模型，离线重聚合不改来源。
- [x] T01–T33 及完整离线回归通过，记录测试环境、实际结果、差异、未验证项和剩余风险。对准确率和耗时的结论另以新版实验为准。

<a id="offline-results"></a>

## 四、离线验收记录

### 4.1 运行范围

- 环境为 Windows、Python 3.10.14、pytest 8.4.2。启用 UTF-8，将 `PYTHONPATH` 指向项目的 `.venv-weighted-tests` 目录，从仓库根目录运行 `.\scripts\run-tests.ps1 -PythonExecutable D:\Anaconda\envs\extractor\python.exe`。预检通过 326 条输入和提示模板，全部 **1,341 项通过**。pytest 耗时 196.17 秒。
- 实施顺序为合成样本、公共模块、自标注、下游来源、两条采样分支及 Fusion、清理、全量回归。迁移验证后移除批准的 7 个旧文件。没有读取历史实验作为测试样本，也没有改写历史输出。三个 PowerShell 入口通过语法检查，派生修复参数转发和互斥项另用本地替身验证。
- 首次全量 pytest 有 4 项沿用旧约定。修正断点 `round_id`、网络超时模拟及已删除参数的解析时机后，项目脚本首轮通过 1,334 项。随后增加 1 个全链路用例和 6 个全失败兜底用例，重新执行完整脚本。
- 派生目录恢复使用独立的 `-RepairDerived` / `--repair-derived` 入口。它只依赖已发布派生目录中的来源引用、解析样本与原摘要，不允许在线续跑。多次采样运行在取得文件锁后重新读取清单，避免沿用分流时读到的旧状态。

### 4.2 按用例核对

下列结果均通过。编号对应 [3.2 节](#acceptance)，每个编号可包含多个参数化测试。

| 编号 | 验证结果 |
| --- | --- |
| T01 | 有效票 0、1、2 均弃权，未调用赋权。两分支按证据使用完整答案、基线或技术失败。 |
| T02 | 5 票中 4、3、2 票为空答时依次判负、未决、进入跨度筛选。 |
| T03 | 4 票和 6 票对应的精确支持门槛是 3 和 4。 |
| T04 | 低权重多数样本中的 A 直接锁定，赋权次数为 0。 |
| T05 | 长变体没有连接两个锁定项，同名异位仍独立计票。 |
| T06 | 55 和 306 分别选中 `[56,70)`、`[207,291)`，各保留 2 张精确票，锁定项分别为 1、6。 |
| T07 | 两个可裁决簇只计算一次权重，4 份完整正答共 6 对，空答只参与人数计算。 |
| T08 | 噪声、人数不足、拆分合并、完全平票和重叠胜者按规则处理，未决不导出部分跨度。 |
| T09 | 0.10、0.40、0.34 等值通过。展示相同但相差 `10⁻⁹` 的分数仍可分出胜者。 |
| T10 | 三入口核对原始票数、状态、原因、坐标和接受方式。覆盖并发 1 与 3、输入重排、审计开关，以及固定随机种子的 500 组比较。 |
| T11 | 验证唯一票、票数、Jaccard 和最早位置四种决胜方式，含全失败时的正、负和不可用基线。 |
| T12 | 预览、断点回放、并发、续跑与离线重聚合投影一致，补采尚未齐备时等待。 |
| T13 | Python、PowerShell 旧选项及失效协议、摘要、缓存和断点均被拒绝。 |
| T14 | 从本地自标注生成决策和 TRF，三种评分分别比较直接检索与快照，再运行两条基线、五次采样和 Fusion。模拟调用为自标注 15 次、词向量 1 批、每条推理分支 18 次、裁决 1 次。 |
| T15 | 初始化、重试、会话、解析器及提交前内部异常没有生成虚假失败票。超时和回答格式错误单独记录。 |
| T16 | 两分支在应用限制前发现漏行、重复与错句，终态发布拒绝漏行、错误来源和空答与空值互换。 |
| T17 | 旧 TRF、模型、词集合、向量内容及快照记录错配被拒绝。相同词集合和嵌入配置允许复用。 |
| T18 | 最后位置失败、首次聚合前、选择输出部分完成及补采后发布中断均可零补采恢复。 |
| T19 | 可信日志可恢复缺失快照，按依赖重建缺失投影。现存文件损坏、旧缓存及原始证据替换被拒绝。 |
| T20 | 验证空白标签、浮点标签、布尔坐标和布尔索引、重复及重叠区间和相邻合法区间。已保存的非法完成记录直接拒绝。 |
| T21 | 202 未赋权，282 赋权一次，第二簇选出 `[148,168)`。两句均保留直接人数不足原因并未决。 |
| T22 | 空回答在位置 4 首次出现，以 2 票胜出。正转负 1 句，丢失锁定项 1 个，无请求错误。 |
| T23 | 四种 Fusion 组合的计划调用分别为 1、0、1、1。另测部分失败仍有预测、未选中、预览零请求及上游未改写。 |
| T24 | 压缩前后已提交的中断目录均可只读恢复。缺位、未提交重试、活跃写入、读取中变化及损坏提交被拒绝。 |
| T25 | 同一运行迁移位置后可验证，离线派生可脱离父目录核验和修复，不能在线续跑。 |
| T26 | 两种集合评分校验实际审计摘要、有效位置及精确证据，同票数的异批审计被拒绝。 |
| T27 | 冻结三阶段提示，拒绝旧任务、缺失词数限制与旧评分占位。示例正文同类文字不会触发替换，模板变更不影响已保存任务。 |
| T28 | 自标注位置补采 5、2、1 次后共 8 条尝试，最终有效票 4。三句用例由 15 次首采再补 3 次，仅重算 1 句。串行快速失败由 10 次再补 6 次。两条采样分支单位置重启各用 3 次阶段请求。 |
| T29 | 补采后技术失败、完整答案投票、共识依次替换上一轮结果。3 句含 1 正、1 空、1 未覆盖时覆盖率为 2/3。 |
| T30 | Fusion 拒绝未发布、旧版本、缺失或错配审计及伪造原因。当前冻结快照可独立恢复，其他来源模式回归通过。 |
| T31 | 连通链的直接支持人数为 2、3、2，中间项胜出。噪声、冲突和可裁决簇并存时仍完成独立裁决。 |
| T32 | 拒绝重复键、非法数值、未知参数和模型或默认配置覆盖。等价键序的摘要一致。 |
| T33 | 自标注日志可保留完整未换行末条。多次采样仅回放换行提交的前缀。损坏正式行、位置回退及快照截断被拒绝。 |

主要证据见[公共共识](../tests/common/test_consensus.py)、[边界](../tests/common/test_consensus_boundaries.py)、[采样兜底](../tests/common/test_sampling_fallback.py)、[自标注增量运行](../tests/self_annotator/test_incremental_run.py)、[来源与全链路](../tests/common/test_consensus_sources.py)、[断点回放](../tests/common/test_interaction_checkpoints.py)和 [Fusion](../tests/test_fusion_agent.py)。

### 4.3 合成样本计数与边界

对[九组合成回答](../tests/common/consensus_cases.py)各执行一次公共采样投影，基线统一设为待定。共调用赋权 5 次，完整答案投票 4 次，基线兜底 0 次。最终由共识产生 4 条预测，由完整答案产生 4 条预测，1 条技术失败。42、202、282、902 使用完整答案，903 全失败无基线。该统计单独计算，不累加验证器复算或重复投影。两条分支另外分别验证全失败时可使用合法正答或空答基线。

以上使用临时目录与模拟客户端。没有访问真实模型或向量服务，也没有重算历史批次。未验证线上服务兼容性、抽取准确率、真实耗时或成本。服务端已接收但本地尚未持久化的请求在中断后可能重发。离线中断恢复依赖文件系统支持互斥锁，无法取得锁时会拒绝恢复。
