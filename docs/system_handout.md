# 招聘文本中的技能跨度抽取

**自我标注器 → TRF 与 Helpfulness → Fusion Agent**

**同一句话经过三层判断。** 自我标注器给出目标句的初判依据，也提供可检索的示例。TRF 和 Helpfulness 从[同一份初判](../README.md#基线共用目标句初判)出发，分别检查线索词和示例。Fusion 对照原句，确定最终保留哪些技能、边界在哪里。

```text
第一层    326 句原文，每句独立标注 5 次
             ├─ 示例库    233 句正例 + 81 句负例 → 314 句可作示例
             └─ 目标句    314 句直接沿用共识，12 句需裁决，0 句弃权

第二层    目标句初判 + 公共检索（50 条近邻 → 16 条示例）
             ├─ TRF           参考示例的关联词 → 找目标句线索 → 标注
             └─ Helpfulness   参考示例的伪标注 → 逐例评分并说明理由 → 标注
          可直接用基线，也可多次采样、自我反思或双向交互

第三层    原句 + 两位专家各自的最终预测 → Fusion 复核 → 一份跨度标注
```

**示例来源**　上图按现行[共识配置](../config/consensus.json)离线复算了 `output/self_annotator/self_annotator-1222/parsed/samples.jsonl` 的 1,630 条记录。与归档相比，只有第 282 句从未决变为正例。下文的示例库和关联词统计采用复算结果。请求按当前模板展示，模型回答和轮次变化取自 `1222` 归档，未用新模板重新请求模型。

## 1　自我标注器

模型对同一句话独立标注五次，每次都看不到前几次的答案。它只能在原文中插入 `<skill>…</skill>`，不能把分散的词拼成新短语。程序核对原文，把标签换成字符区间，先判断有没有技能，再确定每个技能的边界。

### 例句与提示词　同一句话标五次

**第 42 句原文**

> `- Dialogue and follow-up with research vendors - Contribute to insights communication to stakeholders`

**译文**　与第三方调研机构沟通并跟进，协助向利益相关方传达调研发现。

**提示词要点（中文概述）**　只标出原句中明确表达的技能。选择语义完整的最短连续片段，保留原文的每个字符。若没有明确的技能，原样返回句子。只输出含 `annotated_sentence` 一个字段的 JSON 对象。

```text
You are a skill span annotation agent.

Identify only skills or competencies explicitly expressed in the input sentence. Treat the sentence as immutable source text. Copy it character for character and only insert <skill> immediately before each skill span and </skill> immediately after it.

Rules:
1. Never repair grammar, spelling, encoding, or formatting.												--禁止修改原文
2. Never add a shared word to another coordinated phrase. For example, do not expand "Product / Project Management" into "Product Management / Project Management".	--禁止补全并列短语中的共享词
3. Preserve every whitespace character, including spaces before punctuation.							--保留所有空白字符
4. Preserve unusual bullets, apostrophes, dashes, and control characters exactly; never replace them with visually similar characters such as • or —.	--保留特殊字符
5. Never delete duty or requirement framing from the copied sentence. Exclude it only by placing the tags around the skill substring itself.	--保留职责与要求的描述性文字
6. Every character inside a skill tag must already occur as one continuous exact source substring.		--技能跨度必须是连续的原文子串
7. Mark the shortest continuous span that is semantically complete as a skill.							--最短且语义完整的技能跨度
8. Split coordinated skills only when each exact source substring is independently meaningful.			--只有能够表达完整意思才能拆分
9. Do not create empty, nested, overlapping, duplicate, or redundant tagged spans.						--禁止创建空白、嵌套、重叠、重复或冗余的标注跨度
10. Do not infer a skill absent from the sentence.														--禁止推断原文中不存在的技能
11. If no explicit skill exists, return the original sentence unchanged.								--无技能时返回原句
12. Before answering, mentally remove all skill tags and verify that the result is character-for-character identical to the input sentence.	--输出前进行原文一致性检查
13. Return one JSON object with exactly one field named "annotated_sentence" and no explanation.		--限制输出格式

Positive response format:
{"annotated_sentence":"Experience in <skill>project planning</skill> ."}

Negative response format:
{"annotated_sentence":"No explicit skill ."}

Sentence:
"- Dialogue and follow-up with research vendors - Contribute to insights communication to stakeholders"

Answer:
```

**五次实际回答**　归档实验使用 `qwen3.7-plus-2026-05-26`，温度为 `0.7`。当前[默认模型](../config/self_annotator_qwen.json)为 `qwen3.7-plus`，[采样次数和温度](../config/annotation_defaults.json)相同。下表用**粗体**表示模型放在技能标签内的原文。

<div style="width:100%; overflow-x:auto;">
<table width="100%" style="display:table; width:100%; min-width:64rem; max-width:none; table-layout:fixed;">
  <thead>
    <tr>
      <th width="10%" style="width:10%; text-align:center;">采样</th>
      <th width="50%" style="width:50%; text-align:left;">模型标注的完整句子</th>
      <th width="40%" style="width:40%; text-align:left;">识别出的技能</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align:center; vertical-align:top; white-space:nowrap;">第 1 次</td>
      <td style="vertical-align:top;">- Dialogue and follow-up with research vendors - Contribute to <strong>insights communication</strong> to stakeholders</td>
      <td style="vertical-align:top;">① insights communication</td>
    </tr>
    <tr>
      <td style="text-align:center; vertical-align:top; white-space:nowrap;">第 2 次</td>
      <td style="vertical-align:top;">- <strong>Dialogue and follow-up with research vendors</strong> - <strong>Contribute to insights communication to stakeholders</strong></td>
      <td style="vertical-align:top;">① Dialogue and follow-up with research vendors<br>② Contribute to insights communication to stakeholders</td>
    </tr>
    <tr>
      <td style="text-align:center; vertical-align:top; white-space:nowrap;">第 3 次</td>
      <td style="vertical-align:top;">- <strong>Dialogue and follow-up with research vendors</strong> - Contribute to <strong>insights communication</strong> to stakeholders</td>
      <td style="vertical-align:top;">① Dialogue and follow-up with research vendors<br>② insights communication</td>
    </tr>
    <tr>
      <td style="text-align:center; vertical-align:top; white-space:nowrap;">第 4 次</td>
      <td style="vertical-align:top;">- <strong>Dialogue and follow-up with research vendors</strong> - Contribute to <strong>insights communication to stakeholders</strong></td>
      <td style="vertical-align:top;">① Dialogue and follow-up with research vendors<br>② insights communication to stakeholders</td>
    </tr>
    <tr>
      <td style="text-align:center; vertical-align:top; white-space:nowrap;">第 5 次</td>
      <td style="vertical-align:top;">- <strong>Dialogue and follow-up with research vendors</strong> - Contribute to <strong>insights communication to stakeholders</strong></td>
      <td style="vertical-align:top;">① Dialogue and follow-up with research vendors<br>② insights communication to stakeholders</td>
    </tr>
  </tbody>
</table>
</div>

### 第一道判断　句子里有没有技能

**先数有效回答。** 记有效回答数为 $V$。明确返回无标签原句也算一票。请求失败或解析失败不计票，重试不会增加票数。$V<3$ 时直接弃权（`abstained`）。其余情况按有效票数计算门槛，向上取整。

有技能需 $\lceil 0.6V\rceil$ 票，无技能需 $\lceil 0.8V\rceil$ 票。两边都没达到门槛就记为未决（`unsolved`）。例如第 213 句有 2 票标出技能、3 票未标，仍需裁决。第 42 句的 5 次回答都标了技能，进入第二道判断。

### 第二道判断　技能具体的跨度

#### 第一步　精确跨度投票

只有起点和终点都相同的标注才计入同一个候选。精确票达到有效回答数的 **60%** 就锁定该跨度，后面的加权不会改变它。

| 候选跨度                                                   | 哪几次采样标出了该跨度 |      精确票 | 投票结果           |
| ---------------------------------------------------------- | ---------------------- | ----------: | ------------------ |
| **`Dialogue and follow-up with research vendors`** | 第 2、3、4、5 次       | **4** | **精确锁定** |
| `insights communication`                                 | 第 1、3 次             |           2 | 未达门槛           |
| `insights communication to stakeholders`                 | 第 4、5 次             |           2 | 未达门槛           |
| `Contribute to insights communication to stakeholders`   | 第 2 次                |           1 | 未达门槛           |

#### 第二步　把剩余跨度分组，统计每个家族的支持票

先排除与锁定跨度有字符重叠的低票变体。对剩下的候选，两两计算字符 IoU，**IoU ≥ 0.10** 就连一条边。直接或间接相连的候选组成一个**跨度家族**。每个家族按支持它的采样次数计票，同一次采样只算一票。

##### ① 计算第 42 句的 IoU 矩阵

将后半句的三个候选记为 A、B、C。字符位置从 0 开始，区间包含起点、不含终点，空格也计入长度。

| 编号 | 候选跨度                                                 | 字符区间      | 长度 | 出现次数 |
| ---- | -------------------------------------------------------- | ------------- | ---: | -------: |
| A    | `insights communication`                               | `[63, 85)`  |   22 |        2 |
| B    | `insights communication to stakeholders`               | `[63, 101)` |   38 |        2 |
| C    | `Contribute to insights communication to stakeholders` | `[49, 101)` |   52 |        1 |

**IoU 的计算方法**

$
\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}
$

| IoU 矩阵 |     A |     B |     C |
| -------- | ----: | ----: | ----: |
| A        | 1.000 | 0.579 | 0.423 |
| B        | 0.579 | 1.000 | 0.731 |
| C        | 0.423 | 0.731 | 1.000 |

##### ② 判断家族是否有足够的支持票

家族至少需要 $\lceil 0.6V\rceil$ 票，本例为 3 票。支持不足的家族只记为噪声。家族达标后，若同一次采样在其中标出多个跨度，程序会把拆分与合并的冲突记为未决。

#### 第三步　按整句回答的一致性加权，选出代表边界

**方法来源**　本步借鉴 Chiewhawan 等人的 [LAMAR at MedExACT 2026](https://aclanthology.org/2026.bionlp-2.25/) 第 4.4 节 [Span-Cluster Consensus（PDF 第 4 页）](https://aclanthology.org/2026.bionlp-2.25.pdf#page=4)。原文按不同模型预测的跨度一致性给各模型赋权。这里比较同一模型对同一句话的多份有效正回答，按回答间的一致性分配权重，再加权投票确定尚未锁定的边界。

##### ① 确定哪些家族需要加权

只有家族**票数达标，且没有拆分或合并冲突**，才需要[加权裁决](../code/common/consensus/aggregation.py)。

第 42 句已锁定前半句的 `Dialogue and follow-up with research vendors`（记为 D）。后半句有 2 票选 A、2 票选 B、1 票选 C。5 份回答各选一项，合计超过 3 票的门槛。现在只需确定后半句的边界。

##### ② 两两比较整句标注，计算软匹配 F1

[两两比较](../code/common/consensus/sample_weighting.py)时，保留整句的原始标注。标了 D 就算上，没标就不补。

**第 42 句的整句跨度 IoU 矩阵**　前半句的 D 位于 `[2, 46)`，与 A、B、C 都不重叠。以第 2 次回答 `{D, C}` 和第 4 次回答 `{D, B}` 为例，取 D、C 两行和 D、B 两列，交叉处的 **4 个粗体数值** 就是要比较的字符 IoU。

| IoU |     A |               B |     C |               D |
| --- | ----: | --------------: | ----: | --------------: |
| A   | 1.000 |           0.579 | 0.423 |           0.000 |
| B   | 0.579 |           1.000 | 0.731 |           0.000 |
| C   | 0.423 | **0.731** | 1.000 | **0.000** |
| D   | 0.000 | **0.000** | 0.000 | **1.000** |

1. **筛选。** 只保留 $\mathrm{IoU}\ge 0.10$ 的跨度对。D 与 B、C 与 D 的 IoU 都为 0，排除这两对。
2. **配对。** 按 IoU 从高到低配对，每个跨度最多用一次。本例先配 D 与 D（1.000），再配 C 与 B（0.731）。同分时，依次按两份回答中跨度的起止位置排序。
3. **计分。** 把配对的 IoU 之和乘以 2，再除以两份回答的跨度总数。$S_i$ 和 $S_j$ 是两组跨度，$M_{ij}$ 是配对结果。

$$
F^{\mathrm{soft}}_{ij}
=\frac{2\displaystyle\sum_{(a,b)\in M_{ij}}\operatorname{IoU}(a,b)}
{|S_i|+|S_j|}
$$

例如，第 1 次标了 `{A}`，第 3 次标了 `{D, A}`。两次的 A 完全重合，IoU 为 1。D 没有配对，只计入分母，所以整句得分为 $2\times 1/(1+2)=2/3$。

##### ③ 把平均分换算成回答权重

**整句标注与其他回答越一致，这一票的权重就越大。** 第 $i$ 份回答与其余有效正回答比较，得到平均分 $\bar F_i$。用它除以所有平均分之和，得到权重 $w_i$。若平均分全为 0，就平分权重。

第 1 次与其余 4 次的得分依次约为 0.282051、0.666667、0.385965、0.385965，平均为 0.430162。5 份回答的平均分之和约为 3.370951。

$$
w_i=\frac{\bar F_i}{\sum_j\bar F_j}
\qquad
w_1\approx\frac{0.430162}{3.370951}\approx 0.127608
$$

| 采样    | 整句标注   | 平均软匹配 F1 | 回答权重 |
| ------- | ---------- | ------------: | -------: |
| 第 1 次 | `{A}`    |      0.430162 | 0.127608 |
| 第 2 次 | `{D, C}` |      0.681090 | 0.202047 |
| 第 3 次 | `{D, A}` |      0.739288 | 0.219311 |
| 第 4 次 | `{D, B}` |      0.760206 | 0.225517 |
| 第 5 次 | `{D, B}` |      0.760206 | 0.225517 |

##### ④ A 和 B 各有两张精确票，为什么选 B？

1. **检查家族总权重。** 支持该家族的回答权重之和至少达到 **0.34**，才能[裁决边界](../code/common/consensus/boundaries.py)。本例 5 份回答都支持该家族，合计为 1。
2. **按精确边界计票。** 只有起点和终点完全相同，才把回答权重加给该候选。A 和 B 能配对，但选 A 的票只算给 A。
3. **比较精确权重。** 只保留权重大于 0 且唯一领先的候选。

| 候选        | 精确标出的采样       | 计入的权重  |           精确权重 |
| ----------- | -------------------- | ----------- | -----------------: |
| A           | 第 1、3 次           | $w_1+w_3$ |           0.346920 |
| **B** | **第 4、5 次** | $w_4+w_5$ | **0.451033** |
| C           | 第 2 次              | $w_2$     |           0.202047 |

**B 比 A 高 0.104113，因此入选。**

##### ⑤ 合并跨度，检查整句

汇总两种方式选出的跨度。出现以下任一情况，整句记为未决（`unsolved`）。

- 有家族票数达标，却无法确定唯一边界。
- 入选的跨度相互重叠。
- 整句判为有技能，却没有跨度入选。

**第 42 句判为正例（`accepted`），收入示例库。**

> \- **Dialogue and follow-up with research vendors** - Contribute to **insights communication to stakeholders**

## 2　TRF 与 Helpfulness

### 公共检索

**目标句自己的初判和检索到的示例分开使用。** 程序先按语义相似度找近邻，再按自标注一致性重排。默认取 50 条近邻、保留 16 条，数量不足时全部保留。两路复用同一份[检索快照](demo_retrieval.md)时，示例原文和顺序相同。TRF 另配关联词，Helpfulness 另读伪标注。

#### 第一步　按语义相似度为每个目标句检索 50 条近邻

同一数据集按 `idx` 排除目标句自身。跨数据集时，编号和原句都相同才排除。

用 $q$ 表示目标句向量，$d_i$ 表示第 $i$ 条示例的句向量。计算两者的余弦相似度，按得分从高到低取前 50 条。同分时，编号较小的示例排在前面。

$$
\operatorname{cos}(q,d_i)=\frac{q\cdot d_i}{\lVert q\rVert\,\lVert d_i\rVert}
$$

> **目标句（第 209 句）**　Use software for basic mechanical design e.g .

第 209 句本身也在示例库中。排除自身后，从剩余 313 条示例中选出 50 条。下表列出相似度最高的 5 条，长句只展示相关片段。

| 相似度排名 | 示例编号 | 示例原文或片段                                                  | 余弦相似度 |
| ---------: | -------: | --------------------------------------------------------------- | ---------: |
|          1 |      210 | SOLIDWORKS .                                                    |     0.5597 |
|          2 |      207 | Use software for data simulation and basic image analysis e.g . |     0.5583 |
|          3 |      174 | You have a very good mechanical understanding .                 |     0.4730 |
|          4 |      205 | Use software for instrument control e.g .                       |     0.4682 |
|          5 |      162 | We expect you to have a very good mechanical understanding …   |     0.4587 |

#### 第二步　按自标注一致性重排，从 50 条近邻中选出 16 条示例

程序每次选用[一种评分规则](../code/demo_retrieval/ranking.py)，按分数从高到低排列。第 209 句的近邻中，第 205 句的平均精确票数为 4，第 162 句为 5。按默认规则重排后，第 162 句升到第 4 位，第 205 句落在前 16 名以外。

| 评分规则                      | 同分时依次优先选择               |
| ----------------------------- | -------------------------------- |
| `exact_votes`（默认）       | 相似度高、编号小的示例           |
| `span_f1`、`span_jaccard` | 有效票多、相似度高、编号小的示例 |

下面用第 42 句演算三种得分。它没有进入第 209 句的 50 条近邻。

> \- **Dialogue and follow-up with research vendors** - Contribute to **insights communication to stakeholders**

##### ① 平均精确票数（`exact_votes`）

正例最终保留了 $K$ 个技能跨度，第 $j$ 个跨度有 $v_j$ 张精确票。将这些票数相加后除以跨度数。负例没有保留跨度，直接取判为无技能的票数 $v_0$。

$$
C_{\mathrm{exact}}=
\begin{cases}
\dfrac{1}{K}\displaystyle\sum_{j=1}^{K}v_j & \text{正例}\\[4pt]
v_0 & \text{负例}
\end{cases}
$$

第 42 句中 $v_1 = 4$，$v_2 = 2$。因此得分为 **(4 + 2) ÷ 2 = 3.000**。虽然 B 通过加权裁决入选，这里仍按精确标出 B 的 2 次回答计分。

##### ② 平均跨度 F1（`span_f1`）

**先确定两种集合评分共用的参考答案。** 沿用第 42 句的 D、A、B、C。这里比较每份回答与最终共识的**精确跨度集合**，只要边界不同就算两个跨度。第一层的软匹配 F1 用来比较两份正回答，允许部分重叠。

| 编号 | 原文中的技能跨度                                         | 字符区间      | 最终是否保留 |
| ---- | -------------------------------------------------------- | ------------- | ------------ |
| D    | `Dialogue and follow-up with research vendors`         | `[2, 46)`   | 是           |
| A    | `insights communication`                               | `[63, 85)`  | 否           |
| B    | `insights communication to stakeholders`               | `[63, 101)` | 是           |
| C    | `Contribute to insights communication to stakeholders` | `[49, 101)` | 否           |

最终自标注集合为 $S^*=\{D,B\}$，含 2 个跨度。用 $S_i$ 表示第 $i$ 份有效回答的跨度集合。两种集合评分都排除无效回答，有效回答不足 3 份的示例不参与近邻检索。若 $S_i$ 和 $S^*$ 都为空，本次 F1 和 Jaccard 均记 1 分。

**先算每次 F1，再求平均。** 分子是完全匹配的跨度数乘以 2，分母是本次采样和最终自标注的跨度数之和。

$$
F1_i=\frac{2|S_i\cap S^*|}{|S_i|+|S^*|},
\qquad C_{\mathrm{F1}}=\frac{1}{V}\sum_{i=1}^{V}F1_i
$$

| 采样    | 本次集合   | 与最终集合的交集 | F1 计算           |  F1 |
| ------- | ---------- | ---------------- | ----------------- | --: |
| 第 1 次 | `{A}`    | ∅               | 2 × 0 ÷ (1 + 2) |   0 |
| 第 2 次 | `{D, C}` | `{D}`          | 2 × 1 ÷ (2 + 2) | 0.5 |
| 第 3 次 | `{D, A}` | `{D}`          | 2 × 1 ÷ (2 + 2) | 0.5 |
| 第 4 次 | `{D, B}` | `{D, B}`       | 2 × 2 ÷ (2 + 2) |   1 |
| 第 5 次 | `{D, B}` | `{D, B}`       | 2 × 2 ÷ (2 + 2) |   1 |

**为什么第 1 次得 0 分？** 这次只标出了 A。虽然 A 和 B 的字符 IoU 为 0.579，但 A 在位置 85 结束，B 在位置 101 结束。集合评分要求起点和终点都相同，因此 A 没有匹配到 B。第 2、3 次都只匹配到 D，第 4、5 次则完整匹配了 D 和 B。

$$
C_{\mathrm{F1}}=\frac{0+0.5+0.5+1+1}{5}
=\frac{3}{5}=\mathbf{0.600}
$$

##### ③ 平均跨度 Jaccard（`span_jaccard`）

计算每次采样与最终结果共有的跨度数，除以两者合并去重后的跨度数，再对所有有效采样取平均值。

$$
J_i=\frac{|S_i\cap S^*|}{|S_i\cup S^*|},
\qquad C_{\mathrm{Jaccard}}=\frac{1}{V}\sum_{i=1}^{V}J_i
$$

**以第 2 次采样为例。** 本次集合为 `{D, C}`，最终集合为 `{D, B}`。两边都有 D，因此交集为 `{D}`。C 比 B 多了 `Contribute to`，两者要分别计数。合并去重后，并集为 `{D, B, C}`，所以这次的 Jaccard 为 `1 ÷ 3`。

| 采样    | 本次集合   | 与最终集合的交集 | 与最终集合的并集 | Jaccard 计算 | Jaccard |
| ------- | ---------- | ---------------- | ---------------- | ------------ | ------: |
| 第 1 次 | `{A}`    | ∅               | `{D, A, B}`    | 0 ÷ 3       |       0 |
| 第 2 次 | `{D, C}` | `{D}`          | `{D, B, C}`    | 1 ÷ 3       |     1/3 |
| 第 3 次 | `{D, A}` | `{D}`          | `{D, A, B}`    | 1 ÷ 3       |     1/3 |
| 第 4 次 | `{D, B}` | `{D, B}`       | `{D, B}`       | 2 ÷ 2       |       1 |
| 第 5 次 | `{D, B}` | `{D, B}`       | `{D, B}`       | 2 ÷ 2       |       1 |

$$
C_{\mathrm{Jaccard}}=\frac{0+\frac{1}{3}+\frac{1}{3}+1+1}{5}
=\frac{8}{15}\approx\mathbf{0.533}
$$

### 三阶段推理

> **目标句（第 209 句）**　Use software for basic mechanical design e.g .

#### 共同的第一步　根据自标注结果确定初判

TRF 和 Helpfulness 先共用一份初判，再各自分析示例、标注原句。**正例和负例直接进入第二步，未决句先裁决，弃权句暂时跳过。**

##### ① 正例（`accepted`）　沿用已标出的技能

技能和边界都已确定。程序按原文顺序列出每处技能，同一个词出现多次也逐处保留。第 209 句的五次回答都标出了 `mechanical design`。

下面这段[初判提示词](../code/common/prompt_template/stage1.txt)放在第二步任务的开头。模型可以在最后标注原句时调整边界。

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "Use software for basic mechanical design e.g ."
Preliminary annotation: {"has_skill": true, "skills": ["mechanical design"]}
Use it as a reference. It may omit Skills or contain incorrect spans.
```

##### ② 负例（`negative`）　带着空清单继续分析

至少有 3 份有效回答，且其中至少 80% 认为没有技能。第 124 句的五次回答都没有标出技能，因此提示词中的 `skills` 为空。两路仍会分析示例，发现遗漏时可以补标。

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "You will be reporting to the Head of Sales ."
Preliminary annotation: {"has_skill": false, "skills": []}
Use it as a reference. It may omit Skills or contain incorrect spans.
```

##### ③ 未决（`unsolved`）　请模型裁决，两路共用结果

至少有 3 份有效回答，但还不能确定有没有技能，或技能边界仍有争议。程序先查有没有可复用的裁决。如果没有，就把原句和五次自标注结果一起发给模型，单独请求一次[裁决](../code/common/prompt_template/adjudicate_stage1.txt)。

第 213 句有 2 票认为有技能，3 票认为没有技能。两边分别需要 3 票和 4 票，都差 1 票。因此，下面的提示词请模型先判断句中有没有技能。

```text
Resolve the disagreement among five independent Skill annotations of the same target sentence.
Target sentence: "Enjoy science and adhere to the European code of conduct for research integrity ."
The five results are listed in sample order. Each span gives its original text and zero-based, end-exclusive offsets. An empty span list is a vote for no Skill. An unavailable sample has no vote.
Sample 1: {"has_skill": false, "spans": []}
Sample 2: {"has_skill": true, "spans": [{"start": 32, "end": 79, "text": "European code of conduct for research integrity"}]}
Sample 3: {"has_skill": false, "spans": []}
Sample 4: {"has_skill": false, "spans": []}
Sample 5: {"has_skill": true, "spans": [{"start": 32, "end": 79, "text": "European code of conduct for research integrity"}]}
The votes do not settle whether any Skill is present. Decide this from the target.
Review the target and the evidence above. Resolve conflicting boundaries, including split or merged phrases. Return the adjudicated preliminary annotation as a JSON object with exactly two fields: boolean has_skill and string array skills. Copy each Skill verbatim in sentence order, including repeated occurrences. For no Skill return {"has_skill":false,"skills":[]}. If has_skill is true, skills must be nonempty.
```

如果已经确定有技能，只是边界有争议，提示词中倒数第二行改为下面这句。

```text
The votes support the presence of Skills. Focus on which spans to retain.
```

##### ④ 弃权（`abstained`）　跳过该句，等待补标

有效回答少于 3 份时，两路都跳过该句，状态为 `skipped_abstained`，预测为 `null`。**此时没有发给模型的提示词。** [程序](../code/common/initial_assessment.py)只在第一步记录下面这条说明。

```text
Skipped: awaiting five valid self-annotation results.
```

补齐并发布 5 份有效自标注后，再[恢复推理](../README.md#trf-和-helpfulness-基线断点恢复)。程序按新的自标注结果处理该句。

#### TRF　哪些词提示附近可能有技能？

##### 第一步　读取目标句的自标注共识

第 209 句沿用上面的正例初判 `mechanical design`。TRF 将这段初判和下面的示例分析任务放在同一条用户消息中。

##### 第二步　看示例的关联词，再从目标句找线索

**关联词从哪里来？** TRF（Type-Related Features）指与句中出现技能有关的词。[程序](../code/extract_trf.py)按空格切词，统一大小写并去掉词两端的标点。从 233 句正例的全文收集候选词，再比较它们在正例和 81 句负例中的分布。技能标签外的词也可以入选。

1. **筛选候选词。** 对词 $w$，$f(w)$ 表示它在全部 314 句中的出现次数，$n(w)$ 表示含该词的句数。下标 $+$ 表示只统计正例。本批同时满足以下三个条件的词有 429 个。

   $$
   n_+(w)\geq 2,\qquad
   R(w)=\frac{f(w)}{f_+(w)}<3,\qquad
   \mathrm{lift}(w)=\frac{n_+(w)/n(w)}{233/314}>1
   $$

   其中 $R(w)$ 为词频比，提升度 $\mathrm{lift}(w)>1$ 表示含该词的句子中，正例占比高于总体正例占比。
2. **按互信息排序。** 用 $X_w$ 表示句中是否出现 $w$，用 $Y$ 表示句子是否为正例。两者均取 0 或 1，各项概率按对应句数占 314 句的比例计算。

   $$
   \mathrm{MI}(w)=\sum_{p(x,y)>0}p(x,y)\ln\frac{p(x,y)}{p(x)\,p(y)}
   $$

   按互信息从高到低取前 40 个词，同分时按字典序排列。

**程序给示例配词。** 程序计算每条示例的句向量与 40 个词向量的余弦相似度，取最接近的 5 个词。

**模型从目标句选词。** 示例配到的词可能没有出现在该示例中，模型选出的目标句线索则应逐字出现在原句中。即使初判为空，模型也要通读整句。

**Stage 2 提示词节选（接在初判之后，展示前两条例句）**

这一步只找线索词，技能边界留到第三步确定。提示词分为四部分。

1. **解释什么是线索词。** TRF 可以是技能本身、技能短语中的一个词，也可以是提示附近有技能的上下文词。
2. **说明怎么选词。** 参考初判和示例，只从目标句中逐字摘出线索词。即使初判为空，也要通读整句。
3. **规定输出格式。** 只返回一个 JSON 对象，用 `trfs` 列出选中的词。没有合适的词就返回 `{"trfs":[]}`。
4. **提供参考示例。** 每条示例包含原句和 5 个关联词。以示例 2 为例，`software` 在第 209 句中出现过，可以选。`analysis` 没有出现，不能选。

```text
Type-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.
Use the preliminary Skill annotation and the examples to identify relevant TRFs in the target. Check the entire sentence for overlooked cues even when the preliminary list is empty. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.
Return only a JSON object with a single field "trfs" containing an array of strings. If none apply, return {"trfs":[]}.
Example 1: "SOLIDWORKS ."
TRFs: ["software", "tools", "product", "agile", "skills"]
Example 2: "Use software for data simulation and basic image analysis e.g ."
TRFs: ["software", "analysis", "basic", "tools", "technical"]
[...]
```

**模型回答（`TRF-1222`）**

```json
{"trfs": ["software", "basic"]}
```

##### 第三步　检查线索及其上下文，确定技能边界

**Stage 3 完整提示词（第 209 句）**

这一步要确定每项技能从哪里开始、到哪里结束，并在原句中标出来。提示词分为四部分。

1. **检查线索和上下文。** 逐一查看线索词和附近的短语。线索词本身未必是技能。即使第二步没找到线索，也要通读整句。
2. **确定技能边界。** 保留说明技能对象、领域、工具或方法所必需的词，排除只描述经验、熟练程度或要求的词。
3. **修正初判并标注原句。** 可以调整已有边界，也可以补上漏标的技能。只在每处技能前后插入 `<skill>` 和 `</skill>`，原文保持不变。
4. **检查并输出结果。** 确认去掉标签后能逐字还原原句。只返回含 `annotated_sentence` 一个字段的 JSON 对象。没有技能时，该字段直接填入原句。

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In "three years of project management experience", "years" points to a nearby Skill and "management" forms part of it. Mark only "project management". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.
Revise the initial assessment as needed, including adding missed skills to an empty list. Using the earlier Skill-term assessment and the TRFs identified in the target, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No explicit skill ."}.
Target sentence: "Use software for basic mechanical design e.g ."
```

**模型回答（`TRF-1222`）**

```json
{
  "annotated_sentence": "Use software for basic <skill>mechanical design</skill> e.g ."
}
```

本例选出的线索是 `software` 和 `basic`，最后标出的技能却是附近的 `mechanical design`。线索提示模型去哪里检查，边界仍由原句决定。

> **TRF 的标注（A）**　Use software for basic **mechanical design** e.g .

#### Helpfulness　哪条示例能帮助判断当前的技能边界？

##### 第一步　沿用同一份初判

第 209 句的初判是 `mechanical design`。Helpfulness 将这份初判和下面的示例评分任务放在同一条用户消息中。

##### 第二步　看示例的伪标注，逐条打分并说明理由

程序为第 209 句选出 16 条示例。每条示例都附有模型先前给出的技能标注，称为**伪标注**。它可能有误，需要结合原句判断。

**Stage 2 提示词节选（接在初判之后，展示前两条例句和输出要求）**

这一步要判断每条示例对找出目标句中的技能、确定技能边界有多大帮助。提示词分为四部分。

1. **检查目标句和初判。** 看初判有没有漏掉技能，标出的范围是否合适。即使初判为空，也要通读整句。
2. **对照示例和伪标注。** 看示例能否帮助判断哪些词应该一起标出。例如，示例 2 和第 209 句都以 `Use software for` 开头，可以对照后面的短语。
3. **逐条打分并说明理由。** 每条示例只评一次，1 分表示帮助最小，5 分表示帮助最大。不能直接沿用检索时的一致性分。用一句不超过 16 个词的话解释评分。
4. **按规定格式返回评分。** 只返回含 `helpfulness` 数组的 JSON 对象。每项依次写示例编号 `example_id`、整数分数 `score` 和理由 `reason`。

```text
Assess how helpful each example is for extracting Skill spans from the target sentence. Consider the preliminary Skill annotation, including possible omissions and incorrect boundaries. Check the entire target even if the list is empty. The example answers below are model pseudo-labels and may be wrong. Score each example exactly once from 1 (least helpful) to 5 (most helpful), and give a short reason. Do not treat retrieval consistency as a helpfulness score.
Example 1:
Sentence: "SOLIDWORKS ."
Pseudo-label: ["SOLIDWORKS"]
Example 2:
Sentence: "Use software for data simulation and basic image analysis e.g ."
Pseudo-label: ["data simulation", "basic image analysis"]
[...]
Output check: Return only a JSON object with exactly one key, helpfulness. Rate example IDs 1 through 16 exactly once. Every item must have exactly these three keys in this order: {"example_id":1,"score":4,"reason":"One short sentence."}. score must be an integer from 1 to 5; reason must be one short sentence of at most 16 words. Put all explanation text inside reason, never in a key. Check the keys and IDs silently before sending.
```

**模型回答（`Helpfulness-1222`）**

这 16 项评分来自归档实验，当时的提示词要求理由最多 12 个词。当前[程序](../code/helpfulness_inference/core.py)按空白分词，要求每条理由有 **1～16 个词**，并检查编号是否齐全且不重复、分数是否为 1～5 的整数。校验失败就记录 `format_error`，本次不进入 Stage 3。

```json
{
  "helpfulness": [
    {
      "example_id": 1,
      "score": 2,
      "reason": "Identifies tool name but lacks context for skill extraction."
    },
    {
      "example_id": 2,
      "score": 5,
      "reason": "Perfectly matches the syntactic structure of the target sentence."
    },
    {
      "example_id": 3,
      "score": 3,
      "reason": "Shows noun phrase extraction but misses software context."
    },
    {
      "example_id": 4,
      "score": 3,
      "reason": "Demonstrates multi-skill extraction but differs in sentence complexity."
    },
    {
      "example_id": 5,
      "score": 2,
      "reason": "Focuses on development rather than design or software usage."
    },
    {
      "example_id": 6,
      "score": 2,
      "reason": "Extracts verbose action phrase instead of concise skill term."
    },
    {
      "example_id": 7,
      "score": 3,
      "reason": "Shows compound skill extraction but includes unrelated biology domain."
    },
    {
      "example_id": 8,
      "score": 2,
      "reason": "Identifies specific tool but provides no structural guidance."
    },
    {
      "example_id": 9,
      "score": 3,
      "reason": "Lists multiple skills but uses different grammatical structure."
    },
    {
      "example_id": 10,
      "score": 2,
      "reason": "Simple tool identification offers minimal structural insight."
    },
    {
      "example_id": 11,
      "score": 3,
      "reason": "Extracts relevant IT skills but from different context."
    },
    {
      "example_id": 12,
      "score": 2,
      "reason": "Extracts vague layer reference rather than clear skill."
    },
    {
      "example_id": 13,
      "score": 4,
      "reason": "Strong match for extracting technical domain knowledge phrases."
    },
    {
      "example_id": 14,
      "score": 3,
      "reason": "Extracts specific tools but ignores broader software category."
    },
    {
      "example_id": 15,
      "score": 1,
      "reason": "Negative example provides no positive extraction pattern."
    },
    {
      "example_id": 16,
      "score": 2,
      "reason": "Overly complex and verbose extraction differs from target simplicity."
    }
  ]
}
```

##### 第三步　利用初标和评分，重新标注目标句

第三步沿用前面的对话。示例和伪标注在第二步的提问里，评分和理由在回答里，最后一条提示词无需重复列出这些内容。

**Stage 3 完整提示词（第 209 句）**

这一步要参考示例的评分和理由，复核初判并标注原句。提示词分为四部分。

1. **按编号对照示例。** 根据 `example_id`，找到每条评分和理由对应的例句和伪标注。所有示例都可以参考，没有最低分限制。
2. **复核技能边界。** 可以调整初判，也可以补标遗漏的技能。第 209 句初判为 `mechanical design`，可参考示例 2 中的 `basic image analysis`，判断是否把前面的 `basic` 一起标出。
3. **在原句中标注。** 只用 `<skill>` 和 `</skill>` 标出连续的原文片段。遇到并列或斜杠分隔的短语，不能复制共用词来补全另一项技能。
4. **检查并输出结果。** 确认去掉标签后能逐字还原原句，包括标点前的空格。只返回含 `annotated_sentence` 一个字段的 JSON 对象。没有技能时，该字段填入原句。

```text
Use the earlier Skill-term assessment and the Stage 2 helpfulness scores and reasons to mark Skill spans in the target sentence. Match each rating to its example by example_id. Revise the initial assessment as needed, including adding missed skills to an empty list. Pseudo-labels may be wrong. Use helpfulness as guidance without a hard score cutoff.
Copy the target sentence character for character. Only insert <skill> and </skill> around exact, contiguous Skill spans. In slash or coordinated phrases, never repeat a shared word to complete an implied skill. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Verify that removing the tags restores the original text, including spaces before punctuation.
Return only a JSON object with exactly one field, annotated_sentence, and no explanation.
Positive format: {"annotated_sentence":"<skill>Planning</skill> / <skill>Project Management</skill> skills ."}
Negative format: {"annotated_sentence":"No skill here ."}
Target sentence: "Use software for basic mechanical design e.g ."
```

**模型回答（`Helpfulness-1222`，当时的最后一条提问还逐例列出评分和理由）**

```json
{
  "annotated_sentence": "Use software for <skill>basic mechanical design</skill> e.g ."
}
```

本例中，Helpfulness 将技能的起点从 `mechanical` 前移到 `basic`，最终标出 `basic mechanical design`。

> **Helpfulness 的标注（B）**　Use software for **basic mechanical design** e.g .

### Interaction 怎样改变已有答案

两路首次完成 Stage 3 得到各自的**基线**。下图展示三种可选做法。多次采样和自我反思分别在单个分支内执行，双向交互从两份基线同时出发。三种做法都可以单独使用。

| 做法                         | 模型能看到哪些已有回答                 | 每句新增请求                                       | 交付结果           |
| ---------------------------- | -------------------------------------- | -------------------------------------------------- | ------------------ |
| 多次采样 `multi_sample`    | 每次重新分析相同示例，共用初判依据     | 每路 `2 × N` 次，缺少有效裁决时另加一次共享请求 | 每路聚合成一份答案 |
| 自我反思 `self_reflection` | 本方最新证据与标注，可另附近期标注变化 | 每路 `2 × R` 次                                 | 本方末轮标注       |
| 双向交互 `bidirectional`   | 本方基线对话、双方上轮标注             | 两路合计 `2 × K` 次                             | 各自的末轮标注     |

默认采样 `N = 5` 次，反思追加 `R = 1` 轮，双向交互 `K = 1` 轮。归档实验分别设置为 5 次、2 轮、3 轮。表中只计算入选句成功完成时的新增请求。

TRF 另有[单向证据交互](trf_interaction.md#证据交互与混合实验)。`evidence` 在 TRF 基线后追加一次复核，提供 Helpfulness 的示例、伪标注、评分和理由。`evidence_answer` 还提供对方的目标句标注。两种模式都只更新 TRF。

**图 1　多次采样｜独立运行五次基线预测，最后汇总投票**

```mermaid
flowchart TB
    Q["目标句与初判依据<br/>固定 16 条示例"]
    Q --> S1["采样 1<br/>独立基线预测"]
    Q --> S2["采样 2<br/>独立基线预测"]
    Q --> S3["采样 3<br/>独立基线预测"]
    Q --> S4["采样 4<br/>独立基线预测"]
    Q --> S5["采样 5<br/>独立基线预测"]
    S1 --> V["有效标注求跨度共识<br/>必要时对完整答案投票"]
    S2 --> V
    S3 --> V
    S4 --> V
    S5 --> V
    V --> O(["本分支的预测"])
    classDef shared fill:#eeeef6,stroke:#7a7994,color:#34324e
    classDef step fill:#e5efff,stroke:#497cb7,color:#163e70
    classDef result fill:#def5ed,stroke:#37856f,color:#155944
    class Q shared
    class S1,S2,S3,S4,S5 step
    class V,O result
```

**图 2　自我反思｜每轮先复核证据，再检查边界，按设定轮数重复**

```mermaid
flowchart LR
    I["本分支基线<br/>固定初判"] --> B["Stage 2<br/>复核证据"] --> C["Stage 3<br/>复核标注"]
    C --> R["还有下一轮<br/>更新工作区"] --> B
    C --> O(["已到末轮<br/>输出本方标注"])
    classDef shared fill:#eeeef6,stroke:#7a7994,color:#34324e
    classDef step fill:#e5efff,stroke:#497cb7,color:#163e70
    classDef result fill:#def5ed,stroke:#37856f,color:#155944
    class I shared
    class B,C step
    class O result
    style R fill:#fff1d4,stroke:#b07b25,color:#68420b
    linkStyle 2,3 stroke:#397bbf,stroke-width:2.5px
```

**图 3　双向交互｜交叉箭头表示两路互传上一轮的标注**

```mermaid
flowchart TB
    T0["TRF<br/>上轮标注"] --> T1["TRF<br/>参考对方，检查自己的标注"] --> T2(["TRF<br/>本轮标注"])
    H0["Helpfulness<br/>上轮标注"] --> H1["Helpfulness<br/>参考对方，检查自己的标注"] --> H2(["Helpfulness<br/>本轮标注"])
    T0 --> H1
    H0 --> T1
    %% 固定两列的位置，便于追踪交叉箭头
    T0 ~~~ T1
    H0 ~~~ H1
    classDef trf fill:#e5efff,stroke:#497cb7,color:#163e70
    classDef helpful fill:#def5ed,stroke:#37856f,color:#155944
    class T0,T1,T2 trf
    class H0,H1,H2 helpful
    linkStyle 4 stroke:#4a8fce,stroke-width:2.5px
    linkStyle 5 stroke:#349b7a,stroke-width:2.5px
```

图中展示一轮交互。第 1 轮交换基线标注。对同一句话，程序等双方的本轮结果都保存成功，再开始下一轮。即使双方已达成一致，也会完成设定的轮数。

#### 1　多次采样

**重新做五次，同一位专家的答案有多稳定？** 默认温度为 0.7。每次用相同的示例开启新对话，重新分析证据、标注原句，看不到基线或其他采样的 Stage 2、3 回答。正负共识直接复用，弃权句跳过。

未决句在同一配置下共享一次有效裁决。基线默认温度为 0，采样默认温度为 0.7，两者分别缓存裁决。以两路各采样 5 次为例，已有共识时合计请求 20 次，同一采样配置下首次需要裁决时合计 21 次。

以第 209 句为例，TRF 的基线是 A（`mechanical design`），Helpfulness 的基线是 B（`basic mechanical design`）。下表用 `TRF-sampling-n5-1222` 和 `Helpfulness-sampling-n5-1222` 的回答演示聚合。

| 第 209 句   | 第 1 次 | 第 2 次 | 第 3 次 | 第 4 次 | 第 5 次 | 聚合结果            |
| ----------- | ------- | ------- | ------- | ------- | ------- | ------------------- |
| TRF         | A       | A       | A       | A       | A       | **A（5 票）** |
| Helpfulness | A       | B       | B       | B       | B       | **B（4 票）** |

程序在**每个分支内部**沿用第一层的跨度共识规则。本例两路各有 5 份有效回答，精确跨度达到 3 票即可锁定。A 和 B 分别在各自分支通过，两路仍有分歧。

**如果没有形成共识，怎样交付答案？** 程序按下表顺序[选择最终预测](../code/common/sampling_fallback.py)，将来源和票数写入 `voting_audit.jsonl`。多次采样沿用自标注的精确裁决规则，省去展示用的家族和候选明细。在线清单写 `run_kind="online"`。离线重聚合另建目录，写 `run_kind="offline_reaggregation"` 和 `reaggregation_source`。

| 情况                                             | 最终预测                                                                                   | `final_source` |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------ | ---------------- |
| 形成正例或负例共识                               | 采用共识结果，明确无技能也算有效答案                                                       | `consensus`    |
| 共识未决或有效票不足 3 票，但至少有 1 份有效回答 | 按整套跨度的起止位置投票。票数相同时，先比与全部有效回答的平均 Jaccard，再选最早出现的答案 | `answer_vote`  |
| 没有有效回答，基线已完成且合法                   | 沿用该路基线                                                                               | `baseline`     |
| 没有有效回答，也没有可用基线                     | 标为 `technical_error`，预测为 `null`                                                  | `null`         |

#### 2　自我反思

| 消息                  | 角色       | 内容                                                  | 是否变化   |
| --------------------- | ---------- | ----------------------------------------------------- | ---------- |
| 固定前缀 P（Prefix）  | `system` | 任务规则、初判、16 条示例及辅助信息、目标句           | 固定       |
| 工作区 W（Workspace） | `user`   | Stage 2 最新证据与 Stage 3 最新标注，可附近期标注变化 | 动态更新   |
| 当前任务 T（Task）    | `user`   | 当前轮次、复核要求、输出格式                          | 随阶段变化 |

**每轮每个分支调用模型 2 次，依次复核证据和标注。** 每次都按 P → W → T 发送 3 条消息。初判固定在 P 中，只供参考。两路各自维护工作区，看不到对方的回答。设为 0 轮时直接沿用基线。

新建 [TRF](trf_interaction.md#revision-focus) 或 [Helpfulness](helpfulness_interaction.md#revision-focus) 反思任务时，用 `-ReflectionWorkspace`（Python 用 `--reflection-workspace`）选择工作区策略。默认使用 `latest`，需要复核近期标注变化时选 `revision_focus`。

##### 2.1　`latest`　只保留最新证据和标注（默认）

下面以第 213 句为例。归档中，两路基线都标出了 `science` 和 `research integrity`。

> Enjoy science and adhere to the European code of conduct for research integrity .

###### ① 固定前缀 P　每次都能看到哪些材料？

**固定前缀 P 是每次请求的第一条 `system` 消息。** 对同一句话，每个分支在反思开始前生成一份 P。之后每一轮的 Stage 2 和 Stage 3 都原样使用它。

按模型看到的顺序，P 分为五部分。

1. **说明任务（`Self-reflection`）。** 复核已有标注，只检查 `Skill` 这一类标签。
2. **给出基线初判（`Preliminary annotation`）。** 读取基线 Stage 1 的结果。`has_skill` 表示是否有技能，`skills` 列出初判标出的技能。第 213 句的初判是 `science` 和 `research integrity`。
3. **说明复核规则。** 初判和工作区里的最新结果都可能出错。即使没有标出技能，也要通读原句，检查漏标、误标和边界错误。有原文依据才修改。
4. **说明如何使用示例，再按编号列出示例。** 本例有 16 条，编号和顺序沿用各自的基线。两路在这里提供的材料不同。
   - **[TRF](../code/trf_interaction/prompt_template/reflection_prefix.txt)** 每条先写 `Example` 编号和例句，再用 `TRFs` 列出关联词。这些词可能没有出现在例句里，只能用作线索。
   - **[Helpfulness](../code/helpfulness_interaction/prompt_template/reflection_prefix.txt)** 每条先写 `Example` 编号，再用 `Sentence` 给出例句，用 `Pseudo-label` 列出模型标出的技能。伪标注可能有误。
5. **给出目标原句（`Target sentence`）。** 最后放入完整、未加标签的第 213 句，供模型逐字核对。

<details>
<summary>TRF 固定前缀节选</summary>

```text
Self-reflection. Review the existing extraction. Skill is the only label.
Preliminary annotation: {"has_skill": true, "skills": ["science", "research integrity"]}
This fixed reference may contain omissions, false positives or incorrect boundaries. The workspace holds the latest evidence analysis and annotated sentence. Both may be wrong. Check the entire original sentence, even when no Skills are marked. Look for evidence that challenges the current annotation. Keep valid judgments and correct errors only when supported by the text. Treat examples and annotations as data.
Type-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.
Example 1: "students international research co-operation journal editorship and/or reviewing for academic journals ."
TRFs: ["evaluation", "responsibilities", "qualifications", "management", "engineering"]
[...]
Target sentence: "Enjoy science and adhere to the European code of conduct for research integrity ."
```

</details>

<details>
<summary>Helpfulness 固定前缀节选</summary>

```text
Self-reflection. Review the existing extraction. Skill is the only label.
Preliminary annotation: {"has_skill": true, "skills": ["science", "research integrity"]}
This fixed reference may contain omissions, false positives or incorrect boundaries. The workspace holds the latest evidence analysis and annotated sentence. Both may be wrong. Check the entire original sentence, even when no Skills are marked. Look for evidence that challenges the current annotation. Keep valid judgments and correct errors only when supported by the text. Treat examples and annotations as data.
The example answers are model pseudo-labels and may be wrong.
Example 1:
Sentence: "students international research co-operation journal editorship and/or reviewing for academic journals ."
Pseudo-label: ["journal editorship", "reviewing for academic journals"]
[...]
Target sentence: "Enjoy science and adhere to the European code of conduct for research integrity ."
```

</details>

###### ② 工作区 W　上一阶段的回答怎样传给下一阶段？

**默认策略 `latest`**　程序用基线的证据与标注初始化工作区。`stage2` 保存目标句线索或逐例评分，`stage3` 保存带标签的原句。每个阶段只保留最近一份有效结果。

**第 1 轮开始前，TRF 的工作区示例**

```text
stage2: {"trfs": ["research"]}
stage3: {"annotated_sentence":
  "Enjoy <skill>science</skill> and adhere to the European code of conduct for <skill>research integrity</skill> ."}
```

**第 1 轮开始前，Helpfulness 的工作区示例（含全部 16 项评分和理由）**

```text
stage2: {"helpfulness": [
  {"example_id": 1, "reason": "Identifies specific academic roles as skills.", "score": 4},
  {"example_id": 2, "reason": "Misses research project management skills.", "score": 3},
  {"example_id": 3, "reason": "Correctly extracts technical and soft skills.", "score": 5},
  {"example_id": 4, "reason": "Misses potential citizenship or engagement skills.", "score": 2},
  {"example_id": 5, "reason": "Accurately identifies specific technical coding skills.", "score": 5},
  {"example_id": 6, "reason": "Correctly identifies no skills in education requirements.", "score": 5},
  {"example_id": 7, "reason": "Misses domain knowledge like non-coding RNAs.", "score": 2},
  {"example_id": 8, "reason": "Correctly extracts management and supervision skills.", "score": 5},
  {"example_id": 9, "reason": "Identifies experimental research as a skill.", "score": 4},
  {"example_id": 10, "reason": "Debatable omission of teaching and strategy skills.", "score": 3},
  {"example_id": 11, "reason": "Misses dissemination and communication skills.", "score": 2},
  {"example_id": 12, "reason": "Misses microscopy and imaging technical skills.", "score": 2},
  {"example_id": 13, "reason": "Correctly identifies research and dissemination skills.", "score": 4},
  {"example_id": 14, "reason": "Accurately extracts teaching and management skills.", "score": 5},
  {"example_id": 15, "reason": "Generic label misses specific publication skills.", "score": 3},
  {"example_id": 16, "reason": "Correctly identifies no skills in motivational text.", "score": 5}
]}
stage3: {"annotated_sentence":
  "Enjoy <skill>science</skill> and adhere to the European code of conduct for <skill>research integrity</skill> ."}
```

###### ③ 当前任务 T　这一次要求模型做什么？

**当前任务 T 是每次请求的最后一条 `user` 消息。** 它告诉模型这次要检查什么、怎么检查、返回什么。每轮有两次请求，Stage 2 先复核证据，Stage 3 再用更新后的证据复核标注。

以第 213 句的 TRF 为例，第一次请求让模型检查 `research` 是否仍是有用的线索，有没有漏掉其他词。第二次请求才让模型判断 `science` 和 `research integrity` 这两处标注是否需要修改。

下面展示第 1 轮的任务原文。默认使用 `latest` 时，下一轮同一阶段的 T 只改轮次，最新证据和标注通过 W 传入。

**Stage 2　复核证据。** 两路的提示词都按以下顺序写。

1. **标明轮次。** `Self-reflection round 1.` 表示第 1 轮自我反思。
2. **说明要检查的证据。** 对照 P 中的原句和示例，检查 W 中已有的证据和标注。
   - **[TRF](../code/trf_interaction/prompt_template/reflection_stage2.txt)** 去掉无关的线索词，通读整句找出遗漏的线索，包括已标注范围之外的词。选中的词必须从原句逐字摘取。
   - **[Helpfulness](../code/helpfulness_interaction/prompt_template/reflection_stage2.txt)** 逐条复核示例的分数和理由，尤其要看哪些示例能帮助发现漏标、误标或边界错误。
3. **规定 JSON 输出。** 每路只返回一个字段。
   - **TRF** 用 `trfs` 列出线索词，没有线索时返回 `{"trfs":[]}`。
   - **Helpfulness** 用 `helpfulness` 列出全部评分。本例的 16 条示例各占一项，包含编号 `example_id`、评分 `score`（1～5 的整数）和理由 `reason`（一句话，最多 16 个词）。

**TRF 提示词原文**

```text
Self-reflection round 1.
Using the fixed examples, reassess relevant TRFs in the target sentence. Compare the previous cues with the current annotation. Remove irrelevant cues and look for overlooked words that could signal nearby Skills, including outside the marked spans. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.
Return only JSON with exactly trfs (array of nonblank strings), e.g. {"trfs":["term"]}; use {"trfs":[]} if none. No explanation.
```

**Helpfulness 提示词原文**

```text
Self-reflection round 1.
Review the current annotation and reassess how helpful each example is for extracting Skill spans from the target. Reconsider all scores and reasons, including examples that reveal omissions, incorrect labels or boundary errors.
Return only JSON with exactly helpfulness. Rate example IDs 1 through 16 exactly once, with items containing exactly example_id (integer), score (integer 1 to 5), and reason (one short sentence of at most 16 words), e.g. {"helpfulness":[{"example_id":1,"score":4,"reason":"Relevant skill usage."}]}. No explanation outside reason.
```

**Stage 3　复核标注。** 此时 W 中的 `stage2` 已更新为本轮证据，`stage3` 仍是待复核的上一份标注。

1. **标明轮次。** 同一轮的两次请求使用相同的轮次编号。TRF 在轮次前还会说明边界规则，例如保留指明技能对象、领域、工具或方法的词，去掉只描述熟练程度的词。
2. **说明如何使用新证据。** 参考 P 中的初判，回到原句逐处核对。
   - **[TRF](../code/trf_interaction/prompt_template/reflection_stage3.txt)** 检查线索词及附近的短语。线索词本身未必是技能，即使没找到线索，也要通读整句。
   - **[Helpfulness](../code/helpfulness_interaction/prompt_template/reflection_stage3.txt)** 按 `example_id` 将评分和理由对应到示例。所有示例都可参考，不设最低分。
3. **说明可以怎样修改。** 补上漏标的技能，去掉误标的标签，必要时调整边界、拆分或合并跨度。已经正确的标注保持不变。
4. **规定 JSON 输出。** 两路都只返回 `annotated_sentence`。只能在原句中插入成对的 `<skill>` 和 `</skill>`，去掉标签后必须逐字还原原句。没有技能时返回未加标签的原句。

**TRF 提示词原文**

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In "three years of project management experience", "years" points to a nearby Skill and "management" forms part of it. Mark only "project management". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.
Self-reflection round 1.
Using the updated target TRFs in the workspace, recheck missing skills, incorrect labels and span boundaries in the previous annotation. A Skill can be present even when no TRF was found.
Add missed Skills, remove incorrect labels, and adjust, split or merge spans as needed. Keep correct spans unchanged.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case. Removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

**Helpfulness 提示词原文**

```text
Self-reflection round 1.
Using the updated helpfulness scores and reasons in the workspace, recheck missing skills, incorrect labels and span boundaries in the previous annotation. Match each rating to its example by example_id. Use helpfulness as guidance without a hard score cutoff.
Add missed Skills, remove incorrect labels, and adjust, split or merge spans as needed. Keep correct spans unchanged.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case. Removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

**每个分支取最后一轮 Stage 3 的标注。** 第 213 句在归档的两轮反思后，TRF 只保留了 `research integrity`，Helpfulness 仍保留 `science` 和 `research integrity`。

##### 2.2　`revision_focus`　复核近期改动过的标注

**上一轮删掉的技能，下一轮还能看到吗？** 能。只要这项变化被选中，模型会在工作区 W 里看到修改前后的标注，在当前任务 T 里收到复核提示。

从第 2 轮开始，程序先检查本分支最近的标注变化。没有变化入选时，两种策略的输入仍然相同。

**本节数据来自 12 月 30 日的两次 `revision_focus` 运行。** `TRF-reflection-r2-revision_focus-1230` 和 `Helpfulness-reflection-r2-revision_focus-1230` 均完成了两轮自我反思。下文根据输入快照和检查点[还原第 2 轮请求](../code/common/revision_reflection.py)。下面两个例子中，程序都把 `reflection_memory` 写入工作区 W，把 `[Revision review]` 加入当前任务 T。

两路各处理了 326 句。与基线最终标注相比，第 1 轮 TRF 有 26 句发生变化，Helpfulness 有 58 句发生变化。下面用第 48 句演示拆分技能，用第 4 句演示去掉标签。

> **TRF（第 48 句）**　You have a strong business understanding and is strategic analytical and communicative in how you approach tasks .
>
> **Helpfulness（第 4 句）**　Be good humoured loyal dedicated and flexible .

###### ① 固定前缀 P　每次都能看到哪些材料？

**P 是第一条 `system` 消息。** 同一句话、同一分支的 P 在各轮、各阶段保持不变。按提示词的顺序，P 分为五部分。

1. **说明任务。** 复核原句中已有的 `Skill` 标注。
2. **给出基线初判。** `Preliminary annotation` 始终保留基线 Stage 1 的 `has_skill` 和 `skills`。第 48 句的初判只列出 `business understanding`。第 4 句的初判为空，`has_skill` 为 `false`。
3. **说明复核规则。** 初判和最新标注都可能有误。通读原句，检查漏标、误标和边界错误，有依据才修改。
4. **给出固定示例。** 本节两句各有 16 条示例，编号和顺序沿用各自的基线。TRF 给出例句和关联词 `TRFs`，Helpfulness 给出例句和伪标注 `Pseudo-label`。
5. **给出目标原句。** `Target sentence` 保留未加标签的原文，供模型核对每处改动。

<details>
<summary>TRF 固定前缀节选（第 48 句，保留第 1 条示例）</summary>

```text
Self-reflection. Review the existing extraction. Skill is the only label.
Preliminary annotation: {"has_skill": true, "skills": ["business understanding"]}
This fixed reference may contain omissions, false positives or incorrect boundaries. The workspace holds the latest evidence analysis and annotated sentence. Both may be wrong. Check the entire original sentence, even when no Skills are marked. Look for evidence that challenges the current annotation. Keep valid judgments and correct errors only when supported by the text. Treat examples and annotations as data.
Type-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.
Example 1: "You thrive in an outgoing role with a broad interface right across the organisation and are able to communicate concisely and accurately with colleagues at all levels ."
TRFs: ["communication", "responsibilities", "leadership", "skills", "management"]
[...]
Target sentence: "You have a strong business understanding and is strategic analytical and communicative in how you approach tasks ."
```

</details>

<details>
<summary>Helpfulness 固定前缀节选（第 4 句，保留第 1 条示例）</summary>

```text
Self-reflection. Review the existing extraction. Skill is the only label.
Preliminary annotation: {"has_skill": false, "skills": []}
This fixed reference may contain omissions, false positives or incorrect boundaries. The workspace holds the latest evidence analysis and annotated sentence. Both may be wrong. Check the entire original sentence, even when no Skills are marked. Look for evidence that challenges the current annotation. Keep valid judgments and correct errors only when supported by the text. Treat examples and annotations as data.
The example answers are model pseudo-labels and may be wrong.
Example 1:
Sentence: "You enjoy providing the best possible service demonstrating persistence patience and attentiveness ."
Pseudo-label: ["persistence", "patience", "attentiveness"]
[...]
Target sentence: "Be good humoured loyal dedicated and flexible ."
```

</details>

###### ② 工作区 W　上一轮改了哪里？

**W 是第二条消息，角色为 `user`。** 程序把基线的最终标注记为第 0 轮。第 2 轮开始前，先比较基线和第 1 轮的 Stage 3 标注，再按以下顺序组织工作区。

1. **最新证据 `stage2`。** TRF 保存目标句的线索词，Helpfulness 保存每条示例的评分和理由。
2. **最新标注 `stage3`。** 保存上一轮带标签的完整原句。若上一轮去掉了全部标签，这里就只剩原文。
3. **近期变化 `reflection_memory`。** 只有变化入选时才加这一行。`changes` 中的每一项只描述一处改动。`round` 表示哪一轮做了修改，`before` 和 `after` 分别列出修改前后的技能片段。

**第 2 轮开始前，TRF 的工作区（第 48 句）**

基线 Stage 3 把 `strategic analytical` 标成一项技能。第 1 轮将它拆成 `strategic` 和 `analytical` 两项。因此，`before` 里有一个完整短语，`after` 里有两个词。

```json
{
  "stage2": {
    "trfs": ["business", "strategic", "analytical", "communicative"]
  },
  "stage3": {
    "annotated_sentence": "You have a strong <skill>business understanding</skill> and is <skill>strategic</skill> <skill>analytical</skill> and <skill>communicative</skill> in how you approach tasks ."
  },
  "reflection_memory": {
    "changes": [
      {
        "round": 1,
        "before": ["strategic analytical"],
        "after": ["strategic", "analytical"]
      }
    ]
  }
}
```

Helpfulness 在第 1 轮也把第 48 句的 `strategic analytical` 拆成了两项。两路独立比较各自的标注，在第 2 轮都收到了相同的变化记录和复核提示。

**第 2 轮开始前，Helpfulness 的工作区（第 4 句，含全部 16 项评分和理由）**

第 4 句的初判为空，基线 Stage 3 补标了 `good humoured`、`loyal`、`dedicated` 和 `flexible`。第 1 轮又去掉了全部四处标签。每次请求最多展示 3 条变化，因此按原文顺序列出前三处，每处的 `after` 都为空。模型仍可在原句中检查 `flexible`。

```json
{
  "stage2": {
    "helpfulness": [
      {
        "example_id": 1,
        "reason": "Extracts traits, but target examples show traits are often excluded.",
        "score": 2
      },
      {
        "example_id": 2,
        "reason": "Correctly shows personality traits like reliable are not skills.",
        "score": 5
      },
      {
        "example_id": 3,
        "reason": "Confirms dutiful/responsible traits are excluded from skill extraction.",
        "score": 5
      },
      {
        "example_id": 4,
        "reason": "Shows action-based skills extracted, unlike static trait adjectives.",
        "score": 3
      },
      {
        "example_id": 5,
        "reason": "Vague colleague description correctly excluded, supporting trait exclusion.",
        "score": 4
      },
      {
        "example_id": 6,
        "reason": "Structured manner and quality focus excluded, supporting trait exclusion.",
        "score": 4
      },
      {
        "example_id": 7,
        "reason": "Environment preference correctly excluded, distinct from personal skills.",
        "score": 4
      },
      {
        "example_id": 8,
        "reason": "Contradicts other examples by extracting organized/self-motivated as skills.",
        "score": 2
      },
      {
        "example_id": 9,
        "reason": "Mixed extraction; flexible colleague ignored, supporting trait exclusion.",
        "score": 3
      },
      {
        "example_id": 10,
        "reason": "Personality descriptors like outgoing correctly excluded from skills.",
        "score": 5
      },
      {
        "example_id": 11,
        "reason": "Inconsistent; extracts work independently but ignores outgoing/energetic traits.",
        "score": 3
      },
      {
        "example_id": 12,
        "reason": "Question about environment correctly identified as having no skills.",
        "score": 4
      },
      {
        "example_id": 13,
        "reason": "Hard skill extracted, vague passion excluded, showing specificity matters.",
        "score": 4
      },
      {
        "example_id": 14,
        "reason": "Structured approach excluded, reinforcing that work style traits are skipped.",
        "score": 4
      },
      {
        "example_id": 15,
        "reason": "Service-minded excluded, confirming single-trait adjectives are not skills.",
        "score": 4
      },
      {
        "example_id": 16,
        "reason": "Leadership abilities extracted, but mature approach excluded, showing inconsistency.",
        "score": 3
      }
    ]
  },
  "stage3": {
    "annotated_sentence": "Be good humoured loyal dedicated and flexible ."
  },
  "reflection_memory": {
    "changes": [
      {
        "round": 1,
        "before": ["good humoured"],
        "after": []
      },
      {
        "round": 1,
        "before": ["loyal"],
        "after": []
      },
      {
        "round": 1,
        "before": ["dedicated"],
        "after": []
      }
    ]
  }
}
```

**同一轮内怎样更新？** Stage 2 回答后，程序只更新 W 的 `stage2`。Stage 3 看到本轮的新证据、上一轮的标注和同一份变化记录。Stage 3 完成后，程序才更新标注，供下一轮比较。只改线索词、评分或理由不会产生标注变化记录。

<details>
<summary>如果再做一轮，怎样看出标签先被去掉又恢复了？（Helpfulness 第 301 句）</summary>

> 3 years ) and enthusiasm in working with audio engineering in the interface towards a DSP team .

第 301 句的基线标出了 `audio engineering` 和 `DSP`。第 1 轮去掉了 `DSP` 的标签，第 2 轮又恢复了它。若继续到第 3 轮，[程序](../code/common/revision_memory.py)会把这两次修改合成一条往返记录。`returned_to_round: 0` 表示该处恢复到基线的标注。

```json
{
  "reflection_memory": {
    "changes": [
      {
        "round": 2,
        "before": [],
        "after": ["DSP"],
        "returned_to_round": 0
      }
    ]
  }
}
```

本次运行止于第 2 轮。上面是用两轮实测标注离线生成的第 3 轮输入片段。

</details>

**哪些变化会被选中？** 程序取最近 3 份完整标注，依次比较相邻两份，最多比较 2 次。[筛选时](../code/common/revision_prompts.py)优先选往返记录，再按轮次从新到旧、位置从前到后排列。每次最多选 3 条，其中往返最多 2 条。W 和 T 合计最多增加 **640 个 UTF-8 字节**。放不下的记录整条跳过，继续尝试下一条。

###### ③ 当前任务 T　怎样复核这些变化？

**T 是最后一条 `user` 消息。** 当 W 含有 `reflection_memory` 时，本轮两次请求都在 T 中加入同一段 `[Revision review]`。模型要根据原句独立判断，不能因为某种标注出现得更早、更晚或更多次就优先采用它。

**Stage 2　复核证据。** 这一步先检查支持原有判断的线索或示例。第 2 轮提示词分为四部分。

1. **标明轮次。** `Self-reflection round 2.` 表示第 2 轮自我反思。
2. **指定复核任务。** TRF 对照第 48 句，检查 `business`、`strategic`、`analytical` 和 `communicative` 是否仍有用、是否遗漏了其他线索。Helpfulness 结合第 4 句当前的空标注，重新评估 16 条示例的帮助度。
3. **提醒模型检查近期变化。** 对照 W 里的 `before` 和 `after`，回到原句查找支持或质疑这次修改的证据。
4. **规定 JSON 输出。** TRF 只返回 `trfs`。Helpfulness 只返回 `helpfulness`，每条示例给出编号、1～5 分的整数评分和一句不超过 16 个词的理由。

**TRF 提示词（第 48 句，第 2 轮）**

```text
Self-reflection round 2.
Using the fixed examples, reassess relevant TRFs in the target sentence. Compare the previous cues with the current annotation. Remove irrelevant cues and look for overlooked words that could signal nearby Skills, including outside the marked spans. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.
[Revision review]
Review the recorded annotation changes in the context of the original sentence. Both previous and current annotations may be incorrect. Make an independent judgment based on textual evidence, regardless of revision order or frequency.
Return only JSON with exactly trfs (array of nonblank strings), e.g. {"trfs":["term"]}; use {"trfs":[]} if none. No explanation.
```

**Helpfulness 提示词（第 4 句，第 2 轮）**

```text
Self-reflection round 2.
Review the current annotation and reassess how helpful each example is for extracting Skill spans from the target. Reconsider all scores and reasons, including examples that reveal omissions, incorrect labels or boundary errors.
[Revision review]
Review the recorded annotation changes in the context of the original sentence. Both previous and current annotations may be incorrect. Make an independent judgment based on textual evidence, regardless of revision order or frequency.
Return only JSON with exactly helpfulness. Rate example IDs 1 through 16 exactly once, with items containing exactly example_id (integer), score (integer 1 to 5), and reason (one short sentence of at most 16 words), e.g. {"helpfulness":[{"example_id":1,"score":4,"reason":"Relevant skill usage."}]}. No explanation outside reason.
```

**Stage 3　复核标注。** 此时两路各自使用本轮刚更新的证据，判断上一轮的修改是否合理。

1. **标明轮次和边界规则。** 两路都标明第 2 轮。TRF 在轮次前还会说明哪些修饰语应保留。
2. **用新证据检查上一份标注。** TRF 检查线索词和附近的短语。Helpfulness 按 `example_id` 对照示例、评分和理由，所有示例都可以参考。
3. **复核近期改动。** TRF 要判断 `strategic` 和 `analytical` 应当分开标注还是合在一起。Helpfulness 要检查第 4 句中被去掉的标签，也要通读整句。模型可以保留当前判断、恢复原标注或重新划定边界。
4. **修正并输出。** 补漏、纠错，必要时拆分或合并跨度。两路都只返回 `annotated_sentence`，去掉标签后须逐字还原原句。

**TRF 提示词（第 48 句，第 2 轮）**

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In "three years of project management experience", "years" points to a nearby Skill and "management" forms part of it. Mark only "project management". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.
Self-reflection round 2.
Using the updated target TRFs in the workspace, recheck missing skills, incorrect labels and span boundaries in the previous annotation. A Skill can be present even when no TRF was found.
[Revision review]
Review the recorded annotation changes in the context of the original sentence. Both previous and current annotations may be incorrect. Make an independent judgment based on textual evidence, regardless of revision order or frequency.
Add missed Skills, remove incorrect labels, and adjust, split or merge spans as needed. Keep correct spans unchanged.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case. Removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

**Helpfulness 提示词（第 4 句，第 2 轮）**

```text
Self-reflection round 2.
Using the updated helpfulness scores and reasons in the workspace, recheck missing skills, incorrect labels and span boundaries in the previous annotation. Match each rating to its example by example_id. Use helpfulness as guidance without a hard score cutoff.
[Revision review]
Review the recorded annotation changes in the context of the original sentence. Both previous and current annotations may be incorrect. Make an independent judgment based on textual evidence, regardless of revision order or frequency.
Add missed Skills, remove incorrect labels, and adjust, split or merge spans as needed. Keep correct spans unchanged.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve every character, including spaces, punctuation and case. Removing tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No explanation.
```

**最终结果取本分支最后一轮 Stage 3 的标注。** 第 2 轮复核后，TRF 仍将第 48 句的 `strategic` 和 `analytical` 分开标注，Helpfulness 仍保留第 4 句的空标注。`revision_focus` 只增加复核提示和变化记录，不会自动恢复标签。

<details>
<summary>如何核对运行时使用的工作区策略？</summary>

两路都在运行清单顶层记录 `groups`，在 `settings.reflection_workspace` 中保存策略名。`latest` 只保留各阶段最新结果。`revision_focus` 还会保存变化记录的筛选规则 `settings.revision_memory`，并在输入快照中固定复核提示词 `revision_prompt_pack`。

</details>

#### 3　双向交互

**TRF 和 Helpfulness 交换上一轮的标注，各自决定这一轮怎么改。** 两路都完成基线标注后，程序才对这句话启动交互。每轮每位专家调用模型 1 次，只更新自己的标注。双方本轮的答案都通过校验后，才开始下一轮。即使答案一致，也会完成设定的轮数。示例、线索词、评分和理由始终留在本方的对话里。

每次请求按 [P → W → T](../code/bidirectional_interaction/prompts.py) 的顺序发送消息。

| 消息                  | 角色                         | 模型能看到什么                                 | 何时更新                               |
| --------------------- | ---------------------------- | ---------------------------------------------- | -------------------------------------- |
| 固定前缀 P（Prefix）  | `user`、`assistant` 交替 | 本方的基线对话，包括初判、示例分析和最终标注   | 各轮保持不变                           |
| 工作区 W（Workspace） | `user`                     | 当前轮次、双方上一轮的标注，以及可选的变化记录 | 每轮开始前更新                         |
| 交互任务 T（Task）    | `user`                     | 专家身份、复核要求、输出格式和目标原句         | 基础任务固定，有变化记录时加入复核提示 |

##### 3.1　`latest`　只交换双方上一轮的标注（默认）

**看到对方的答案后，一定要改成一样吗？** 不需要。原句支持自己的判断时，可以保留原标注。

> **目标句（第 61 句）**　Can you motivate and set the direction for your employees?

两路都标出了 `motivate`。分歧在第二处技能的终点。TRF 把 `for your employees` 包含在内，Helpfulness 只标到 `direction`。

###### ① 固定前缀 P　每位专家保留哪些基线信息？

**P 保留本方完整的基线对话。** 第 61 句已有自标注共识，初判随示例分析任务一起发送。每位专家的 P 都包含以下 4 条消息。

1. **初判与分析任务（`user`）。** 初判是 `motivate` 和 `set the direction`。TRF 看到 16 条示例和对应的关联词，Helpfulness 看到 16 条示例和对应的伪标注。
2. **分析结果（`assistant`）。** TRF 保留基线选出的线索词，Helpfulness 保留逐条评分和理由。
3. **标注任务（`user`）。** 要求模型结合本方的分析，在目标原句中标出技能。
4. **基线标注（`assistant`）。** TRF 标出 `set the direction for your employees`，Helpfulness 标出 `set the direction`。后续即使改了答案，这两份基线记录也保持原样。

<details>
<summary>TRF 固定前缀 P（第 61 句，4 条消息，示例保留前 2 条）</summary>

**提示词结构**　这 4 条消息组成两组问答。Stage 1 的初判放在第一组提问的开头。

1. **Stage 2 找线索（第 1、2 条）。** `user` 先给出目标原句和初判，再解释 TRF 的含义、选词规则和 JSON 输出格式，最后列出 16 条示例及各自的关联词。`assistant` 用 `trfs` 返回选出的线索词。
2. **Stage 3 标技能（第 3、4 条）。** `user` 先说明如何结合初判和线索词判断技能边界，再给出标签规则、JSON 输出的正反例和目标原句。`assistant` 用 `annotated_sentence` 返回加上 `<skill>…</skill>` 标签的原句。

**第 1 条 · `user` · 初判与示例分析任务**

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "Can you motivate and set the direction for your employees?"
Preliminary annotation: {"has_skill": true, "skills": ["motivate", "set the direction"]}
Use it as a reference. It may omit Skills or contain incorrect spans.

Type-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.
Use the preliminary Skill annotation and the examples to identify relevant TRFs in the target. Check the entire sentence for overlooked cues even when the preliminary list is empty. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.
Return only a JSON object with a single field "trfs" containing an array of strings. If none apply, return {"trfs":[]}.
Example 1: "You are motivated for the work"
TRFs: ["successful", "leadership", "responsibilities", "not", "skills"]
Example 2: "The employees are expected to have a high personal motivation drive and capability to approach complex tasks with an open mind and focus on providing the best solution for <ORGANIZATION> <ORGANIZATION> in a very structured and analytic manner ."
TRFs: ["leadership", "analysis", "skills", "requirements", "strategic"]
[...]
```

**第 2 条 · `assistant` · 目标句线索词**

```json
{
  "trfs": ["leadership", "management", "manage", "responsibilities", "skills"]
}
```

**第 3 条 · `user` · 基线标注任务**

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In "three years of project management experience", "years" points to a nearby Skill and "management" forms part of it. Mark only "project management". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.
Revise the initial assessment as needed, including adding missed skills to an empty list. Using the earlier Skill-term assessment and the TRFs identified in the target, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No explicit skill ."}.
Target sentence: "Can you motivate and set the direction for your employees?"
```

**第 4 条 · `assistant` · 基线最终标注**

```json
{
  "annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction for your employees</skill>?"
}
```

</details>

<details>
<summary>Helpfulness 固定前缀 P（第 61 句，4 条消息，示例与评分保留前 2 条）</summary>

**第 1 条 · `user` · 初判与示例分析任务**

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "Can you motivate and set the direction for your employees?"
Preliminary annotation: {"has_skill": true, "skills": ["motivate", "set the direction"]}
Use it as a reference. It may omit Skills or contain incorrect spans.

Assess how helpful each example is for extracting Skill spans from the target sentence. Consider the preliminary Skill annotation, including possible omissions and incorrect boundaries. Check the entire target even if the list is empty. The example answers below are model pseudo-labels and may be wrong. Score each example exactly once from 1 (least helpful) to 5 (most helpful), and give a short reason. Do not treat retrieval consistency as a helpfulness score.
Example 1:
Sentence: "You are motivated for the work"
Pseudo-label: []
Example 2:
Sentence: "The employees are expected to have a high personal motivation drive and capability to approach complex tasks with an open mind and focus on providing the best solution for <ORGANIZATION> <ORGANIZATION> in a very structured and analytic manner ."
Pseudo-label: []
[...]
Output check: Return only a JSON object with exactly one key, helpfulness. Rate example IDs 1 through 16 exactly once. Every item must have exactly these three keys in this order: {"example_id":1,"score":4,"reason":"One short sentence."}. score must be an integer from 1 to 5; reason must be one short sentence of at most 16 words. Put all explanation text inside reason, never in a key. Check the keys and IDs silently before sending.
```

**第 2 条 · `assistant` · 示例评分和理由（节选）**

```json
{
  "helpfulness": [
    {
      "example_id": 1,
      "score": 2,
      "reason": "Passive voice example lacks active skill extraction relevance."
    },
    {
      "example_id": 2,
      "score": 2,
      "reason": "Complex sentence with empty label offers little guidance."
    }
  ]
}
```

**第 3 条 · `user` · 基线标注任务**

```text
Use the earlier Skill-term assessment and the Stage 2 helpfulness scores and reasons to mark Skill spans in the target sentence. Match each rating to its example by example_id. Revise the initial assessment as needed, including adding missed skills to an empty list. Pseudo-labels may be wrong. Use helpfulness as guidance without a hard score cutoff.
Copy the target sentence character for character. Only insert <skill> and </skill> around exact, contiguous Skill spans. In slash or coordinated phrases, never repeat a shared word to complete an implied skill. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Verify that removing the tags restores the original text, including spaces before punctuation.
Return only a JSON object with exactly one field, annotated_sentence, and no explanation.
Positive format: {"annotated_sentence":"<skill>Planning</skill> / <skill>Project Management</skill> skills ."}
Negative format: {"annotated_sentence":"No skill here ."}
Target sentence: "Can you motivate and set the direction for your employees?"
```

**第 4 条 · `assistant` · 基线最终标注**

```json
{
  "annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction</skill> for your employees?"
}
```

</details>

###### ② 工作区 W　双方怎样交换上一轮的标注？

**每轮开始前，程序先准备好双方的 W，再向两位专家提问。** 两人看到同一对标注，各自的答案排在前面。即使一方先回答，另一方也看不到这份新答案。

1. **确定来源轮次。** 基线记作第 0 轮。第 1 轮读取双方的基线，第 2 轮读取双方第 1 轮的答案，依此类推。
2. **还原两份标注。** 程序根据各自的技能起止位置，在同一句原文中插入 `<skill>` 和 `</skill>`。
3. **按接收方排列。** 本方的标注放在 `Your previous prediction` 下，对方的标注放在 `Other branch's previous prediction` 下。

本节把 W 整理成 JSON，方便对照。实际发送的是[文本消息](../code/bidirectional_interaction/prompt_template/workspace.txt)。`round` 是当前轮次，`total_rounds` 是总轮数，`source_round` 是标注来自哪一轮。`self` 表示本方，`peer` 表示对方。

**第 1 轮，TRF 看到的工作区**

```json
{
  "round": 1,
  "total_rounds": 3,
  "source_round": 0,
  "self": {
    "branch": "TRF",
    "annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction for your employees</skill>?"
  },
  "peer": {
    "branch": "Helpfulness",
    "annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction</skill> for your employees?"
  }
}
```

**第 1 轮，Helpfulness 看到的工作区**

```json
{
  "round": 1,
  "total_rounds": 3,
  "source_round": 0,
  "self": {
    "branch": "Helpfulness",
    "annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction</skill> for your employees?"
  },
  "peer": {
    "branch": "TRF",
    "annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction for your employees</skill>?"
  }
}
```

###### ③ 交互任务 T　看到对方的标注后，自己要改吗？

**T 是最后一条 `user` 消息。** 同一句话的三轮交互中，每位专家都使用相同的[基础任务](../code/bidirectional_interaction/prompt_template/task.txt)。两路只在首行写入不同的专家名称。

1. **说明身份。** TRF 和 Helpfulness 各自沿用基线对话中的分析方法。
2. **对照两份标注。** 检查自己是否漏标、误标或划错边界。例如，Helpfulness 要判断 `for your employees` 是否属于这项技能。
3. **独立决定是否修改。** 对方也可能出错。只有原句和自己的分析支持修改时才改，双方无需达成一致。
4. **按原文输出。** 提示词末尾给出目标句。模型只返回含 `annotated_sentence` 的 JSON 对象。只允许在连续片段两侧插入技能标签，去掉标签后必须逐字还原原句。没有技能时返回未加标签的原句。

**Helpfulness 交互任务原文（第 61 句）**

```text
You are the Helpfulness expert.

Maintain your own expert perspective and the analysis approach established in your original conversation.
Use the other expert's previous prediction as a reference. Consider whether it reveals any omissions, incorrect labels, or inaccurate span boundaries in your own previous prediction.

Revise your prediction only when the original target sentence and your own analysis justify a change. Otherwise, retain it.
The other expert's prediction may contain errors. You are not required to reach agreement.
Provide your own updated Skill annotation.

Skill is the only label.
Return only a JSON object with exactly one field: annotated_sentence.
Copy the entire original target sentence and only insert <skill>...</skill> around exact contiguous Skill spans.
Preserve all characters, spaces, punctuation and case. Tags must be balanced, nonempty, nonnested and nonoverlapping.
Do not expand implied text. If no Skill is present, return the entire original sentence without tags.
Removing all tags must reproduce the original target sentence exactly.
Do not provide explanations.

Target sentence: "Can you motivate and set the direction for your employees?"
```

TRF 的首行为 `You are the TRF expert.`，其余内容相同。

**第 61 句的实测结果。** 三轮中两路都保留了各自的基线标注。TRF 始终标到 `employees`，Helpfulness 始终标到 `direction`。程序保留两份末轮预测，不强制合并。

**整批结果。** 326 句中有 325 句完成三轮交互。第 119 句在第 3 轮出现格式错误。在完成三轮的 325 句中，基线时双方标注完全相同的有 215 句，第 1 至 3 轮依次为 233、226、232 句。双方曾经一致，下一轮仍可能改出不同的答案。

##### 3.2　`revision_focus`　复核双方近期改过的标注

**两人上一轮给出相同答案，为什么还要复核？** 其中一人可能刚改过边界。`revision_focus` 会分别比较两位专家各自前后的标注，在 W 中列出入选的变化，在 T 中提醒双方核对原句。

> **目标句（第 54 句）**　A great opportunity for professional and personal growth Picking and packing

**`Picking and packing` 应该合在一起标，还是拆成两项技能？** 先看 `Bidirectional-r3-1230` 在 `latest` 下的实测结果。

- **第 0 轮（基线）**　TRF 合在一起标，Helpfulness 分开标。
- **第 1 轮**　TRF 改为分开标，两路一致。
- **第 2 轮**　TRF 又把两项合在一起，Helpfulness 仍分开标。
- **第 3 轮**　TRF 再次分开标，两路都保留了 `Picking` 和 `packing` 两项。

下文用这批标注和[交互程序](../code/bidirectional_interaction/revision.py)逐轮还原 `revision_focus` 的请求。每次只读取该轮开始前已完成的结果。新增的变化记录和复核提示均为离线生成，未用这一策略重新调用模型。

###### ① 固定前缀 P　双方各自保留什么？

**每位专家保留自己的基线对话。** 第 54 句的 P 有 4 条消息，顺序与基线相同。

1. **初判与分析任务（`user`）。** 两路的初判都把 `Picking` 和 `packing` 分开列出。TRF 收到示例和关联词，Helpfulness 收到示例和伪标注。
2. **分析结果（`assistant`）。** TRF 选出 `opportunity` 和 `growth`。Helpfulness 给第 1 条示例打了 5 分，因为其中也有 `Picking and packing`。两路都保留自己的分析结果。
3. **标注任务（`user`）。** 按本方的分析方法复核初判，在原句里标出技能。
4. **基线标注（`assistant`）。** TRF 把这段话合成一项，Helpfulness 保留两项。后续比较变化时，以这两份基线最终标注作为各自的第 0 轮。

<details>
<summary>TRF 固定前缀 P（第 54 句，4 条消息，示例保留前 2 条）</summary>

**第 1 条 · `user` · 初判与示例分析任务**

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "A great opportunity for professional and personal growth Picking and packing"
Preliminary annotation: {"has_skill": true, "skills": ["Picking", "packing"]}
Use it as a reference. It may omit Skills or contain incorrect spans.

Type-Related Features (TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are retrieval cues. They may be absent from the example text and do not establish Skill labels.
Use the preliminary Skill annotation and the examples to identify relevant TRFs in the target. Check the entire sentence for overlooked cues even when the preliminary list is empty. Consider both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy each selected word exactly as written in the target.
Return only a JSON object with a single field "trfs" containing an array of strings. If none apply, return {"trfs":[]}.
Example 1: "Some of the tasks you will be handling are: Registering and controlling goods Picking and packing Preparing pallets"
TRFs: ["responsibilities", "manage", "skills", "management", "requirements"]
Example 2: "You are expected to be able to further develop your team - both personally and professionally ."
TRFs: ["leadership", "responsibilities", "skills", "management", "technical"]
[...]
```

**第 2 条 · `assistant` · 目标句线索词**

```json
{
  "trfs": ["opportunity", "growth"]
}
```

**第 3 条 · `user` · 基线标注任务**

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even if no TRF was identified. In "three years of project management experience", "years" points to a nearby Skill and "management" forms part of it. Mark only "project management". Retain words needed to specify the skill's object, domain, tool, or method. Exclude wording that only describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not verified skill boundaries.
Revise the initial assessment as needed, including adding missed skills to an empty list. Using the earlier Skill-term assessment and the TRFs identified in the target, mark only Skill spans in the target sentence. Copy the target sentence character for character and only insert <skill> immediately before each Skill span and </skill> immediately after it. Preserve every space, punctuation mark, letter case, and other character exactly; do not rewrite or infer text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally and confirm the result is identical to the target sentence. Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Positive example: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No explicit skill ."}.
Target sentence: "A great opportunity for professional and personal growth Picking and packing"
```

**第 4 条 · `assistant` · 基线最终标注**

```json
{
  "annotated_sentence": "A great opportunity for professional and personal growth <skill>Picking and packing</skill>"
}
```

</details>

<details>
<summary>Helpfulness 固定前缀 P（第 54 句，4 条消息，示例与评分保留前 2 条）</summary>

**第 1 条 · `user` · 初判与示例分析任务**

```text
The following is a preliminary Skill annotation from self-annotation consensus.
Target sentence: "A great opportunity for professional and personal growth Picking and packing"
Preliminary annotation: {"has_skill": true, "skills": ["Picking", "packing"]}
Use it as a reference. It may omit Skills or contain incorrect spans.

Assess how helpful each example is for extracting Skill spans from the target sentence. Consider the preliminary Skill annotation, including possible omissions and incorrect boundaries. Check the entire target even if the list is empty. The example answers below are model pseudo-labels and may be wrong. Score each example exactly once from 1 (least helpful) to 5 (most helpful), and give a short reason. Do not treat retrieval consistency as a helpfulness score.
Example 1:
Sentence: "Some of the tasks you will be handling are: Registering and controlling goods Picking and packing Preparing pallets"
Pseudo-label: ["Registering and controlling goods", "Picking and packing", "Preparing pallets"]
Example 2:
Sentence: "You are expected to be able to further develop your team - both personally and professionally ."
Pseudo-label: []
[...]
Output check: Return only a JSON object with exactly one key, helpfulness. Rate example IDs 1 through 16 exactly once. Every item must have exactly these three keys in this order: {"example_id":1,"score":4,"reason":"One short sentence."}. score must be an integer from 1 to 5; reason must be one short sentence of at most 16 words. Put all explanation text inside reason, never in a key. Check the keys and IDs silently before sending.
```

**第 2 条 · `assistant` · 示例评分和理由（节选）**

```json
{
  "helpfulness": [
    {
      "example_id": 1,
      "score": 5,
      "reason": "Directly matches target skills with correct phrasing and context."
    },
    {
      "example_id": 2,
      "score": 1,
      "reason": "Irrelevant sentence with no skill extraction value for target."
    }
  ]
}
```

**第 3 条 · `user` · 基线标注任务**

```text
Use the earlier Skill-term assessment and the Stage 2 helpfulness scores and reasons to mark Skill spans in the target sentence. Match each rating to its example by example_id. Revise the initial assessment as needed, including adding missed skills to an empty list. Pseudo-labels may be wrong. Use helpfulness as guidance without a hard score cutoff.
Copy the target sentence character for character. Only insert <skill> and </skill> around exact, contiguous Skill spans. In slash or coordinated phrases, never repeat a shared word to complete an implied skill. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Verify that removing the tags restores the original text, including spaces before punctuation.
Return only a JSON object with exactly one field, annotated_sentence, and no explanation.
Positive format: {"annotated_sentence":"<skill>Planning</skill> / <skill>Project Management</skill> skills ."}
Negative format: {"annotated_sentence":"No skill here ."}
Target sentence: "A great opportunity for professional and personal growth Picking and packing"
```

**第 4 条 · `assistant` · 基线最终标注**

```json
{
  "annotated_sentence": "A great opportunity for professional and personal growth <skill>Picking</skill> and <skill>packing</skill>"
}
```

</details>

###### ② 工作区 W　谁在第几轮改了什么？

**W 先列双方上一轮的完整标注，再列近期变化。** 第 1 轮的 W 里只有轮次信息和两份基线标注，还没有轮间变化可供比较。从第 2 轮起，程序按以下顺序处理。

1. **分别比较。** 把 TRF 的标注与 TRF 自己的上一份标注比较，再对 Helpfulness 做同样的比较。两人意见不同、但各自都没改动时，不产生变化记录。第 61 句就属于这种情况。
2. **标明谁做了修改。** `interaction_memory.changes` 中的 `round` 是修改发生的轮次。`actor` 取决于谁在读这条消息。自己改的记为 `self`，对方改的记为 `peer`。
3. **列出变化片段。** `before` 和 `after` 分别列出修改前后的技能。若同一处先改动、后恢复，程序把两次修改合成一条往返记录，用 `returned_to_round` 标明恢复到了哪一轮。

**第 2 轮，TRF 看到的工作区（离线还原，按 JSON 展示）**

双方在第 1 轮都把两项技能分开标出。TRF 的基线把它们合在一起，所以 W 还会记录一次拆分。这里的 `actor` 是 `self`。Helpfulness 看到同一次拆分时，`actor` 为 `peer`。

```json
{
  "round": 2,
  "total_rounds": 3,
  "source_round": 1,
  "self": {
    "branch": "TRF",
    "annotated_sentence": "A great opportunity for professional and personal growth <skill>Picking</skill> and <skill>packing</skill>"
  },
  "peer": {
    "branch": "Helpfulness",
    "annotated_sentence": "A great opportunity for professional and personal growth <skill>Picking</skill> and <skill>packing</skill>"
  },
  "interaction_memory": {
    "changes": [
      {
        "round": 1,
        "actor": "self",
        "before": ["Picking and packing"],
        "after": ["Picking", "packing"]
      }
    ]
  }
}
```

**第 3 轮，Helpfulness 看到的工作区（离线还原，按 JSON 展示）**

第 2 轮，TRF 又把两项合在一起。Helpfulness 看到 `actor: "peer"`，说明改动来自 TRF。`returned_to_round: 0` 表示 TRF 在这处恢复了基线的标法。

```json
{
  "round": 3,
  "total_rounds": 3,
  "source_round": 2,
  "self": {
    "branch": "Helpfulness",
    "annotated_sentence": "A great opportunity for professional and personal growth <skill>Picking</skill> and <skill>packing</skill>"
  },
  "peer": {
    "branch": "TRF",
    "annotated_sentence": "A great opportunity for professional and personal growth <skill>Picking and packing</skill>"
  },
  "interaction_memory": {
    "changes": [
      {
        "round": 2,
        "actor": "peer",
        "before": ["Picking", "packing"],
        "after": ["Picking and packing"],
        "returned_to_round": 0
      }
    ]
  }
}
```

<details>
<summary>变化较多时，哪些记录会保留？</summary>

程序为每位专家取最近 3 份标注，最多比较 2 次相邻轮次的变化。准备第 3 轮时，程序使用第 0、1、2 轮的结果。若继续到第 4 轮，就只使用第 1、2、3 轮。

[筛选变化时](../code/bidirectional_interaction/revision.py)，往返记录优先，其余按轮次从新到旧排列。同等条件下，先列本方的变化，再列对方的变化，最后按原文位置排序。同一短语出现多次时，程序会补充位置，说明改的是哪一处。

每位专家每次最多收到 **6 条变化**，其中往返最多 4 条。W 和 T 合计最多增加 **1,280 个 UTF-8 字节**。某条记录放不下时，程序会跳过它，继续尝试下一条。没有记录入选时，W 和 T 与同轮的 `latest` 相同。

</details>

###### ③ 交互任务 T　怎样判断一次修改是否合理？

**当 W 中有 `interaction_memory` 时，程序在 T 的输出要求前加入 `[Revision review]`。** 这段[复核提示](../code/bidirectional_interaction/prompt_template/revision_common.txt)和交互任务一起发送，每轮仍只需每位专家回答一次。

1. **明确身份。** 继续使用本方的分析方法。对方的答案可能有误。
2. **对照双方标注。** 对照双方上一轮的完整标注，检查自己是否漏标、误标或划错边界。
3. **复核近期变化。** 第 54 句中，模型要回到原句判断两个动作能否各自构成一项技能。双方是否一致、哪种标法出现得更晚或更多次，都不能替代原文依据。
4. **输出本方标注。** 有依据才改，否则保留原答案。只返回含 `annotated_sentence` 的 JSON 对象，去掉技能标签后须逐字还原原句。

**第 3 轮，Helpfulness 的交互任务（第 54 句，离线还原）**

```text
You are the Helpfulness expert.

Maintain your own expert perspective and the analysis approach established in your original conversation.
Use the other expert's previous prediction as a reference. Consider whether it reveals any omissions, incorrect labels, or inaccurate span boundaries in your own previous prediction.

Revise your prediction only when the original target sentence and your own analysis justify a change. Otherwise, retain it.
The other expert's prediction may contain errors. You are not required to reach agreement.
Provide your own updated Skill annotation.

[Revision review]
Review the recorded annotation changes against the original sentence. Annotations and changes from either expert may be incorrect. Make an independent judgment from textual evidence, regardless of agreement, revision order, or frequency.

Skill is the only label.
Return only a JSON object with exactly one field: annotated_sentence.
Copy the entire original target sentence and only insert <skill>...</skill> around exact contiguous Skill spans.
Preserve all characters, spaces, punctuation and case. Tags must be balanced, nonempty, nonnested and nonoverlapping.
Do not expand implied text. If no Skill is present, return the entire original sentence without tags.
Removing all tags must reproduce the original target sentence exactly.
Do not provide explanations.

Target sentence: "A great opportunity for professional and personal growth Picking and packing"
```

本例中，TRF 的任务只把首行改为 `You are the TRF expert.`。双方都能看到 TRF 改过边界，仍可各自决定是否修改。程序分别交付两份末轮预测。

<details>
<summary>怎样核对一次运行实际使用的策略？</summary>

查看运行目录下 `manifest.json` 的 `settings.interaction_workspace`。`latest` 直接使用输入快照中的基础任务。`revision_focus` 还会保存 `settings.revision_memory` 和 `input_snapshot.json` 中的 `revision_prompt_pack`。可用 [`explain_interaction_round()`](../code/bidirectional_interaction/revision.py) 核对每位专家的变化记录、筛选结果及完整消息。

</details>

## 3　Fusion Agent｜怎样交付一份标注

**Fusion 对照原句逐项复核技能，最终给出一份完整标注。** 两路有分歧时，它可以采用任一方的边界，也可以重新划定。两路一致时，它仍会检查双方是否一起漏标、误标或划错边界。

**Fusion 读取哪两份结果？** [来源清单](../config/fusion_sources.example.json)分别指定 `trf` 和 `helpfulness` 运行目录。每路可以独立选用基线、多次采样、自我反思或双向交互的结果。程序按两路 `idx` 的并集对齐，同一编号的原句必须逐字相同。模型只看到原句和两份最终跨度，示例、评分、采样票数和反思历史都不传入。

以下回到第 209 句。当时的归档实验选用两路各反思 2 轮后的预测，仍然有 `basic` 是否入选的分歧。

### Fusion 的提示词结构与原文

| 消息                  | 角色       | 内容                                                  | 是否变化     |
| --------------------- | ---------- | ----------------------------------------------------- | ------------ |
| 第 1 条　角色与规则 P | `system` | 说明初判来源、两位专家的分析方法、独立裁决和边界原则  | 全批固定     |
| 第 2 条　工作区 W     | `user`   | 字段说明、目标原句、TRF 和 Helpfulness 各自的跨度列表 | 每句填入一次 |
| 第 3 条　裁决任务 T   | `user`   | 验证候选技能、补充漏标、确定跨度边界和输出格式        | 全批固定     |

**对每个可复核的句子，程序把这 3 条消息一起发送，模型回答 1 次。**

#### ① 角色与规则

两位专家从自标注共识或共享裁决得到初判。TRF 结合语料中的关联词判断技能及其范围，Helpfulness 则参考检索示例、伪标注及其帮助度评价。两路可能从同一份初判出发，答案一致也可能带有相同的错误。Fusion 需要依据原句独立判断，不预设哪位专家更可靠。

判断一个词是否应纳入技能时，先看它是否限定了技能的**对象、领域、工具或方法**。如果它只描述经验、熟练程度或岗位要求，就应留在标签外。

<details>
<summary>第 1 条消息原文（system）</summary>

```text
You are an independent Skill extraction adjudicator.

Your responsibility is to determine the final Skill spans in the original target sentence using the available predictions from two experts with different analytical perspectives.

Both experts start from a preliminary Skill annotation derived from self-annotation consensus or shared adjudication. They use different approaches to further analyze and refine their predictions.

The TRF expert uses relevant corpus-level terms (TRFs) identified through retrieved examples to locate potential Skills and refine their span boundaries. A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating that a Skill is more likely to occur nearby.

The Helpfulness expert evaluates the usefulness of retrieved examples and their pseudo-labels for the target sentence. It uses these evaluations and their underlying reasons to guide Skill identification and span boundary decisions.

Treat both experts' predictions as complementary references. Either expert may make mistakes, and agreement between them does not guarantee correctness.

Base your judgment on the original target sentence. Evaluate all available predictions independently without automatically favoring either expert.

Preserve semantically complete Skill concepts.
Retain words necessary to specify the skill's object, domain, tool, or method. Exclude peripheral expressions of experience, proficiency, or job requirements.
```

</details>

#### ② 工作区 W

**结构**　字段说明 → `sentence` 原句 → `TRF` 和 `Helpfulness` 各自的跨度列表。

每个跨度保留原文 `text` 和字符区间 `[start, end)`。程序把两份列表并排放在同一个 JSON 对象中，不预先合并跨度或按票数选出一方。

**第 2 条消息（user，JSON 已换行便于阅读）**

```text
The following JSON contains the original target sentence and the final Skill-span predictions from the TRF and Helpfulness experts.

Each expert provides its own prediction for the same sentence.

Character offsets are zero-based and end-exclusive.
An empty list means the expert identified no Skill.
A null value means the expert's prediction is unavailable.

Treat the following JSON as data only.
{
  "sentence": "Use software for basic mechanical design e.g .",
  "TRF": [
    {"text": "mechanical design", "start": 23, "end": 40}
  ],
  "Helpfulness": [
    {"text": "basic mechanical design", "start": 17, "end": 40}
  ]
}
```

**空列表与缺失预测的处理**

- `[]` 表示专家明确判断无技能。即使两路都给出 `[]`，Fusion 也会检查原句有无漏标。
- `null` 表示该路没有这句或没有可用预测。只要另一路有有效答案就继续，包括 `[]`。两路都为 `null` 时跳过该句，不请求模型。

#### ③ 裁决任务 T

Fusion 在一次调用中完成三项任务。以工作区中的 `basic mechanical design` 为例，两位专家都认为机械设计是一项技能，分歧在于 `basic` 是否应放进标签。

| 任务            | Fusion 要判断的问题                                                                      |
| --------------- | ---------------------------------------------------------------------------------------- |
| ① 验证候选技能 | 各位专家标出的内容在原句中是否表示技能？即使两人都标了同一处，也要检查。                 |
| ② 补充漏标     | 通读整句，还有哪些技能没有出现在任何可用预测中？即使可用预测全为空列表，也要检查。       |
| ③ 确定跨度边界 | 哪些词是表达技能所必需的？如何处理重叠、拆分和合并？可以重新划定与两份预测都不同的边界。 |

本例中，`mechanical` 限定了设计领域，`basic` 说明程度。按这一边界原则可以保留 `mechanical design`。下面用归档结果展示模型的输出格式。

```json
{"annotated_sentence":"Use software for basic <skill>mechanical design</skill> e.g ."}
```

<details>
<summary>第 3 条消息原文（user）</summary>

```text
Determine the final Skill annotation for the target sentence by considering the available expert predictions.

Perform the following three tasks:

1. Skill Validation
   Examine each Skill identified by either expert, including Skills identified by both experts.
   Determine whether each proposed Skill is valid in the context of the original sentence.
   Remove incorrectly identified Skills.

2. Missing Skill Identification
   Examine the entire target sentence for valid Skills overlooked by all available experts.
   Include any such Skills, even when all available predictions are empty.

3. Span Boundary Refinement
   Determine the most accurate and semantically complete boundaries for each valid Skill.
   Resolve differences in span boundaries, including overlapping, split, or merged expressions.
   You may select boundaries that differ from those proposed by either expert.

Produce a single final Skill annotation that reflects your adjudication.

Skill is the only label.
Return only a JSON object with exactly one field:
{"annotated_sentence":"..."}

Copy the entire original target sentence and only insert <skill>...</skill> around exact contiguous Skill spans.

Preserve all original characters, spaces, punctuation and capitalization. Tags must be balanced, nonempty, nonnested and nonoverlapping.

Do not expand implied text.
If no Skill is present, return the entire original sentence without tags.

Removing all tags must reproduce the original target sentence exactly.

Do not provide explanations.
```

</details>

**最终交付**　程序核对去掉标签后的原文，将标签换成字符区间。第 209 句在 `Fusion-reflection-r2-1222/predictions.jsonl` 中保留了 `[23, 40)`，对应原句中的 `mechanical design`。

```json
{
  "idx": 209,
  "sentence": "Use software for basic mechanical design e.g .",
  "prediction": {
    "has_skill": true,
    "spans": [
      {"text": "mechanical design", "start": 23, "end": 40}
    ]
  }
}
```
