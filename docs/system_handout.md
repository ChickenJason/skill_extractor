# 招聘文本中的技能跨度抽取｜听众讲义

**自我标注器 → TRF 与 Helpfulness → Fusion Agent**

```text
第一层    326 句原文，每句独立标注 5 次
             └─ 232 句正例 + 81 句负例 → 313 句可作示例

第二层    每条目标句从示例库检索 50 条近邻，重排后选 16 条
             ├─ TRF           读示例和关联词 → 标注 → 独立反思 2 轮
             └─ Helpfulness   读示例和伪标注 → 标注 → 独立反思 2 轮

第三层    原句 + 两位专家各自的末轮答案 → Fusion 复核 → 最终跨度
```

## 1　自我标注器

模型对同一句话独立标注五次，每次都看不到前几次的答案。它只能在原文中插入 `<skill>…</skill>`，不能把分散的词拼成新短语。程序核对原文后，把标签转换成字符位置，再按位置计票。

### 例句与提示词　同一句话标五次

**第 42 句原文**

> `- Dialogue and follow-up with research vendors - Contribute to insights communication to stakeholders`

翻译：与第三方调研机构进行对话和后续跟进——为面向利益相关方的洞察沟通提供支持

**提示词要点（中文概述）**　只标出原句中明确表达的技能。选择语义完整的最短连续片段，保留原文的每个字符。若没有明确的技能，原样返回句子。只输出含 `annotated_sentence` 一个字段的 JSON 对象。

```text
You are a skill span annotation agent.

Identify only skills or competencies explicitly expressed in the input sentence. Treat the
sentence as immutable source text. Copy it character for character and only insert <skill>
immediately before each skill span and </skill> immediately after it.

Rules:
1. Never repair grammar, spelling, encoding, or formatting.												--禁止修改原文
2. Never add a shared word to another coordinated phrase. For example, do not expand					--禁止补全并列短语中的共享词
   "Product / Project Management" into "Product Management / Project Management".
3. Preserve every whitespace character, including spaces before punctuation.							--保留所有空白字符
4. Preserve unusual bullets, apostrophes, dashes, and control characters exactly; never replace			--保留特殊字符
   them with visually similar characters such as • or —.
5. Never delete duty or requirement framing from the copied sentence. Exclude it only by placing		--保留职责与要求的描述性文字
   the tags around the skill substring itself.
6. Every character inside a skill tag must already occur as one continuous exact source substring.		--技能跨度必须是连续的原文子串
7. Mark the shortest continuous span that is semantically complete as a skill.							--最短且语义完整的技能跨度
8. Split coordinated skills only when each exact source substring is independently meaningful.			--只有能够表达完整意思才能拆分
9. Do not create empty, nested, overlapping, duplicate, or redundant tagged spans.						--创建空白、嵌套、重叠、重复或冗余的标注跨度
10. Do not infer a skill absent from the sentence.														--禁止推断原文中不存在的技能
11. If no explicit skill exists, return the original sentence unchanged.								--无技能时返回原句
12. Before answering, mentally remove all skill tags and verify that the result is character-for-character identical to the input sentence.
																										--输出前进行原文一致性检查
13. Return one JSON object with exactly one field named "annotated_sentence" and no explanation.		--限制输出格式

Positive response format:
{"annotated_sentence":"Experience in <skill>project planning</skill> ."}

Negative response format:
{"annotated_sentence":"No explicit skill ."}

Sentence:
"- Dialogue and follow-up with research vendors - Contribute to insights communication to stakeholders"

Answer:
```

**五次实际回答**　同一份提示词由 `qwen3.7-plus-2026-05-26` 独立回答五次，温度为 `0.7`。下表用**粗体**表示模型放在技能标签内的原文。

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

实际门槛按有效回答数计算。有技能需 60%，无技能需 80%，票数向上取整。有效回答少于 3 份则弃权。

### 第二道判断　技能具体的跨度

#### 第一步　精确跨度投票

只有起点和终点都相同的标注才计入同一个候选。精确票达到有效回答数的 **60%** 就直接接受该跨度。第 42 句有 5 份有效回答，因此门槛是 **3 票**。

| 候选跨度                                                   | 哪几次采样标出了该跨度 |      精确票 | 投票结果           |
| ---------------------------------------------------------- | ---------------------- | ----------: | ------------------ |
| **`Dialogue and follow-up with research vendors`** | 第 2、3、4、5 次       | **4** | **直接接受** |
| `insights communication`                                 | 第 1、3 次             |           2 | 未达门槛           |
| `insights communication to stakeholders`                 | 第 4、5 次             |           2 | 未达门槛           |
| `Contribute to insights communication to stakeholders`   | 第 2 次                |           1 | 未达门槛           |

#### 第二步　跨度家族硬匹配

先排除与已接受跨度重叠的低票变体，再把剩余候选中直接或间接重叠的区间归为一个**跨度家族**。至少 60% 的有效回答支持这个家族，才进入硬匹配。第 42 句后半段的三个候选属于同一家族，共获得 5 次采样支持。

##### ① 计算第 42 句的 IoU 矩阵

将后半句的三个候选记为 A、B、C。字符位置从 0 开始，区间包含起点、不含终点，空格也计入长度。

| 编号 | 候选跨度                                                 | 字符区间      | 长度 | 出现次数 |
| ---- | -------------------------------------------------------- | ------------- | ---: | -------: |
| A    | `insights communication`                               | `[63, 85)`  |   22 |        2 |
| B    | `insights communication to stakeholders`               | `[63, 101)` |   38 |        2 |
| C    | `Contribute to insights communication to stakeholders` | `[49, 101)` |   52 |        1 |

**IoU 的计算方法**

交并比（IoU）衡量两个跨度共同覆盖的字符数占它们合计覆盖字符数的比例。计算并集时，重叠部分只算一次。

1. **交集长度** ＝ 两个终点中的较小值 − 两个起点中的较大值。若结果小于 0，取 0。
2. **并集长度** ＝ 两个跨度的长度之和 − 交集长度。
3. **IoU** ＝ 交集长度 ÷ 并集长度。

每个跨度与自身的 IoU 都是 1，交换两个跨度的顺序也不改变结果，因此下方矩阵沿主对角线对称。

| IoU 矩阵 |     A |     B |     C |
| -------- | ----: | ----: | ----: |
| A        | 1.000 | 0.579 | 0.423 |
| B        | 0.579 | 1.000 | 0.731 |
| C        | 0.423 | 0.731 | 1.000 |

##### ② 按五次采样计算重叠支持票

五次采样按顺序标出了 **A、C、A、B、B**。把矩阵按这个顺序展开，逐行统计有多少个 IoU **大于或等于 0.4**。每次采样对同一候选最多投一票，也可以同时支持不同候选。

| 待判断候选 | 第 1 次 A | 第 2 次 C | 第 3 次 A | 第 4 次 B | 第 5 次 B | 重叠支持票 |
| ---------- | --------: | --------: | --------: | --------: | --------: | ---------: |
| A          |     1.000 |     0.423 |     1.000 |     0.579 |     0.579 |          5 |
| B          |     0.579 |     0.731 |     0.579 |     1.000 |     1.000 |          5 |
| C          |     0.423 |     1.000 |     0.423 |     0.731 |     0.731 |          5 |

本例最低的 IoU 也有 0.423，超过 0.4。三个候选都拿到 5 票，均达到至少 3 票的要求（5 份有效回答的 60%），因此需要继续比较平均 IoU。

##### ③ 计算平均 IoU，选出代表边界

把每行的 5 个 IoU 相加后除以 5。A 和 B 各出现 2 次，C 出现 1 次，因此三种边界的权重分别为 2、2、1。即使某次 IoU 低于投票门槛，也会计入平均值。下表用原始分数计算，最后保留三位小数。

| 候选        | 平均 IoU 的计算（按 A、B、C 分组）      |        平均 IoU |  重叠支持票 |      精确票 |
| ----------- | --------------------------------------- | --------------: | ----------: | ----------: |
| A           | (2 × 1 + 2 × 22/38 + 1 × 22/52) ÷ 5 |           0.716 |           5 |           2 |
| **B** | (2 × 22/38 + 2 × 1 + 1 × 38/52) ÷ 5 | **0.778** | **5** | **2** |
| C           | (2 × 22/52 + 2 × 38/52 + 1 × 1) ÷ 5 |           0.662 |           5 |           1 |

硬匹配依次比较**重叠支持票数、平均 IoU、精确票数**，前一项相同才比较下一项。

##### ④ 第 42 句的最终决策

**整句判为正例（`accepted`），收入示例库。** 前半句凭 4 张精确票直接通过，后半句通过硬匹配选出 B。

> \- **Dialogue and follow-up with research vendors** - Contribute to **insights communication to stakeholders**

## 2　TRF 与 Helpfulness

### 公共检索

每个目标句都有自己的一组示例。先按**语义相似度**找出 50 条近邻，再按**自标注一致性**从中选出 16 条。TRF 和 Helpfulness 读取同一份检索结果，示例内容与顺序保持一致。

#### 第一步　按语义相似度为每个目标句检索 50 条近邻

用 $q$ 表示目标句向量，$d_i$ 表示第 $i$ 条示例的句向量。计算两者的余弦相似度，按得分从高到低取前 50 条。同分时，编号较小的示例排在前面。

$$
\operatorname{cos}(q,d_i)=\frac{q\cdot d_i}{\lVert q\rVert\,\lVert d_i\rVert}
$$

> **目标句（第 209 句）**　Use software for basic mechanical design e.g .

第 209 句本身也在示例库中。排除自身后，从剩余 312 条示例中选出 50 条。下表列出相似度最高的 5 条，长句只展示相关片段。

| 相似度排名 | 示例编号 | 示例原文或片段                                                  | 余弦相似度 |
| ---------: | -------: | --------------------------------------------------------------- | ---------: |
|          1 |      210 | SOLIDWORKS .                                                    |     0.5597 |
|          2 |      207 | Use software for data simulation and basic image analysis e.g . |     0.5583 |
|          3 |      174 | You have a very good mechanical understanding .                 |     0.4730 |
|          4 |      205 | Use software for instrument control e.g .                       |     0.4682 |
|          5 |      162 | We expect you to have a very good mechanical understanding …   |     0.4587 |

#### 第二步　按自标注一致性重排，从 50 条近邻中选出 16 条示例

下面沿用第一层的第 42 句演算。它是独立的评分示例，未进入第 209 句的 50 条近邻。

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

第 42 句中 $v_1 = 4$，$v_2 = 2$。因此得分为 **(4 + 2) ÷ 2 = 3.000**。

##### ② 平均跨度 F1（`span_f1`）

**先确定两种评分共用的参考答案。** 沿用硬匹配阶段的 A、B、C，把前半句通过精确投票的技能记为 D。第 42 句的五次采样共出现过四种跨度。

| 编号 | 原文中的技能跨度                                         | 字符区间      | 最终是否保留 |
| ---- | -------------------------------------------------------- | ------------- | ------------ |
| D    | `Dialogue and follow-up with research vendors`         | `[2, 46)`   | 是           |
| A    | `insights communication`                               | `[63, 85)`  | 否           |
| B    | `insights communication to stakeholders`               | `[63, 101)` | 是           |
| C    | `Contribute to insights communication to stakeholders` | `[49, 101)` | 否           |

最终自标注集合为 $S^*=\{D,B\}$，含 2 个跨度。用 $S_i$ 表示第 $i$ 次采样的跨度集合。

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

**`basic` 要不要和 `mechanical design` 一起标出来？** 两路先独立初判，再按相同顺序分析同一批 16 条示例，最后回到原句标注。每一路都保留自己前两步的问答，看不到另一路的回答。

#### TRF　哪些词提示附近可能有技能？

##### 第一步　零示例自我标注

模型还看不到检索示例。它先判断第 209 句有没有技能，再列出可能的技能词。这一步只给出候选，第三步才确定标签放在哪里。

**完整提示词（第 209 句）**

```text
Task: identify possible Skill terms in the target sentence.
Skill is the only label. List each possible skill term, or
represent None with has_skill=false and skills=[].
Return only a JSON object with boolean has_skill and
string-list skills. If has_skill=true, skills must be nonempty.
Target sentence: "Use software for basic mechanical design e.g ."
```

**模型回答**

```json
{"has_skill": true, "skills": ["mechanical design"]}
```

##### 第二步　看示例的关联词，再从目标句找线索

**关联词从哪里来？** TRF（Type-Related Features）指与句中出现技能有关的词。程序从第一层正例的全文收集候选词，比较它们在 232 句正例和 81 句负例中的分布。

1. **筛选候选词。** 对词 $w$，$f(w)$ 表示它在全部 313 句中的出现次数，$n(w)$ 表示含该词的句数。下标 $+$ 表示只统计正例。本批同时满足以下三个条件的词有 424 个。

    $$
    n_+(w)\geq 2,\qquad
    R(w)=\frac{f(w)}{f_+(w)}<3,\qquad
    \mathrm{lift}(w)=\frac{n_+(w)/n(w)}{232/313}>1
    $$

    其中 $R(w)$ 为词频比，提升度 $\mathrm{lift}(w)>1$ 表示含该词的句子中，正例占比高于总体正例占比。

2. **按互信息排序。** 用 $X_w$ 表示句中是否出现 $w$，用 $Y$ 表示句子是否为正例。两者均取 0 或 1，各项概率按对应句数占 313 句的比例计算。

    $$
    \mathrm{MI}(w)=\sum_{p(x,y)>0}p(x,y)\ln\frac{p(x,y)}{p(x)\,p(y)}
    $$

    按互信息从高到低取前 40 个词，同分时按字典序排列。

**程序给示例配词。** 程序计算每条示例的句向量与 40 个词向量的余弦相似度，取最接近的 5 个词。

**模型从目标句选词。** 读完 16 条示例后，模型结合初判寻找线索。这一步有更严格的要求，选出的词必须逐字出现在第 209 句中。

**提示词**

```text
Type-Related Features (TRFs) are words statistically associated
with the presence of Skills in the corpus. A TRF may be a Skill
itself, part of a longer Skill expression, or a context word
indicating that a Skill is more likely to occur nearby. The
vector-matched TRFs listed with each example are retrieval cues.
They may be absent from the example text and do not establish
Skill labels.

Use the examples and your initial assessment to identify relevant
TRFs in the target. Consider both Skill terms and contextual cues.
Select only TRFs that occur in the target sentence. Copy each
selected word exactly as written in the target.
Return only a JSON object with a single field "trfs" containing an
array of strings. If none apply, return {"trfs":[]}.

Target sentence: "Use software for basic mechanical design e.g ."

Example 1: "SOLIDWORKS ."
TRFs: ["software", "tools", "product", "agile", "skills"]

......
Example 16: "..."
TRFs: [......]
```

**模型回答**

```json
{"trfs": ["software", "basic"]}
```

##### 第三步　检查线索及其上下文，确定技能边界

**完整提示词（第 209 句）**

```text
For each TRF present in the target, examine the word itself and
nearby phrases for missed Skills. Do not tag a word solely because
it is a TRF. Check the full sentence for Skills even if no TRF was
identified. In "three years of project management experience",
"years" points to a nearby Skill and "management" forms part of
it. Mark only "project management". Retain words needed to specify
the skill's object, domain, tool, or method. Exclude wording that
only describes experience, degree of proficiency, or requirements.
TRFs are auxiliary cues, not verified skill boundaries.

Using the earlier Skill-term assessment and the TRFs identified in
the target, mark only Skill spans in the target sentence. Copy the
target sentence character for character and only insert <skill>
immediately before each Skill span and </skill> immediately after
it. Preserve every space, punctuation mark, letter case, and other
character exactly; do not rewrite or infer text. Tags must be
balanced and cannot be empty, nested, overlapping, or redundant.
If there is no Skill, copy the entire sentence unchanged. Before
answering, remove the tags mentally and confirm the result is
identical to the target sentence. Return only a JSON object with
exactly one field, annotated_sentence, and no explanation.
Positive example:
{"annotated_sentence":"Use <skill>SQL</skill> ."}.
Negative example:
{"annotated_sentence":"No explicit skill ."}.

Target sentence: "Use software for basic mechanical design e.g ."
```

**模型回答**

```json
{
  "annotated_sentence": "Use software for basic <skill>mechanical design</skill> e.g ."
}
```

> **TRF 的标注（A）**　Use software for basic **mechanical design** e.g .

#### Helpfulness　哪条示例能帮助判断当前的技能边界？

##### 第一步　独立初判同一个目标句

Helpfulness 用相同的提示词，只读第 209 句，也给出 `mechanical design`。

**完整提示词（第 209 句）**

```text
Task: identify possible Skill terms in the target sentence.
Skill is the only label. List each possible skill term, or
represent None with has_skill=false and skills=[].
Return only a JSON object with boolean has_skill and
string-list skills. If has_skill=true, skills must be nonempty.
Target sentence: "Use software for basic mechanical design e.g ."
```

**模型回答**

```json
{"has_skill": true, "skills": ["mechanical design"]}
```

##### 第二步　看示例的伪标注，逐条打分并说明理由

模型结合目标句和初判，给 16 条示例各打一次分。1 分表示帮助最小，5 分表示帮助最大。每条评分附一句理由，最多 **16 个英文单词**。程序按空白分词，任一条理由超长就停止本次推理，不进入第三步。

**当前提示词节选（第 209 句）**

```text
Assess how helpful each example is for extracting Skill spans from
the target sentence. Use the earlier preliminary Skill-term
assessment. The example answers below are model pseudo-labels and
may be wrong. Score each example exactly once from 1 (least
helpful) to 5 (most helpful), and give a short reason. Do not
treat retrieval consistency as a helpfulness score.

Example 1:
Sentence: "SOLIDWORKS ."
Pseudo-label: ["SOLIDWORKS"]

...

Example 16:
Sentence: "..."
Pseudo-label: [...]

Output check: Return only a JSON object with exactly one key,
helpfulness. Rate example IDs 1 through 16 exactly once. Every
item must have exactly these three keys in this order:
{"example_id":1,"score":4,"reason":"One short sentence."}.
score must be an integer from 1 to 5; reason must be one
short sentence of at most 16 words. Put all explanation text
inside reason, never in a key. Check the keys and IDs
silently before sending.
```

**模型回答（原实验记录）**

以下评分来自 `Helpfulness-1222`。当时提示词要求最多 12 词，程序只检查理由是否为非空字符串。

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

**一致性分**看示例自己的五次标注有多一致。本批按平均精确票数重排，第 210 句的一个跨度得了 5 票，第 207 句的两个跨度各得 5 票，平均分都是 5。**帮助度**看示例对当前目标句有多大参考价值。这两条中，只有第 207 句示范了怎样处理以 `basic` 开头的短语。

##### 第三步　利用前两轮对话，重新标注目标句

第三轮保留前两轮问答。模型在第二轮的提问中能看到 16 条示例和伪标注，在回答中能看到各自的评分和理由。

**当前第三轮新增的提示词（第 209 句）**

```text
Use the earlier Skill-term assessment and the Stage 2 helpfulness
scores and reasons to mark Skill spans in the target sentence. Match
each rating to its example by example_id. The initial assessment may
be revised. Pseudo-labels may be wrong. Use helpfulness as guidance
without a hard score cutoff.
Copy the target sentence character for character. Only insert
<skill> and </skill> around exact, contiguous Skill spans. In slash
or coordinated phrases, never repeat a shared word to complete an
implied skill. Tags must be balanced and cannot be empty, nested,
overlapping, or redundant. If there is no Skill, copy the entire
sentence unchanged. Verify that removing the tags restores the
original text, including spaces before punctuation.
Return only a JSON object with exactly one field,
annotated_sentence, and no explanation.
Positive format: {"annotated_sentence":"<skill>Planning</skill> / <skill>Project Management</skill> skills ."}
Negative format: {"annotated_sentence":"No skill here ."}
Target sentence: "Use software for basic mechanical design e.g ."
```

**模型回答**

下方回答来自 `Helpfulness-1222`。当时的第三轮提示词还逐条列出了示例、伪标注、评分和理由。上方展示的是精简后的提示词，尚未用它重跑该实验。

```json
{
  "annotated_sentence": "Use software for <skill>basic mechanical design</skill> e.g ."
}
```

> **Helpfulness 的标注（B）**　Use software for **basic mechanical design** e.g .

### Interaction 怎样改变已有答案

两路首次完成三阶段推理得到的答案称为**基线**。前两张图各展示一位专家的流程，TRF 和 Helpfulness 分别执行。第三张图展示两位专家如何交换标注。

**图 1　多次采样｜五次推理各自从空对话开始，最后汇总投票**

```mermaid
flowchart TB
    Q["同一目标句<br/>固定 16 条示例"]
    Q --> S1["采样 1<br/>三阶段推理"]
    Q --> S2["采样 2<br/>三阶段推理"]
    Q --> S3["采样 3<br/>三阶段推理"]
    Q --> S4["采样 4<br/>三阶段推理"]
    Q --> S5["采样 5<br/>三阶段推理"]
    S1 --> V["汇总 5 份标注<br/>按跨度投票"]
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

**图 2　自我反思｜第一轮的结果带回下一轮，第二轮结束后输出标注**

```mermaid
flowchart LR
    I["本分支基线"] --> A["复核初判"] --> B["复核证据"] --> C["复核边界"]
    C --> R["第 1 轮结束<br/>带着新结果继续"] --> A
    C --> O(["第 2 轮结束<br/>输出末轮标注"])
    classDef shared fill:#eeeef6,stroke:#7a7994,color:#34324e
    classDef step fill:#e5efff,stroke:#497cb7,color:#163e70
    classDef result fill:#def5ed,stroke:#37856f,color:#155944
    class I shared
    class A,B,C step
    class O result
    style R fill:#fff1d4,stroke:#b07b25,color:#68420b
    linkStyle 3,4 stroke:#397bbf,stroke-width:2.5px
```

**图 3　双向交互｜交叉箭头表示两路互传上一轮的标注**

```mermaid
flowchart TB
    T0["TRF<br/>上轮标注"] --> T1["TRF<br/>复核两份标注"] --> T2(["TRF<br/>本轮标注"])
    H0["Helpfulness<br/>上轮标注"] --> H1["Helpfulness<br/>复核两份标注"] --> H2(["Helpfulness<br/>本轮标注"])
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

图中展示一轮交互。第一轮交换基线标注，之后每轮等双方都提交结果再交换。本批共交互 3 轮，最后保留两份预测。

#### 1　多次采样

**重新做五次，同一位专家的答案有多稳定？** 两路各自使用固定的 16 条示例。每次都从空对话开始，独立完成技能初判、示例分析和原句标注，看不到之前的回答。

以第 209 句为例，TRF 的基线是 A（`mechanical design`），Helpfulness 的基线是 B（`basic mechanical design`）。下表列出两路各自五次采样的结果。

| 第 209 句 | 第 1 次 | 第 2 次 | 第 3 次 | 第 4 次 | 第 5 次 | 聚合结果 |
| --- | --- | --- | --- | --- | --- | --- |
| TRF | A | A | A | A | A | **A（5 票）** |
| Helpfulness | A | B | B | B | B | **B（4 票）** |

程序在**每个分支内部**沿用第一层的跨度共识规则。若无法确定共识，再对整份答案投票。本例两路各有 5 份有效回答，精确跨度达到 3 票即可保留。A 和 B 分别在各自分支通过，两路仍有分歧。

#### 2　自我反思

| 消息 | 角色 | 内容 | 是否变化 |
|---|---|---|---|
| 固定前缀 P（Prefix） | `system` | 任务规则、目标句、16 条示例及辅助信息 | 固定 |
| 工作区 W（Workspace） | `user` | 三个阶段最近的有效结果 | 动态更新 |
| 当前任务 T（Task） | `user` | 当前轮次、复核要求、输出格式 | 随阶段变化 |

**对每个目标句，每个分支每轮调用模型 3 次，依次复核初判、证据和边界。** 每次调用都按 P → W → T 的顺序发送上表中的 3 条消息。P 提供固定材料，W 记录当前判断，T 指定这一次要复核哪一项。TRF 和 Helpfulness 各自维护一份工作区，互相看不到对方的回答。

下面以第 213 句为例。两路基线都标出了 `science` 和 `research integrity`。复核时，模型可以重新判断这两处边界，也可以增删候选技能。

> Enjoy science and adhere to the European code of conduct for research integrity .

##### ① 固定前缀 P　每次都能看到哪些材料？

**结构**　反思规则 → 16 条带编号的示例 → 目标原句。同一句、同一分支的前缀在各阶段和各轮之间保持不变。两路的区别在于示例附带的信息。

| 分支 | 每条示例的结构 | 提示词强调的规则 |
| --- | --- | --- |
| TRF | `Example` 原句 + `TRFs` 关联词 | 关联词可能出现在技能附近，也可能没有出现在示例原文中。它们只提供线索。 |
| Helpfulness | `Example` 编号 + `Sentence` 原句 + `Pseudo-label` 伪标注 | 伪标注由模型生成，可能有误，复核时可以质疑它。 |

以下原文为便于阅读做了换行。示例 5 末尾的控制字符用 JSON 转义 `\u0095` 显示。

<details>
<summary>TRF 固定前缀原文（含全部 16 条示例）</summary>

```text
Self-reflection. Update your judgments from the latest structured results in the workspace; do
not review a full preceding conversation. Skill is the only label. Type-Related Features
(TRFs) are words statistically associated with the presence of Skills in the corpus. A TRF may
be a Skill itself, part of a longer Skill expression, or a context word indicating that a
Skill is more likely to occur nearby. The vector-matched TRFs listed with each example are
retrieval cues. They may be absent from the example text and do not establish Skill labels.
Example 1: "..."
TRFs: ["...","..."]

...

Example 16: "..."
TRFs: [...]
Target sentence: "..."
```

</details>

<details>
<summary>Helpfulness 固定前缀原文（含全部 16 条示例）</summary>

```text
Self-reflection. Update your judgments from the latest structured results in the workspace; do
not review a full preceding conversation. Skill is the only label. The example answers are
model pseudo-labels and may be wrong.
Example 1:
Sentence: "..."
Pseudo-label: ["...", "..."]

...

Example 16:
Sentence: "..."
Pseudo-label: [...]
Target sentence: "..."
```

</details>

##### ② 工作区 W　上一阶段的回答怎样传给下一阶段？

**结构**　`stage1` 候选技能 → `stage2` 目标句线索或逐例评分 → `stage3` 带标签的原句。工作区由程序从已有回答中提取，每个阶段最多保留一份最近的有效结果。

**第 1 轮开始前，TRF 的工作区原文**

```text
stage1: {"has_skill": true, "skills": ["science", "research integrity"]}
stage2: {"trfs": ["research"]}
stage3: {"annotated_sentence":
  "Enjoy <skill>science</skill> and adhere to the European code of conduct for <skill>research integrity</skill> ."}
```

<details>
<summary>第 1 轮开始前，Helpfulness 的工作区原文（含全部 16 项评分和理由）</summary>

```text
stage1: {"has_skill": true, "skills": ["science", "research integrity"]}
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

</details>

**每完成一个阶段，程序只更新对应的一项。**

<details>
<summary>第 1 轮复核边界前，TRF 的工作区原文</summary>

```text
stage1: {"has_skill": true, "skills": ["research integrity"]}
stage2: {"trfs": ["research"]}
stage3: {"annotated_sentence":
  "Enjoy <skill>science</skill> and adhere to the European code of conduct for <skill>research integrity</skill> ."}
```

</details>

##### ③ 当前任务 T　这一次要求模型做什么？

**结构**　轮次、当前阶段要复核的内容和 JSON 输出要求。下面列出当前模板生成的第 1 轮任务原文。第 2 轮将轮次改为 `Self-reflection round 2.`，最新判断通过 W 传入。

**Stage 1　独立复核候选技能。** 两路使用相同的提示词，检查漏掉的技能和误收的文字，只更新 `has_skill` 和 `skills`。

```text
Self-reflection round 1.
Reassess possible Skill terms in the target; check for omissions and non-skill text previously
included.
Return only JSON with exactly has_skill (boolean) and skills (string array). has_skill must
equal whether skills is nonempty; no skills: {"has_skill":false,"skills":[]}. No explanation.
```

**Stage 2　分别复核证据。** TRF 对照本轮初判和固定示例，重新从目标句摘取线索词。Helpfulness 对全部 16 条示例重新打分，每条给出 1～5 分和一句理由。

**TRF 提示词原文**

```text
Self-reflection round 1.
Using this round's Stage 1 assessment and the fixed examples, reassess relevant TRFs in the
target sentence. Remove irrelevant cues and look for overlooked words that could signal nearby
Skills. Consider both Skill terms and contextual cues. Select only TRFs that occur in the
target sentence. Copy each selected word exactly as written in the target.
Return only JSON with exactly trfs (array of nonblank strings), e.g. {"trfs":["term"]}; use
{"trfs":[]} if none. No explanation.
```

**Helpfulness 提示词原文**

```text
Self-reflection round 1.
Using this round's Stage 1 assessment, reassess how helpful each example is for extracting
Skill spans from the target. Reconsider earlier scores and reasons.
Return only JSON with exactly helpfulness. Rate example IDs 1 through 16 exactly once, with
items containing exactly example_id (integer), score (integer 1 to 5), and reason (one short
sentence of at most 16 words), e.g.
{"helpfulness":[{"example_id":1,"score":4,"reason":"Relevant skill usage."}]}. No explanation
outside reason.
```

**Stage 3　复核技能边界。** 两路都参考本轮初判、最新证据和上一份标注，检查漏标、误标和边界。TRF 特别说明哪些修饰语应保留，Helpfulness 允许参考全部示例，不设帮助度淘汰线。两路都只返回 `annotated_sentence`。

**TRF 提示词原文**

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed
Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even
if no TRF was identified. In "three years of project management experience", "years" points to
a nearby Skill and "management" forms part of it. Mark only "project management". Retain words
needed to specify the skill's object, domain, tool, or method. Exclude wording that only
describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not
verified skill boundaries.
Self-reflection round 1.
Using this round's Stage 1 assessment and the target TRFs in the workspace, recheck missing
skills, incorrect labels and span boundaries.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only
insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and
nonoverlapping. Preserve every character, including spaces, punctuation and case; removing
tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No
explanation.
```

**Helpfulness 提示词原文**

```text
Self-reflection round 1.
Using this round's Stage 1 assessment and the helpfulness scores in the workspace, recheck
missing skills, incorrect labels and span boundaries. Use helpfulness as guidance without a
hard score cutoff.
Return only JSON with exactly annotated_sentence (string). Copy the entire target and only
insert <skill>...</skill> around Skill spans. Tags must be balanced, nonempty, nonnested and
nonoverlapping. Preserve every character, including spaces, punctuation and case; removing
tags must reproduce the target exactly. If no Skill, return the full untagged sentence. No
explanation.
```

**两轮结束后，各分支取最后一轮 Stage 3 的标注。**

#### 3　双向交互

**看到对方的标注后，两路会达成一致吗？**

> **原句**　Can you motivate and set the direction for your employees?

| 消息 | 角色 | 内容 | 是否变化 |
| --- | --- | --- | --- |
| 第 1～6 条　固定前缀 P（Prefix） | `user`、`assistant` 交替 | 本分支基线推理的三组问答 | 固定 |
| 第 7 条　工作区 W（Workspace） | `user` | 当前轮次、来源轮次、双方上一轮的标注 | 每轮替换 |
| 第 8 条　复核任务 T（Task） | `user` | 分支身份、复核要求、输出格式、目标原句 | 固定 |

**对同一个目标句，每轮每个分支只调用模型 1 次，按 P → W → T 发送 8 条消息。** 两路分别保留本方的三阶段问答，只向对方提供上一轮带标签的原句。换到下一轮时，只有第 7 条消息会变。

##### ① 固定前缀 P　各自保留哪些信息？

| 消息位置 | TRF 看到的本方记录 | Helpfulness 看到的本方记录 |
| --- | --- | --- |
| 第 1、2 条　初判 | 候选技能为 `motivate`、`set the direction` | 候选技能相同 |
| 第 3、4 条　证据 | 示例及TRF词| 示例及伪标注，16 条示例各自的评分和理由 |
| 第 5、6 条　标注 | TRF推理基线的结果 | helpfulness推理基线的结果 |

<details>
<summary>TRF 固定前缀 P 原文（第 1～6 条消息，示例列表节选）</summary>

**第 1 条 · `user` · 技能初判**

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List each
possible skill term, or represent None with has_skill=false and skills=[]. Return only a JSON
object with boolean has_skill and string-list skills. If has_skill=true, skills must be
nonempty.
Target sentence: "Can you motivate and set the direction for your employees?"
```

**第 2 条 · `assistant` · 初判结果**

```text
{"has_skill": true, "skills": ["motivate", "set the direction"]}
```

**第 3 条 · `user` · 分析示例**

```text
Type-Related Features (TRFs) are words statistically associated with the presence of Skills in
the corpus. A TRF may be a Skill itself, part of a longer Skill expression, or a context word
indicating that a Skill is more likely to occur nearby. The vector-matched TRFs listed with
each example are retrieval cues. They may be absent from the example text and do not establish
Skill labels.
Use the examples and your initial assessment to identify relevant TRFs in the target. Consider
both Skill terms and contextual cues. Select only TRFs that occur in the target sentence. Copy
each selected word exactly as written in the target.
Return only a JSON object with a single field "trfs" containing an array of strings. If none
apply, return {"trfs":[]}.
Target sentence: "Can you motivate and set the direction for your employees?"
Example 1: "You are motivated for the work"
TRFs: ["successful", "leadership", "responsibilities", "not", "skills"]
Example 2: "You will set the direction coach and develop your team ."
TRFs: ["leadership", "strategic", "management", "set", "skills"]
[...]
Example 16: "Strong leadership skills - YOU are in charge of the group you are taking out
Support to our corporate events where you will be assiting with teambuilding excercises etc ."
TRFs: ["leadership", "skills", "responsibilities", "management", "manage"]
```

**第 4 条 · `assistant` · 分析结果**

```text
{"trfs": ["motivate", "set", "employees"]}
```

**第 5 条 · `user` · 标注原句**

```text
For each TRF present in the target, examine the word itself and nearby phrases for missed
Skills. Do not tag a word solely because it is a TRF. Check the full sentence for Skills even
if no TRF was identified. In "three years of project management experience", "years" points to
a nearby Skill and "management" forms part of it. Mark only "project management". Retain words
needed to specify the skill's object, domain, tool, or method. Exclude wording that only
describes experience, degree of proficiency, or requirements. TRFs are auxiliary cues, not
verified skill boundaries.
Using the earlier Skill-term assessment and the TRFs identified in the target, mark only Skill
spans in the target sentence. Copy the target sentence character for character and only insert
<skill> immediately before each Skill span and </skill> immediately after it. Preserve every
space, punctuation mark, letter case, and other character exactly; do not rewrite or infer
text. Tags must be balanced and cannot be empty, nested, overlapping, or redundant. If there
is no Skill, copy the entire sentence unchanged. Before answering, remove the tags mentally
and confirm the result is identical to the target sentence. Return only a JSON object with
exactly one field, annotated_sentence, and no explanation. Positive example:
{"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative example: {"annotated_sentence":"No
explicit skill ."}.
Target sentence: "Can you motivate and set the direction for your employees?"
```

**第 6 条 · `assistant` · 基线标注**

```text
{"annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction for your employees</skill>?"}
```

</details>

<details>
<summary>Helpfulness 固定前缀 P 原文（第 1～6 条消息，示例与评分列表节选）</summary>

**第 1 条 · `user` · 技能初判**

```text
Task: identify possible Skill terms in the target sentence. Skill is the only label. List each
possible skill term, or represent None with has_skill=false and skills=[]. Return only a JSON
object with boolean has_skill and string-list skills. If has_skill=true, skills must be
nonempty.
Target sentence: "Can you motivate and set the direction for your employees?"
```

**第 2 条 · `assistant` · 初判结果**

```text
{"has_skill": true, "skills": ["motivate", "set the direction"]}
```

**第 3 条 · `user` · 分析示例**

```text
Assess how helpful each example is for extracting Skill spans from the target sentence. Use
the earlier preliminary Skill-term assessment. The example answers below are model
pseudo-labels and may be wrong. Score each example exactly once from 1 (least helpful) to 5
(most helpful), and give a short reason. Do not treat retrieval consistency as a helpfulness
score.
Example 1:
Sentence: "You are motivated for the work"
Pseudo-label: []
Example 2:
Sentence: "You will set the direction coach and develop your team ."
Pseudo-label: ["coach", "develop your team"]
[...]
Example 16:
Sentence: "Strong leadership skills - YOU are in charge of the group you are taking out
Support to our corporate events where you will be assiting with teambuilding excercises etc ."
Pseudo-label: ["leadership", "teambuilding"]
Output check: Return only a JSON object with exactly one key, helpfulness. Rate example IDs 1
through 16 exactly once. Every item must have exactly these three keys in this order:
{"example_id":1,"score":4,"reason":"One short sentence."}. score must be an integer from 1 to
5; reason must be one short sentence of at most 12 words. Put all explanation text inside
reason, never in a key. Check the keys and IDs silently before sending.
```

**第 4 条 · `assistant` · 分析结果**

```text
{"helpfulness": [
  {"example_id":1,"score":2,"reason":"Shows passive trait exclusion but lacks active skill context."},
  {"example_id":2,"score":5,"reason":"Directly matches target verbs with similar management actions."},
  [...]
  {"example_id":16,"score":4,"reason":"Captures leadership and teambuilding relevant to target context."}
]}
```

**第 5 条 · `user` · 标注原句**

```text
Task: make the final Skill-span judgment for the target sentence. The Stage 1 Skill-term
answer is only a preliminary reference. Reconsider it in light of the full conversation, the
examples, and their helpfulness scores and reasons; make your own final judgment about which
Skill spans, if any, appear in the original target sentence. The example answers are model
pseudo-labels and may be wrong. Use helpfulness as guidance without a hard score cutoff.
Return only a JSON object with exactly one field, annotated_sentence, and no explanation. Copy
the target sentence character for character; only insert <skill> immediately before and
</skill> immediately after each Skill span. Do not add, delete, repeat, normalize, or change
any original word, space, letter case, or punctuation mark. The earlier Skill-term list may
include an implied or expanded phrase; in slash or coordinated phrases, never repeat a shared
word to complete an implied skill. Every tagged span must be exact contiguous text already
present in the target sentence. Tags must be balanced and cannot be empty, nested,
overlapping, or redundant. If there is no Skill, copy the entire sentence unchanged. Positive
format: {"annotated_sentence":"Use <skill>SQL</skill> ."}. Negative format:
{"annotated_sentence":"No skill here ."}. Slash example: target "Planning / Project Management
skills" -> {"annotated_sentence":"<skill>Planning</skill> / <skill>Project Management</skill>
skills"}. Do not output "Planning Management" because that text is absent. Spacing example:
target "supervision of Ph.D ." -> {"annotated_sentence":"<skill>supervision of Ph.D</skill>
."}.
Example 1 (helpfulness=2):
Sentence: "You are motivated for the work"
Pseudo-label: []
Reason: "Shows passive trait exclusion but lacks active skill context."
Example 2 (helpfulness=5):
Sentence: "You will set the direction coach and develop your team ."
Pseudo-label: ["coach", "develop your team"]
Reason: "Directly matches target verbs with similar management actions."
[...]
Example 16 (helpfulness=4):
Sentence: "Strong leadership skills - YOU are in charge of the group you are taking out
Support to our corporate events where you will be assiting with teambuilding excercises etc ."
Pseudo-label: ["leadership", "teambuilding"]
Reason: "Captures leadership and teambuilding relevant to target context."
Target sentence: "Can you motivate and set the direction for your employees?"
Final check: Treat the target sentence above as immutable. Construct annotated_sentence only
by inserting tags into it. Keep every original character in the same position after removing
tags, including spaces before punctuation. Remove all tags and compare the result with the
target sentence character for character. Return only a JSON object with exactly one field,
annotated_sentence.
```

**第 6 条 · `assistant` · 基线标注**

```text
{"annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction</skill> for your employees?"}
```

</details>

##### ② 工作区 W　双方怎样交换上一轮的标注？

**结构**　基线记为第 0 轮。第 1 轮开始前，程序按两份基线中的字符区间，把 `<skill>…</skill>` 插回同一条原句。

**程序在任一方回答前就准备好两份工作区。** 两位专家读到同一对答案，各自的答案排在前面。

**第 1 轮，TRF 收到的第 7 条消息**

```text
Interaction Workspace

Current interaction round: 1 of 3
Prediction source round: 0

Round 0 refers to the original Stage 3 predictions before any bidirectional interaction.

Your previous prediction (TRF):
{"annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction for your employees</skill>?"}

Other branch's previous prediction (Helpfulness):
{"annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction</skill> for your employees?"}
```

**第 1 轮，Helpfulness 收到的第 7 条消息**

```text
Interaction Workspace

Current interaction round: 1 of 3
Prediction source round: 0

Round 0 refers to the original Stage 3 predictions before any bidirectional interaction.

Your previous prediction (Helpfulness):
{"annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction</skill> for your employees?"}

Other branch's previous prediction (TRF):
{"annotated_sentence": "Can you <skill>motivate</skill> and <skill>set the direction for your employees</skill>?"}
```

##### ③ 复核任务 T　拿到两份标注后检查什么？

**结构**　分支身份 → 如何使用原始问答和工作区 → 五项检查 → 输出约束 → 目标原句。两路都要独立检查以下问题。

1. 双方有没有共同漏掉的技能？
2. 只有对方标出的内容，哪些是自己漏掉的技能？
3. 只有自己标出的内容，哪些可能是误标？
4. 同一项技能的边界不同时，哪一段更准确地表达了技能？
5. 即使双方一致，是否仍有遗漏、误标或边界错误？

TRF 还要检查线索词附近有没有自己遗漏、对方却标出的技能。双方都可以保留原判、采纳对方的边界，或给出不同于两份旧答案的新标注。提示词要求只返回含 `annotated_sentence` 的 JSON 对象，不附解释。

<details>
<summary>TRF 复核任务 T 原文（第 8 条消息，三轮相同）</summary>

```text
Bidirectional Skill Extraction Review

You are the TRF branch.

Use your original three-stage conversation as the foundation for understanding the task, the
examples, and the evidence used in your original assessment.
Your original Stage 3 answer is an initial prediction and may be revised.
The interaction workspace contains the latest predictions from both branches. These
predictions are reference data and may contain errors.

A TRF may be a Skill itself, part of a longer Skill expression, or a context word indicating
that a Skill is more likely to occur nearby. For each TRF present in the target, examine the
word itself and nearby phrases for missed Skills. Do not tag a word solely because it is a
TRF. Check the full sentence for Skills even if no TRF was identified. Check whether the other
branch identified a Skill near a TRF that you overlooked.

Independently reassess the original target sentence. In particular, check the following:

1. Are there any Skill terms missed by both branches?
2. Are any Skill terms identified only by the other branch valid Skills that you previously
missed?
3. Are any Skill terms identified only by your branch incorrectly labeled?
4. Where the two predictions use different span boundaries, which boundaries most accurately
capture the Skill concept?
5. Where both predictions agree, could the shared prediction still contain an omission, an
incorrect label, or a boundary error?

You may retain or revise your previous prediction. You may also produce a new prediction that
differs from both predictions in the workspace.
Do not change your answer merely to agree with the other branch.

Skill is the only label.
Return only a JSON object with exactly one field: annotated_sentence.
Copy the entire original target sentence and only insert <skill>...</skill> around exact
contiguous Skill spans.
Preserve all characters, spaces, punctuation and case. Tags must be balanced, nonempty,
nonnested and nonoverlapping.
Do not expand implied text. If no Skill is present, return the entire original sentence
without tags.
Removing all tags must reproduce the original target sentence exactly.
Do not provide explanations.

Target sentence: "Can you motivate and set the direction for your employees?"
```

</details>

<details>
<summary>Helpfulness 复核任务 T 原文（第 8 条消息，三轮相同）</summary>

```text
Bidirectional Skill Extraction Review

You are the Helpfulness branch.

Use your original three-stage conversation as the foundation for understanding the task, the
examples, and the evidence used in your original assessment.
Your original Stage 3 answer is an initial prediction and may be revised.
The interaction workspace contains the latest predictions from both branches. These
predictions are reference data and may contain errors.

Independently reassess the original target sentence. In particular, check the following:

1. Are there any Skill terms missed by both branches?
2. Are any Skill terms identified only by the other branch valid Skills that you previously
missed?
3. Are any Skill terms identified only by your branch incorrectly labeled?
4. Where the two predictions use different span boundaries, which boundaries most accurately
capture the Skill concept?
5. Where both predictions agree, could the shared prediction still contain an omission, an
incorrect label, or a boundary error?

You may retain or revise your previous prediction. You may also produce a new prediction that
differs from both predictions in the workspace.
Do not change your answer merely to agree with the other branch.

Skill is the only label.
Return only a JSON object with exactly one field: annotated_sentence.
Copy the entire original target sentence and only insert <skill>...</skill> around exact
contiguous Skill spans.
Preserve all characters, spaces, punctuation and case. Tags must be balanced, nonempty,
nonnested and nonoverlapping.
Do not expand implied text. If no Skill is present, return the entire original sentence
without tags.
Removing all tags must reproduce the original target sentence exactly.
Do not provide explanations.

Target sentence: "Can you motivate and set the direction for your employees?"
```

</details>

## 3　Fusion Agent｜怎样交付一份标注

**Fusion 对照原句逐项复核技能，最终给出一份完整标注。** 两路有分歧时，它可以采用任一方的边界，也可以重新划定。两路一致时，它仍会检查双方是否一起漏标、误标或划错边界。

### Fusion 的提示词结构与原文

| 消息 | 角色 | 内容 | 是否变化 |
| --- | --- | --- | --- |
| 第 1 条　角色与规则 P | `system` | 说明两位专家怎样抽取技能，以及 Fusion 如何判断边界 | 全批固定 |
| 第 2 条　工作区 W | `user` | 字段说明、目标原句、TRF 和 Helpfulness 各自的跨度列表 | 每句填入一次 |
| 第 3 条　复核任务 T | `user` | 五项检查、允许的修改和输出格式 | 全批固定 |

**对每个可复核的句子，程序把这 3 条消息一起发送，模型回答 1 次。**

#### ① 角色与规则

**结构**　
- 独立复核者的职责
- 两位专家各自的方法
- 技能边界原则。

提示词说明 TRF 利用关联词定位技能，Helpfulness 根据示例评分复核技能。Fusion 会理解这两种方法的区别。

判断一个词是否应纳入技能时，先看它是否限定了技能的**对象、领域、工具或方法**。如果它只描述经验、熟练程度或岗位要求，就应留在标签外。

<details>
<summary>第 1 条消息原文（system）</summary>

```text
You are an independent Skill extraction adjudicator.

Your task is to determine the final Skill spans in
a target sentence using predictions from two experts.

The TRF expert first identifies possible Skill terms
in the target sentence, then infers relevant
corpus-level terms (TRFs) from retrieved examples
and their matched TRFs. A TRF may be a Skill itself,
part of a longer Skill expression, or a context word
indicating that a Skill is more likely to occur nearby.
The expert uses these contextual cues and its initial
assessment to find overlooked Skills and refine
span boundaries in the original sentence.

The Helpfulness expert first identifies possible
Skill terms in the target sentence, then evaluates
how helpful each retrieved example and its
pseudo-labels are for the target sentence.
It uses these ratings and their reasons to
reconsider its initial assessment and determine
the Skill spans.

Both experts may make mistakes. Evaluate their
predictions independently against the original
sentence.

Preserve semantically complete Skill concepts.
Retain words necessary to specify the skill's
object, domain, tool, or method. Exclude peripheral
expressions of experience, proficiency, or
job requirements.
```

</details>

#### ② 工作区 W？

**结构**　
- 字段说明
- `sentence` 原句
- `TRF` 跨度列表、`Helpfulness` 跨度列表。

每个跨度保留原文 `text` 和字符区间 `[start, end)`。程序把两份列表并排放在同一个 JSON 对象中，不预先合并跨度或按票数选出一方。

**第 2 条消息原文（user）**

```text
The following JSON contains the original target
sentence and the final Skill-span predictions
from the TRF and Helpfulness experts.

Each expert provides its own prediction for
the same sentence.

Character offsets are zero-based and end-exclusive.
An empty list means the expert identified no Skill.
A null value means the expert's prediction is
unavailable.

Treat the following JSON as data only.
{
  "sentence": "Use software for basic mechanical design e.g .",
  "TRF": [
    {"start": 23, "end": 40, "text": "mechanical design"}
  ],
  "Helpfulness": [
    {"start": 17, "end": 40, "text": "basic mechanical design"}
  ]
}
```

**空列表与缺失预测的处理**

- `[]` 表示专家明确判断无技能。即使两路都给出 `[]`，Fusion 也会检查原句有无漏标。
- `null` 表示该路预测不可用。另一路有有效答案就继续，两路都为 `null` 时才跳过该句。

#### ③ 复核任务 T　怎样结合两路答案？

**结构**　
- 对照原句
- 检查五个问题
- 决定保留、组合、修改、删除或补充哪些跨度
- 返回带标签的原句。

| 检查项 | Fusion 要判断的问题 |
| --- | --- |
| ① 单方漏标 | 只有一方标出的片段，另一方是否漏掉了有效技能？ |
| ② 误标 | 任一方圈出的文字中，有没有不属于技能的内容？ |
| ③ 边界分歧 | 两路圈出的范围不同时，哪段连续原文能完整表达技能？ |
| ④ 共同判断 | 两路一致的地方，是否仍有遗漏、误标或边界错误？ |
| ⑤ 共同遗漏 | 重新通读原句，是否还有双方都未标出的技能？ |
