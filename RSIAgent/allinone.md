# 通用 Skill 与任务具体执行的论文核对

核对日期：2026-10-14。问题是：Skill 是否可以像类一样保存通用方法，由执行器结合当前任务、软件和观察生成具体执行步骤。论文支持这种设计；PolySkill 直接使用抽象类与具体子类，SCAFFOLD 使用参数化技能和运行时绑定，MMG2Skill 则让策略同时依赖任务、轨迹与技能。不同论文的具体机制不能混称为同一个类实例化模块。

## 全部接口检索结果

查询：`GUI agent reusable skill`；年份：2024–2026；每源最多 2 条。
per-source hits: arxiv=2, dblp=0, open_alex=2, openreview=0, semantic_scholar=0, crossref=2。
unique papers: 4 (2 cross-source duplicate records merged)。未启用过滤。

| 排名 | 论文 | 年份 | 来源或出版物 | 接口引用数 | 相关分数 | 检索来源 |
|---|---|---|---|---|---|---|
| 1 | [Reflect, Revise, Reuse: Training-Free Skill Evolution for GUI Agents](https://arxiv.org/abs/2609.17653) | 2026 | arXiv | 0 | 3 | OpenAlex、arXiv |
| 2 | [Work2Skill: Capturing Human GUI Experience for Reusable Agent Skill Induction](https://arxiv.org/abs/2610.12984) | 2026 | arXiv | 0 | 3 | OpenAlex、arXiv |
| 3 | [Morphowiki: reusable agent-skill infrastructure for morphology-centered vocabulary knowledge construction](https://doi.org/10.1016/j.softx.2026.103114) | 2026 | SoftwareX | 0 | 3 | Crossref |
| 4 | [From Experience to Skill: Multi-Agent Generative Engine Optimization via Reusable Strategy Learning](https://doi.org/10.18653/v1/2026.findings-acl.2149) | 2026 | Findings of ACL 2026 | 0 | 3 | Crossref |

引用数来自本次接口输出，0 不能据此解释为不存在引用。第 3、4 项只是词面检索命中，没有用来支持 GUI 技能实例化结论。

## 补充检索与原文核对

以下均由在线检索定位并核对论文原文，不是未验证的模型回忆。

| 论文 | 年份 | 核对内容 |
|---|---|---|
| [PolySkill: Learning Generalizable Skills Through Polymorphic Abstraction](https://arxiv.org/html/2510.15863v2) | 2025，ICLR 2026 | 第 3.2–3.3 节：抽象领域类定义方法接口，网站子类实现具体动作；组合方法无需为每个网站重写。 |
| [SCAFFOLD: Self-Improving Web Agents via Recursive Parametric Skill Abstraction](https://arxiv.org/html/2609.05511v1) | 2026 | 第 3.1、3.3 节：Skill 含类型化参数、前提、程序体和后置条件；语义对象引用在运行时绑定。 |
| [MMG2Skill: Can Agents Distill In-the-Wild Guides into Self-Evolving Skills?](https://arxiv.org/html/2606.01993v1) | 2026 | 第 3.2 节：动作策略同时以当前任务、最近历史和 Skill 为条件；修改技能与执行技能属于不同阶段。 |
| [Skill-V: Verifiable Self-Evolving Skill Library for Interactive Agents](https://arxiv.org/html/2610.11781v1) | 2026 | 第 3.4 节：候选检索与适用性判断分开；附录 E.1 的适用性不要求前提已经在当前时刻满足。实验环境是 ALFWorld、WebShop，不能直接当作桌面 GUI 的效果证据。 |

EvoSkill-GUI 的第 3.2–3.4 节还包含输入槽、执行时修订与相关任务复用；Work2Skill 的第 3 节要求抽象演示的具体输入，同时保留程序规则、步骤依赖与完成检查。它们支持可复用方法和任务细节分离，但不等于每个框架都有显式类与对象结构。

## 模型知识补充

未加入仅凭记忆、未经在线核实的额外论文。

## Overview

接口检索得到 4 个唯一结果，另有 4 篇针对问题的原文补查。最直接的证据是 PolySkill 和 SCAFFOLD。用户的类与对象比喻适合表达通用方法到具体执行的关系；技术上还应区分抽象接口、环境实现和一次带参数的调用。

## Trends

本次相关原文展示了程序化多态接口、参数化执行、自然语言程序上下文和执行反馈修订等并行路线。这是小范围机制核对，不能据此推断整个领域的年度趋势或主流程度。

## Key themes

- 抽象与具体实现分离：PolySkill。
- 参数与运行时对象绑定：SCAFFOLD。
- 任务和观察共同决定执行：MMG2Skill、EvoSkill-GUI。
- 抽象任务细节并保留可操作方法：Work2Skill。
- 检索相关性和适用性分离：Skill-V。

## Keywords frequency

按全部 8 个标题的英文词语计数；仅用于描述本次小样本。单复数和 skill 词缀统一。

| 词语 | 标题数 |
|---|---|
| Skill | 8 |
| Agent | 7 |
| Reusable | 3 |
| GUI | 2 |
| Abstraction | 2 |

## Most cited by accepted paper

接口输出未提供可用于比较的已录用论文引用数据，因此不做最被引排名。会议或期刊字段不应替代引用数。

## Most cited by first author

同样缺少可比较的引用数据，不按作者排名，也不把接口返回的 0 当成可靠的引用统计。

## Recommendations for reading

1. PolySkill：最直接对应抽象类、具体实现与组合复用。
2. SCAFFOLD：查看参数绑定、当前对象定位和前后条件。
3. MMG2Skill：对照现有集成如何让 Actor 结合任务和轨迹使用 Skill。
4. Skill-V：了解相关候选与适用技能的区别。
5. Work2Skill：检查抽象时应保留什么、应去掉什么。

## 对 T077 的推论

以下是基于论文机制和已有 T077 核对的工程判断，不是论文对 T077 的实验结论。

`self-verification` 无需预先写明本次文件名、页码或具体比例。应先检查 Actor 能否将其通用步骤具体化为：与本次 PDF 和邮件逐项对照，检查当前图表类别、颜色、比例和重复事件表述。任务信息绑定属于正常使用，不应自动计为进化。

如果 Skill 已给出足够方法而执行器没有落实，问题可能在任务具体化或执行；如果只有泛泛的检查要求，没有帮助执行器决定如何检查，则可能是程序知识缺口。仅凭缺少任务专属措辞，不能判定 Skill 不适用；同样，也不能因它足够通用就判定它有效。需要实际执行证据区分两者。

## 检索接口失败原文

以下错误由检索脚本返回。原文核对通过独立网页访问完成，没有把这些失败接口当作已成功查询。

```text
[dblp] Error on query 'GUI agent reusable skill': Expecting value: line 1 column 1 (char 0)
[openreview] Error on query 'GUI agent reusable skill': {'name': 'Error', 'message': 'Invalid username or password (2026-10-14-7034667)', 'status': 400, 'details': {'reqId': '2026-10-14-7034667'}}
[semantic_scholar] Error on query 'GUI agent reusable skill': 429 Client Error:  for url: https://api.semanticscholar.org/graph/v1/paper/search?query=GUI+agent+reusable+skill&offset=0&limit=2&fields=title%2Cauthors%2Cyear%2Cabstract%2CcitationCount%2Curl%2Cvenue%2CpublicationDate%2CexternalIds&year=2024-2026
```
