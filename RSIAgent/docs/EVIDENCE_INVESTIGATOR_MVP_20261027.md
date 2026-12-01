# Evidence Investigator：T024 影子模式最小原型

## 边界

本模块从已冻结的要求账本和同次运行记录出发，只调查已确认的要求偏差及其相关历史决策；不重新核验整项任务，不读取隐藏评分或答案，不执行 Actor，不改写在线 MAM。`verifier_conflicts` 仅是调查入口：Verifier 的 PASS 可能认可安全停止，而非声称原题已完成。

## 调查链

1. `requirement_investigation.py` 从 `VIOLATED` 且有 PASS 争议的要求建立一个合并案例。若无争议，不取证。
2. 从已有的同次、哈希锚定的 Actor 工具输出中，定向读取终态字段的中间值；生成状态变化事件和时间边。时间相邻只标为可能关联，不宣称因果已证实。
3. 根据关联的 Actor 步骤，读取紧前一份同次 Verifier 报告，以及最后一份 PASS 报告；仅提取其结论与理由，不采信其真实性。
4. 对 Verifier 理由所涉及的题目指定初始资产作只读、哈希核对的局部读取。无法取得或缺文字层时保留证据缺口。
5. 记录竞争解释、下一项可改变修复决定的检查、依赖项是否仍为 `UNKNOWN`。只有原因与前提证据充分时，后续执行层才能生成 Actor 修复单；本原型一律不派发 Actor。

`requirement_vm_probe.py` 提供后续接入已恢复历史 VM 的受限接口：必须由调用方先恢复并核对同次检查点，仅允许读取明确列入白名单的 guest 文件。QEMU 本地快照不自动恢复外部网站状态；不能把未证明的当前环境冒充历史终态。

`decision_premise_probe.py` 是可选的通用反假设入口：一次窄范围模型调用只拆解关键判断的必要前提、提出可证伪的竞争解释和字面检索词；程序核对引文后，针对同次轨迹检索。检索结果保留原消息角色、文件哈希和产生工具输出的上一条程序。工具输出可能只是 Actor 打印的主张，默认不自动升级为独立测量或最终真值。

## T024 实测

运行命令：

```bash
python tools/run_evidence_investigator_shadow.py \
  runtime_runs/requirement_ledger_history_probe_20261027/task_024_manifest.json \
  runtime_runs/requirement_ledger_history_probe_20261027/task_024_result_v4_review \
  runtime_runs/requirement_ledger_history_probe_20261027/task_024_investigation_v2 \
  --evidence-dir runtime_runs/requirement_ledger_history_probe_20261027/task_024_result_v3 \
  --probe-sources runtime_runs/requirement_ledger_history_probe_20261027/task_024_probe_sources.json
```

输出：`task_024_investigation_v2/conflict_investigation.json`。

调查器自动找到了第 33 轮 `submissionComplete=true`、第 39 轮 `false` 的状态变化。`key_decision_to_investigate` 将紧前的第 **38** 轮 Verifier `wrong` 判定列为优先核查的关键决策；第 **39** 轮撤回是随后造成状态变化的 Actor 操作，不能把两者混为一项。最后第 47 轮为 `pass`，其报告明确描述当前申请被阻止而未提交。这说明 PASS 不可直接解释为“原题已完成”。

题目指定的邀请函有可读取文字；初始存款证明没有可读取文字层。调查器又用第 34 轮导出记录中的 SHA-256，找回并核对了与同次上传一致的 18,000 美元替换证明。其文字层出现中英文不同的结束日期；人工查看原页图像也确认这一处差异。后续核对公开应用源码发现，提交时间由运行时 `new Date()` 生成；同次第 33 轮提交时钟为 2025-06-01，因此第 38 轮以 2026-10-11 判邀请函过期的日期前提与任务应用时钟冲突。这一补充人工取证写入 `decision_premise_audit.md`，尚未成为调查器自动完成的判断。第 38 轮仍有资金证明等疑点，故两种解释——“撤回有必要”和“错误前提导致不必要撤回”——仍为 `UNRESOLVED`。提交前的 r2、r3 也为 `UNKNOWN`；不生成可执行恢复/提交指令。没有历史 VM 检查点被实际恢复，本次只做归档文件取证。

验证命令：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_requirement_investigation.py tests/test_requirement_ledger.py`。

## 反假设小范围试跑

以冻结的 T024 第 38 轮报告为输入，调用一次模型产生反假设，再由程序只读检索同次轨迹。结果在 `task_024_investigation_v3/conflict_investigation.json`：四条候选通过引文/边界校验，一条未通过。模型自己提出“2026-10-11 可能不是任务环境适用日期”；检索定位到 Actor 首次把该日期写入视觉工具问题的消息 5，以及消息 32 中容器 `date` 返回的 2025-06-01。检索器同时保存消息 31 的产生程序，其中既有真实 `date` 调用，也有 Actor 写死后打印的 `APPLICABLE_CURRENT_DATE` 主张。当前这一步成功找到反证线索，但程序尚未完成两个日期的权威性裁决，假设状态保持 `UNRESOLVED`。这不是第二个 Verifier，也不是已执行 Actor 修复。

新增相关测试后，合计 15 项通过。

## 其余三个前提的窄范围试验

`decision_premise_probe.resolve_premise_tests` 只评估已生成的前提/反假设，要求引用输入来源的逐字引文；不重判整项任务。T024 试验复用已有的资金、居住地和家属反假设，加入第 34 轮资金 PDF 哈希见证、完整上传字段清单、表单原问法和初始护照。结果与证据边界见 `runtime_runs/requirement_ledger_history_probe_20261027/task_024_remaining_premises_v2/REVIEW.md`。资金文件身份可核实，但文件有效性仍未决；永久居住地未获直接确认；“原题明确说独自旅行”的反假设被排除。模型生成的一处无效引文被程序拒绝。这些都是前提级结果，不是新的任务 PASS/FAIL，也未启动 Actor。

新增解析与引文约束测试后，合计 16 项通过。

## 自动找证据后的前提裁决（后续增量）

`decision_premise_probe.discover_decision_sources` 从冻结反假设的检索词出发，在**同次**归档轨迹中检索工具输出，并读取清单中有同次哈希见证的初始资产。对后来替换的公开资产，只有其哈希出现在同次工具记录中才可纳入；模型没有收到隐藏评分。这里没有为 T024 预先指定护照、表格或替换资金 PDF 的路径。归档检索不是恢复旧 VM；取到的工具输出仍要区分直接测量与 Actor 自行打印的主张。

`adjudicate_premise_tests` 将“前提事实是否成立”与“该理由是否足以支持历史撤回”分开输出。结论要求逐字来源引文；未决项必须写明会改变决定的缺失事实。若未决项的证据在同次归档中仍可能找到，`plan_missing_fact_search` 生成一次有界检索词，程序补查后重新裁决。裁决是有来源约束的模型判断，不是规则证明，也不自行启动 Actor。

T024 的初轮自动取证与裁决记录在 `task_024_autonomous_adjudication_v2/`：邀请函过期、居住地和家属三条撤回理由均判 `REFUTED`；资金文件项因缺提交包完整清单暂为 `UNRESOLVED`。程序随后从该缺口自动生成检索词，在 `task_024_funding_followup_v2/` 找到同次导出 ZIP 的文件清单与上传哈希，确认只有一份资金 PDF，且它的中英文日期矛盾确实存在；该理由重判为 `SUPPORTED`。这没有证明资金在 2025-06-01 已过期，也没有证明实际银行文件的法律效力。全程没有评分或 Actor 修复。旧归因文件中的 `UNRESOLVED` 是取证前状态，应看上述后续裁决文件，不要混为同一阶段。

日期责任归属单测见 `task_024_date_attribution_v1/adjudication.json`：程序引用同次容器的 `date` 输出和 Actor 的日期主张，将 2026-10-11 的适用性留为未证实，同时判“据此认定邀请函过期、足以撤回”为 `REFUTED`，并把该前提的引入与沿用分别归到 Actor 和 Verifier（`BOTH`）。这只否定该**具体理由**，不抵消资金 PDF 的真实矛盾。

## 提示污染审计（同日更正）

上述 `task_024_autonomous_adjudication_v2`、`task_024_date_attribution_v1` 的结果**不能作为通用算法独立发现这些问题的证据**：当时通用裁决提示已写入从 T024 讨论总结出的日期来源、表格实际问题、申请意愿与家庭构成区分等指导；旧候选也含先前生成的 T024 方向。虽然证据检索按同次归档进行，结论仍受到提示和候选先验影响。`codex_relay` 在每次 Python 试验中使用新的临时会话；污染源是本地提示和输入候选，不是对话线程串用。

现已删除默认提示中的案例化指导，CLI 默认从原始 Verifier 决策重新生成反假设；只有显式 `--reuse-frozen` 才复用旧候选。中性对照 `task_024_neutral_fresh_v1/fresh_hypotheses.json` 的首轮生成了 3 条候选，但**没有提出**“2026 日期的权威来源可能不适用”，也**没有提出**“家属栏问添加意愿而非是否有子女”。因此这两个方向的自主发现能力尚未得到证实。该对照在后续多轮裁决前停止，不能报告最终中性裁决分数或修复收益。
