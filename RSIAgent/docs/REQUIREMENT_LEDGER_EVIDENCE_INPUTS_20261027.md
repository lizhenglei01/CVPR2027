# Requirement Ledger 四类证据输入（影子模式）

账本现在接收：原题与任务指定文字、任务初始资产、同次运行的执行记录、最终交付物或终态快照。`run_requirement_ledger_shadow.py` 仍只读，不修改 Actor、Verifier 或在线 MAM；不读取官方评分、隐藏参考或其他运行。

## 输入及信任边界

| manifest 字段 | 作用 | 进入完成判定的条件 |
|---|---|---|
| `run`、`run_id` | 锁定同次运行，从 Actor 开头恢复原题 | 运行目录与 ID 一致 |
| `sources`、`task_images` | 原题明确指定的文字和图片 | 指定语句能在原题找到，路径和哈希被记录 |
| `initial_assets` | 任务开始时的 PDF、文档等事实材料 | 文件哈希与同次运行工具输出中的哈希见证一致，并有归档证明；本身不是最终成品 |
| `run_observations` | 关键动作、工具输出、Verifier 结论 | 必须来自该运行内的迭代记录、带文件 SHA-256 和原文锚点；普通历史只产生核查线索 |
| `artifacts` | 同次运行最终交付文件 | 原始提交身份和哈希确认，检查范围足以覆盖具体要求 |
| `terminal_states` | 独立保存的最终状态 JSON | 同次运行、哈希及终态归属确认 |

最后一次迭代中的 Verifier **直接工具输出**可以作为终态证据：必须指定状态字段、原文锚点、来源哈希及读取该状态的工具命令锚点；账本检查该字段的最后一次成功工具读取。Actor 自述、Verifier 的 PASS、先前的成功操作均不能单独证明最终完成。局部终态可证明具体违反；要据此宣布整个任务满足，还需单独确认覆盖范围。

## 输出

`requirement_ledger.json` 保存要求来源、AND/OR/条件/依赖关系、每项 `SATISFIED`／`VIOLATED`／`UNKNOWN`、证据绑定和独立的覆盖状态。`artifact_readings.json`、`initial_asset_readings.json`、`run_observations.json` 保存来源与哈希。`evidence_review.json` 另列可复查的操作线索、具体步骤假设，以及“Verifier PASS 与已确认违反冲突”的记录。步骤假设默认保留为待核查，不当作因果结论。账本不输出官方扣分权重。

## T024 小范围验证

输入同次运行的三份初始 PDF、六处历史记录和最后的浏览器状态。逐项复核模型同时接收原题原文及要求来源引用。账本把“申请填完”和“最终提交”标为 `VIOLATED`，将 Actor 第 39 步的撤回及删除部分已提交问卷列为步骤假设，并指出第 47 步 Verifier PASS 与两项违例冲突。“仔细复核”和“确保没有问题”仍为 `UNKNOWN`；原题覆盖审计仍是 `UNKNOWN`，不能宣称任务账本已完整。测试目录：`runtime_runs/requirement_ledger_history_probe_20261027/task_024_result_v4_review/`。

验证命令：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_requirement_ledger.py`，10 项通过。

后续的只读决策回溯原型见 [EVIDENCE_INVESTIGATOR_MVP_20261027.md](EVIDENCE_INVESTIGATOR_MVP_20261027.md)。它从已冻结账本继续调查历史决策，不改变这里的三态判定或在线执行流程。
