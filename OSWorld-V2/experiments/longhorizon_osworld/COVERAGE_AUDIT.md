# 通用目标覆盖审计

覆盖审计解决的是“修复了一个最显眼对象，就误以为整页完成”的完整性问题。它不包含任何任务名称、固定坐标、对象数量或 evaluator 标准。

## 角色协议

Manager 为当前语义步骤声明：

- `COVERAGE_SCOPE_ID`：当前要整体检查的语义作用范围；
- `COVERAGE_OBJECT_TYPES`：需要枚举的对象类型；
- `COVERAGE_COMPLETION`：所有候选对象通过时才成立的完成条件；
- `COVERAGE_PRESERVE`：必须保持不变的通用约束。

Auditor 承担视觉 Coverage Scanner 职责。它只使用正式运行中允许看到的截图、局部图和动作证据，输出 `COVERAGE_CANDIDATES`。每个候选必须有稳定语义 `id`/`fingerprint`、对象类型和 `PASS`、`FAIL` 或 `UNKNOWN` 状态。不能确认的对象必须为 `UNKNOWN`。

Executor 一次只修改一个 `FAIL` 候选。Executor episode 结束后，宿主将账本标记为需要重新扫描；旧的 PASS 不再具有完成效力。

## 完成门控

覆盖账本按以下条件释放当前语义步骤：

```text
candidate_set_stable
and all_candidates == PASS
and no UNKNOWN
and no FAIL
and rescan_required == false
```

候选集合至少需要连续两次扫描保持一致。新发现候选、候选消失、扫描不完整或视觉证据不足都会使当前步骤保持未完成。MCP/隐藏状态可以用于后台真值和离线分析，但不能填充正式运行的候选清单或完成状态。

账本文件是当前运行 workspace 下的 `coverage_contract.json` 和 `coverage_ledger.json`，用于审计和恢复，不作为任务专属知识库。
