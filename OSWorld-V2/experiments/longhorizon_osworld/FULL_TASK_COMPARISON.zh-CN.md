# 完整 Task080 对照运行方案

本方案只用于后续完整任务对照，不会自动启动。单目标结果、正式 Agent 结果和 ProgressGate 结果保持不变。

## 固定条件

- 任务：官方 OSWorld-V2 Task080；
- 模型：当前 DeepSeek Harness 配置的同一模型；
- 工具：GUI 工具；
- LongHorizon：官方 Manager、账本、子任务合同、Executor、Auditor 和完成门控；
- 总预算：500 步；
- 新运行目录：外置盘 `longhorizon_osworld_probe/runs/official_gui_500_full_task`；
- 不启用正式 Agent 的 ProgressGate、可靠输入和 Action Verification；
- 不覆盖 `official_gui_500_20260916_single_goal` 或其它历史目录。

## 启动前检查

1. 确认没有其它 OSWorld 任务正在使用同一个 VM；
2. 确认根分区和外置盘空间充足；
3. 确认 VM、任务资产和 API 余额可用；
4. 确认运行编号尚未存在；
5. 先执行入口的帮助/导入检查，不直接重复运行 smoke。

## 当前默认启动命令（短轮次验证）

```bash
cd /home/lzl/OSWorld-V2
PYTHONPATH=. .venv/bin/python \
  experiments/longhorizon_osworld/run_goal_task.py \
  --full-task \
  --task-id 080 \
  --agent-steps 30 \
  --max-rounds 2 \
  --run-id official_gui_short_sequence
```

当前禁止直接使用 500 步参数。只有在短轮次、多子任务和 100–180 步真实 GUI 验证连续稳定，
并完成同条件对照方案登记后，才允许单独人工批准一次 500 步运行；不得把 500 步命令放进
自动脚本或每次修改后的默认流程。

## 必须保留的结果

- 官方 Manager/Auditor 原始报告；
- 每轮任务账本和子任务合同；
- UI Agent 原始轨迹与截图；
- `metrics.json`、`score.json`、`artifact_verification.json`；
- Partial、Binary、调用次数、耗时、Token（无法取得时记为未知）；
- 首次真实修改、首次正确修改（无法从官方日志核验时记为未知）；
- 失败类别、恢复次数和恢复成功率。

## 解释边界

只有该完整任务运行完成且评分文件有效后，才能与单循环 Agent 和 ProgressGate 做同条件性能比较。现有单目标 500 步结果只能证明官方结构和适配链路，不代表完整 Task080 性能。
