# 官方 LongHorizon 结构的独立 OSWorld 适配实验

本目录是隔离实验，不属于当前 Agent 运行链路。

直接复用：

- `third_party/LongHorizon-Harness` 的 Manager；
- 官方任务账本和轮次状态；
- 官方子任务合同；
- 官方 GUI Executor/Auditor 编排；
- 官方完成门控和失败分类。

本目录只提供 OSWorld 环境与官方 `Environment`、`AgentAdapter` 协议之间的连接代码，不能称为重新实现 LongHorizon 插件。

`dsh_bridge_runner.py` 只负责安全传递提示词和补丁，并将官方 DeepSeek Harness
结果包装为官方解析器已支持的 `dsh.result` 记录；它不实现任何任务账本或审计决策。
每次运行还会生成 `metrics.json`。如果官方日志没有提供可核验的 Token usage，指标中明确记为未知，不做估算。

GUI-only 入口 `run_goal_task_gui_only.py` 的 Manager 反馈方式由 `--manager-feedback-mode` 控制，默认 `dual`，保留 Auditor 报告和监督器反馈两条通路；设为 `supervisor_only` 时，Manager 提示不包含独立的 Auditor 报告，监督器每轮综合 Auditor、Executor、子任务评分与分数进展后提供一份汇报。监督器诊断为 Executor/动作判断器或 Auditor 的问题时，Harness 会在再次调用 Manager 之前把纠正意见交给对应角色，重新执行或审核并重新评分；若仍未达成，会基于新证据再次诊断。诊断指向规划/目标绑定或证据不足时才交回 Manager。纠错循环受 `--max-rounds` 总轮数限制，不设连续失败次数自动停止。

Codex Replay 可用 `--replay-mode three_role` 启用三角色模式：模型调用归并为 Manager、Executor、Supervisor 三种逻辑角色；Executor 连续执行并自行读取动作后的截图，不再为每个动作额外调用 Action Verifier/Action Advice Supervisor；轮次结束后由 Supervisor 检查进度和结果。此模式关闭独立评分预测器、子任务评分器和最终汇总模型调用，官方任务评分仍保留。默认 `full` 不变。

```bash
.venv/bin/python experiments/longhorizon_osworld/run_goal_task_gui_only.py \
  --task-id 0a0faba3-5580-44df-965d-f562a99b291c --eval-version v1 --task-domain libreoffice_writer \
  --replay-mode three_role --agent-steps 10 --max-rounds 10
```

短测试的步骤上限复用隔离 DeepSeek Harness 副本中已有的步骤边界钩子；`OSWORLD_MAX_STEPS`
本身不是官方 DSH 的参数，因此不能单独限制模型步数。该钩子只用于分级 smoke 的安全边界，
不参与任务判断、恢复或评分。达到该边界时，桥接器会把 DSH 的预期非零退出转换为官方
LongHorizon 可继续审计的“不完整结果”，同时保留原始输出；其它非预期错误不应被静默转换。

验证顺序：

1. 先做导入和静态检查；
2. 再做 5～20 步接口 smoke；
3. 再做 30～60 步单目标闭环；
4. 再做 100～180 步；
5. 所有阶段稳定前禁止运行 500 步。

如果短测只是因为轮次上限结束，只有在同一个 VM 仍然存活、工作簿仍可读取时，才可以使用同一
`--run-id --resume` 续跑已有官方账本；VM 重启后不能仅凭账本恢复 GUI 工作簿状态。
更安全的做法是在同一次 VM 生命周期内预先把 `--max-rounds` 设到所需轮次。

续跑示例：

```bash
.venv/bin/python experiments/longhorizon_osworld/run_goal_task.py \
  --task-id 080 --full-task --agent-steps 60 --max-rounds 1 \
  --role-timeout 300 --run-id official_gui_full_task_60x3_stable_20260916 \
  --resume
```

`--resume` 只在权威工作簿存在时追加官方 Manager 轮次；若工作簿不存在会在调用模型前停止。
它不修改正式 Agent，也不覆盖原始 Task080 结果。

当前已完成的接口验证：

- 5 步单轮 smoke：Manager、GUI Executor、GUI Auditor 均成功返回；
- 30 步单轮闭环：四类官方角色回合均成功返回；
- 两次测试均只因 `max_rounds=1` 正常结束为未完成，没有接口或运行时错误。

这两次只证明适配链路，不代表业务子目标已经完成，也不替代后续 100～180 步真实 GUI 验证。

实验结果默认写入 `/mnt/docker_disk/tmp/data`，每次运行使用独立运行编号，不覆盖当前实验结果。可通过 `LONGHORIZON_OSWORLD_ROOT` 或入口脚本的 `--root` 显式覆盖默认目录。

当前阶段说明：30 步×3 轮已验证 B4 的失败恢复和完成锁定，但后续字段仍不稳定；100 步验证
出现后续 Executor 超时。因此当前只允许短轮次验证，禁止直接启动 500 步完整任务。
