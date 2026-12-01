# 任务运行监督与失败案例沉淀

## 当前实现

- 运行中的 Manager/角色进度和动作证据会进入统一监督事件流；每个完成 Auditor 的轮次再将 Manager 计划、Executor 输出、Auditor 报告、子任务评分和动作证据关联成案例索引。
- Codex Relay 开启时，任务开始前由独立 `score_predictor` 角色只根据原始任务说明预测可能影响得分的结果；官方评分定义、分数、截图、历史运行和对话都不进入预测。预测项写入 `<run>/score_expectation.json`，并只注入 Manager 提示。
- Manager 的每轮计划需要将当前子任务关联到零个或多个预测项 ID，并标记 `observation`、`preparation`、`score_bearing_attempt`、`verification`、`save` 或 `other`。监督器会把关联和阶段写入轮次索引。
- Codex Relay 开启时，额外调用隔离的 `task_supervisor` 角色。它负责证据归因、提出继续/复核/停止建议，并可写 Candidate Skill 草案；它不执行 GUI 动作，也收不到数字 `benchmark_score` 或 evaluator 分项。若某个被 Manager 标记的预测结果尝试后总分没有增长，监督器只向它提供“未观察到进展”的布尔触发信号。
- 未见预期分数增长会触发最多 10 次监督器复核。每次复核都能看到原始任务目标、Manager 计划、动作证据、截图、Auditor 报告和子任务评分；后续轮次收到通用纠错提示和自己的先前判断，不能收到正确原因提示。模型给出带证据的根因与 Manager 修正建议后可提前结束；该根因仍标为未独立验证。
- 每次失败都会生成可追溯 Failure Case，并记录归因类型：`skill_gap`、`framework_candidate`、`task_specific` 或 `insufficient_evidence`。只有 `skill_gap` 可以生成 Candidate Skill；草案必须标明适用角色、触发条件和至少两个操作步骤，否则不入候选队列。
- 监督器按根因选择反馈对象。目标绑定或计划错误回到 Manager；有证据支持的定位/动作问题可直接反馈给 Executor/动作判断器。Auditor 漏审或误判时，监督器自己用原目标、动作和截图作独立审核，不再把同一份证据反复派回 Auditor；证据不足时再判断应让 Executor 补证据还是 Manager 重规划。
- 监督器的独立审核结论可覆盖内部子任务评分器对当前小步骤的结论，并写入语义游标；这只修正内部步骤状态，不改变官方 benchmark 分数。Manager 下一轮会收到原评分和监督器纠正后的结论来源，监督器还会检查后续计划与动作是否落实反馈。
- Harness 会记录监督反馈的来源轮、目标轮和接收角色。目标轮结束后，监督器再记录反馈是否被采纳、是否出现可见进展；只把反馈写进提示不算采纳。
- 没有 Codex Relay 时仍会记录轮次证据和失败案例，但不会生成模型归因或 Skill 步骤。
- 停止条件是本地可追溯的：相同 Manager 计划连续 3 轮失败；或者 Codex 给出高置信度 STOP，且相同计划已连续至少 2 轮明确失败。单轮失败只进入复核与案例存档。
- Candidate Skill 放在隔离目录，状态为待回放；当前不会写入 `default_skill_library.json`。框架问题也不会由单个任务直接确认。

## 产物

- 单次运行轮次索引：`<run>/supervision/round_evidence_index.jsonl`
- 单次运行监督事件：`<run>/supervision/events.jsonl`
- 失败案例：`<run>/supervision/failure_cases/round_NNN.json`
- 隔离 Candidate Skill：`<run>/supervision/candidate_skills/<task>_round_NNN.json`
- 跨任务案例登记表：`<experiment-root>/skill_evolution/failure_cases.jsonl`
- 跨任务框架补丁候选：`<experiment-root>/skill_evolution/framework_candidate_patches.jsonl`
- 原始截图、动作、角色提示和评分文件仍保存在原日志位置；索引通过路径引用它们，不向 Manager 或监督器提供数字官方分数或 evaluator 分项。

## 尚未实现

- 监督器在完整轮次审核后调用，不会在 Executor 的每一次点击之间调用。
- 若 Manager 未输出有效的预测项 ID 或阶段标记，该轮会记录为未关联，不能触发预测得分进展复核。
- 监督器早停依据是模型自报“已找到根因”且提供证据引用与 Manager 修正建议；宿主不会独立判断该诊断是否正确。
- 跨任务框架候选按模型提供的稳定 key 和不同 task ID 计数；达到两个任务只表示进入待回放/复核队列，不代表已确认框架缺陷。
- Candidate Skill 尚无历史轨迹回放器和自动晋级流程；所有草案都保持隔离，`validation.status` 为 `not_run`。
