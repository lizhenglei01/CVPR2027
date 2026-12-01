# Online-MAM 源码结合方案

整理日期：2026-10-11。本文保留源码检查与整体设计；Online MAM-V1 已实现最小接入，当前范围、命令与限制见 [MAM_V1.md](MAM_V1.md)。
仓库版本与评分样本快照见 `results/mam_design_20261011/source_inventory.json`
和 `results/mam_design_20261011/evolution_sample_snapshot.json`。

## 样本口径

- 只使用用户指定的 82 个任务，范围来自现有调度器的 `BENCHMARK_TASKS`。
- 在 `results/task_XXX` 和旧 `results/osworld_v2/task_XXX` 中选择历史最高有效官方评分。
- 最高分严格小于 0.8 的任务进入待诊断进化样本；恰好 0.8 不进入。
- 未评分单列，不能按 0 分当作能力失败。基础设施中断后得到的真实低分也需要归因审查。
- 本次快照为 37 个低分任务、16 个未评分任务、29 个最高分达到 0.8 的任务。
- 评分只负责离线选样。默认在线演化只接收执行与 Verifier 证据。
- 历史最高分用于选样，不作为相同预算基线；对照实验另冻结指定运行与预算。

## 已检查的项目与职责

用户最新确定的核心组合为 RSIAgent + GUI-HARVEST + MMG2Skill。
UI-Evol 与 Pi 为辅助参考；Memento-Skills、EvoSkill-GUI、MMSkills 保留为可选参考，
不作为第一版必装依赖。PILOT 暂不列为已核实的代码依赖。

| 项目 | 实际入口 | 建议复用 | 需要适配的边界 |
| --- | --- | --- | --- |
| RSIAgent | `core/loop.py`、`benchmarks/osworld/task.py` | Actor、Verifier、VM、轨迹与最终评分生命周期 | 新增在线演化控制器、持久执行状态和统一成本账本 |
| GUI-HARVEST | `gui_harvest/roles/analyst.py`、`roles/validator.py`、`campaign/adapters.py` | 证据引用验证、行为预测、框架指纹、离线 Harness 候选管理 | 默认是完整任务多次运行，Analyst 针对零分运行；不能直接替代部分低分诊断与在线门控 |
| MMG2Skill | `anything2skill/reviser/analyzer.py`、`refiner.py`、`skills_io.py` | ReviserAnalyzer、ReviserRefiner、Skill/Skills 表示及序列化 | 轨迹、观察、模型调用通过 Adapter 连接；不采用跨尝试重跑循环 |
| UI-Evol | `UI-Evol/src/retrace.py`、`critic.py` | 前后截图与动作关联、操作知识纠错 | 依赖自己的轨迹字段与 Azure 调用，只作为可选诊断参考 |
| Pi | `packages/agent/src/agent.ts`、`agent-loop.ts` | steer/followUp 消息队列、动作边界回调、会话持久化设计 | TypeScript 运行时，不替换 RSIAgent Python 执行器 |
| Memento-Skills | `core/skill/evolution/engine.py` | 单技能失败归因、隔离候选、检查、备份与部署失败回滚 | 依赖自己的 Skill schema、异步 LLM 和执行器；合成测试不等于 OSWorld GUI 回归 |
| EvoSkill-GUI | `src/mobile_world/skills/skill_manager.py`、`skill_retriever.py` | 技能元数据、plan/backup/recover、生成与轻量检索 | 当前控制器依赖 AndroidEnvClient，每次演化重新初始化任务，成功判据是 score > 0 |
| MMSkills | `mm_agents/skill_loader.py` | SKILL.md、按需图像、视觉状态卡 | 外部 task_id 到技能映射不采用；按当前目标和证据检索，避免写死题目 |

GUI-HARVEST、MMG2Skill、FIVE-UI-Evol、Pi 此次分别新克隆到
`/mnt/docker_disk/tmp/data/` 下的同名目录（Pi 目录名为 `pi`）。
其他项目原已在本地，保留其当前版本。RSIAgent 有本地运行修复，不能用上游覆盖。
Memento-Skills 与 RSIAgent 都有顶层 `core` 包，不应把两个仓库直接加入同一
进程的 PYTHONPATH。优先通过独立适配层或子进程交换结构化数据；少量移植代码需保留来源和许可证。

## 原模式兼容要求

- 所有新策略仅在显式选择 `--arm mam` 后启用；默认入口不改成 MAM。
- `baseline`、`rsi`、`both` 保留原执行路径、配置、终止与评分边界。
- 不替换原 Actor、Verifier、Curriculum、Memory 学习器；MAM 通过 Adapter 调用。
- 共享循环若需要增加参数，只加默认 None 的可选接口；未传入时不改变控制流。
- 原配置不用新增 MAM 字段也必须能够运行；不自动修改冻结 Memory、技能或评分器。
- MAM 候选、版本与演化日志写在该模式专属运行目录，不覆盖历史 RSI 结果。
- 不把新项目的依赖安装进原运行环境；需要隔离调用时单独建环境。
- 验收分别运行原模式兼容检查和 MAM 新行为检查，不能只证明 MAM 能运行。

## 核心代码复用映射

| 功能 | 已存在的源码符号 | 调用方式与缺口 |
| --- | --- | --- |
| GUI 执行与验证 | RSIAgent `core/loop.py::run_attempt()`、`run_with_resume()` | 复用；增加可选的结构化事件与暂停边界 |
| Memory 传输与版本基础 | RSIAgent `explore/commit.py::push_memory()`、`pull_memory()`、`explore/memory_hash.py::tree_sha256()` | 复用；在线候选的接纳与安装由 MAM 控制 |
| 轨迹分析 | MMG2Skill `ReviserAnalyzer.analyze(traj_path, instruction, result_dir, audit_dir)` | 用轨迹/观察 Adapter 与 VLM Adapter 调用；不提供 benchmark score |
| Skill 修订 | MMG2Skill `ReviserRefiner.refine(skills, root_cause, tutorial, instruction, history)` | 复用修订算法；设置 include_tutorial_in_refine=False 可省教程内容，传显式空 TutorialMaterial；此场景需验证效果 |
| Skill 提取与表示 | MMG2Skill `parser/skill_extractor.py::extract_skills()`、`parser/data_types.py::Skill/Skills/TutorialMaterial` | 复用已有教程提取；纯轨迹生成首个技能的输入适配仍需单独验证 |
| Skill 读写 | MMG2Skill `reviser/skills_io.py::load_skills_from_dir()`、`save_skills_to_dir()` | 仅写隔离候选目录；save 会先删除目标目录，不能用于直接覆盖活跃库 |
| 证据引用核验 | HARVEST `roles/analyst.py::locate_quote()`、`verify_finding()`、`analyse_bundle()` | 可复用引用机制；verify_finding 的零分约束须在独立在线 Adapter 中替换，不能伪造零分来调用 |
| Harness Engineer | HARVEST `roles/engineer_agent.py::EngineerWorkspace`、`run_api_engineer()`；`roles/engineer.py::validate_proposal()` | offline 候选工作区与权限限制可适配；第一版 online 暂不启用 |
| Gate 与候选账本 | HARVEST `roles/validator.py::soft_gate()`、`decide()`、`append_ledger()`；`campaign/flow.py::close_round()` | 原 decide 必须有 Search/Validation 分数，不直接用于默认在线模式；行为验收可复用，局部门控与共享推广分开 |
| 源码隔离与指纹 | HARVEST `campaign/adapters.py::HarnessAdapter`、`get_adapter()` | 新建 RSI Adapter，指纹覆盖实际行为源码和配置，避免把 results/cache/工具二进制整库复制 |
| VM 验证回滚 | RSIAgent `env/qemu_rollback.py::QemuRollbackTransaction.begin()/rollback()` | 在独立候选事务中适配；不是已有任务级持久 checkpoint |
| 在线注入参考 | Pi `Agent.subscribe()`、`steer()`、`followUp()`；loop 的 prepareNextTurn/finishTurn | 参考其边界语义，在 Python 原循环扩展；不引入另一个 Actor |
| 辅助纠错 | UI-Evol `Retrace.extract_process()`、`Critic.catch_crime()` | 按需替换轨迹与 LLM Adapter，不运行原 Pipeline/Benchmark Runner |

MMG2Skill 的 Analyzer 返回 RootCauseAnalysis（issues、what_worked、outcome_assessment 等），
不输出 Memory/Skill/Harness 的预算路由结论；此处仍由 MAM 决策层完成。
Refiner 在模型失败或解析失败时可能返回原 Skills，不能把“函数返回”算作演化成功。
其 ReviserRunner 把每次尝试交给 run_single_task，并给各次 max_steps，
因此不用于当前任务内的累计 500 步控制。

统一模型适配应保留 messages 多模态内容、角色隔离、模型配置、usage、错误与重试信息。
MMG2Skill 通过 vlm.chat(messages, max_tokens, temperature) 调用，适合注入适配器。
RSIAgent 现有 Relay/API 支持不代表已兼容所有开源模型；每个目标服务需分别验证。
HARVEST/UI-Evol 自带客户端不直接读取或替代原模式的模型配置。

## RSIAgent 中的真实接入点

### Actor 与 Verifier

`run_attempt()` 接受 instruction、vm、cfg、sink，并返回 LoopResult 和 history。
Program、Look、Done 是解析后的动作类型；一次 Program 可能包含多次 GUI 操作，
不能把 Actor 轮次或 Program 数直接当作 GUI 步数。

已有 `iter_hook` 只接收 `res.iters`，为真时结束为 `stalled_quiescent`，
缺少在线诊断需要的动作、trace、Verifier 报告及下一条观察。
已有 `verifier_failure_router` 可以在具体 FAIL 后路由 REVISE/EVOLVE，
但普通任务 runner 明确拒绝 `verifier_evolve_route`，防止退出后提前进入密封评分。
MAM 必须在任务最终结束前处理 EVOLVE，再进入原有最终评分流程。

最小新增一个可选的结构化事件/暂停回调，在动作结果落盘后、Verifier 报告返回后、
终止决定前调用。未配置时继续原路径，baseline/rsi 的默认行为不变。
暂停发生在完整动作与 Verifier 清理完成的边界，不能打断正在执行的 Program。

### 恢复与预算

`run_with_resume()` 已支持同一 VM 上换 Actor 上下文，传入剩余 iters/wall，
累计 iters、turns、programs_run 等，并保存到 resumeN 子目录。
它仅在 stalled 且预算足够时自动恢复，不是任意事件的 Online-MAM 控制器。
`runtime_state` 目前是内存字典，不能证明进程退出后可以恢复任务。

`core/self_evolving_loop.py` 的外层 RSI 演化调用 fresh_target_environment，
会创建新的目标环境；可参考其职责与事件结构，不直接复用这个循环来满足“保留当前任务”。

`AgentBudget` 的共享轮次上限可作为同一次进程内累计预算基础。
其 snapshot 是内存中的 result/history 引用，不是 VM 快照。
MAM 候选验证、失败尝试和回滚不返还预算；剩余预算不足时拒绝演化，按原生命周期结束并评分。
所有角色调用、GUI 操作和额外验证均入账，不在恢复后创建一份完整的新预算。

### Memory

`benchmarks/osworld/task.py --memory-dir` 读取宿主机冻结记忆快照，
经 `explore/commit.py::push_memory()` 复制到客机 `~/.memory`，不回写宿主机。
Actor 自行读取记忆，`_memory_revisit()` 只是提醒，并不检索或热更新记忆。

第一版复用记忆树、哈希和拷贝工具，但新增 MAM 专属版本目录。
先生成候选与证据引用，验证后安装当前任务的记忆副本，再用明确的变化说明恢复 Actor。
不能把原版冻结 Memory 直接改成共享可写目录。共享记忆推广需另经跨任务回归。

### Checkpoint

`env/qemu_rollback.py::QemuRollbackTransaction` 已通过 savevm/loadvm 实现
Verifier 操作后的 VM 回滚，覆盖客机磁盘、内存、进程与 GUI。
它会检查控制器和部分原有接口恢复，并删除该临时快照。

这可作为在线候选实验的事务基础，但它不是持久断点服务：
还需要保存 snapshot 标识、VM/容器身份、Actor/Verifier 状态、Memory/Skill 版本、
待发送观察与累计预算。恢复必须先校验环境身份并获取现场观察。
远端网页、邮箱、服务端写操作和宿主机副作用不随 QEMU 回滚，不能宣称完整事务隔离。
第一版优先实现同一存活 VM 上的暂停/恢复；进程级恢复只有通过现场恢复验证后才标记支持。

### 成本与反馈

现有 provider_counts 只统计成功调用的提供商次数，部分 API usage 写日志。
Codex Relay 分支未将 Token usage 汇总进 result，不能用调用次数代替 Token。
需在 LLM 传输边界记录 role、请求/成功/失败/重试、耗时和服务端 usage；
不返回 usage 时明确 unknown，估计值另列。

GUI 步数需要在实际 GUI 动作执行边界计数。现有任意 Python/Bash Program
不能可靠静态统计所有 GUI 动作，未覆盖的路径标记未知，并保留轮次和 Program 数。

Verifier Feedback 默认保持评分器在循环外。Evaluator Feedback 用单独实验配置与
权限边界，记录调用次数和污染风险。评估调用本身可能改变环境或依赖外部状态，
接入前验证能否在隔离环境运行；不把官方 GT 或评估器源码交给演化角色。

## 建议的 MAM 控制流程

```text
执行动作/得到 Verifier 证据
  -> Progress Monitor: 正常 / 停滞 / 错误 / 可疑终止
  -> Root Cause Analyzer: 证据、归因、置信度、缺失信息
  -> Budget-aware Router: Memory / Skill / Harness / 恢复环境 / 不演化
  -> 隔离候选生成
  -> Regression Gate
  -> 接受或拒绝候选，记录版本与成本
  -> 在当前任务状态上恢复 Actor，使用剩余预算
  -> 最终终止后执行原评分流程
```

模型没有返回、Relay 异常、加载中和重复轮询不能仅凭“轮次未更新”统一归因。
Monitor 联合动作结果、观察变化、可用的逐要求 Verifier 判断和传输状态。
屏幕不变只作为信号，不能单独否定后台下载、保存或其他有效工作。
路由需支持低置信度时补证据/拒绝演化，而非每次都强选一个分支。

候选首先局部激活。第一版 Gate 包含：结构与修改范围、证据可追溯性、适用性检查，
以及受限行为验证。候选产生 GUI 动作时应使用隔离分支或可确认恢复的事务。
拒绝候选要恢复候选版本及其可回滚副作用，但保留原先已完成工作和全部已消耗预算。
全局 Memory/Skill 推广还要在固定回归集验证；局部 Gate 不等于无负向迁移的证明。

HARVEST 的 Search/Validation 分数门不能直接用于默认在线模式。
可复用行为预测及证据检查，完整多任务分数门保留在 offline Harness 演化。
第一版 HarnessEvolution 只提供适配接口，返回 deferred，不自动修改运行中的源码。

## 最小修改范围（拟定，尚未执行）

| 文件/模块 | 拟修改内容 |
| --- | --- |
| 新增 `mam/` | Monitor、EvidenceAdapter、Analyzer、Router、Memory/Skill 候选、Gate、状态和账本 |
| `run_osworld.py` | 在原分支之外增加 mam，明确 online/offline 与固定任务清单 |
| `benchmarks/osworld/task.py` | 复用准备/VM/保存/最终评分，只在执行循环入口选择 MAM 控制器 |
| `core/loop.py` | 可选事件/暂停回调、必要的状态导出与恢复，默认关闭 |
| `llm/client.py` / Relay 适配 | 可选成本观察器，收集所有角色和重试成本 |
| VM/GUI 适配层 | 动作计数与候选试验的 checkpoint 生命周期，保留原默认路径 |

建议版本化技能以 SKILL.md 为入口，可附 plan、recover、成功判据、证据和图像。
检索按当前语义目标、应用、失败证据做轻量候选召回，再判断适用性；
不导入 task_id 答案映射，不用单张成功截图证明技能已泛化。

## 实施顺序与验收

1. 只记录 Monitor 事件与成本，不改策略；验证原 Actor/Verifier 输出与终止路径。
2. 增加 Memory 候选，局部 Gate 后同 VM 恢复；验证累计步数没有重置。
3. 接 Skill 包管理、检索、修复、版本回退，并建立固定回归案例。
4. 验证候选副作用隔离与恢复截图，再开放可信的 checkpoint/进程恢复。
5. 在 offline 模式适配 HARVEST；Harness online 接口在前两层有证据后启用。

针对新增行为做必要检查：baseline/rsi 回归、低分/未评分边界、预算不重置、
Gate 拒绝后的状态和版本恢复、反馈隔离、缺失 Token/截图时不伪造证据。
设计阶段只克隆/阅读源码并保存样本快照。随后新增了独立 mam 模块、可选循环事件与运行入口；原模式不启用这些事件。已进行确定性 Smoke 和自动化检查，尚未启动真实任务实验；offline 和 Harness 完整演化仍未实现。
