# AgentDebug / AgentDebugX / CUADebug 源码核查

核查日期：2026-10-13。范围：下载源码、阅读实际接口、验证导入和数据结构；本轮不修改 MAM、Actor、Verifier 或 OSWorld 运行代码，不执行模型诊断或恢复任务。

## 下载结果

| 项目 | 本地目录 | 固定提交 | 许可 |
| --- | --- | --- | --- |
| AgentDebug | `/mnt/docker_disk/tmp/data/external_debug_sources/AgentDebug` | `7740fe3a5c4822b2143cbde78ecfffeace0bb166` | MIT |
| AgentDebugX | `/mnt/docker_disk/tmp/data/external_debug_sources/AgentDebugX` | `2437c73c3183e6b6495259dfbb12464a7f07f6b8` | MIT |

CUADebug 的 GUI 根因分析实现位于 AgentDebugX 的 `src/agentdebug/gui/`，本轮没有第三个独立 CUADebug 仓库。两者的 Python 包都叫 `agentdebug`，不应同时安装进一个环境。

## 原版 AgentDebug

| 实际源码入口 | 功能 | 对 MAM 的判断 |
| --- | --- | --- |
| `detector/fine_grained_analysis.py: ErrorTypeDetector.parse_trajectory` | 从 messages/chat_history 提取任务与步骤 | 原生面向其消息格式，需要适配 RSIAgent |
| `ErrorTypeDetector.analyze_step / analyze_trajectory` | 检查 memory、reflection、planning、action 等模块 | 读取 `<memory>`、`<reflection>`、`<plan>`、`<action>`；RSIAgent 不具有相同结构，不能直接搬用 |
| `detector/critical_error_detection.py: CriticalErrorAnalyzer.identify_critical_error` | 使用逐步分析和完整轨迹找关键错误 | 使用最终 task_success；适合事后分析，原样使用不满足在线前缀隔离 |
| `detector/error_definitions.py` | 错误分类与解释 | 可以作为分类参考，但不是 Memory/Skill 演化路由策略 |

旧版分析可能每步调用多次模型；不宜默认加入每轮在线执行。其依赖包含 torch、ray 和多家模型 SDK，本轮没有安装这些依赖。

## AgentDebugX / CUADebug

以下路径均相对于 AgentDebugX 本地目录。

| 实际源码入口 | 功能 | 能否直接复用 |
| --- | --- | --- |
| `src/agentdebug/ingest/adapters/osworld.py: convert_osworld_dir` | 原生 OSWorld 目录导入，生成 AgentTrajectory | 接口可调用；我们的 iter_*/trace.txt/verify2.json 目录格式不匹配 |
| `src/agentdebug/gui/trajectory.py: load_trajectory / image_block` | 读取 traj.jsonl 或 trajectory.jsonl、编码截图 | 图片编码可调用；轨迹读取需适配 |
| `src/agentdebug/gui/ingester.py: Step / IngestionResult` | 保存动作、推理、error、reward、done、截图，确定终止步 | 可以构造；缺失 reward 和未结束状态不能伪装成真实失败 |
| `src/agentdebug/gui/dispatch.py: dispatch_tool` | 提供步骤详情和操作前后图片 | 可复用工具机制；需要正确标记图片来源，并补充 Program 标准输出和 Verifier 报告 |
| `src/agentdebug/gui/rca.py: run_rca / RCAResult` | 从终止失败步向前追查，输出根因步骤、分类、证据、修正建议、置信度 | 优先评估的离线诊断入口；不是现成的在线预警器 |
| `src/agentdebug/gui/taxonomy.py` | 感知、交互、推理控制、外部系统和不可行性分类 | 可复用；分类不能机械映射成 Memory 或 Skill |
| `src/agentdebug/diagnose/gui_rca.py: GuiRcaAnalyzer.analyze` | 将 GUI RCA 转成通用 DiagnosticReport | 会重新读取 source_dir；只构造通用 AgentTrajectory 仍不足以运行 GUI RCA |
| `src/agentdebug/runtime/llm_channel.py: CoreLLMChannel` | 把通用模型客户端包装成 messages.create 接口 | 需要兼容工具调用、图片以及 MAM 预算记账 |
| `src/agentdebug/gui/openai_adapter.py: OpenAICompatAdapter` | 使用支持工具和视觉的 Chat Completions 服务 | 已有通用服务适配；不能据此认定 Codex Relay 的调用形状兼容 |
| `src/agentdebug/gui/memory/distill.py: distill_lesson / distill_contrastive` | 从失败分析或失败/成功对照提炼 Lesson | 可以后续比较；生成 Lesson 不等于已验证的 MAM Memory/Skill |
| `src/agentdebug/gui/memory/lesson_memory.py: Lesson / LessonMemory` | 保存、检索经验及触发条件 | 有 LangChain/Chroma 等额外依赖；第一阶段不替换现有 MAM 版本库 |
| `src/agentdebug/rerun/workflow.py: RerunWorkflow / build_rerun_request` | 生成恢复计划，交给应用自有执行器运行 | 不是 RSIAgent 同 VM 恢复的现成替代；继续保留现有执行器和累计预算 |

CUADebug 的 `correction` 是诊断建议，不是可安装且通过 Gate 的 Skill。`confidence` 是模型自报值，不能直接视为校准后的正确概率。

## 实际兼容性检查

结果保存在 `results/mam_comparisons/agentdebug_source_study_20261013/schema_compatibility.json`。

1. 从历史 T102 运行截取截至第 45 轮的 Actor 可见事件：32 条 Program、10 条 Look、1 条 Verifier，共 43 条。
2. 直接调用 `convert_osworld_dir` 被拒绝：目录没有原生 `traj.jsonl` / `trajectory.jsonl`。
3. 在独立 Python 进程中，将真实事件构造成通用 AgentTrajectory，全部 43 条文本输出保持一致。示例标明它只是结构兼容性数据，不是可执行 GUI RCA 输入。
4. 这份旧 Actor 历史记录没有通过现有提取器恢复出 Look 图片；文字版视觉报告不能充当截图像素。
5. 另外只读当前 T102 运行截至第 21 轮的记录，验证 3 张已存图片能被原生 `image_block` 解码。它们包含文档/拼图，不能标为相邻操作前后的桌面状态。
6. 本轮上述检查没有模型调用、GUI 操作或官方评分调用，不读取官方分数或隐藏 GT。
7. 单独运行 AgentDebugX 上游的 `tests/test_gui_boundary.py`：124 项通过，覆盖 GUI 包导入、原生导入与输出映射等边界；没有在 OSWorld 运行环境安装新依赖。运行命令：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=/mnt/docker_disk/tmp/data/external_debug_sources/AgentDebugX/src python3 -m pytest -q tests/test_gui_boundary.py`。

以上只验证接口与数据结构，没有验证错误定位准确率、修复成功率或最终得分提升。

## 必须适配的边界

- **动作与证据：**保留代码、标准输出、错误、真实事件 ID、角色和顺序。原生 Step 没有独立 stdout 字段，不应在转换中丢掉输出，也不应把工具结果伪称为 Actor 推理。
- **图片来源：**区分 screen:、源文件、文档渲染和拼图；只有确实采集的操作前后状态才能组成比较对，缺图显式记录缺失。
- **在线信息隔离：**原生导入器读取 result.txt、reward 和 evaluator_func，RCA 假定存在已结束的失败轨迹。未来在线适配必须另建仅含当前前缀的输入，不能加载未来动作、最终分数、GT 或评分器标签。
- **多重根因：**原生 RCA 寻找单个最早根因；复杂 V2 任务可能存在多个独立问题，不能强迫所有扣分都由一个步骤解释。
- **模型与预算：**默认 RCA 最多 60 轮、单请求上限 16000 Token，明显不同于当前 MAM 限额。接入时由 MAM 统一限额和统计，工具检查不应暗中开启第二套无界模型循环。
- **恢复与学习：**诊断建议先供普通修复；只有可复用缺陷才进入既有 Router、Memory/Skill Adapter、Gate 与行为验证。不能把完整任务重跑或模拟续写称为同任务在线自进化。

## 数据集状态

本轮克隆提供了导入器、人工标注读取代码、示例及测试，但没有获得完整的 204 条人工标注 OSWorld 数据集。`trajectory_data/README.md` 明确说明实际轨迹数据被 Git 忽略；下载脚本默认指向 OSWorld-Verified 的 Claude 50-step 轨迹压缩包，它不能自动等同于人工标注集或我们使用的 OSWorld-V2。

本轮不下载数据集、模型权重或模型缓存。后续必须分别确认轨迹、人工标注、许可和基准版本，不将机器诊断直接当作正确训练标签。

## 推荐接入顺序

1. 优先在独立离线环境评估 AgentDebugX 的 `run_rca`，原版 AgentDebug 用作分类和实现对照。
2. 写小型 RSIAgent 轨迹适配器，先验证顺序、角色、标准输出、图像来源及分数隔离；不改运行中的 T102。
3. 固定一小批已有明确执行/验证问题的历史前缀，让现有 MAM 和 CUADebug 使用相同可见证据进行诊断，分别保存定位、证据与不确定性。
4. 人工核对错误步骤及证据，比较引用真实性、定位正确性、误诊和模型成本；不能只比较输出详细程度。
5. 确认诊断有增益后，以 MAM 专用 Adapter 接入 Controller；Actor、Verifier、预算、Skill 引擎、Gate 和同 VM 恢复继续复用。
6. 有足够核对过的样本后再评估小型风险模型。CUADebug 本身不是已经训练好的早期报警模型。

本次没有搜索或下载未经确认源码地址的 PrefixGuard；此前的 Monitoring Web Agents 论文也不因概念相关就自动成为可用代码依赖。
