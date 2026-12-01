// 验证驱动的通用 GUI 技能记忆。
// 只保存语义策略，不保存屏幕坐标；技能不能绕过当前语义步骤和验证器。
import fs from 'node:fs'
import path from 'node:path'
import crypto from 'node:crypto'

function text(value) { return String(value || '').trim() }
function words(value) { return new Set(text(value).toLowerCase().replace(/[^\p{L}\p{N}_]+/gu, ' ').split(/\s+/).filter(Boolean)) }
function semanticSignature(action = {}, expected = '') {
  return { action: text(action.action).toLowerCase(), target: text(action.target), purpose: text(action.purpose), expected_effect: text(action.expected_effect || expected), local_stage: text(action.local_stage || action.stage) }
}
function skillKey(signature) {
  const canonical = JSON.stringify({ target: signature.target.toLowerCase(), purpose: signature.purpose.toLowerCase(), expected_effect: signature.expected_effect.toLowerCase(), local_stage: signature.local_stage.toLowerCase() })
  return crypto.createHash('sha256').update(canonical).digest('hex').slice(0, 16)
}
function emptyLibrary() { return { schema_version: 2, skills: [], failure_experiences: [], updated_at: new Date().toISOString() } }
function loadLibrary(file) {
  try { const value = JSON.parse(fs.readFileSync(file, 'utf8')); if (value && Array.isArray(value.skills)) { value.failure_experiences ||= []; return value } } catch { /* start empty */ }
  return emptyLibrary()
}
function saveLibrary(file, library) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  const tmp = `${file}.tmp-${process.pid}`
  fs.writeFileSync(tmp, `${JSON.stringify(library, null, 2)}\n`)
  fs.renameSync(tmp, file)
}
function contextFromOracle(oracle, action = {}) {
  const before = oracle?.before || oracle || {}
  const active = text(before.active_window || before.active_window_class || 'unknown').toLowerCase()
  return { app_scope: active.split(/[\s:|]/)[0] || 'unknown', window_type: active.slice(0, 160) || 'unknown', dialog_type: text(before.dialog_type || before.blocking_dialog || '').toLowerCase() || 'none', semantic_stage: text(action.local_stage || action.stage) || 'unknown' }
}

function scopeOf(textValue) {
  const value = text(textValue).toLowerCase()
  if (/桌面|desktop|activities|活动概览|顶部栏|顶栏|顶部面板|任务栏|taskbar|dock|启动器|launcher|窗口总览|窗口切换器|gnome shell|super\s*键|应用总览/.test(value)) return 'desktop'
  if (/wps|presentation|演示|spreadsheet|workbook|表格|工作簿|office/.test(value)) return 'wps'
  if (/pdf|evince|document viewer|阅读器|文档阅读/.test(value)) return 'pdf'
  return 'generic'
}

function skillScope(skill) {
  return scopeOf([
    skill.skill_name,
    skill.semantic_goal,
    skill.trigger?.target,
    skill.trigger?.purpose,
  ].join(' '))
}
function lifecycle(skill) {
  const total = skill.success_count + skill.failure_count
  const rate = total ? skill.success_count / total : 0
  const tasks = new Set(skill.source_tasks || [])
  if (skill.failure_count >= 6 && skill.failure_count > skill.success_count * 2) return 'DEPRECATED'
  if (skill.failure_count > skill.success_count && skill.failure_count >= 3) return 'DEGRADED'
  if (skill.success_count >= 5 && rate >= 0.8 && tasks.size >= 2) return 'TRUSTED'
  if (skill.success_count >= 2 && rate >= 0.6) return 'VALIDATED'
  return 'CANDIDATE'
}
function similarSkill(skills, signature) {
  const query = words([signature.target, signature.purpose, signature.expected_effect, signature.local_stage].join(' '))
  let best = null; let bestScore = 0
  for (const skill of skills) {
    if (skill.status === 'DEPRECATED') continue
    const corpus = words([skill.skill_name, skill.semantic_goal, skill.trigger?.target, skill.trigger?.purpose, skill.trigger?.semantic_stage].join(' '))
    const score = [...query].filter(item => corpus.has(item)).length / Math.max(1, Math.min(query.size, corpus.size))
    if (score > bestScore) { bestScore = score; best = skill }
  }
  return bestScore >= 0.45 ? best : null
}

export function recordSkillOutcome(file, { action = {}, expected_effect = '', effect_status, stage_status, local_stage_completed = false, oracle = null, source_task = null, trajectory = [] } = {}) {
  if (!file || (!effect_status && !stage_status)) return null
  const signature = semanticSignature(action, expected_effect)
  if (!signature.target && !signature.purpose && !signature.expected_effect) return null
  const library = loadLibrary(file)
  const key = skillKey(signature)
  // 一个大语义步骤可以包含多个局部语义阶段。局部阶段已由独立验证器
  // 确认完成时，也允许生成候选技能，但不能推动大步骤游标。
  const completed = effect_status === 'COMPLETED' && (stage_status === 'ACHIEVED' || local_stage_completed === true)
  const failed = effect_status === 'NOT_COMPLETED' || stage_status === 'NO_PROGRESS' || stage_status === 'REGRESSED'

  // 失败/不确定只形成经验，不创建可复用技能。
  if (!completed) {
    if (failed) {
      library.failure_experiences.push({ signature, context: contextFromOracle(oracle, action), source_task: source_task || null, seen_at: new Date().toISOString() })
      library.failure_experiences = library.failure_experiences.slice(-500)
      // 失败只能归因给本次明确采用的技能。不能因为某个技能出现在候选
      // 列表或语义相似，就把无关失败记到它身上。
      const declaredSkillId = text(action.skill_id || action.skill_used)
      const existing = declaredSkillId
        ? library.skills.find(item => item.skill_id === declaredSkillId)
        : null
      if (existing) {
        existing.failure_count += 1
        existing.failure_strategies ||= []
        existing.failure_strategies.push({ strategy: signature, context: contextFromOracle(oracle, action), count: 1, last_seen: new Date().toISOString() })
        existing.status = lifecycle(existing)
      }
    }
    library.updated_at = new Date().toISOString(); saveLibrary(file, library); return null
  }

  let skill = library.skills.find(item => item.skill_id === `skill-${key}`) || similarSkill(library.skills, signature)
  if (!skill) {
    skill = { skill_id: `skill-${key}`, skill_name: signature.purpose || signature.target || '未命名语义操作', trigger: { target: signature.target, purpose: signature.purpose, semantic_stage: signature.local_stage }, semantic_goal: signature.expected_effect, procedure: [], preferred_strategy: signature, success_criteria: signature.expected_effect, failure_strategies: [], success_count: 0, failure_count: 0, uncertain_count: 0, source_tasks: [], context_stats: {}, status: 'CANDIDATE', version: 1, last_outcome: null, created_at: new Date().toISOString() }
    library.skills.push(skill)
  }
  skill.success_count += 1
  if (source_task && !skill.source_tasks.includes(String(source_task))) skill.source_tasks.push(String(source_task))
  const usableTrajectory = Array.isArray(trajectory) && trajectory.length
    ? trajectory.filter(item => !['NOT_COMPLETED', 'UNCERTAIN'].includes(item.effect_status) && !['NO_PROGRESS', 'REGRESSED', 'UNCERTAIN'].includes(item.stage_status))
    : []
  skill.procedure = usableTrajectory.length ? usableTrajectory.map(item => semanticSignature(item, item.expected_effect || expected_effect)) : [signature]
  const context = contextFromOracle(oracle, action)
  const contextKey = JSON.stringify(context)
  skill.context_stats ||= {}
  skill.context_stats[contextKey] ||= { context, success_count: 0, failure_count: 0 }
  skill.context_stats[contextKey].success_count += 1
  skill.context = context
  skill.status = lifecycle(skill)
  if (skill.status === 'TRUSTED') skill.version = Math.max(skill.version, 2)
  skill.last_outcome = { outcome: 'SUCCESS', effect_status, stage_status, oracle: oracle || null, seen_at: new Date().toISOString() }
  library.updated_at = new Date().toISOString(); saveLibrary(file, library)
  return skill
}

export function retrieveSkills(file, query = {}, limit = 3) {
  if (!file) return []
  const library = loadLibrary(file)
  const oracleText = typeof query.oracle_context === 'object'
    ? JSON.stringify(query.oracle_context)
    : text(query.oracle_context)
  const queryWords = words([query.goal, query.target, query.purpose, query.expected_effect, query.local_stage, oracleText].join(' '))
  const stateText = `${query.target || ''} ${query.purpose || ''} ${query.expected_effect || ''} ${oracleText}`.toLowerCase()
  const desktopState = /桌面|desktop|activities|活动概览|活动按钮|顶部栏|顶栏|顶部面板|任务栏|taskbar|dock|启动器|launcher|窗口总览|窗口切换器|gnome shell|super\s*键|super\+|应用总览/.test(stateText)
  const dialogState = /(dialog|popup|modal|弹窗|浮层|阻塞|close|关闭|systemcheck|system check)/i.test(stateText)
  const queryScope = scopeOf([query.target, query.purpose, query.expected_effect, query.local_stage].join(' '))
  const minimumScore = Math.max(0, Number(process.env.OSWORLD_SKILL_MIN_SCORE || 2))
  const scored = library.skills.filter(skill => !['DEPRECATED'].includes(skill.status)).map(skill => {
    const skillWords = words([skill.skill_name, skill.semantic_goal, skill.trigger?.target, skill.trigger?.purpose, skill.trigger?.semantic_stage].join(' '))
    const overlap = [...queryWords].filter(item => skillWords.has(item)).length
    const total = skill.success_count + skill.failure_count
    const successRate = total ? skill.success_count / total : 0
    const lifecycleBonus = skill.status === 'TRUSTED' ? 1 : skill.status === 'VALIDATED' ? 0.5 : 0
    const failurePenalty = skill.failure_count > skill.success_count ? 0.5 : 0
    const skillText = [skill.skill_name, skill.semantic_goal, skill.trigger?.target, skill.trigger?.purpose].join(' ')
    const candidateScope = skillScope(skill)
    // 先做界面层级/应用范围门控，再做文字相似度排序。
    // generic 技能可以跨界面复用；desktop、WPS、PDF 技能不能互相借用。
    if (queryScope !== 'generic' && candidateScope !== 'generic' && queryScope !== candidateScope) return null
    const skillIsDesktop = /桌面|desktop|activities|活动概览|活动按钮|顶部栏|顶栏|顶部面板|任务栏|taskbar|dock|启动器|launcher|窗口总览|窗口切换器|gnome shell|super\s*键|super\+|应用总览/i.test(skillText)
    // 桌面级动作不能借用“激活 WPS/PDF 窗口”这类应用内技能。
    // 这不是任务专用规则，而是按技能的适用界面层级做通用隔离。
    if (desktopState && !skillIsDesktop && /wps|presentation|spreadsheet|workbook|pdf|evince|document|窗口|前台|激活/i.test(skillText)) return null
    // 降级技能只留在失败分析中，不进入正常动作推荐。
    if (skill.status === 'DEGRADED') return null
    const dialogBonus = dialogState && /(dialog|popup|modal|弹窗|浮层|阻塞|close|关闭|systemcheck|system check)/i.test(skillText) ? 3 : 0
    return { skill, score: overlap + successRate + lifecycleBonus + dialogBonus - failurePenalty }
  })
  return scored.filter(Boolean).filter(item => item.score >= minimumScore).sort((a, b) => b.score - a.score).slice(0, limit).map(item => ({ skill_id: item.skill.skill_id, skill_name: item.skill.skill_name, score: Number(item.score.toFixed(3)), status: item.skill.status, version: item.skill.version, trigger: item.skill.trigger, semantic_goal: item.skill.semantic_goal, procedure: item.skill.procedure, preferred_strategy: item.skill.preferred_strategy, failure_strategies: (item.skill.failure_strategies || []).slice(-3), success_count: item.skill.success_count, failure_count: item.skill.failure_count }))
}

export function librarySummary(file) {
  const library = loadLibrary(file)
  const lifecycleCounts = library.skills.reduce((map, item) => {
    const status = item.status || 'CANDIDATE'
    map[status] = (map[status] || 0) + 1
    return map
  }, {})
  return { schema_version: library.schema_version, skills: library.skills.length, failure_experiences: library.failure_experiences?.length || 0, lifecycle: lifecycleCounts, updated_at: library.updated_at }
}
