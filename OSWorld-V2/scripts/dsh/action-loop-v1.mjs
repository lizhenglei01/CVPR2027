// Executor action-level loop v1.
//
// This layer is deliberately independent from Manager, ProgressGate and the
// final Auditor.  It verifies every state-changing computer call locally by
// taking a post-action screenshot, records the evidence, and blocks an
// unchanged action after it has failed twice in the same visible UI state.
// A screenshot fingerprint is only evidence of a visible change; it is not a
// claim that the task-level goal is correct.

import fs from 'node:fs'
import crypto from 'node:crypto'
import { readUiState, summarizeUiDelta, makeWindowCrop, oracleEnabled } from './ui-state-oracle.mjs'
import { retrieveSkills } from './skill-memory.mjs'
import { normalizeTargetBbox, mapWindowCropBboxToScreen, WINDOW_CROP_BBOX_SPACE } from './target-bbox.mjs'

export const name = 'osworld-executor-action-loop-v1'
export const inject = ['agents', 'tools']

// The patch is shared by all LongHorizon roles. Keep this controller local
// to the GUI Executor; Manager and Auditor must not receive action-loop
// feedback or write action evidence as if they had executed GUI actions.
const loopRole = process.env.ACTION_SEMANTIC_VERIFIER_ROLE || ''
const loopEnabled = !loopRole || loopRole === 'gui_executor' || loopRole === 'executor'

const workspace = process.env.OSWORLD_WORKSPACE || process.env.OSWORLD_RUNTIME_TMP || '/tmp'
const screenshotPath = `${workspace}/osworld_screen.png`
const mcpWindowStateFile = process.env.OSWORLD_MCP_WINDOW_STATE_FILE || `${workspace}/mcp_window_state.json`
const evidenceDir = process.env.ACTION_LOOP_EVIDENCE_DIR
const semanticRouteFile = process.env.OSWORLD_SEMANTIC_ROUTE_FILE || `${workspace}/semantic_route.json`
const semanticGateFile = process.env.OSWORLD_SEMANTIC_GATE_FILE || `${workspace}/semantic_gate.json`
const skillLibraryFile = process.env.OSWORLD_SKILL_LIBRARY_FILE || `${workspace}/skill_library.json`
const repeatLimit = Math.max(1, Number(process.env.ACTION_LOOP_REPEAT_LIMIT || 2))
const requireIntent = /^(1|true|yes)$/i.test(String(process.env.ACTION_LOOP_REQUIRE_INTENT || '0'))
const oraclePrecheck = /^(1|true|yes|on)$/i.test(String(process.env.OSWORLD_UI_ORACLE_PRECHECK || ''))
const requireTargetBbox = !/^(0|false|no|off)$/i.test(String(process.env.ACTION_LOOP_REQUIRE_TARGET_BBOX || 'true'))

const LOCAL_STAGES = [
  'LOCATE_TARGET',
  'CONFIRM_PROBLEM',
  'CHOOSE_OPERATION',
  'APPLY_CHANGE',
  'VERIFY_RESULT',
  'RECOVER',
]
const NEXT_LOCAL_STAGE = {
  LOCATE_TARGET: 'CONFIRM_PROBLEM',
  CONFIRM_PROBLEM: 'CHOOSE_OPERATION',
  CHOOSE_OPERATION: 'APPLY_CHANGE',
  APPLY_CHANGE: 'VERIFY_RESULT',
  VERIFY_RESULT: 'VERIFY_RESULT',
  RECOVER: 'LOCATE_TARGET',
}

function hashFile(path) {
  try { return crypto.createHash('sha256').update(fs.readFileSync(path)).digest('hex') } catch { return null }
}

function actionOf(exec) {
  return exec?.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}
}

function isStateChanging(exec) {
  if (exec?.name !== 'computer') return false
  return !['screenshot', 'read', 'observe'].includes(String(actionOf(exec).action || '').toLowerCase())
}

// 桌面外壳、任务栏和桌面图标不是某个应用窗口的子区域。
// 这类目标必须使用完整屏幕坐标，不能继承当前前台 PDF/WPS 窗口范围。
function isDesktopLevelAction(action = {}) {
  const text = [action.target, action.purpose, action.expected_effect, action.local_stage]
    .filter(Boolean).join(' ').toLowerCase()
  return /桌面|desktop|activities|活动概览|活动按钮|顶部栏|顶栏|顶部面板|任务栏|taskbar|dock|启动器|launcher|窗口总览|窗口切换器|gnome shell|supers*键|super+|应用总览/.test(text)
}

function toolFailed(result) {
  if (result?.isError) return true
  const text = (result?.content || []).filter(x => x.type === 'text').map(x => x.text || '').join('\n').toLowerCase()
  return /http\s*5\d\d|command failed|timeout|timed out|error:|failed|read-only file system/.test(text)
}

// A changed screenshot is not semantic proof.  Only an explicit verifier
// signal is allowed to promote an action to ACTION_SUCCESS.  This keeps the
// executor from treating an accidental window switch as a successful click.
function explicitEffectVerification(result) {
  const candidates = [
    result?.expected_effect_met,
    result?.effect_verified,
    result?.verification?.expected_effect_met,
    result?.metadata?.expected_effect_met,
    result?.structuredContent?.expected_effect_met,
  ]
  for (const value of candidates) {
    if (value === true || value === false) return value
    if (typeof value === 'string' && /^(true|yes|pass|passed|success|completed)$/i.test(value.trim())) return true
    if (typeof value === 'string' && /^(false|no|fail|failed|incomplete)$/i.test(value.trim())) return false
  }
  const text = (result?.content || []).filter(x => x.type === 'text').map(x => x.text || '').join('\n')
  if (/EXPECTED_EFFECT_MET\s*=\s*(TRUE|YES|PASS|SUCCESS|COMPLETED)/i.test(text)) return true
  if (/EXPECTED_EFFECT_MET\s*=\s*(FALSE|NO|FAIL|FAILED|INCOMPLETE)/i.test(text)) return false
  return null
}

function normalizeStageStatus(value) {
  const text = String(value || '').trim().toUpperCase()
  if (/^(ACHIEVED|COMPLETED|DONE|已完成)$/.test(text)) return 'ACHIEVED'
  if (/^(PROGRESS|IN_PROGRESS|有进展)$/.test(text)) return 'PROGRESS'
  if (/^(NO_PROGRESS|NOT_COMPLETED|FAILED|无进展)$/.test(text)) return 'NO_PROGRESS'
  if (/^(REGRESSED|BACKSLID|发生倒退)$/.test(text)) return 'REGRESSED'
  if (/^(UNCERTAIN|不确定)$/.test(text)) return 'UNCERTAIN'
  return null
}

function explicitStageStatus(result) {
  const candidates = [
    result?.stage_status,
    result?.verification?.stage_status,
    result?.metadata?.stage_status,
    result?.structuredContent?.stage_status,
  ]
  for (const value of candidates) {
    const normalized = normalizeStageStatus(value)
    if (normalized) return normalized
  }
  const text = (result?.content || []).filter(x => x.type === 'text').map(x => x.text || '').join('\n')
  const match = text.match(/(?:STAGE_STATUS|阶段状态)\s*[:=：]\s*(ACHIEVED|COMPLETED|DONE|PROGRESS|IN_PROGRESS|NO_PROGRESS|NOT_COMPLETED|FAILED|REGRESSED|BACKSLID|UNCERTAIN|已完成|有进展|无进展|发生倒退|不确定)/i)
  return normalizeStageStatus(match?.[1])
}

function localStageFields(raw) {
  const text = String(raw || '')
  const pick = (pattern) => text.match(pattern)?.[1]?.trim().slice(0, 800) || ''
  const candidate = pick(/(?:^|\n)\s*(?:LOCAL_STAGE|当前阶段)\s*[:=：]\s*([A-Z_]+)/i).toUpperCase()
  return {
    plan: pick(/(?:^|\n)\s*(?:LOCAL_PLAN|局部路线)\s*[:=：]\s*(.+)/i),
    stage: LOCAL_STAGES.includes(candidate) ? candidate : '',
    goal: pick(/(?:^|\n)\s*(?:STAGE_GOAL|阶段目标)\s*[:=：]\s*(.+)/i),
  }
}

function actionKey(exec) {
  const a = actionOf(exec)
  return JSON.stringify({
    name: exec?.name,
    action: a.action,
    x: a.x,
    y: a.y,
    text: a.text,
    keys: a.keys,
    direction: a.direction,
    amount: a.amount,
  })
}

// 坐标有少量抖动不代表换了策略。策略签名保留动作类型、目标区域和
// 操作语义，只把坐标量化到较大的网格，防止模型用 375→380 规避封锁。
function strategyKey(exec) {
  const a = actionOf(exec)
  const bucket = (value) => Number.isFinite(Number(value)) ? Math.round(Number(value) / 40) : null
  return JSON.stringify({
    action: String(a.action || '').toLowerCase(),
    target: String(a.target || '').trim().toLowerCase(),
    purpose: String(a.purpose || '').trim().toLowerCase(),
    x: bucket(a.x), y: bucket(a.y),
    text: String(a.text || ''), keys: String(a.keys || ''),
  })
}

function assistantText(exec) {
  const candidates = [exec?.expected_effect, exec?.metadata?.expected_effect, exec?.reasoning,
    exec?.description, exec?.assistantText, exec?.text]
  return candidates.filter(x => typeof x === 'string').join('\n')
}

function textFrom(value) {
  if (typeof value === 'string') return value
  if (!value || typeof value !== 'object') return ''
  if (typeof value.text === 'string') return value.text
  if (typeof value.content === 'string') return value.content
  if (Array.isArray(value.content)) return value.content.map(textFrom).join('\n')
  if (value.message) return textFrom(value.message)
  if (value.data) return textFrom(value.data)
  if (value.frame) return textFrom(value.frame)
  return ''
}

function intentFields(raw) {
  const text = String(raw || '')
  const labels = 'ACTION|TARGET|PURPOSE|EXPECTED_EFFECT|动作|目标|目的|预期(?:变化|效果)'
  const pick = (label) => {
    const pattern = new RegExp(`(?:^|[\\n\\s])[*_\`#>\\-]*(?:${label})\\s*[:=：]\\s*(.*?)(?=\\s+(?:${labels})\\s*[:=：]|\\n|$)`, 'is')
    return text.match(pattern)?.[1]?.replace(/[>*_`]+$/g, '').trim().slice(0, 500) || ''
  }
  return {
    action: pick('ACTION|动作'),
    target: pick('TARGET|目标'),
    purpose: pick('PURPOSE|目的'),
    expected_effect: pick('EXPECTED_EFFECT|预期(?:变化|效果)'),
  }
}

function expectedEffect(exec, intent = {}) {
  const fields = intentFields(assistantText(exec))
  return String(actionOf(exec).expected_effect || '').trim()
    || fields.expected_effect || intent.expected_effect || '未提供；本轮只做本地变化验证'
}

function message(text, label) {
  return { id: crypto.randomUUID(), role: 'user', content: [{ type: 'text', text }],
    source: { kind: 'plugin', plugin: name, form: 'action-loop-v1', label } }
}

async function imageMessage(ctx, text, filePath, label, exec) {
  // additionalContexts are DSH-native UserMessages.  Passing a provider-level
  // image_url block here is not valid in the internal content protocol and is
  // silently dropped by some DSH versions.  Reuse read_image so the returned
  // canonical { type: 'image', attachment } block reaches the model.
  if (!filePath) return null
  try {
    const image = await ctx.tools.execute({
      callId: `action-loop-read-image-${crypto.randomUUID()}`,
      name: 'read_image',
      arguments: { file_path: filePath },
      agent: exec?.agent,
      signal: exec?.signal,
    })
    const content = Array.isArray(image?.content) ? image.content : []
    if (image?.isError || !content.some(block => block?.type === 'image')) return null
    return { id: crypto.randomUUID(), role: 'user', content: [{ type: 'text', text }, ...content],
      source: { kind: 'plugin', plugin: name, form: 'action-loop-v1', label } }
  } catch {
    return null
  }
}

function persistMcpWindowState(window, screenSize, fingerprint, crop = {}) {
  if (!window) return
  try {
    const payload = {
      available: true,
      updated_at: new Date().toISOString(),
      ui_fingerprint: fingerprint || null,
      screen_size: screenSize || null,
      window,
      crop: {
        preview_path: crop.preview_path || null,
        native_path: crop.native_path || null,
        native_size: crop.native_size || null,
        capture_method: crop.capture_method || null,
      },
    }
    fs.mkdirSync(workspace, { recursive: true })
    const temp = `${mcpWindowStateFile}.${process.pid}.tmp`
    fs.writeFileSync(temp, `${JSON.stringify(payload, null, 2)}\n`)
    fs.renameSync(temp, mcpWindowStateFile)
  } catch { /* mapping state is evidence/bridge data; never break the loop */ }
}

function readSemanticRoute() {
  try {
    const value = JSON.parse(fs.readFileSync(semanticRouteFile, 'utf8'))
    return Array.isArray(value?.steps) ? value.steps.filter(step => step && typeof step.goal === 'string' && step.goal.trim()) : []
  } catch { return [] }
}

function syncSemanticGate(s) {
  const route = readSemanticRoute()
  if (!route.length) return { route, changed: false }
  const routeIdentity = route.map(step => String(step.step_id || step.goal || '')).join('\u001f')
  if (s.semanticRouteIdentity !== routeIdentity) {
    // A new Harness semantic step gets a fresh local action-loop cursor.  The
    // process can outlive several LongHorizon rounds, so carrying semanticIndex
    // from the previous one-step projection would falsely mark the new step
    // complete before the Executor acts.
    s.semanticRouteIdentity = routeIdentity
    s.semanticIndex = 0
    s.semanticGateConsumed = null
    s.semanticRoute = route
    return { route, changed: false, route_changed: true }
  }
  s.semanticRoute = route
  if (!Number.isInteger(s.semanticIndex)) s.semanticIndex = 0
  let gate = null
  try { gate = JSON.parse(fs.readFileSync(semanticGateFile, 'utf8')) } catch { gate = null }
  if (gate?.verification_id && gate.verification_id !== s.semanticGateConsumed && gate.stage_status === 'ACHIEVED') {
    s.semanticGateConsumed = gate.verification_id
    s.semanticIndex = Math.min(s.semanticIndex + 1, route.length)
    try { fs.writeFileSync(semanticRouteFile, `${JSON.stringify({ steps: route, current_index: s.semanticIndex }, null, 2)}\n`) } catch { /* process state remains authoritative */ }
    return { route, changed: true, gate }
  }
  return { route, changed: false, gate }
}

function oracleSkillContext(oracle) {
  const before = oracle || {}
  const windows = Array.isArray(before.windows) ? before.windows : []
  const stack = Array.isArray(before.stacking_top_to_bottom) ? before.stacking_top_to_bottom : []
  const topId = stack[0] || ''
  const top = windows.find(item => String(item?.id || '') === String(topId)) || windows[0] || null
  const active = String(before.active_window || '')
  const topTitle = String(top?.title || '')
  const topClass = String(top?.class || '')
  const activeClass = String(before.active_window_class || '')
  const differentTop = Boolean(top && active && (topTitle && !active.includes(topTitle)) && (topClass !== activeClass || top?.width < 1200 || top?.height < 800))
  return {
    active_window: active,
    top_window: `${topTitle} ${topClass}`.trim(),
    visible_windows: windows.slice(0, 8).map(item => `${item?.title || ''} ${item?.class || ''}`).join(' | '),
    dialog_present: differentTop ? '阻塞弹窗/浮层可能存在' : '',
    stacking: stack.slice(0, 8).join(' '),
  }
}

function semanticStepContext(s, actionOverride = null) {
  const route = s.semanticRoute || readSemanticRoute()
  const index = Number.isInteger(s.semanticIndex) ? s.semanticIndex : 0
  if (!route.length) return []
  if (index >= route.length) return [message('语义步骤路线已全部完成。当前 Executor 不得再执行新的 GUI 修改；请停止并交给官方 Auditor 做大子任务验收。', 'semantic-route-complete')]
  const step = route[index]
  const action = actionOverride || s.intent || {}
  const oracleContext = oracleSkillContext(s.oracleBefore)
  const hints = retrieveSkills(skillLibraryFile, {
    goal: step.goal,
    target: action.target || '',
    purpose: action.purpose || '',
    expected_effect: action.expected_effect || step.completion_criteria,
    local_stage: action.local_stage || s.currentStage || step.step_id,
    oracle_context: JSON.stringify(oracleContext),
  }, 3)
  s.availableSkillHints = hints.map(item => ({
    skill_id: item.skill_id,
    skill_name: item.skill_name,
    status: item.status,
    score: item.score,
  }))
  const skillText = hints.length
    ? `\n当前状态匹配到的历史技能（只能作为语义路线参考，不得照搬坐标）：\n${JSON.stringify(hints)}\n本次动作必须明确填写 skill_id=采用的技能编号；如果明确不适用，填写 skill_id=none，并在 skill_reason 中说明原因。优先选择与当前前台窗口、阻塞弹窗和动作目标最匹配的技能。`
    : '\n历史技能参考：当前没有匹配的已验证技能。'
  if (hints.length) appendEvidence({
    event: 'SKILL_HINTS_RETRIEVED',
    semantic_step_index: index,
    semantic_step: step,
    oracle_context: oracleContext,
    skills: hints.map(item => ({ skill_id: item.skill_id, status: item.status, score: item.score })),
  })
  return [message(`当前唯一可执行语义步骤：${step.step_id || `S${index + 1}`}\n目标：${step.goal}\n完成条件：${step.completion_criteria || '由动作级证据和独立语义验证确认'}\n\n后续语义步骤被宿主隐藏。当前步骤未收到 STAGE_STATUS=ACHIEVED 前，不得跳到后续步骤；动作有效但步骤未完成时继续当前步骤。${skillText}`, 'semantic-step-current')]
}

function appendEvidence(event) {
  if (!evidenceDir) return
  try {
    fs.mkdirSync(evidenceDir, { recursive: true })
    fs.appendFileSync(`${evidenceDir}/action_loop_v1.jsonl`, `${JSON.stringify({
      timestamp: new Date().toISOString(), ...event,
    })}\n`)
  } catch { /* evidence must not break the executor */ }
}

function skillUsage(action, available = []) {
  const declared = String(action?.skill_id || action?.skill_used || '').trim()
  const reason = String(action?.skill_reason || '').trim()
  const availableIds = available.map(item => String(item?.skill_id || '')).filter(Boolean)
  if (!availableIds.length) {
    return { reference_available: false, declared_skill_id: declared || null, skill_reason: reason || null, attribution: declared ? 'DECLARED_WITHOUT_REFERENCE' : 'NO_SKILL_AVAILABLE' }
  }
  if (!declared || declared.toLowerCase() === 'none' || declared.toLowerCase() === '无') {
    return { reference_available: true, available_skill_ids: availableIds, declared_skill_id: declared || null, skill_reason: reason || null, attribution: declared ? 'EXPLICITLY_REJECTED' : 'NOT_DECLARED' }
  }
  return {
    reference_available: true,
    available_skill_ids: availableIds,
    declared_skill_id: declared,
    skill_reason: reason || null,
    attribution: availableIds.includes(declared) ? 'DECLARED' : 'INVALID_DECLARATION',
  }
}

function withContexts(decision, contexts) {
  const existing = [...(decision?.additionalContexts || [])]
  return { ...(decision || {}), additionalContexts: [...existing, ...contexts] }
}

function extractJsonAfterLabel(text, label) {
  const source = String(text || '')
  const start = source.search(new RegExp(`${label}\\s*=\\s*`, 'i'))
  if (start < 0) return null
  const openerIndex = source.indexOf('{', start)
  if (openerIndex < 0) return null
  let depth = 0; let quoted = false; let escaped = false
  for (let i = openerIndex; i < source.length; i += 1) {
    const ch = source[i]
    if (quoted) { if (escaped) escaped = false; else if (ch === '\\') escaped = true; else if (ch === '"') quoted = false; continue }
    if (ch === '"') { quoted = true; continue }
    if (ch === '{') depth += 1
    if (ch === '}') { depth -= 1; if (depth === 0) { try { return JSON.parse(source.slice(openerIndex, i + 1)) } catch { return null } } }
  }
  return null
}

function contractFromText(text) {
  const state = extractJsonAfterLabel(text, 'PERSISTENT_STATE')
  if (!state || !Array.isArray(state.subgoals)) return null
  const activeId = String(state.active_subgoal_id || '').trim()
  const subgoal = state.subgoals.find(item => String(item?.id || '') === activeId) || state.subgoals.find(item => item?.status === 'MUTATING')
  if (!subgoal || typeof subgoal !== 'object') return null
  return {
    id: String(subgoal.id || ''),
    status: String(subgoal.status || '').toUpperCase(),
    target_scope: Array.isArray(subgoal.target_scope || subgoal.allowed_targets) ? (subgoal.target_scope || subgoal.allowed_targets).map(String) : [],
    expected_values: Array.isArray(subgoal.expected_values || subgoal.targets) ? (subgoal.expected_values || subgoal.targets) : [],
    allowed_actions: Array.isArray(subgoal.allowed_actions) ? subgoal.allowed_actions.map(String) : [],
    forbidden_actions: Array.isArray(subgoal.forbidden_actions) ? subgoal.forbidden_actions.map(String) : [],
    expected_state: String(subgoal.expected_state || subgoal.expected || '').trim(),
    allowed_changes: Array.isArray(subgoal.allowed_changes) ? subgoal.allowed_changes.map(String) : [],
    preserve_constraints: Array.isArray(subgoal.preserve_constraints || subgoal.boundaries) ? (subgoal.preserve_constraints || subgoal.boundaries).map(String) : [],
  }
}

function isBusinessMutation(action) {
  return ['type', 'paste', 'write', 'insert'].includes(String(action?.action || '').toLowerCase())
}

function compact(value) { return String(value || '').trim().toLowerCase().replace(/[\s\u3000]+/g, '') }

function contractMutationFailure(action, contract) {
  if (!contract || !['MUTATING', 'VERIFYING'].includes(contract.status)) return null
  const target = String(action.target || '').trim()
  const text = String(action.text || '').replace(/\n+$/g, '').trim()
  if (!contract.target_scope.length && !contract.expected_state && !contract.expected_values.length) return '当前业务合同没有提供语义目标或预期状态'
  const targetKey = compact(target)
  const allowedTarget = [...contract.target_scope, ...contract.expected_values.map(item => item?.target)]
    .filter(Boolean).some(value => { const key = compact(value); return key && (targetKey.includes(key) || key.includes(targetKey)) })
  if ((contract.target_scope.length || contract.expected_values.length) && !allowedTarget) return `目标不在当前合同允许范围内：${target || '未提供目标'}`
  const expected = contract.expected_values.find(item => {
    const key = compact(item?.target); return key && (targetKey.includes(key) || key.includes(targetKey))
  })
  if (contract.expected_values.length && (!expected || String(expected.expected_value ?? expected.value ?? '').trim() !== text)) return '写入内容不是当前目标的正式预期值'
  const actionName = String(action.action || '').toLowerCase()
  const description = `${actionName} ${action.target || ''} ${action.purpose || ''} ${action.text || ''}`.toLowerCase()
  if (contract.allowed_actions.length && !contract.allowed_actions.some(value => description.includes(String(value).toLowerCase()))) return `动作目的不在当前合同允许范围内：${description.slice(0, 160)}`
  if (contract.forbidden_actions.some(value => description.includes(String(value).toLowerCase()))) return '动作命中合同禁止项'
  if (contract.preserve_constraints.some(value => description.includes(String(value).toLowerCase()))) return '动作可能修改合同要求保持不变的内容'
  return null
}

export function apply(ctx) {
  if (!loopEnabled) return
  const state = new Map()
  let internal = false

  const rememberIntent = (frame, agentId = 'default') => {
    const text = textFrom(frame)
    if (!text) return
    const key = agentId || 'default'
    const s = state.get(key) || { lastFingerprint: hashFile(screenshotPath), repeats: new Map(), index: 0, semanticIndex: 0, semanticRoute: readSemanticRoute(), currentStage: 'LOCATE_TARGET', previousStage: null, localPlan: '', stageGoal: '', replanRequired: false, lastFailedStrategy: '', lastFailedFingerprint: '', planFailureCount: 0 }
    const fields = intentFields(text)
    if (fields.expected_effect || fields.target || fields.purpose) {
      s.intent = fields
      s.intentConsumed = false
    }
    const local = localStageFields(text)
    if (local.plan) s.localPlan = local.plan
    if (local.goal) s.stageGoal = local.goal
    if (local.stage && !s.stageObserved) s.currentStage = local.stage
    if (local.stage) s.stageObserved = local.stage
    const contract = contractFromText(text)
    if (contract) s.contract = contract
    state.set(key, s)
  }
  ctx.on('agent/assistant-stream', ({ frame, agent }) => rememberIntent(frame, agent?.id))
  ctx.on('session/event', (_session, event) => {
    if (event?.type === 'assistant/message' || event?.type === 'assistant/attempt') {
      rememberIntent(event.data, event.data?.agent?.id)
    }
  })

  ctx.on('tools/pre-execute', async (exec, next) => {
    if (internal || !isStateChanging(exec) || exec.signal?.aborted) return next()
    const rawAction = actionOf(exec)
    const clickLike = ['click', 'double_click'].includes(String(rawAction.action || '').toLowerCase())
    const bboxResult = normalizeTargetBbox(rawAction)
    const key = exec.agent?.id || 'default'
    const s = state.get(key) || { lastFingerprint: hashFile(screenshotPath), repeats: new Map(), index: 0, semanticIndex: 0, semanticRoute: readSemanticRoute(), currentStage: 'LOCATE_TARGET', previousStage: null, localPlan: '', stageGoal: '' }
    const gate = syncSemanticGate(s)
    if (gate.changed) appendEvidence({ event: 'SEMANTIC_STEP_RELEASED', semantic_step_index: s.semanticIndex, semantic_step: s.semanticRoute[s.semanticIndex - 1] || null, verification_id: gate.gate?.verification_id || null })
    if (s.semanticRoute?.length && s.semanticIndex >= s.semanticRoute.length) {
      state.set(key, s)
      return { kind: 'deny', reason: 'SEMANTIC_ROUTE_COMPLETE\n当前 Manager 子任务的全部语义步骤已经由独立验证器确认，停止继续操作并交给 Auditor。', additionalContexts: semanticStepContext(s) }
    }
    const action = actionKey(exec)
    const strategy = strategyKey(exec)
    const currentFingerprint = s.lastFingerprint || 'no-screen'

    // 失败后同一界面下必须改变策略。这个检查放在意图格式检查之前，
    // 避免模型用“重新提交但仍缺字段”无限绕过重复动作封锁。
    if (s.replanRequired && s.lastFailedFingerprint === currentFingerprint && s.lastFailedStrategy === strategy) {
      s.planFailureCount = (s.planFailureCount || 0) + 1
      const resetRequired = s.planFailureCount >= 2
      const reason = resetRequired
        ? '同一失败策略已重复提交，要求清空当前局部执行思路并从当前截图重新规划'
        : '同一界面下该动作策略已经失败，必须改变目标、操作类型、窗口或定位路线'
      appendEvidence({ event: resetRequired ? 'LOCAL_CONTEXT_RESET_REQUIRED' : 'ACTION_PLAN_BLOCKED', action: actionOf(exec), action_key: action, strategy_key: strategy, ui_fingerprint: currentFingerprint, reason })
      state.set(key, s)
      return { kind: 'deny', reason: `ACTION_PLAN_BLOCKED\n${reason}`, additionalContexts: [message(
        `${resetRequired ? 'LOCAL_CONTEXT_RESET_REQUIRED' : 'ACTION_PLAN_BLOCKED'}\n原失败策略已锁定，当前动作没有发送到 GUI。不得只微调坐标；请从当前截图重新规划一个实质不同的动作。`, resetRequired ? 'local-context-reset-required' : 'action-plan-blocked')] }
    }
    if (s.replanRequired && (s.lastFailedFingerprint !== currentFingerprint || s.lastFailedStrategy !== strategy)) {
      s.replanRequired = false
      s.planFailureCount = 0
      state.set(key, s)
    }
    // DSH freezes exec.arguments.  All normalization/mapping below therefore
    // operates on this host-owned copy; the registered tool performs the same
    // final mapping at its execution boundary using mcp_window_state.json.
    let currentAction = bboxResult.ok ? bboxResult.action : { ...rawAction }
    s.lastPreparedAction = currentAction
    state.set(key, s)
    const desktopLevelTarget = isDesktopLevelAction(currentAction)
    // A crop-relative box is intentionally not treated as a desktop point.
    // Once the MCP window geometry is known, convert it before any point or
    // target-window checks run.
    if (bboxResult.ok && bboxResult.space === WINDOW_CROP_BBOX_SPACE && s.oracleSelectedWindow) {
      const mapped = mapWindowCropBboxToScreen(currentAction, s.oracleSelectedWindow)
      if (!mapped.ok) {
        appendEvidence({ event: 'TARGET_BBOX_MAPPING_REQUIRED', action: currentAction, reason: mapped.reason, selected_window: s.oracleSelectedWindow })
        state.set(key, s)
        return { kind: 'deny', reason: `TARGET_BBOX_MAPPING_REQUIRED\n局部弹窗图中的按钮框尚未映射到完整屏幕：${mapped.reason}。请重新读取 MCP 局部图和窗口几何。`, additionalContexts: [message(
          'TARGET_BBOX_MAPPING_REQUIRED\n宿主尚未完成局部弹窗图坐标到完整屏幕坐标的映射，本次点击未执行。', 'target-bbox-mapping-required')] }
      }
      currentAction = mapped.action
      currentAction.mcp_window_crop_preview_path = s.oracleWindowCropPreviewPath || null
      currentAction.mcp_window_crop_native_path = s.oracleWindowCropNativePath || null
      currentAction.mcp_window_crop_size = s.oracleWindowCropSize || null
      currentAction.mcp_window_geometry = s.oracleSelectedWindow || null
      s.lastPreparedAction = currentAction
      appendEvidence({ event: 'TARGET_BBOX_MAPPED', action: currentAction, source_target_bbox: currentAction.source_target_bbox, screen_target_bbox: currentAction.screen_target_bbox, bbox_mapping: currentAction.bbox_mapping })
    }
    // 即使同一界面已经做过一次窗口预检查，模型也可能重新提交原来的
    // 越界坐标。不能因为 fingerprint 相同就放行；越界动作必须回到模型
    // 重新看窗口图并重新选点，绝不能发送给 GUI 控制器。
    if (oracleEnabled && oraclePrecheck && s.oraclePrecheckedFingerprint === currentFingerprint && s.oracleSelectedWindow?.normalized_range) {
      const range = s.oracleSelectedWindow.normalized_range
      const hasCoordinate = Number.isFinite(Number(currentAction.x)) && Number.isFinite(Number(currentAction.y))
      const inside = !hasCoordinate || (
        Number(currentAction.x) >= Number(range.x1) && Number(currentAction.x) <= Number(range.x2)
        && Number(currentAction.y) >= Number(range.y1) && Number(currentAction.y) <= Number(range.y2)
      )
      if (!inside) {
        appendEvidence({ event: 'ORACLE_COORDINATE_OUT_OF_WINDOW', action: currentAction, ui_fingerprint: currentFingerprint, selected_window: s.oracleSelectedWindow, mcp_window_range: range, reason: '同一界面下坐标仍然超出目标窗口范围，未发送给 GUI' })
        state.set(key, s)
        return { kind: 'deny', reason: `ORACLE_COORDINATE_OUT_OF_WINDOW\n当前坐标 (${currentAction.x},${currentAction.y}) 不在目标窗口范围内。动作没有发送给 GUI。`, additionalContexts: [message(
          `ORACLE_COORDINATE_OUT_OF_WINDOW\n当前目标窗口：${s.oracleSelectedWindow.title || s.oracleSelectedWindow.class}\n允许坐标范围：x=${range.x1}～${range.x2}，y=${range.y1}～${range.y2}\n当前输出坐标：x=${currentAction.x}，y=${currentAction.y}\n请重新查看已经提供的目标窗口截图，只输出一个落在上述范围内的新坐标；不得重复旧坐标。`, 'oracle-coordinate-out-of-window')] }
      }
    }
    if (clickLike && requireTargetBbox && !bboxResult.ok) {
      appendEvidence({ event: 'TARGET_BBOX_REQUIRED', action: currentAction, reason: bboxResult.reason, local_crop_attached: Boolean(s.oracleWindowCropImage), local_crop_path: s.oracleWindowCropPreviewPath || null, local_crop_size: s.oracleWindowCropSize || null, selected_window: s.oracleSelectedWindow || null })
      const contexts = [message(
        `TARGET_BBOX_REQUIRED\n请只输出目标控件本身的四角框，不要输出 x/y。MCP 已提供下方局部弹窗图。target_bbox 必须使用该局部图坐标 0-1000 归一化，并同时填写 target_bbox_space=window_crop_normalized_0_1000；宿主会把局部框映射到完整屏幕并点击框中心。框不能包含弹窗空白或整个弹窗。原因：${bboxResult.reason}。`, 'target-bbox-required')]
      const cropContext = await imageMessage(ctx,
        'MCP_WINDOW_CROP_INPUT\n请基于这张已缓存的局部窗口图识别目标按钮四个角；输出局部图 0-1000 归一化框。',
        s.oracleWindowCropPreviewPath || s.oracleWindowCropNativePath, 'mcp-window-crop-input', exec)
      if (cropContext) contexts.push(cropContext)
      state.set(key, s)
      return { kind: 'deny', reason: 'TARGET_BBOX_REQUIRED\n已提供 MCP 局部弹窗图；请基于该图重新提交按钮四角框。', additionalContexts: contexts }
    }
    if (oracleEnabled && oraclePrecheck && s.oraclePrecheckedFingerprint !== currentFingerprint) {
      // Synchronize the screenshot and Oracle state. Otherwise a current
      // window rectangle could be applied to an older screenshot after a
      // focus/window transition.
      internal = true
      try {
        await ctx.tools.execute({ callId: `oracle-precheck-screenshot-${crypto.randomUUID()}`, name: 'computer', arguments: { action: 'screenshot' }, agent: exec.agent, signal: exec.signal })
      } finally { internal = false }
      s.oracleBefore = await readUiState()
      const windowCrop = desktopLevelTarget
        ? { window: { id: 'desktop-root', title: '桌面外壳', class: 'desktop', x: 0, y: 0,
          width: Number(String(s.oracleBefore?.screen_size || '').split('x')[0]) || 1920,
          height: Number(String(s.oracleBefore?.screen_size || '').split('x')[1]) || 1080,
          normalized_range: { x1: 0, y1: 0, x2: 1000, y2: 1000 } },
          capture_method: 'desktop_fullscreen', image: null, native_path: null, preview_path: null }
        : await makeWindowCrop(currentAction, s.oracleBefore, screenshotPath, workspace)
      const exactWindowCapture = windowCrop?.capture_method === 'xwindow_exact'
      if (!desktopLevelTarget && !exactWindowCapture) {
        s.oraclePrecheckedFingerprint = null
        appendEvidence({ event: 'ORACLE_PRECHECK_CAPTURE_FAILED', action: currentAction, ui_fingerprint: currentFingerprint, oracle_before: s.oracleBefore, selected_window: windowCrop?.window || null, window_capture_method: windowCrop?.capture_method || null, capture_error: windowCrop?.capture_error || null, reason: '未获得目标窗口自身截图，禁止继续执行动作' })
        state.set(key, s)
        return { kind: 'deny', reason: '动作已阻断：未获得目标窗口自身截图，不能使用全屏裁剪图代替。请重新获取前台窗口和窗口级截图后再提出动作。', additionalContexts: [message(
          `ORACLE_PRECHECK_CAPTURE_FAILED\n目标窗口自身截图没有成功生成，本次动作没有执行。\n具体原因：${windowCrop?.capture_error || '未知'}\n请先重新确认前台窗口、重新读取窗口范围，只有拿到窗口级截图后才能继续。`, 'oracle-precheck-capture-failed')] }
      }
      s.oraclePrecheckedFingerprint = currentFingerprint
      s.oracleSelectedWindow = windowCrop?.window || null
      s.oracleWindowCaptureMethod = windowCrop?.capture_method || null
      s.oracleWindowCropImage = windowCrop?.image || null
      s.oracleWindowCropNativePath = windowCrop?.native_path || null
      s.oracleWindowCropPreviewPath = windowCrop?.preview_path || null
      s.oracleWindowCropSize = windowCrop?.native_size || null
      persistMcpWindowState(s.oracleSelectedWindow, s.oracleBefore?.screen_size, currentFingerprint, windowCrop)
      if (bboxResult.ok && bboxResult.space === WINDOW_CROP_BBOX_SPACE) {
        const mapped = mapWindowCropBboxToScreen(currentAction, s.oracleSelectedWindow || {})
        if (!mapped.ok) {
          appendEvidence({ event: 'TARGET_BBOX_MAPPING_REQUIRED', action: currentAction, reason: mapped.reason, selected_window: s.oracleSelectedWindow })
          state.set(key, s)
          return { kind: 'deny', reason: `TARGET_BBOX_MAPPING_REQUIRED\n局部弹窗图中的按钮框尚未映射到完整屏幕：${mapped.reason}。`, additionalContexts: [message(
            'TARGET_BBOX_MAPPING_REQUIRED\n宿主无法根据 MCP 窗口几何把按钮框映射到完整屏幕，本次点击未执行。', 'target-bbox-mapping-required')] }
        }
        currentAction = mapped.action
        currentAction.mcp_window_crop_preview_path = s.oracleWindowCropPreviewPath || null
        currentAction.mcp_window_crop_native_path = s.oracleWindowCropNativePath || null
        currentAction.mcp_window_crop_size = s.oracleWindowCropSize || null
        currentAction.mcp_window_geometry = s.oracleSelectedWindow || null
        s.lastPreparedAction = currentAction
        appendEvidence({ event: 'TARGET_BBOX_MAPPED', action: currentAction, source_target_bbox: currentAction.source_target_bbox, screen_target_bbox: currentAction.screen_target_bbox, bbox_mapping: currentAction.bbox_mapping })
      }
      const range = windowCrop?.window?.normalized_range || null
      const hasCoordinate = Number.isFinite(Number(currentAction.x)) && Number.isFinite(Number(currentAction.y))
      const pointInsideWindow = Boolean(range && hasCoordinate
        && Number(currentAction.x) >= Number(range.x1) && Number(currentAction.x) <= Number(range.x2)
        && Number(currentAction.y) >= Number(range.y1) && Number(currentAction.y) <= Number(range.y2))
      appendEvidence({ event: pointInsideWindow || !hasCoordinate ? 'ORACLE_PRECHECK_PASSED' : 'ORACLE_PRECHECK_REQUIRED', action: currentAction, ui_fingerprint: currentFingerprint, oracle_before: s.oracleBefore, selected_window: s.oracleSelectedWindow, target_scope: desktopLevelTarget ? 'DESKTOP' : 'APPLICATION_WINDOW', mcp_window_range: range, requested_click_position: hasCoordinate ? { x: Number(currentAction.x), y: Number(currentAction.y), coordinate_space: 'screen_normalized_0_1000' } : null, source_target_bbox: currentAction.source_target_bbox || null, screen_target_bbox: currentAction.screen_target_bbox || currentAction.target_bbox || null, bbox_mapping: currentAction.bbox_mapping || null, target_bbox_space: currentAction.target_bbox_space || null, point_inside_target_window: pointInsideWindow, window_crop_attached: Boolean(windowCrop?.image), window_capture_method: s.oracleWindowCaptureMethod, native_crop_path: windowCrop?.native_path || null, preview_crop_path: windowCrop?.preview_path || null, native_crop_size: windowCrop?.native_size || null })
      if (clickLike && requireTargetBbox && !bboxResult.ok) {
        appendEvidence({ event: 'TARGET_BBOX_REQUIRED', action: currentAction, reason: bboxResult.reason, local_crop_attached: Boolean(windowCrop?.image), local_crop_path: windowCrop?.preview_path || null, local_crop_size: windowCrop?.native_size || null, selected_window: s.oracleSelectedWindow })
        const contexts = [message(
          `TARGET_BBOX_REQUIRED\n请只输出目标控件本身的四角框，不要输出 x/y。MCP 已提供下方局部弹窗图。target_bbox 必须使用该局部图坐标 0-1000 归一化，并同时填写 target_bbox_space=window_crop_normalized_0_1000；宿主会把局部框映射到完整屏幕并点击框中心。框不能包含弹窗空白或整个弹窗。原因：${bboxResult.reason}。`, 'target-bbox-required')]
        const cropContext = await imageMessage(ctx,
          `MCP_WINDOW_CROP_INPUT\n这是当前目标窗口的局部图，必须以此图识别按钮四个角。局部图坐标原点在左上角，横纵坐标均为 0-1000 归一化；不要使用聊天预览像素，也不要输出完整屏幕坐标。`,
          windowCrop?.preview_path || windowCrop?.native_path, 'mcp-window-crop-input', exec)
        if (cropContext) contexts.push(cropContext)
        state.set(key, s)
        return { kind: 'deny', reason: 'TARGET_BBOX_REQUIRED\n已先提供 MCP 局部弹窗图；请基于该图重新提交按钮四角框。', additionalContexts: contexts }
      }
      // 窗口身份和窗口级截图已经确认，且坐标落在该窗口内时，
      // 先把最新窗口状态用于技能检索；首次检索必须先反馈给模型，
      // 不能等动作已经执行后才把技能提示补进去。
      if (pointInsideWindow || !hasCoordinate) {
        const skillContexts = semanticStepContext(s, currentAction)
        const skillKey = `${currentFingerprint}|${action}`
        if (s.skillContextKey !== skillKey) {
          s.skillContextKey = skillKey
          state.set(key, s)
        return { kind: 'deny', reason: 'SKILL_CONTEXT_REQUIRED\n已根据当前真实窗口状态重新检索技能，动作尚未发送。', additionalContexts: skillContexts }
        }
        const skillChoice = skillUsage(currentAction, s.availableSkillHints || [])
        if (skillChoice.reference_available && (!skillChoice.declared_skill_id || !skillChoice.skill_reason)) {
          state.set(key, s)
          return { kind: 'deny', reason: 'SKILL_SELECTION_REQUIRED\n当前有匹配技能，必须声明采用的技能，或填写 skill_id=none 并说明不采用原因。', additionalContexts: skillContexts }
        }
        state.set(key, s)
        return withContexts(await next(), skillContexts)
      }
      state.set(key, s)
      const contexts = [message(
        `动作前真实界面状态\n当前前台窗口：${s.oracleBefore?.active_window || '未知'}\n结构化窗口范围：${JSON.stringify(s.oracleBefore?.windows || [])}\n屏幕尺寸：${s.oracleBefore?.screen_size || '未知'}\n坐标规则：动作坐标是完整屏幕的 0 到 1000 归一化坐标。${desktopLevelTarget ? '当前目标属于桌面级目标，使用完整屏幕范围，不得套用前台应用窗口范围。' : '当前目标属于应用窗口，先确定目标窗口，再在窗口内部定位按钮并换算全屏坐标。'}\n本次目标${desktopLevelTarget ? '桌面' : '窗口'}允许范围：x=${range?.x1 ?? '未知'}～${range?.x2 ?? '未知'}，y=${range?.y1 ?? '未知'}～${range?.y2 ?? '未知'}。下一次 click/double_click 必须满足 x1≤x≤x2 且 y1≤y≤y2；范围外坐标不得提交，也不得重发旧坐标。请重新查看目标范围，只提交一个范围内的动作。`, 'oracle-precheck-required')]
      const cropContext = await imageMessage(ctx,
        `目标窗口局部放大图：${windowCrop.window.title || windowCrop.window.class}\n红框范围对应 MCP 返回的窗口范围；请只在此窗口内重新定位目标。`,
        windowCrop?.preview_path || windowCrop?.native_path, 'oracle-window-crop', exec)
      if (cropContext) contexts.push(cropContext)
      return { kind: 'deny', reason: '动作尚未执行：先完成只读界面预检查。', additionalContexts: contexts }
    }
    const skillContexts = semanticStepContext(s, currentAction)
    const skillKey = `${currentFingerprint}|${action}`
    if (s.skillContextKey !== skillKey) {
      s.skillContextKey = skillKey
      state.set(key, s)
      return { kind: 'deny', reason: 'SKILL_CONTEXT_REQUIRED\n已根据当前真实窗口状态重新检索技能，动作尚未发送。', additionalContexts: skillContexts }
    }
    const skillChoice = skillUsage(currentAction, s.availableSkillHints || [])
    if (skillChoice.reference_available && (!skillChoice.declared_skill_id || !skillChoice.skill_reason)) {
      state.set(key, s)
      return { kind: 'deny', reason: 'SKILL_SELECTION_REQUIRED\n当前有匹配技能，必须声明采用的技能，或填写 skill_id=none 并说明不采用原因。', additionalContexts: skillContexts }
    }
    const intent = s.intent || {}
    const actionCarriesIntent = Boolean(String(currentAction.target || '').trim() && String(currentAction.purpose || '').trim() && String(currentAction.expected_effect || '').trim())
    if (requireIntent && !actionCarriesIntent && (s.intentConsumed || !String(intent.target || '').trim() || !String(intent.purpose || '').trim() || !String(intent.expected_effect || '').trim())) {
      appendEvidence({ event: 'ACTION_INTENT_REQUIRED', action: actionOf(exec), action_key: action,
        strategy_key: strategy, verification: 'ACTION_UNCERTAIN', reason: 'missing_action_intent' })
      s.replanRequired = true
      s.lastFailedStrategy = strategy
      s.lastFailedFingerprint = currentFingerprint
      state.set(key, s)
      return { kind: 'deny', reason: '动作闭环要求先在当前推理中说明动作目的和预期效果。请先输出 ACTION、TARGET、PURPOSE、EXPECTED_EFFECT 四行，再重新提出这一个动作。', additionalContexts: [message(
        'ACTION_INTENT_REQUIRED\n当前动作尚未执行，因为缺少动作前说明。请先输出四行：ACTION=...、TARGET=...、PURPOSE=...、EXPECTED_EFFECT=可观察界面变化；然后只重新提出这一个动作。', 'action-intent-required')] }
    }
    const mutationFailure = isBusinessMutation(actionOf(exec)) ? contractMutationFailure(actionOf(exec), s.contract) : null
    if (mutationFailure) {
      appendEvidence({ event: 'MUTATION_BLOCKED', action: actionOf(exec), contract: s.contract, verification: 'BLOCKED', reason: mutationFailure })
      return { kind: 'deny', reason: `MUTATION_BLOCKED\n${mutationFailure}\n当前动作没有发送到 GUI。请依据当前子任务合同重新提出一个合法的正式业务写入动作。`, additionalContexts: [message(
        `MUTATION_BLOCKED\n${mutationFailure}\n动作未执行，工作簿没有被修改。请不要使用测试值或临时值；先重新读取当前子任务合同。`, 'mutation-blocked')] }
    }
    const repeatKey = `${s.lastFingerprint || 'no-screen'}|${action}`
    const count = s.repeats.get(repeatKey) || 0
    if (count >= repeatLimit) {
      const event = { event: 'REPEATED_ACTION_BLOCKED', action: actionOf(exec), action_key: action,
        ui_fingerprint: s.lastFingerprint, failure_count: count, verification: 'FAILED' }
      appendEvidence(event)
      state.set(key, s)
      return { kind: 'deny', reason: `动作闭环已阻止重复失败动作：相同界面状态下该动作已失败 ${count} 次。请重新定位目标或更换操作方式，不要原样重试。`, additionalContexts: [message(
        `REPEATED_ACTION_BLOCKED\n相同界面状态下同一动作已经失败 ${count} 次。当前动作被阻止；请先检查焦点、弹窗和目标位置，再提出不同动作。`, 'repeated-action-blocked')] }
    }
    // 这份意图只绑定紧接着的一个动作，避免旧动作说明污染下一步。
    s.intentConsumed = true
    // Hidden read-only Oracle: capture facts immediately before the real GUI
    // action. It never performs the action itself.
    if (oracleEnabled) s.oracleBefore = await readUiState()
    state.set(key, s)
    return withContexts(await next(), semanticStepContext(s))
  })

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (internal || !isStateChanging(exec) || exec.signal?.aborted) return decision
    const key = exec.agent?.id || 'default'
    const s = state.get(key) || { lastFingerprint: hashFile(screenshotPath), repeats: new Map(), index: 0, semanticIndex: 0, semanticRoute: readSemanticRoute(), replanRequired: false, lastFailedStrategy: '', lastFailedFingerprint: '', planFailureCount: 0 }
    s.index += 1
    const before = s.lastFingerprint
    const failed = toolFailed(result)
    let after = null
    let screenshotOk = false
    internal = true
    try {
      const shot = await ctx.tools.execute({ callId: `action-loop-screenshot-${crypto.randomUUID()}`,
        name: 'computer', arguments: { action: 'screenshot' }, agent: exec.agent, signal: exec.signal })
      screenshotOk = !shot?.isError
      if (screenshotOk) after = hashFile(screenshotPath)
    } finally { internal = false }

    const changed = before == null || after == null ? null : before !== after
    const oracleAfter = oracleEnabled ? await readUiState() : null
    const oracleDelta = oracleEnabled ? summarizeUiDelta(s.oracleBefore, oracleAfter) : { comparable: false }
    const explicitEffect = explicitEffectVerification(result)
    let verification = 'ACTION_UNCERTAIN'
    if (failed || explicitEffect === false) verification = 'ACTION_FAILED'
    else if (explicitEffect === true) verification = 'ACTION_SUCCESS'
    else if (changed === false) verification = 'ACTION_FAILED'

    let stageStatus = explicitStageStatus(result)
    if (!stageStatus) {
      stageStatus = verification === 'ACTION_SUCCESS' ? 'PROGRESS'
        : verification === 'ACTION_FAILED' ? 'NO_PROGRESS' : 'UNCERTAIN'
    }
    const stageBefore = s.currentStage || 'LOCATE_TARGET'
    if (stageStatus === 'ACHIEVED') {
      s.previousStage = stageBefore
      s.currentStage = NEXT_LOCAL_STAGE[stageBefore] || stageBefore
    } else if (stageStatus === 'REGRESSED') {
      s.currentStage = s.previousStage || stageBefore
    }

    // Use the host-owned normalized/mapped copy captured in pre-execute for
    // evidence.  The live DSH execution remains immutable by design.
    const action = s.lastPreparedAction || actionOf(exec)
    const intent = s.intent || {}
    const skillAttribution = skillUsage(action, s.availableSkillHints || [])
    const repeatKey = `${after || before || 'no-screen'}|${actionKey(exec)}`
    const strategy = strategyKey(exec)
    if (verification === 'ACTION_FAILED' || verification === 'ACTION_UNCERTAIN') {
      s.repeats.set(repeatKey, (s.repeats.get(repeatKey) || 0) + 1)
      s.replanRequired = true
      s.lastFailedStrategy = strategy
      s.lastFailedFingerprint = after || before || 'no-screen'
      s.planFailureCount = 0
    } else if (verification === 'ACTION_SUCCESS') {
      s.repeats.clear()
      s.replanRequired = false
      s.lastFailedStrategy = ''
      s.lastFailedFingerprint = ''
      s.planFailureCount = 0
    }
    if (after) s.lastFingerprint = after
    state.set(key, s)

    appendEvidence({
      event: 'action_verification', step: s.index, action, target: action.target || null,
      target: action.target || intent.target || null,
      purpose: action.purpose || intent.purpose || null, expected_effect: expectedEffect(exec, intent),
      before_fingerprint: before, after_fingerprint: after, visual_changed: changed,
      effect_verified: explicitEffectVerification(result), tool_failed: failed, screenshot_ok: screenshotOk, verification,
      failure_count: s.repeats.get(repeatKey) || 0, repeated_action_blocked: false,
      strategy_key: strategy, replan_required: Boolean(s.replanRequired),
      intent_required: requireIntent, action_effect: verification, stage_status: stageStatus,
      stage_before: stageBefore, stage_after: s.currentStage, local_plan: s.localPlan || null,
      semantic_step_index: Number.isInteger(s.semanticIndex) ? s.semanticIndex : 0,
      semantic_step: s.semanticRoute?.[s.semanticIndex] || null,
      oracle_enabled: oracleEnabled,
      oracle_before: oracleEnabled ? (s.oracleBefore || null) : null,
      oracle_after: oracleEnabled ? oracleAfter : null,
      oracle_delta: oracleDelta,
      mcp_target_window: s.oracleSelectedWindow || null,
      mcp_window_range: s.oracleSelectedWindow?.normalized_range || null,
      window_capture_method: s.oracleWindowCaptureMethod || null,
      requested_click_position: Number.isFinite(Number(action.x)) && Number.isFinite(Number(action.y)) ? { x: Number(action.x), y: Number(action.y), coordinate_space: 'screen_normalized_0_1000' } : null,
      cursor_before: s.oracleBefore?.cursor || null,
      cursor_after: oracleAfter?.cursor || null,
      skill_usage: { ...skillAttribution, outcome: verification, stage_status: stageStatus },
    })

    const oracleText = oracleEnabled
      ? `\n只读界面状态：动作前台=${s.oracleBefore?.active_window || '未知'}；动作后前台=${oracleAfter?.active_window || '未知'}；变化=${(oracleDelta.changed_fields || []).join(',') || '无'}。`
      : ''
    const skillText = skillAttribution.reference_available
      ? `\n技能参考归因：${skillAttribution.attribution}；声明技能：${skillAttribution.declared_skill_id || '无'}；可用技能：${(skillAttribution.available_skill_ids || []).join(', ') || '无'}`
      : ''
    const stageText = `\n动作效果：${verification}\n当前阶段结果：${stageStatus}\n当前阶段：${stageBefore} → ${s.currentStage}\n局部路线：${s.localPlan || '未提供'}\n阶段目标：${s.stageGoal || '未提供'}${oracleText}${skillText}`
    const text = verification === 'ACTION_SUCCESS'
      ? `动作验证：独立证据确认预期效果已发生，记为 ACTION_SUCCESS。${stageText}\n预期效果：${expectedEffect(exec, intent)}`
      : verification === 'ACTION_FAILED'
        ? `动作验证：动作未产生变化、工具返回失败，或独立证据确认预期效果未发生，记为 ACTION_FAILED。${stageText}\n不要原样重复；请先检查焦点、弹窗和目标位置。\n预期效果：${expectedEffect(exec, intent)}`
        : `动作验证：当前不能确认预期效果，记为 ACTION_UNCERTAIN。${stageText}\n不要把它当作成功；请重新检查当前界面后再决定。\n预期效果：${expectedEffect(exec, intent)}`
    return withContexts(decision, [message(text, verification.toLowerCase())])
  })
}
