// Fresh-context semantic ProgressGate-Judge-v2 online adapter.
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import { createHash, randomUUID } from 'node:crypto'

export const name = 'osworld-progress-gate-judge-v2-online'
export const inject = ['agents', 'tools']
const traceDir = process.env.PROGRESS_JUDGE_TRACE_DIR
const evidenceDir = process.env.PROGRESS_JUDGE_EVIDENCE_DIR
const ledgerPath = evidenceDir && path.join(evidenceDir, 'execution_ledger.jsonl')
const auditorEvidenceDir = process.env.GOAL_STATE_AUDITOR_EVIDENCE_DIR
const auditorLedgerPath = auditorEvidenceDir && path.join(auditorEvidenceDir, 'goal_state_auditor.jsonl')
const workspace = process.env.OSWORLD_WORKSPACE || '/tmp'
const model = process.env.PROGRESS_JUDGE_MODEL || 'deepseek-v4-flash-vision-exp'
const baseUrl = (process.env.PROGRESS_JUDGE_BASE_URL || 'https://api.deepseek.com').replace(/\/$/, '')
const key = process.env.DEEPSEEK_API_KEY
const instruction = process.env.PROGRESS_JUDGE_TASK_INSTRUCTION || ''
const priorSummary = process.env.PROGRESS_JUDGE_TASK_STATE_SUMMARY || ''
const windowSize = Math.max(8, Number(process.env.PROGRESS_JUDGE_WINDOW || 10))
const cooldown = Math.max(1, Number(process.env.PROGRESS_JUDGE_COOLDOWN || 1))
const holdSteps = Math.max(1, Number(process.env.PROGRESS_JUDGE_EXECUTE_HOLD_STEPS || 5))
const returnHoldSteps = Math.max(1, Number(process.env.PROGRESS_JUDGE_RETURN_HOLD_STEPS || 4))
const requestTimeoutMs = Math.max(1000, Number(process.env.PROGRESS_JUDGE_TIMEOUT_MS || 30000))
// The persistent plan needs room for a short ordered subgoal list. Keep this
// configurable so experiments can measure the cost, but do not silently let
// the default 256-token response truncate the ledger.
const judgeMaxTokens = Math.max(256, Number(process.env.PROGRESS_JUDGE_MAX_TOKENS || 1024))

function record(value) { if (!evidenceDir) return; try { mkdirSync(evidenceDir, { recursive: true }); appendFileSync(path.join(evidenceDir, 'progress_gate_judge_v2_online.jsonl'), JSON.stringify(value) + '\n') } catch {} }
// LongHorizon-style append-only run ledger.  It stores observations and
// classifications as events; it never rewrites Host state and never treats an
// agent claim as proof of task completion.
function ledger(value) { if (!ledgerPath) return; try { mkdirSync(evidenceDir, { recursive: true }); appendFileSync(ledgerPath, JSON.stringify({ ts: new Date().toISOString(), ...value }) + '\n') } catch {} }
function rows() { const file = traceDir && path.join(traceDir, 'traj.jsonl'); if (!file || !existsSync(file)) return []; return readFileSync(file, 'utf8').split(/\r?\n/).filter(Boolean).flatMap(x => { try { return [JSON.parse(x)] } catch { return [] } }) }
function image() { const file = path.join(workspace, 'osworld_screen.png'); if (!existsSync(file)) return null; try { return `data:image/png;base64,${readFileSync(file).toString('base64')}` } catch { return null } }
function fingerprint() {
  const file = path.join(workspace, 'osworld_screen.png')
  if (!existsSync(file)) return null
  try {
    const data = readFileSync(file)
    const sample = Buffer.concat([data.subarray(0, 4096), data.subarray(Math.max(0, data.length - 4096))])
    return `${data.length}:${createHash('sha256').update(sample).digest('hex')}`
  } catch { return null }
}
function listField(text, name) { const m = new RegExp(`${name}\\s*=\\s*(\\[[^\\n]*\\])`, 'i').exec(text); if (!m) return []; try { const value = JSON.parse(m[1]); return Array.isArray(value) ? value.map(String).slice(0, 20) : [] } catch { return [] } }
function checklistField(text) { const m = /SOURCE_CHECKLIST\s*=\s*(\[[^\n]*\])/i.exec(text); if (!m) return []; try { const value = JSON.parse(m[1]); return Array.isArray(value) ? value.filter(x => x && typeof x === 'object').slice(0, 20) : [] } catch { return [] } }
function mergeChecklist(existing, incoming) { const merged = existing.map(item => ({ ...item, evidence_steps: [...item.evidence_steps] })); for (const raw of incoming) { const item = { id: String(raw.id || raw.requirement || ''), requirement: String(raw.requirement || raw.id || ''), confirmed: raw.confirmed === true, evidence_steps: Array.isArray(raw.evidence_steps) ? raw.evidence_steps.map(String).slice(0, 10) : [] }; if (!item.id) continue; const found = merged.find(x => x.id === item.id); if (!found) merged.push(item); else { found.confirmed = found.confirmed || item.confirmed && item.evidence_steps.length > 0; found.evidence_steps = [...new Set([...found.evidence_steps, ...item.evidence_steps])].slice(0, 10) } } return merged.slice(0, 20) }
function parse(text) { const m = text.match(/PHASE\s*=\s*(ENVIRONMENT_PREP|SOURCE_READING|RETURN_TO_TARGET|NAVIGATION|BUSINESS_EXECUTION|RECOVERY).*?STATE\s*=\s*(OBSERVE|EXECUTE|RECOVER).*?CONFIDENCE\s*=\s*(0(?:\.\d+)?|1(?:\.0+)?)/is); const located = /TARGET_OBJECT_LOCATED\s*=\s*(TRUE|FALSE)/i.exec(text)?.[1]?.toUpperCase() === 'TRUE'; const sourceSufficient = /SOURCE_INFORMATION_SUFFICIENT\s*=\s*(TRUE|FALSE)/i.exec(text)?.[1]?.toUpperCase() === 'TRUE'; const sourceEndVisible = /SOURCE_END_VISIBLE\s*=\s*(TRUE|FALSE)/i.exec(text)?.[1]?.toUpperCase() === 'TRUE'; const sourceContentEmptyMatch = /SOURCE_CONTENT_EMPTY\s*=\s*(TRUE|FALSE)/i.exec(text); const sourceContentEmpty = sourceContentEmptyMatch ? sourceContentEmptyMatch[1].toUpperCase() === 'TRUE' : undefined; const sourceSubstantiveMatch = /SOURCE_SUBSTANTIVE_CONTENT_REMAINING\s*=\s*(TRUE|FALSE)/i.exec(text); const sourceSubstantiveRemaining = sourceSubstantiveMatch ? sourceSubstantiveMatch[1].toUpperCase() === 'TRUE' : undefined; const foregroundApp = /FOREGROUND_APP\s*=\s*(SOURCE|TARGET|OTHER|UNCERTAIN)/i.exec(text)?.[1]?.toUpperCase() || 'UNCERTAIN'; const targetRegion = /TARGET_REGION_VISIBLE\s*=\s*(TRUE|FALSE)/i.exec(text)?.[1]?.toUpperCase() === 'TRUE'; const targetEditable = /TARGET_REGION_EDITABLE\s*=\s*(TRUE|FALSE)/i.exec(text)?.[1]?.toUpperCase() === 'TRUE'; const focusBlocker = /FOCUS_BLOCKER\s*=\s*(TRUE|FALSE)/i.exec(text)?.[1]?.toUpperCase() === 'TRUE'; const targetReady = foregroundApp === 'TARGET' && targetRegion && targetEditable && !focusBlocker; const requirements = listField(text, 'SOURCE_REQUIREMENTS'); const confirmedFacts = listField(text, 'CONFIRMED_SOURCE_FACTS'); const unresolvedQuestions = listField(text, 'UNRESOLVED_SOURCE_QUESTIONS'); const checklist = checklistField(text); const coverageComplete = checklist.length > 0 && checklist.every(x => x.confirmed === true && Array.isArray(x.evidence_steps) && x.evidence_steps.length > 0) && unresolvedQuestions.length === 0; const base = { target_object_located: located, source_information_sufficient: sourceSufficient, source_end_visible: sourceEndVisible, source_content_empty: sourceContentEmpty, source_substantive_content_remaining: sourceSubstantiveRemaining, foreground_app: foregroundApp, target_region_visible: targetRegion, target_region_editable: targetEditable, focus_blocker: focusBlocker, target_application_ready: targetReady, source_requirements: requirements, confirmed_source_facts: confirmedFacts, unresolved_source_questions: unresolvedQuestions, source_checklist: checklist, source_coverage_complete: coverageComplete }; if (!m) return { phase: 'NAVIGATION', state: 'OBSERVE', confidence: 0, ...base, parse_mode: 'fallback', raw: text.slice(0, 2000) }; const phase = m[1].toUpperCase(); let state = m[2].toUpperCase(); if (phase !== 'BUSINESS_EXECUTION') state = state === 'RECOVER' ? state : 'OBSERVE'; return { phase, state, confidence: Number(m[3]), ...base, parse_mode: 'fixed-line', raw: text.slice(0, 2000) } }
function mutationIssued(row) { return /computer\(action=['"](?:type|write|paste)['"]/i.test(String(row?.action || '')) || /computer\(action=['"]keypress['"].*(?:enter|return|delete|backspace|ctrl\+v)/i.test(String(row?.action || '')) }
function candidateBusinessMutation(exec) {
  if (exec?.name !== 'computer') return false
  const a = exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}
  const kind = String(a.action || '').toLowerCase()
  const text = String(a.text || '')
  if (!['type', 'write', 'paste'].includes(kind)) return false
  // File names, cell references and short navigation strings are preparation;
  // tabular/formula-like input is only a candidate until screenshot evidence
  // confirms that the target business region changed.
  if (/\.(pdf|xlsx?|csv|txt)$/i.test(text) || /^[$A-Z]{1,3}\$?\d+(?::[$A-Z]{1,3}\$?\d+)?$/i.test(text.trim())) return false
  if (/^(?:'[^']+'|[A-Za-z_][A-Za-z0-9_ ]*)![$A-Z]{1,3}\$?\d+(?::[$A-Z]{1,3}\$?\d+)?$/i.test(text.trim())) return false
  return text.length >= 2 && (/\t|\n|=|\d|%/.test(text))
}
function actionClass(row) { const action = String(row?.action || '').toLowerCase(); if (!action) return 'unknown'; if (/type|write|paste/.test(action)) return 'input'; if (/scroll|click|double_click|move|keypress|hotkey/.test(action)) return 'navigation_or_control'; if (/wait/.test(action)) return 'wait'; return 'other' }
function updateActionLedger(host, row) {
  if (!row) return
  const action = String(row.action || '')
  const response = String(row.response || '')
  const step = Number(row.step_num || 0)
  if (host.last_action_ledger_step === step) return
  host.last_action_ledger_step = step
  const outcome = classifyExecutionOutcome(row)
  host.last_action_effect = { step, action: action.slice(0, 300), outcome: outcome.class, evidence: outcome.evidence }
  // MemGUI-Agent adaptation: keep a compact folded action history and one
  // recent step record. Unlike ConAct, these fields are Host-owned and do not
  // require changing the DeepSeek action protocol.
  const record = { step, action_class: actionClass(row), action: action.slice(0, 240), outcome: outcome.class }
  host.recent_step_record = record
  host.folded_action_history = [...(host.folded_action_history || []), record].slice(-12)
  if (/keypress|hotkey/i.test(action) && /ctrl\+o|control\+o/i.test(action)) {
    host.pending_ui_events = [...(host.pending_ui_events || []).filter(x => x.type !== 'possible_open_file_dialog'), {
      type: 'possible_open_file_dialog', step, source: 'Ctrl+O', status: 'awaiting_screenshot_confirmation'
    }].slice(-8)
  }
  if (/dialog|modal|file chooser|open\(o\)|cancel/i.test(response) && !/no dialog|dialog (?:is )?closed|closed successfully/i.test(response)) {
    host.pending_ui_events = [...(host.pending_ui_events || []).filter(x => x.step !== step), {
      type: 'possible_modal_blocker', step, source: 'agent/tool observation', status: 'awaiting_screenshot_confirmation', evidence: response.slice(0, 240)
    }].slice(-8)
  }
}
function updateUiLedgerFromJudge(host, raw) {
  const text = String(raw || '')
  if (!/ACTIVE_UI_BLOCKERS\s*=/i.test(text)) return
  const previous = [...(host.unresolved_ui_states || [])]
  host.unresolved_ui_states = listField(text, 'ACTIVE_UI_BLOCKERS')
    .filter(value => !/^(none|无|no[_ -]?blockers?)$/i.test(value.trim()))
    .slice(0, 8)
  if (host.unresolved_ui_states.length === 0) host.pending_ui_events = []
  host.folded_ui_state = {
    foreground_app: host.foreground_app || 'UNCERTAIN',
    target_application_ready: Boolean(host.target_application_ready),
    target_region_visible: Boolean(host.target_region_visible),
    target_region_editable: Boolean(host.target_region_editable),
    focus_blocker: Boolean(host.focus_blocker),
    active_blockers: [...host.unresolved_ui_states],
    screenshot_fingerprint: fingerprint(),
    last_observed_step: host.last_action_ledger_step,
  }
  ledger({ event: 'ui_state_update', status: host.unresolved_ui_states.length ? 'unresolved' : 'clear', previous, current: host.unresolved_ui_states, source: 'judge_current_screenshot' })
}
const SUBGOAL_STATES = new Set(['PENDING', 'READY', 'LOCATING', 'MUTATING', 'VERIFYING', 'COMPLETED', 'BLOCKED'])
const SUBGOAL_PROGRESS = { PENDING: 0, READY: 1, LOCATING: 2, MUTATING: 3, VERIFYING: 4, COMPLETED: 5, BLOCKED: 6 }
// LongHorizon-Harness adaptation (types.py/role_prompts.py, commit a1dd930):
// retain its routed single-subtask contract, acceptance criteria, dependency,
// boundary and audit-reference fields without importing its Python runtime.
const SUBGOAL_ROUTES = new Set(['GUI', 'CLI', 'CLI+GUI'])
function stringList(value, limit = 12) { return Array.isArray(value) ? value.map(String).map(x => x.trim()).filter(Boolean).slice(0, limit) : [] }
function targetValues(value, limit = 24) {
  if (!Array.isArray(value)) return []
  return value.slice(0, limit).filter(item => item && typeof item === 'object').map(item => ({
    target: String(item.target || item.cell || item.region || '').trim().slice(0, 300),
    expected_value: String(item.expected_value || item.value || item.expected || '').trim().slice(0, 800),
  })).filter(item => item.target && item.expected_value)
}
function normalizeSubgoal(raw, index) {
  if (!raw || typeof raw !== 'object') return null
  const id = String(raw.id || raw.subgoal_id || `subgoal-${index + 1}`).trim()
  const title = String(raw.title || raw.name || raw.goal || '').trim()
  if (!id || !title) return null
  const requested = String(raw.status || 'PENDING').toUpperCase()
  const route = String(raw.route || raw.owner || 'GUI').toUpperCase()
  return {
    id,
    title: title.slice(0, 300),
    task: String(raw.task || raw.instruction || title).trim().slice(0, 800),
    route: SUBGOAL_ROUTES.has(route) ? route : 'GUI',
    status: SUBGOAL_STATES.has(requested) ? requested : 'PENDING',
    target: String(raw.target || raw.target_region || '').trim().slice(0, 300),
    expected: String(raw.expected || raw.success_criteria || '').trim().slice(0, 500),
    expected_state: String(raw.expected_state || raw.target_state || '').trim().slice(0, 600),
    acceptance_criteria: stringList(raw.acceptance_criteria || raw.acceptance || raw.criteria, 6),
    depends_on: stringList(raw.depends_on, 12),
    boundaries: stringList(raw.boundaries || raw.constraints, 8),
    allowed_changes: stringList(raw.allowed_changes || raw.permitted_changes, 10),
    preserve_constraints: stringList(raw.preserve_constraints || raw.preserve || raw.keep_unchanged, 10),
    target_scope: stringList(raw.target_scope || raw.allowed_targets, 16),
    expected_values: targetValues(raw.expected_values || raw.targets),
    allowed_actions: stringList(raw.allowed_actions, 10),
    forbidden_actions: stringList(raw.forbidden_actions, 10),
    recovery: stringList(raw.recovery || raw.recovery_actions, 8),
    blockers: stringList(raw.blockers, 8),
    related_audit_reports: stringList(raw.related_audit_reports || raw.audit_refs, 8),
    related_audited_state: String(raw.related_audited_state || '').trim().slice(0, 800),
    evidence: stringList(raw.evidence, 8),
    attempts: Number.isFinite(Number(raw.attempts)) ? Math.max(0, Number(raw.attempts)) : 0,
  }
}
function mergeSubgoalLedger(host, incoming) {
  if (!Array.isArray(incoming) || !incoming.length) return
  const existing = new Map((host.subgoals || []).map(item => [item.id, item]))
  for (let index = 0; index < incoming.length; index += 1) {
    const item = normalizeSubgoal(incoming[index], index)
    if (!item) continue
    const old = existing.get(item.id)
    // Completion is Host-owned. A Judge plan may propose COMPLETED, but that
    // proposal is only a verification candidate until an independent readback
    // or Goal-State Auditor records evidence.
    if (old?.status === 'COMPLETED') item.status = 'COMPLETED'
    else if (item.status === 'COMPLETED') item.status = 'VERIFYING'
    else if (SUBGOAL_STATES.has(old?.status) && (SUBGOAL_PROGRESS[old.status] || 0) > (SUBGOAL_PROGRESS[item.status] || 0)) item.status = old.status
    existing.set(item.id, { ...old, ...item, evidence: [...new Set([...(old?.evidence || []), ...item.evidence])].slice(-8) })
  }
  host.subgoals = [...existing.values()].slice(0, 32)
  host.completed_subgoals = host.subgoals.filter(item => item.status === 'COMPLETED').map(item => item.id)
  host.missing_subgoals = host.subgoals.filter(item => item.status !== 'COMPLETED').map(item => item.id)
  const requested = String(host.requested_active_subgoal_id || '').trim()
  const candidate = host.subgoals.find(item => item.id === requested && item.status !== 'COMPLETED' && item.depends_on.every(id => host.completed_subgoals.includes(id)))
  if (candidate) host.active_subgoal_id = candidate.id
  const active = host.subgoals.find(item => item.id === host.active_subgoal_id)
  if (!active || active.status === 'COMPLETED' || !active.depends_on.every(id => host.completed_subgoals.includes(id))) {
    const next = host.subgoals.find(item => item.status !== 'COMPLETED' && item.depends_on.every(id => host.completed_subgoals.includes(id)))
    host.active_subgoal_id = next?.id || ''
  }
  ledger({ event: 'subgoal_state_update', active_subgoal_id: host.active_subgoal_id, completed_subgoals: host.completed_subgoals, missing_subgoals: host.missing_subgoals })
}
function activeSubgoal(host) {
  const item = (host.subgoals || []).find(value => value.id === host.active_subgoal_id)
  return item && item.status !== 'COMPLETED' ? item : null
}
function completeEvidenceBackedSetupSubgoals(host) {
  const sourceReady = Boolean(host.source_completion_evidence || host.source_information_sufficient)
  const targetReady = Boolean(host.target_application_ready)
  for (const item of host.subgoals || []) {
    if (item.status === 'COMPLETED' || item.status === 'BLOCKED') continue
    const text = `${item.title || ''} ${item.target || ''} ${item.expected || ''}`.toLowerCase()
    const sourceSetup = /source|memo|document|资料|阅读|read/.test(text) && !/repair|修复|修改/.test(text)
    const targetSetup = /workbook|target application|open target|load target|工作簿|目标应用/.test(text) && !/repair|修复|修改/.test(text)
    if (sourceReady && sourceSetup) { item.status = 'COMPLETED'; item.evidence = [...new Set([...(item.evidence || []), 'host-source-completion-evidence'])].slice(-8) }
    else if (targetReady && targetSetup) { item.status = 'COMPLETED'; item.evidence = [...new Set([...(item.evidence || []), 'host-target-ready-evidence'])].slice(-8) }
  }
  host.completed_subgoals = (host.subgoals || []).filter(item => item.status === 'COMPLETED').map(item => item.id)
  host.missing_subgoals = (host.subgoals || []).filter(item => item.status !== 'COMPLETED').map(item => item.id)
  const active = (host.subgoals || []).find(item => item.id === host.active_subgoal_id)
  if (!active || active.status === 'COMPLETED' || !active.depends_on.every(id => host.completed_subgoals.includes(id))) {
    const next = (host.subgoals || []).find(item => item.status !== 'COMPLETED' && item.status !== 'BLOCKED' && item.depends_on.every(id => host.completed_subgoals.includes(id)))
    host.active_subgoal_id = next?.id || ''
  }
}
function syncAuditorState(host) {
  if (!auditorLedgerPath || !existsSync(auditorLedgerPath)) return
  let events = []
  try { events = readFileSync(auditorLedgerPath, 'utf8').split(/\r?\n/).filter(Boolean).flatMap(line => { try { return [JSON.parse(line)] } catch { return [] } }) } catch { return }
  const judgments = events.filter(item => item.phase === 'judgment' && item.status)
  const judgment = judgments.at(-1)
  if (!judgment || host.last_auditor_id === judgment.audit_id) return
  const audit = events.find(item => item.phase === 'audit' && item.audit_id === judgment.audit_id)
  const active = activeSubgoal(host)
  host.last_auditor_id = judgment.audit_id
  host.last_auditor_status = judgment.status
  host.last_auditor_evidence = String(judgment.evidence || '').slice(0, 800)
  if (!active) return
  if (judgment.status === 'COMPLETED' && audit?.screenshot_ok && audit?.read_image_ok) {
    active.status = 'COMPLETED'
    active.evidence = [...new Set([...(active.evidence || []), `audit-${judgment.audit_id}:COMPLETED`])].slice(-8)
    host.completed_subgoals = [...new Set([...(host.completed_subgoals || []), active.id])]
    host.missing_subgoals = (host.subgoals || []).filter(item => item.status !== 'COMPLETED').map(item => item.id)
    host.last_subgoal_verification = { subgoal_id: active.id, status: 'COMPLETED', audit_id: judgment.audit_id }
    const next = host.subgoals.find(item => item.status !== 'COMPLETED' && item.depends_on.every(id => host.completed_subgoals.includes(id)))
    host.active_subgoal_id = next?.id || ''
    ledger({ event: 'subgoal_completed', subgoal_id: active.id, audit_id: judgment.audit_id, evidence: active.evidence })
  } else if (judgment.status === 'NOT_COMPLETED') {
    active.status = 'BLOCKED'
    host.last_subgoal_verification = { subgoal_id: active.id, status: 'NOT_COMPLETED', audit_id: judgment.audit_id, failure_class: 'auditor_reported_failure' }
    ledger({ event: 'subgoal_blocked', subgoal_id: active.id, audit_id: judgment.audit_id, evidence: host.last_auditor_evidence })
  }
}
function extractJsonValue(text, label) {
  const start = String(text || '').search(new RegExp(`${label}\\s*=\\s*`, 'i'))
  if (start < 0) return null
  const offset = String(text || '').slice(start).search(/[\[{]/)
  if (offset < 0) return null
  const source = String(text || '').slice(start + offset)
  const opener = source[0]
  const closer = opener === '{' ? '}' : ']'
  let depth = 0; let quoted = false; let escaped = false
  for (let index = 0; index < source.length; index += 1) {
    const char = source[index]
    if (quoted) { if (escaped) escaped = false; else if (char === '\\') escaped = true; else if (char === '"') quoted = false; continue }
    if (char === '"') { quoted = true; continue }
    if (char === opener) depth += 1
    else if (char === closer) { depth -= 1; if (depth === 0) { try { return JSON.parse(source.slice(0, index + 1)) } catch { return null } } }
  }
  return null
}
function trajectoryMeta(recent) { let navigationStreak = 0; for (const row of [...recent].reverse()) { if (actionClass(row) === 'navigation_or_control') navigationStreak += 1; else break } const lastMutation = [...recent].reverse().find(row => mutationIssued(row)); return { recent_action_classes: recent.map(actionClass), consecutive_navigation_or_control: navigationStreak, steps_since_recent_mutation: lastMutation ? Math.max(0, Number(recent.at(-1)?.step_num || 0) - Number(lastMutation.step_num || 0)) : null } }
function currentPlan(host) { if (host.unresolved_ui_states?.length) return { phase: 'RECOVER', completed: '已保存任务进度，不会被当前弹窗覆盖', pending: `未解决界面状态：${host.unresolved_ui_states.join('、')}`, next: '先处理并截图确认这些界面状态已消失，再继续原任务' }; if (host.pending_ui_events?.length) return { phase: 'VERIFY_UI', completed: '上一动作已经记录，长期任务状态继续保留', pending: `待确认界面事件：${host.pending_ui_events.map(x => x.source || x.type).join('、')}`, next: '先截图并读取当前界面，确认待确认状态，再继续任务动作' }; if (host.focus_blocker || host.tool_failure_evidence) return { phase: 'RECOVER', completed: '已记录工具或焦点问题', pending: '恢复可操作界面', next: '先截图确认界面，再恢复焦点或更换动作' }; if (!host.source_information_sufficient) return { phase: 'READ_SOURCE', completed: host.confirmed_source_facts.length ? `已确认 ${host.confirmed_source_facts.length} 项资料事实` : '尚未确认资料事实', pending: host.source_requirements.length ? `仍需确认 ${host.source_requirements.length} 项资料要求` : '确认源资料是否已读到末尾', next: '继续查看当前源资料的下一页或下一段，并记录证据' }; if (!host.target_application_ready) return { phase: 'RETURN_TARGET', completed: '资料信息已锁定', pending: '目标应用尚未确认可编辑', next: '切回目标应用并确认前台、目标区域和焦点' }; if (!host.target_ready) return { phase: 'LOCATE', completed: '目标应用已就绪', pending: '业务目标位置尚未确认', next: '定位已知业务目标，不再重新阅读源资料' }; const subgoal = activeSubgoal(host); if (subgoal) { if (subgoal.status === 'BLOCKED') return { phase: 'RECOVER', completed: `${host.completed_subgoals.length}/${host.subgoals.length} 个子目标已完成`, pending: `${subgoal.title} 未通过审计`, next: '根据审计失败证据重新定位或更换动作，修复后重新验证' }; const hasSemanticContract = Boolean(subgoal.target || subgoal.expected || subgoal.expected_state || subgoal.target_scope?.length || subgoal.expected_values?.length || subgoal.acceptance_criteria?.length); if (subgoal.status === 'MUTATING' && !hasSemanticContract) return { phase: 'PLAN_INCOMPLETE', completed: `${host.completed_subgoals.length}/${host.subgoals.length} 个子目标已完成`, pending: `${subgoal.title} 缺少目标对象、预期状态或验收条件`, next: 'Manager 必须补齐语义目标、预期状态、允许变化和完成条件；不要规定固定坐标' }; return { phase: subgoal.status === 'VERIFYING' ? 'VERIFY' : 'MUTATE', completed: `${host.completed_subgoals.length}/${host.subgoals.length} 个子目标已完成`, pending: `${subgoal.title}${subgoal.target ? `；目标：${subgoal.target}` : ''}${subgoal.expected || subgoal.expected_state ? `；完成条件：${subgoal.expected || subgoal.expected_state}` : ''}`, next: subgoal.status === 'VERIFYING' ? '回读并审计当前子目标；未确认前不要切换' : '先规划当前子任务的语义阶段，再一次执行一个实际动作，完成后立即验证' } }; return { phase: 'MUTATE', completed: '资料和目标位置已确认', pending: host.pending_business_goal || '待执行业务修改', next: '执行一个明确的业务修改，然后截图验证' } }
function planMessage(step, host) {
  const plan = currentPlan(host)
  const pending = (host.pending_ui_events || []).map(x => `第${x.step}步：${x.source || x.type}（${x.status}）`).join('；') || '无'
  const unresolved = (host.unresolved_ui_states || []).join('、') || '无'
  const last = host.last_action_effect ? `第${host.last_action_effect.step}步 ${host.last_action_effect.outcome}：${host.last_action_effect.evidence || host.last_action_effect.action}` : '无'
  const active = activeSubgoal(host)
  const subgoals = (host.subgoals || []).map(x => `${x.id}:${x.status}`).join('，') || '尚未生成'
  const contract = host.task_contract_fields || {}
  const criteria = active?.acceptance_criteria?.join('；') || active?.expected || '尚未定义'
  const dependencies = active?.depends_on?.join('、') || '无'
  const targets = active?.expected_values?.map(item => `${item.target}=${item.expected_value}`).join('；') || '尚未定义'
  const text = `当前任务状态（Harness 实时账本，第 ${step} 步）\n当前阶段：${plan.phase}\n已完成：${plan.completed}\n待完成：${plan.pending}\n稳定任务契约：目标状态=${contract.target_state || '尚未定义'}；状态载体=${contract.state_carrier || '尚未定义'}；持久化边界=${contract.persistence_boundary || '尚未定义'}\n子目标账本：${subgoals}\n当前唯一子目标：${active ? `${active.id}；路线=${active.route}；任务=${active.task || active.title}` : '尚未确定'}\n当前子目标目标范围：${active?.target_scope?.join('、') || '尚未定义'}\n当前子目标预期状态：${active?.expected_state || active?.expected || '尚未定义'}\n当前子目标允许变化：${active?.allowed_changes?.join('、') || '由 Executor 根据界面选择'}\n当前子目标必须保持：${active?.preserve_constraints?.join('、') || active?.boundaries?.join('；') || '无关内容保持不变'}\n当前子目标正式目标值：${targets}\n允许动作：${active?.allowed_actions?.join('、') || '不规定固定坐标或动作顺序'}\n禁止动作：${active?.forbidden_actions?.join('、') || '无'}\n失败恢复：${active?.recovery?.join('、') || '根据动作验证结果重新规划'}\n当前子目标验收标准：${criteria}\n当前子目标依赖：${dependencies}\n当前子目标边界：${active?.boundaries?.join('；') || '只处理当前子目标'}\n当前子目标阻塞：${active?.blockers?.join('；') || '无'}\n未解决界面状态：${unresolved}\n待确认的新界面状态：${pending}\n最近动作结果：${last}\n下一步：${plan.next}\n必须先处理未解决状态；未被截图、回读或独立审计确认解决前，不要开启新的任务动作。不要只根据最近一两步重新猜测；历史状态只有在新的证据明确证明后才能更新。`
  return { id: randomUUID(), role: 'user', content: [{ type: 'text', text }], source: { kind: 'plugin', plugin: name, form: 'persistent-current-state', step } }
}
function classifyExecutionOutcome(row) {
  if (!row) return { class: 'none', evidence: 'no preceding action' }
  const action = String(row.action || '')
  const response = String(row.response || '')
  const text = `${action}\n${response}`
  if (/HTTP\s*5\d\d|server error|read-only file system|connection refused|timeout|timed out|tool failure|run_python.*failed/i.test(text)) {
    return { class: 'tool_failure', evidence: response.slice(0, 500) }
  }
  if (/did(?:n't| not) (?:register|change|switch|work)|did not (?:register|change|switch|work)|invalid reference|still (?:on|showing)|no change|failed to/i.test(response)) {
    return { class: 'model_execution_error', evidence: response.slice(0, 500) }
  }
  if (mutationIssued(row)) return { class: 'action_issued_unverified', evidence: 'mutation action issued; independent verification required' }
  return { class: 'no_failure_evidence', evidence: 'no failure signal in action result' }
}
function advanceHostState(host, decision) {
  const task = decision.task_state || {}
  let candidate = {}
  const parsed = extractJsonValue(String(decision.raw || ''), 'PERSISTENT_STATE')
  if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) candidate = parsed
  if (Array.isArray(candidate.confirmed_facts)) host.confirmed_facts = [...new Set([...host.confirmed_facts, ...candidate.confirmed_facts.map(String)])].slice(-12)
  if (Array.isArray(decision.source_requirements)) host.source_requirements = [...new Set([...host.source_requirements, ...decision.source_requirements.map(String)])].slice(-20)
  if (Array.isArray(decision.confirmed_source_facts)) host.confirmed_source_facts = [...new Set([...host.confirmed_source_facts, ...decision.confirmed_source_facts.map(String)])].slice(-20)
  if (Array.isArray(decision.unresolved_source_questions)) host.unresolved_source_questions = [...new Set(decision.unresolved_source_questions.map(String))].slice(-20)
  if (Array.isArray(decision.source_checklist) && decision.source_checklist.length) host.source_checklist = mergeChecklist(host.source_checklist, decision.source_checklist)
  if (Array.isArray(candidate.source_requirements)) host.source_requirements = [...new Set([...host.source_requirements, ...candidate.source_requirements.map(String)])].slice(-20)
  if (Array.isArray(candidate.confirmed_source_facts)) host.confirmed_source_facts = [...new Set([...host.confirmed_source_facts, ...candidate.confirmed_source_facts.map(String)])].slice(-20)
  if (Array.isArray(candidate.unresolved_source_questions)) host.unresolved_source_questions = [...new Set(candidate.unresolved_source_questions.map(String))].slice(-20)
  if (candidate.task_contract && typeof candidate.task_contract === 'object' && !Array.isArray(candidate.task_contract)) {
    // LongHorizon's stable contract is separate from the per-round plan. Keep
    // the same distinction in the JSON ledger while retaining task_contract
    // as a compact backwards-compatible field.
    host.task_contract_fields = {
      target_state: String(candidate.task_contract.target_state || '').trim().slice(0, 800),
      state_carrier: String(candidate.task_contract.state_carrier || '').trim().slice(0, 400),
      authoritative_inputs: stringList(candidate.task_contract.authoritative_inputs, 12),
      persistence_boundary: String(candidate.task_contract.persistence_boundary || '').trim().slice(0, 500),
      acceptance_constraints: stringList(candidate.task_contract.acceptance_constraints, 12),
    }
    host.task_contract = JSON.stringify(host.task_contract_fields)
  } else if (typeof candidate.task_contract === 'string' && candidate.task_contract.trim()) host.task_contract = candidate.task_contract.trim().slice(0, 2400)
  if (Array.isArray(candidate.subgoals)) {
    host.requested_active_subgoal_id = String(candidate.active_subgoal_id || '').trim()
    mergeSubgoalLedger(host, candidate.subgoals)
  }
  if (candidate.source_coverage_complete === true) host.source_coverage_complete = true
  host.source_coverage_complete = host.source_checklist.length > 0 && host.source_checklist.every(item => item.confirmed && item.evidence_steps.length > 0) && host.unresolved_source_questions.length === 0
  host.source_information_sufficient = host.source_coverage_complete
  host.source_end_visible = task.source_end_visible === true || candidate.source_end_visible === true
  host.source_content_empty = task.source_content_empty === true || candidate.source_content_empty === true
  if (typeof task.source_substantive_content_remaining === 'boolean') host.source_substantive_content_remaining = task.source_substantive_content_remaining
  else if (typeof candidate.source_substantive_content_remaining === 'boolean') host.source_substantive_content_remaining = candidate.source_substantive_content_remaining
  const currentFingerprint = fingerprint()
  host.source_stable_observations = currentFingerprint && currentFingerprint === host.source_last_fingerprint
    ? Number(host.source_stable_observations || 0) + 1
    : 1
  host.source_last_fingerprint = currentFingerprint
  // Generic end-of-source evidence: when the Judge explicitly identifies the
  // end of the source and says that no substantive body text remains, this is
  // sufficient evidence on its own. Footers/page numbers do not require a
  // second read. A second screenshot is reserved for an uncertain or
  // contradictory end-of-source judgment, rather than being mandatory for
  // every document.
  const noSubstantiveContentRemaining = host.source_substantive_content_remaining === false
    || (host.source_content_empty && host.source_substantive_content_remaining !== true)
  if (host.source_end_visible && noSubstantiveContentRemaining) {
    host.source_information_sufficient = true
    host.source_coverage_complete = true
    host.source_completion_evidence = 'explicit_end_of_source_without_substantive_text'
  }
  // Completion is a monotonic fact. Later screenshots of the target
  // application may omit source-end fields, but must not reopen source
  // reading or erase the evidence already accepted by the Host.
  if (host.source_completion_evidence) {
    host.source_information_sufficient = true
    host.source_coverage_complete = true
  }
  if (!host.pending_business_goal && (task.concrete_business_goal_available || candidate.pending_business_goal)) host.pending_business_goal = candidate.pending_business_goal || 'pending business mutation'
  if (task.target_object_located && task.target_application_ready) host.target_ready = true
  if (candidate.target_ready === true) host.target_ready = true
  if (candidate.navigation_supports_goal === true) host.navigation_supports_goal = true
  // Unlike confirmed facts, these are current screenshot evidence and must
  // not be monotonic: a later window switch can make the target unavailable.
  host.foreground_app = decision.foreground_app || 'UNCERTAIN'
  host.target_region_visible = task.target_region_visible === true || candidate.target_region_visible === true
  host.target_region_editable = task.target_region_editable === true || candidate.target_region_editable === true
  host.focus_blocker = task.focus_blocker === true || candidate.focus_blocker === true
  host.target_application_ready = host.foreground_app === 'TARGET' && host.target_region_visible && host.target_region_editable && !host.focus_blocker
  host.folded_ui_state = {
    ...(host.folded_ui_state || {}),
    foreground_app: host.foreground_app,
    target_application_ready: host.target_application_ready,
    target_region_visible: host.target_region_visible,
    target_region_editable: host.target_region_editable,
    focus_blocker: host.focus_blocker,
    active_blockers: [...(host.unresolved_ui_states || [])],
    screenshot_fingerprint: currentFingerprint,
    last_observed_step: host.last_action_ledger_step,
  }
  // Active evidence only; a recoverable failure must not permanently block
  // later execution after a clean observation window.
  host.tool_failure_evidence = task.recent_tool_failure === true || task.unresolved_blocker === true
  // This transition is owned by the Host: once source information is
  // sufficient, a source-app navigation loop must not erase that fact.
  if (host.source_information_sufficient && host.foreground_app !== 'TARGET' && host.pending_business_goal) {
    decision.phase = 'RETURN_TO_TARGET'
    decision.state = 'OBSERVE'
    decision.return_to_target = true
  }
  const readyForMutation = task.required_information_observed === true
    && host.target_application_ready
    && task.target_object_located === true
    && task.concrete_business_goal_available === true
    && task.recent_new_information === false
    && !host.tool_failure_evidence
  // The host owns the transition.  Do not require the fresh Judge to label
  // the phase BUSINESS_EXECUTION first; it may keep calling the same state
  // NAVIGATION while the persistent evidence already says to execute.
  if (host.pending_business_goal && host.target_ready && readyForMutation) { decision.state = 'EXECUTE'; decision.host_override = true }
  completeEvidenceBackedSetupSubgoals(host)
  decision.host_state = { ...host }
  return decision
}
function controlMessage(step, held, overdue = false, stage = 'MUTATE') {
  const text = overdue
    ? 'EXECUTE signal was not followed by a mutation in the allowed window. Stop broad observation and either issue the clearest existing business-state mutation now or report the concrete blocker; do not repeat navigation without a blocker.'
    : stage === 'LOCATE'
      ? 'EXECUTE signal is active. Only perform the minimum target-positioning action needed for the already-known business goal; do not reopen documents, inspect unrelated sheets, zoom, or re-plan. After positioning, issue the business mutation.'
      : 'EXECUTE signal is active and the target should already be positioned. In this turn issue the clearest existing business-state mutation (type/paste/edit), then verify it. Do not continue broad observation or navigation.'
  return { id: randomUUID(), role: 'user', content: [{ type: 'text', text: `<system-reminder>ProgressGate-Judge-v2 ${held ? 'continued' : 'signal'}: ${text}</system-reminder>` }], source: { kind: 'plugin', plugin: name, form: 'progress-gate-judge-v2', step } }
}
function returnToTargetMessage(step) { return { id: randomUUID(), role: 'user', content: [{ type: 'text', text: '<system-reminder>ProgressGate phase RETURN_TO_TARGET: source information is sufficient and the pending business goal is established. Stop reading or re-checking source material. Return to the task target application, then perform only the minimum action needed to locate the known business target. Do not open unrelated documents or re-plan.</system-reminder>' }], source: { kind: 'plugin', plugin: name, form: 'progress-gate-return-to-target', step } } }
function returnActionAllowed(exec) {
  if (exec?.name === 'read_image') return true
  if (exec?.name !== 'computer') return false
  const action = String(exec.arguments?.action || '').toLowerCase()
  return ['click', 'keypress', 'hotkey', 'screenshot'].includes(action)
}
async function judge(recent, dynamicState = {}) {
  if (!key) throw new Error('DEEPSEEK_API_KEY missing')
  const prompt = `You are an independent semantic progress judge. Return a fixed first line: PHASE=ENVIRONMENT_PREP|NAVIGATION|BUSINESS_EXECUTION|RECOVERY STATE=OBSERVE|EXECUTE|RECOVER CONFIDENCE=0.00; then return the structured state fields requested below and at most one short reason. Only output EXECUTE when phase is BUSINESS_EXECUTION AND the concrete target object for the next business mutation is visibly located and ready; otherwise output OBSERVE (or RECOVER for a failure). Environment preparation includes startup dialogs and opening apps/files. Navigation includes switching sheets, scrolling, zooming, selecting cells, and opening menus; these must be OBSERVE. EXECUTE means the next operation should truly change the user's business task state, not merely perform a necessary GUI action. RECOVER means tool failure, invalid input, repeated ineffective action, or a stalled foreground window.\nTask instruction: ${instruction}\nPrior state summary: ${priorSummary}\nRecent trajectory: ${JSON.stringify(recent)}`
  const normalizedPrompt = prompt.replace(' AND the concrete target object for the next business mutation is visibly located and ready', '') + '\nFirst classify only the frontmost application from the current screenshot: FOREGROUND_APP=SOURCE|TARGET|OTHER|UNCERTAIN. Do not mark TARGET merely because it is open in a background tab/window. Then classify TARGET_REGION_VISIBLE=TRUE|FALSE, TARGET_REGION_EDITABLE=TRUE|FALSE, and FOCUS_BLOCKER=TRUE|FALSE. For source material also return SOURCE_END_VISIBLE=TRUE|FALSE and SOURCE_SUBSTANTIVE_CONTENT_REMAINING=TRUE|FALSE. Set SOURCE_END_VISIBLE=TRUE only when the screenshot visibly shows the end of the source. Set SOURCE_SUBSTANTIVE_CONTENT_REMAINING=TRUE only when there is still unread substantive body text; set it FALSE when only page numbers, footers, copyright, headers, or other non-substantive text remains. Do not use pixel-level blankness as the criterion. If source_information_sufficient is true and FOREGROUND_APP is not TARGET, choose PHASE=RETURN_TO_TARGET and STATE=OBSERVE. Only after FOREGROUND_APP=TARGET and the target region is visible/editable may the phase be LOCATE or MUTATE. If required_information_observed, target_application_ready, and concrete_business_goal_available are true, and recent records repeat already-confirmed structure without a new task fact, set recent_new_information=false and choose EXECUTE. Use this generic trajectory metadata as evidence: ' + JSON.stringify(trajectoryMeta(recent)) + '.\nPrevious persistent task state (verify, update, and carry forward): ' + JSON.stringify(dynamicState)
  const content = [{ type: 'text', text: normalizedPrompt + '\nAlso return a third line BUSINESS_MUTATION_READY=TRUE|FALSE. Set TRUE only when the next turn should begin the pending direct business mutation; it may be TRUE after target navigation. Return a fourth line TASK_STATE={"instruction_understood":true,"source_information_sufficient":false,"required_information_observed":false,"foreground_app":"UNCERTAIN","target_region_visible":false,"target_region_editable":false,"focus_blocker":false,"target_application_ready":false,"target_object_located":false,"concrete_business_goal_available":false,"recent_new_information":false,"recent_business_progress":false,"recent_navigation_only":false,"recent_tool_failure":false,"recent_execution_attempt":false,"unresolved_blocker":false}. Return a fifth line SOURCE_REQUIREMENTS=[]. Return a sixth line CONFIRMED_SOURCE_FACTS=[]. Return a seventh line UNRESOLVED_SOURCE_QUESTIONS=[]. Return an eighth line SOURCE_CHECKLIST=[{"id":"fact-1","requirement":"...","confirmed":false,"evidence_steps":[]}]. Each checklist item must have evidence_steps containing trajectory step numbers only when the current screenshot/trajectory supports it. Return a ninth line PERSISTENT_STATE={"confirmed_facts":[],"pending_business_goal":"","task_contract":{"target_state":"","state_carrier":"","authoritative_inputs":[],"persistence_boundary":"","acceptance_constraints":[]},"subgoals":[{"id":"subgoal-1","title":"...","task":"...","route":"GUI","status":"PENDING","target":"","expected":"","expected_state":"","acceptance_criteria":[],"target_scope":[],"allowed_changes":[],"preserve_constraints":[],"depends_on":[],"boundaries":[],"blockers":[],"related_audit_reports":[],"related_audited_state":""}],"active_subgoal_id":"","source_information_sufficient":false,"foreground_app":"UNCERTAIN","target_region_visible":false,"target_region_editable":false,"focus_blocker":false,"target_application_ready":false,"target_ready":false,"navigation_supports_goal":false,"source_requirements":[],"confirmed_source_facts":[],"unresolved_source_questions":[],"source_checklist":[],"source_coverage_complete":false}; Generate an ordered, short, generic subgoal queue from the task and confirmed source evidence. Each response routes only one dominant state change. Never mark a subgoal COMPLETED without verification evidence. The Host owns completion and will preserve completed subgoals. Keep lists short and derived from the task. The Host computes source coverage from checklist evidence and ignores a bare coverage claim.' }]
  content[0].text = 'Output format priority: begin with the normal PHASE/STATE/CONFIDENCE line, then immediately output ACTIVE_UI_BLOCKERS=[]. This field must appear before any explanation or JSON. Use [] only when the current screenshot shows no active blocking modal, overlay, wrong-focus state, or other UI blocker; otherwise list the blocker names.\n' + content[0].text
  content[0].text += '\nReturn an additional line ACTIVE_UI_BLOCKERS=[]. Include only a visibly active modal, file chooser, overlay, wrong-focus state, or other UI condition that blocks the next task action; use [] when none is visibly blocking. Preserve any blocker from the previous persistent state unless the current screenshot or tool result clearly shows it is gone. An intentionally opened dialog used to select the requested source is not automatically a blocker.'
  content[0].text += '\nFinal output constraint: emit PERSISTENT_STATE immediately after TASK_STATE and before source facts or explanations. Keep confirmed_facts to at most 8 items and subgoals to at most 6 short items so the PERSISTENT_STATE line is never truncated. The Host needs this line on every response.'
  const uri = image(); if (uri) content.push({ type: 'image_url', image_url: { url: uri } })
  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), requestTimeoutMs)
  let response
  try {
    response = await fetch(`${baseUrl}/chat/completions`, { method: 'POST', headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json' }, body: JSON.stringify({ model, messages: [{ role: 'user', content }], temperature: 0, max_tokens: judgeMaxTokens, thinking: { type: 'disabled' } }), signal: controller.signal })
  } finally {
    clearTimeout(timeout)
  }
  if (!response.ok) throw new Error(`judge HTTP ${response.status}`)
  const data = await response.json(); const message = data.choices?.[0]?.message || {}; const raw = message.content || ''; const decision = parse(raw); decision.raw = raw.slice(0, 8000); decision.active_ui_blockers = listField(raw, 'ACTIVE_UI_BLOCKERS'); decision.business_mutation_ready = /BUSINESS_MUTATION_READY\s*=\s*TRUE/i.test(raw); const stateMatch = raw.match(/TASK_STATE\s*=\s*(\{.*?\})/is); if (stateMatch) { try { decision.task_state = JSON.parse(stateMatch[1]) } catch { decision.task_state = {} } } else decision.task_state = {}; if (decision.state === 'EXECUTE' && !decision.business_mutation_ready) decision.state = 'OBSERVE'; return { decision, usage: data.usage || {} }
}
export function apply(ctx) {
  let lastStep = 0; let lastJudged = -Infinity; let holdRemaining = 0; let executePending = null; let returnPending = null; let dynamicState = { confirmed_facts: [], task_contract: '', task_contract_fields: { target_state: '', state_carrier: '', authoritative_inputs: [], persistence_boundary: '', acceptance_constraints: [] }, source_requirements: [], confirmed_source_facts: [], source_checklist: [], unresolved_source_questions: [], source_coverage_complete: false, source_completion_evidence: '', source_end_visible: false, source_content_empty: false, source_substantive_content_remaining: true, source_stable_observations: 0, source_last_fingerprint: null, pending_business_goal: '', subgoals: [], active_subgoal_id: '', requested_active_subgoal_id: '', completed_subgoals: [], missing_subgoals: [], foreground_app: 'UNCERTAIN', target_region_visible: false, target_region_editable: false, focus_blocker: false, target_application_ready: false, target_ready: false, navigation_supports_goal: false, tool_failure_evidence: false, unresolved_ui_states: [], pending_ui_events: [], folded_action_history: [], folded_ui_state: {}, recent_step_record: null, last_action_effect: null, last_action_ledger_step: null, last_subgoal_verification: null, last_auditor_id: null, last_auditor_status: null, last_auditor_evidence: '' }
  let targetLocated = false
  let internalVerification = false
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (internalVerification || exec?.name !== 'computer' || exec.signal?.aborted || !executePending || !candidateBusinessMutation(exec)) return decision
    const before = executePending.pre_fingerprint || fingerprint()
    let after = null; let screenshotOk = false
    internalVerification = true
    try {
      const shot = await ctx.tools.execute({ callId: `execution-closure-screenshot-${randomUUID()}`, name: 'computer', arguments: { action: 'screenshot' }, agent: exec.agent, signal: exec.signal })
      screenshotOk = !shot?.isError
      after = screenshotOk ? fingerprint() : null
    } finally { internalVerification = false }
    const changed = before != null && after != null && before !== after
    const active = activeSubgoal(dynamicState)
    if (active) {
      active.status = changed ? 'VERIFYING' : 'MUTATING'
      active.attempts += 1
      if (changed) active.evidence = [...new Set([...(active.evidence || []), `step-${executePending.signal_step}:post_action_visual_change`])].slice(-8)
      dynamicState.last_subgoal_verification = { subgoal_id: active.id, status: changed ? 'CANDIDATE_CHANGED_NEEDS_AUDIT' : 'NO_CONFIRMED_CHANGE', step: executePending.signal_step }
    }
    ledger({ event: 'business_mutation_verification', step: executePending.signal_step, subgoal_id: active?.id || null, action: exec.arguments, screenshot_ok: screenshotOk, before, after, visual_changed: changed, status: changed ? 'candidate_verified' : 'candidate_unverified' })
    if (changed) {
      ledger({ event: 'execution_compliance', step: executePending.signal_step, trajectory_step: rows().at(-1)?.step_num || null, action: exec.arguments, status: 'candidate_verified_by_post_action_change' })
      executePending = null
      holdRemaining = 0
    }
    return decision
  })
  ctx.on('tools/pre-execute', async (exec, next) => {
    if (dynamicState.unresolved_ui_states?.length && !internalVerification) {
      const action = String(exec?.arguments?.action || '').toLowerCase()
      const canResolveUi = exec?.name === 'read_image' || (exec?.name === 'computer' && ['screenshot', 'click', 'double_click', 'keypress', 'hotkey', 'move'].includes(action))
      if (!canResolveUi) {
        ledger({ event: 'ui_blocker_action_blocked', step: lastStep, blockers: dynamicState.unresolved_ui_states, action })
        return { kind: 'deny', reason: `当前账本仍有未解决界面状态：${dynamicState.unresolved_ui_states.join('、')}。先截图确认并关闭/恢复该界面，不要继续输入或滚动业务内容。` }
      }
    }
    if (!returnPending || dynamicState.target_application_ready || internalVerification) return next()
    if (!returnActionAllowed(exec)) {
      ledger({ event: 'return_action_blocked', step: lastStep, action: String(exec?.arguments?.action || exec?.name || ''), status: 'return_to_target_only' })
      return { kind: 'deny', reason: 'RETURN_TO_TARGET is active: do not write, scroll, inspect unrelated content, or continue source reading. Only switch/focus the target application, make its target region visible, or take a screenshot for readiness verification.' }
    }
    ledger({ event: 'return_action_allowed', step: lastStep, action: String(exec?.arguments?.action || exec?.name || '') })
    return next()
  })
  ctx.on('agent/pre-step', async ({ step, signal }, next) => {
    const decision = await next(); if (decision.kind === 'reject' || signal.aborted) return decision
    const current = rows()
    const latest = current.at(-1)
    updateActionLedger(dynamicState, latest)
    syncAuditorState(dynamicState)
    const withPlan = (value) => ({ ...value, messages: [...(value.messages || []), planMessage(step, dynamicState)] })
    if (returnPending && !dynamicState.target_application_ready && step > returnPending.deadline_step) {
      ledger({ event: 'return_noncompliance', step, signal_step: returnPending.signal_step, deadline_step: returnPending.deadline_step, status: 'target_not_ready', recent_actions: current.slice(-returnHoldSteps).map(row => String(row.action || '').slice(0, 300)) })
      returnPending = null
    }
    if (returnPending && !dynamicState.target_application_ready) {
      record({ plugin: name, step, status: 'return_hold', deadline_step: returnPending.deadline_step, target_application_ready: false })
    }
    if (executePending && latest && !mutationIssued(latest)) {
      executePending.observed_steps += 1
      if (actionClass(latest) === 'navigation_or_control') executePending.locate_steps += 1
      if (executePending.locate_steps >= 2) executePending.stage = 'MUTATE'
      ledger({ event: 'execution_stage', step, signal_step: executePending.signal_step, stage: executePending.stage, locate_steps: executePending.locate_steps, observed_steps: executePending.observed_steps, last_action: String(latest.action || '').slice(0, 400) })
    }
    if (executePending && step > executePending.deadline_step) {
      ledger({ event: 'execution_noncompliance', step, signal_step: executePending.signal_step, deadline_step: executePending.deadline_step, status: 'gate_ignored', recent_actions: current.slice(-holdSteps).map(row => String(row.action || '').slice(0, 300)) })
      executePending = null
      holdRemaining = 0
      return withPlan({ ...decision, kind: 'enter', messages: [...(decision.messages || []), controlMessage(step, true, true, 'MUTATE')] })
    }
    if (holdRemaining > 0) { holdRemaining -= 1; record({ plugin: name, step, status: 'hold', hold_remaining: holdRemaining, execution_stage: executePending?.stage || 'MUTATE', trajectory_step: latest?.step_num || null }); return withPlan({ ...decision, kind: 'enter', messages: [...(decision.messages || []), controlMessage(step, true, false, executePending?.stage || 'MUTATE')] }) }
    if (step - lastJudged < cooldown) return withPlan(decision)
    const all = rows(); const fresh = all.filter(row => Number(row.step_num || 0) > lastStep); if (!fresh.length) return withPlan(decision)
    lastStep = Math.max(...fresh.map(row => Number(row.step_num || 0))); lastJudged = step
    const previous = all.at(-1)
    const executionOutcome = classifyExecutionOutcome(previous)
    ledger({ event: 'action_outcome', step, trajectory_step: previous?.step_num || null, action: String(previous?.action || '').slice(0, 500), outcome: executionOutcome })
    let judged; try { judged = await judge(all.slice(-windowSize), dynamicState) } catch (error) { record({ plugin: name, step, status: 'error', error: String(error) }); return decision }
    updateUiLedgerFromJudge(dynamicState, judged.decision.raw)
    advanceHostState(dynamicState, judged.decision)
    if (judged.decision.target_object_located) targetLocated = true
    if (judged.decision.state === 'RECOVER') targetLocated = false
    judged.decision.target_object_located_persistent = targetLocated
    const item = { plugin: name, step, trajectory_step: all.at(-1)?.step_num || null, ...judged }
    record(item)
    ledger({ event: 'gate_decision', step, trajectory_step: all.at(-1)?.step_num || null, state: judged.decision.state, phase: judged.decision.phase, confidence: judged.decision.confidence, host_override: Boolean(judged.decision.host_override), persistent_state: judged.decision.host_state || dynamicState, auditor_authority: 'verification/auditor may report only; Host state changes require evidence' })
    if (judged.decision.return_to_target) {
      returnPending = returnPending || { signal_step: step, deadline_step: step + returnHoldSteps }
      ledger({ event: 'return_to_target_signal', step, trajectory_step: all.at(-1)?.step_num || null, status: 'source_sufficient_target_not_ready', pending_goal: dynamicState.pending_business_goal })
      return withPlan({ ...decision, kind: 'enter', messages: [...(decision.messages || []), returnToTargetMessage(step)] })
    }
    if (dynamicState.target_application_ready && returnPending) {
      ledger({ event: 'return_to_target_verified', step, signal_step: returnPending.signal_step, status: 'target_application_ready' })
      returnPending = null
    }
    if (judged.decision.state !== 'EXECUTE') return withPlan(decision)
    holdRemaining = holdSteps
    executePending = { signal_step: step, deadline_step: step + holdSteps, stage: 'LOCATE', locate_steps: 0, observed_steps: 0, pre_fingerprint: fingerprint() }
    ledger({ event: 'execute_signal', step, deadline_step: step + holdSteps, status: 'awaiting_mutation', pending_goal: dynamicState.pending_business_goal })
    return withPlan({ ...decision, kind: 'enter', messages: [...(decision.messages || []), controlMessage(step, false)] })
  }, { prepend: true })
}
