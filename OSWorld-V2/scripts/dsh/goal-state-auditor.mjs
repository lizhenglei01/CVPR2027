// Explicit-subgoal Goal-State Auditor. It audits only a declared goal/action
// pair and records audit -> next action -> follow-up screenshot evidence.
import fs from 'node:fs'
import crypto from 'node:crypto'

export const name = 'osworld-goal-state-auditor'
export const inject = ['tools']
const workspace = process.env.OSWORLD_WORKSPACE || '/tmp'
const screenshotPath = `${workspace}/osworld_screen.png`
const goal = process.env.GOAL_STATE_AUDITOR_GOAL || ''
const cooldown = Math.max(0, Number(process.env.GOAL_STATE_AUDITOR_COOLDOWN || 8))
const evidenceDir = process.env.GOAL_STATE_AUDITOR_EVIDENCE_DIR

function profile() {
  const text = goal.toLowerCase()
  if (/弹窗|对话框|dialog|popup|modal/.test(text)) return 'close'
  if (/写入|输入|单元格|字段|value|cell/.test(text)) return 'write'
  if (/保存|save/.test(text)) return 'save'
  return 'explicit'
}
function matches(exec) {
  if (!goal || exec.name !== 'computer') return false
  const a = exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}
  const kind = String(a.action || '').toLowerCase(), keys = String(a.keys || '').toLowerCase()
  const p = profile()
  if (p === 'close') {
    if (kind === 'keypress' || kind === 'hotkey') return /enter|return|escape|alt\+f4/.test(keys)
    if (kind === 'click') { const x = Number(a.x), y = Number(a.y); return Number.isFinite(x) && Number.isFinite(y) && x >= 200 && x <= 800 && y >= 200 && y <= 800 }
    return false
  }
  if (p === 'write') return ['type', 'hotkey'].includes(kind) || (kind === 'keypress' && /enter|return|ctrl\+v/.test(keys))
  if (p === 'save') return (kind === 'keypress' || kind === 'hotkey') && /ctrl\+s/.test(keys)
  return process.env.GOAL_STATE_AUDITOR_TRIGGER_ACTIONS?.split(',').map(x => x.trim()).includes(kind)
}
function msg(content, label) { return { id: crypto.randomUUID(), role: 'user', content, source: { kind: 'plugin', plugin: name, form: 'goal-state-auditor', label } } }
function record(item) { if (!evidenceDir) return; try { fs.mkdirSync(evidenceDir, { recursive: true }); fs.appendFileSync(`${evidenceDir}/goal_state_auditor.jsonl`, JSON.stringify(item) + '\n') } catch {} }
function textFrom(value) {
  if (typeof value === 'string') return value
  if (!value || typeof value !== 'object') return ''
  if (typeof value.text === 'string') return value.text
  if (typeof value.content === 'string') return value.content
  if (Array.isArray(value.content)) return value.content.map(textFrom).join('')
  if (value.message) return textFrom(value.message)
  if (value.chunk) return textFrom(value.chunk)
  if (value.frame) return textFrom(value.frame)
  return ''
}
function parseJudgment(buffer) {
  const fixed = buffer.match(/(?:^|\n)\s*AUDIT_STATUS\s*=\s*(COMPLETED|NOT_COMPLETED|UNCERTAIN)\b/i)?.[1]?.toUpperCase()
  if (fixed) return { status: fixed, parse_mode: 'fixed-line' }
  const candidates = []
  for (const match of buffer.matchAll(/\{[\s\S]*?\}/g)) candidates.push(match[0])
  for (const candidate of candidates.reverse()) {
    try {
      const parsed = JSON.parse(candidate)
      if (['COMPLETED', 'NOT_COMPLETED', 'UNCERTAIN'].includes(String(parsed.status).toUpperCase())) return { ...parsed, status: String(parsed.status).toUpperCase(), parse_mode: 'json' }
    } catch {}
  }
  const status = buffer.match(/"status"\s*:\s*"(COMPLETED|NOT_COMPLETED|UNCERTAIN)"/i)?.[1]?.toUpperCase()
  if (status) return { status, parse_mode: 'json-fragment' }
  const lower = buffer.toLowerCase()
  if (/not[_ -]?completed|未完成|仍然.*(弹窗|对话框|窗口)|弹窗.*(仍在|还在|出现|存在)|对话框.*(出现|存在)|dialog.*(still|remains|persists|open|present|appeared|didn['’]?t close)|popup.*(still|remains|persists|open|present|appeared|didn['’]?t close)|窗口.*(仍在|还在|没有关闭|出现|存在)/i.test(lower)) return { status: 'NOT_COMPLETED', parse_mode: 'keyword' }
  if (/\bcompleted\b|已完成|已关闭|弹窗.*(不存在|消失)|dialog.*(gone|closed|dismissed)|popup.*(gone|closed|dismissed)|窗口.*(消失|关闭)/i.test(lower)) return { status: 'COMPLETED', parse_mode: 'keyword' }
  if (/uncertain|不确定|无法判断|看不清/i.test(lower)) return { status: 'UNCERTAIN', parse_mode: 'keyword' }
  return null
}
function saveJudgment(pending, judgment, source) {
  if (!pending || pending.judgment) return
  pending.judgment = judgment
  record({
    plugin: name,
    phase: 'judgment',
    audit_id: pending.audit_id,
    goal,
    check_phase: pending.phase || 'audit',
    status: judgment.status,
    evidence: typeof judgment.evidence === 'string' ? judgment.evidence : null,
    next_check: typeof judgment.next_check === 'string' ? judgment.next_check : null,
    parse_mode: judgment.parse_mode || 'unknown',
    source,
    raw: pending.buffer.slice(-12000),
  })
}
function classifyFailure(judgment) {
  const text = `${judgment?.evidence || ''} ${judgment?.next_check || ''}`.toLowerCase()
  if (/http\s*5\d\d|server error|read-only|connection refused|timeout|timed out|tool|接口|工具/.test(text)) return 'tool_failure'
  if (/wrong|incorrect|焦点|focus|cell|单元格|定位|target|目标|没有变化|no change|did not|未生效|仍然|still/.test(text)) return 'target_or_focus_failure'
  if (/popup|dialog|弹窗|对话框|window|窗口|blocked|阻塞/.test(text)) return 'foreground_window_blocker'
  return 'unverified_goal_state'
}
function recoveryPrompt(goal, failureClass, priorStatus) {
  const action = failureClass === 'tool_failure'
    ? '先停止重复业务动作，检查工具是否返回错误；如果工具可用，再重新获取截图并恢复。'
    : failureClass === 'foreground_window_blocker'
      ? '先处理遮挡当前目标的前景窗口，再重新截图确认目标应用和目标区域。'
      : failureClass === 'target_or_focus_failure'
        ? '不要重复原动作；重新确认目标应用、工作表、目标区域和输入焦点，再换一种定位方式后执行。'
        : '重新获取截图，确认目标区域和动作结果；不要假设上一次动作已成功。'
  return `Goal-State Auditor recovery\nGoal: ${goal}\nPrevious audit: ${priorStatus}\nFailure class: ${failureClass}\n${action}\n只执行一个有明确目的的恢复动作，随后重新检查目标状态。`
}
function actionSignature(action) {
  if (!action || typeof action !== 'object') return ''
  return JSON.stringify(action, Object.keys(action).sort())
}
function followUpRelation(pending, nextAction) {
  if (!pending?.trigger_action || !nextAction) return 'UNKNOWN'
  return actionSignature(pending.trigger_action) === actionSignature(nextAction) ? 'SAME_ACTION' : 'CHANGED_ACTION'
}
async function capture(ctx, exec, signal) {
  const shot = await ctx.tools.execute({ callId: `goal-auditor-screenshot-${crypto.randomUUID()}`, name: 'computer', arguments: { action: 'screenshot' }, agent: exec.agent, signal })
  if (shot.isError) return { screenshotOk: false, image: null }
  const image = await ctx.tools.execute({ callId: `goal-auditor-read-image-${crypto.randomUUID()}`, name: 'read_image', arguments: { file_path: screenshotPath }, agent: exec.agent, signal })
  return { screenshotOk: true, image }
}
export function apply(ctx) {
  const state = new Map(); let internal = false
  const absorb = (frame, source) => {
    const text = textFrom(frame)
    if (!text) return
    for (const s of state.values()) {
      if (!s.pending || s.pending.judgment) continue
      s.pending.buffer = `${s.pending.buffer}${text}`.slice(-16000)
      const judgment = parseJudgment(s.pending.buffer)
      if (judgment) {
        saveJudgment(s.pending, judgment, source)
        if (judgment.status === 'NOT_COMPLETED') {
          s.pending.recovery_class = classifyFailure(judgment)
          s.pending.recovery_required = true
          record({
            plugin: name,
            phase: 'recovery_classification',
            audit_id: s.pending.audit_id,
            goal,
            status: 'NOT_COMPLETED',
            failure_class: s.pending.recovery_class,
          })
        }
        if (s.pending.phase === 'followup') s.pending = null
      }
    }
  }
  // Stream frames are useful for low-latency parsing; the durable event below
  // is the fallback for adapters that do not expose text-delta frames.
  ctx.on('agent/assistant-stream', ({ frame }) => absorb(frame, 'agent/assistant-stream'))
  ctx.on('session/event', (_session, event) => {
    if (event?.type !== 'assistant/message' && event?.type !== 'assistant/attempt') return
    absorb(event.data, 'session/event')
  })
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (internal || exec.name !== 'computer' || exec.signal.aborted || !goal) return decision
    const key = exec.agent?.id || 'default'
    const s = state.get(key) || { actions: 0, lastAudit: -Infinity, pending: null }
    s.actions += 1; const contexts = [...(decision.additionalContexts || [])]
    if (s.pending?.phase === 'followup') {
      // The follow-up response has not arrived yet. Do not start a second
      // follow-up chain for an unrelated tool action.
      state.set(key, s); return decision
    }
    if (s.pending) {
      const pending = s.pending; internal = true; let follow
      try { follow = await capture(ctx, exec, exec.signal) } finally { internal = false }
      record({ plugin: name, phase: 'follow_up', audit_id: pending.audit_id, goal, next_action: exec.arguments, prior_status: pending.judgment?.status || 'UNPARSED', prior_evidence: pending.judgment?.evidence || null, action_relation: followUpRelation(pending, exec.arguments), screenshot_ok: follow.screenshotOk, read_image_ok: !!follow.image && !follow.image.isError })
      if (pending.recovery_required) {
        contexts.push(msg([{ type: 'text', text: recoveryPrompt(goal, pending.recovery_class, pending.judgment?.status || 'NOT_COMPLETED') }], 'goal-recovery'))
        record({ plugin: name, phase: 'recovery_instruction', audit_id: pending.audit_id, goal, failure_class: pending.recovery_class, next_action: exec.arguments })
      }
      if (follow.image && !follow.image.isError) contexts.push(msg([{ type: 'text', text: `Goal-State Auditor follow-up\nGoal: ${goal}\nFirst line must be exactly one of:\nAUDIT_STATUS=COMPLETED\nAUDIT_STATUS=NOT_COMPLETED\nAUDIT_STATUS=UNCERTAIN\nAfter the first line, explain freely what is visible and why.` }, ...(follow.image.content || [])], 'goal-follow-up'))
      pending.phase = 'followup'; pending.buffer = ''; pending.judgment = null
      state.set(key, s); return contexts.length ? { ...decision, additionalContexts: contexts } : decision
    }
    if (!matches(exec) || s.actions - s.lastAudit <= cooldown) { state.set(key, s); return decision }
    s.lastAudit = s.actions; const auditId = crypto.randomUUID(); internal = true; let shot
    try { shot = await capture(ctx, exec, exec.signal) } finally { internal = false }
    record({ plugin: name, phase: 'audit', audit_id: auditId, goal, trigger_action: exec.arguments, screenshot_ok: shot.screenshotOk, read_image_ok: !!shot.image && !shot.image.isError })
    if (shot.image && !shot.image.isError) contexts.push(msg([{ type: 'text', text: `Goal-State Auditor\nGoal: ${goal}\nJudge only what is visible in this screenshot. First line must be exactly one of:\nAUDIT_STATUS=COMPLETED\nAUDIT_STATUS=NOT_COMPLETED\nAUDIT_STATUS=UNCERTAIN\nAfter the first line, explain freely what is visible, what evidence supports the status, and what should be checked next.` }, ...(shot.image.content || [])], 'goal-audit'))
    else contexts.push(msg([{ type: 'text', text: `Goal-State Auditor could not obtain a fresh screenshot for goal: ${goal}. Return UNCERTAIN.` }], 'goal-audit-error'))
    s.pending = { audit_id: auditId, goal, trigger_action: exec.arguments, phase: 'audit', buffer: '', judgment: null }; state.set(key, s); return { ...decision, additionalContexts: contexts }
  })
}
