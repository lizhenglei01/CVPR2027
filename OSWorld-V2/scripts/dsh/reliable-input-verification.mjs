// Reliable business-input verification.
// This plugin does not assume that a visual change means a correct write.
// It asks the Agent to read back the selected target and records corruption
// separately from tool failures. It never performs an unsafe blind correction.
import fs from 'node:fs'
import crypto from 'node:crypto'

export const name = 'osworld-reliable-input-verification'
export const inject = ['tools']
const workspace = process.env.OSWORLD_WORKSPACE || '/tmp'
const screenshotPath = `${workspace}/osworld_screen.png`
const evidenceDir = process.env.RELIABLE_INPUT_EVIDENCE_DIR
const cooldown = Math.max(0, Number(process.env.RELIABLE_INPUT_COOLDOWN || 0))

function record(item) {
  if (!evidenceDir) return
  try {
    fs.mkdirSync(evidenceDir, { recursive: true })
    fs.appendFileSync(`${evidenceDir}/reliable_input.jsonl`, `${JSON.stringify(item)}\n`)
  } catch {}
}

function ledger(item) {
  if (!evidenceDir) return
  try {
    fs.mkdirSync(evidenceDir, { recursive: true })
    fs.appendFileSync(`${evidenceDir}/reliable_input_ledger.jsonl`, `${JSON.stringify({ ts: new Date().toISOString(), ...item })}\n`)
  } catch {}
}

function msg(text, label) {
  return {
    id: crypto.randomUUID(),
    role: 'user',
    content: [{ type: 'text', text }],
    source: { kind: 'plugin', plugin: name, form: 'reliable-input', label },
  }
}

function isBusinessInput(exec) {
  if (exec?.name !== 'computer') return false
  const a = exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}
  const kind = String(a.action || '').toLowerCase()
  const text = String(a.text || '')
  if (!['type', 'write', 'paste'].includes(kind)) return false
  if (text.length < 2) return false
  // Cell references and filenames are navigation/setup, not business writes.
  if (/^[$A-Z]{1,3}\$?\d+(?::[$A-Z]{1,3}\$?\d+)?$/i.test(text.trim())) return false
  // A sheet-qualified cell reference (for example Charts!A1 or
  // 'Role Assumptions'!B4) is also navigation/setup, not a business value.
  if (/^(?:'[^']+'|[A-Za-z_][A-Za-z0-9_ ]*)![$A-Z]{1,3}\$?\d+(?::[$A-Z]{1,3}\$?\d+)?$/i.test(text.trim())) return false
  if (/\.(pdf|xlsx?|csv|txt)$/i.test(text.trim())) return false
  return /\t|\n|=|\d|%/.test(text)
}
function isTimeoutUnknown(result) {
  const text = JSON.stringify(result || '')
  return /timeout|timed out|deadline|ETIMEDOUT|server error 5\d\d/i.test(text)
}
function textFrom(value) {
  if (typeof value === 'string') return value
  if (!value || typeof value !== 'object') return ''
  if (typeof value.text === 'string') return value.text
  if (typeof value.content === 'string') return value.content
  if (Array.isArray(value.content)) return value.content.map(textFrom).join('')
  if (value.message) return textFrom(value.message)
  if (value.data) return textFrom(value.data)
  if (value.chunk) return textFrom(value.chunk)
  if (value.frame) return textFrom(value.frame)
  return ''
}

async function capture(ctx, exec) {
  const shot = await ctx.tools.execute({
    callId: `reliable-input-screenshot-${crypto.randomUUID()}`,
    name: 'computer',
    arguments: { action: 'screenshot' },
    agent: exec.agent,
    signal: exec.signal,
  })
  if (shot?.isError) return { screenshotOk: false, image: null }
  const image = await ctx.tools.execute({
    callId: `reliable-input-read-image-${crypto.randomUUID()}`,
    name: 'read_image',
    arguments: { file_path: screenshotPath },
    agent: exec.agent,
    signal: exec.signal,
  })
  return { screenshotOk: true, image }
}

export function apply(ctx) {
  let lastAudit = -Infinity
  let pending = null
  let internal = false
  let actionCount = 0
  let blocked = false
  let recoveryArmed = false

  const absorb = (frame) => {
    if (!pending) return
    const text = textFrom(frame)
    if (!text) return
    pending.buffer = `${pending.buffer}\n${text}`.slice(-12000)
    const status = pending.buffer.match(/(?:^|\n)\s*INPUT_STATUS\s*=\s*(EXACT|CORRUPTED|UNCERTAIN)\b/i)?.[1]?.toUpperCase()
    if (!status || pending.status) return
    pending.status = status
    const event = {
      phase: 'readback_judgment',
      audit_id: pending.audit_id,
      status,
      intended_text: pending.intended_text,
      raw: pending.buffer.slice(-4000),
    }
    record(event)
    ledger({ event: 'input_status', status, audit_id: pending.audit_id, intended_text: pending.intended_text })
    if (status === 'CORRUPTED') {
      blocked = true
      recoveryArmed = false
      record({
        phase: 'input_corruption',
        audit_id: pending.audit_id,
        classification: 'input_corruption',
        intended_text: pending.intended_text,
        recovery_required: true,
      })
      ledger({ event: 'input_corruption', status: 'CORRUPTED', audit_id: pending.audit_id, recovery_required: true })
    } else if (status === 'EXACT') {
      blocked = false
      recoveryArmed = false
      ledger({ event: 'input_recovery', status: 'EXACT', audit_id: pending.audit_id, recovery_completed: true })
    }
  }

  ctx.on('agent/assistant-stream', ({ frame }) => absorb(frame))
  ctx.on('session/event', (_session, event) => {
    if (event?.type === 'assistant/message' || event?.type === 'assistant/attempt') absorb(event.data)
  })

  // A failed read-back creates a real write barrier.  Recovery remains an
  // Agent decision: navigation/clearing actions are allowed, while another
  // business input is denied until such a recovery action has occurred.
  ctx.on('tools/pre-execute', async (exec, next) => {
    if (internal || !blocked) return next()
    if (isBusinessInput(exec)) {
      if (!recoveryArmed) {
        ledger({ event: 'business_input_blocked', status: 'CORRUPTED', intended_text: String(exec.arguments?.text || '') })
        return { kind: 'deny', reason: 'Reliable Input BLOCKED: the previous business input was CORRUPTED. Do not write another business field. Re-select the target, clear the corrupted content, and perform a recovery/navigation action first; then retry the same input and wait for read-back EXACT.' }
      }
      recoveryArmed = false
      ledger({ event: 'recovery_retry_allowed', status: 'CORRUPTED', intended_text: String(exec.arguments?.text || '') })
      return next()
    }
    if (exec?.name === 'computer') {
      recoveryArmed = true
      ledger({ event: 'recovery_action_observed', action: String(exec.arguments?.action || '') })
    }
    return next()
  })

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (internal || !isBusinessInput(exec) || exec.signal?.aborted) return decision
    actionCount += 1
    if (actionCount - lastAudit <= cooldown) return decision
    lastAudit = actionCount
    const intended = String(exec.arguments?.text || '')
    internal = true
    let shot
    try { shot = await capture(ctx, exec) } finally { internal = false }
    const auditId = crypto.randomUUID()
    record({
      phase: 'readback_request',
      audit_id: auditId,
      intended_text: intended,
      screenshot_ok: shot.screenshotOk,
      read_image_ok: !!shot.image && !shot.image.isError,
      tool_error: !!result?.isError,
      classification: isTimeoutUnknown(result) ? 'tool_timeout_unknown' : (result?.isError ? 'tool_execution_error' : 'pending_readback'),
    })
    ledger({
      event: 'input_attempt',
      audit_id: auditId,
      intended_text: intended,
      status: isTimeoutUnknown(result) ? 'tool_timeout_unknown' : 'pending',
      tool_error: !!result?.isError,
    })
    pending = {
      audit_id: auditId,
      intended_text: intended,
      buffer: '',
      status: null,
    }
    const contexts = [...(decision.additionalContexts || [])]
    if (shot.image && !shot.image.isError) {
      const timeoutRule = isTimeoutUnknown(result)
        ? '\nThe tool response was timeout/unknown. Do not repeat the input yet: first determine from the screenshot whether it already took effect.'
        : ''
      contexts.push(msg(`Reliable Input Readback\nIntended business input (must compare exactly): ${intended}\nInspect the newest screenshot and the currently selected target cell/range. Return the first line exactly as one of:\nINPUT_STATUS=EXACT\nINPUT_STATUS=CORRUPTED\nINPUT_STATUS=UNCERTAIN\nEXACT means the visible target content matches the intended input exactly. CORRUPTED means characters, separators, formulas, or target content differ. UNCERTAIN means the target cannot be read. If CORRUPTED, do not continue to another business field: explain the visible corruption and recommend clearing/reselecting the target, then retrying with paste and another read-back.${timeoutRule}`, 'readback'))
    } else {
      contexts.push(msg(`Reliable Input Readback\nThe verification screenshot failed. Return INPUT_STATUS=UNCERTAIN and do not assume the input was correct.`, 'readback-error'))
    }
    return contexts.length ? { ...decision, additionalContexts: contexts } : decision
  })
}
