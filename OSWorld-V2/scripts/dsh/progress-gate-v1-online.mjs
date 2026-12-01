/**
 * Online adapter for the task-agnostic Progress Gate v1.
 *
 * This file is Harness glue, not a second agent.  It observes the recorder's
 * completed trajectory and, only when the generic gate sees covered task
 * information plus an unexecuted mutation plan, appends a steering message to
 * the next model request.  The model still chooses and executes the GUI tool
 * call.  RECOVER is recorded here but deliberately does not invent recovery
 * actions; GUI tool-health/recovery is a separate layer.
 */

import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { createHash, randomUUID } from 'node:crypto'

export const name = 'osworld-progress-gate-v1-online'
export const inject = ['agents']

const MAX_STEPS = Math.max(1, Number(process.env.PROGRESS_GATE_MAX_STEPS || 500))
const INJECT_COOLDOWN = Math.max(1, Number(process.env.PROGRESS_GATE_INJECT_COOLDOWN || 8))
const MIN_FALLBACK_STEP = Math.max(1, Number(process.env.PROGRESS_GATE_MIN_FALLBACK_STEP || 50))
const TRACE_DIR = process.env.PROGRESS_GATE_TRACE_DIR || process.env.OURS_TRACE_DIR
const EVIDENCE_DIR = process.env.PROGRESS_GATE_EVIDENCE_DIR || process.env.OURS_EVIDENCE_DIR

const TOKEN_RE = /[a-z0-9][a-z0-9_'-]{1,}/gi
const COVERAGE_PATTERNS = {
  goal: /\b(goal|task|objective|need to|must|should|required|required to|complete|finish)\b/i,
  constraints: /\b(rule|constraint|requirement|only|except|format|condition|according to|should remain)\b/i,
  facts: /\b(fact|value|data|amount|target|currently|contains|means|because|according|confirmed|found)\b/i,
  target_state: /\b(cell|row|column|sheet|table|field|window|dialog|file|document|browser|app|formula|workbook|page)\b/i,
}
const PLAN_PATTERN = /\b(i will|i'll|i am going to|i'm going to|i plan to|i need to)\b.{0,120}\b(type|enter|select|update|edit|modify|change|fill|save|write|set|paste|split|rebuild|replace)\b/i

function text(value) {
  if (value == null) return ''
  return typeof value === 'string' ? value : JSON.stringify(value)
}

function actionType(action) {
  return (action.match(/action=['"]([^'"]+)/i)?.[1] || 'unknown').toLowerCase()
}

function isWrite(row) {
  const action = text(row.action)
  const kind = actionType(action)
  if (['type', 'write', 'paste'].includes(kind)) return true
  return kind === 'keypress' && /(delete|backspace|return|enter|ctrl\+s|cmd\+s)/i.test(action)
}

function isObservation(row) {
  const kind = actionType(text(row.action))
  if (['wait', 'scroll', 'screenshot', 'read_image'].includes(kind)) return true
  return !isWrite(row) && /\b(look|inspect|check|read|review|explore|observe|verify|zoom|see|show)\b/i.test(text(row.response))
}

function hasToolError(row) {
  return /(server error|http\s*5\d\d|execution failed|tool error|not responding|unresponsive|timeout|timed out|connection reset)/i.test(
    `${text(row.info)} ${text(row.response)}`,
  )
}

function tokenSet(value) {
  return new Set((text(value).toLowerCase().match(TOKEN_RE) || []))
}

function novelty(current, previous) {
  const now = tokenSet(current)
  if (!now.size) return 0
  let overlap = 0
  for (const oldText of previous) {
    const old = tokenSet(oldText)
    if (!old.size) continue
    let intersection = 0
    for (const token of now) if (old.has(token)) intersection += 1
    overlap = Math.max(overlap, intersection / new Set([...now, ...old]).size)
  }
  return 1 - overlap
}

function screenshotHash(row) {
  const name = row.screenshot_file
  if (!TRACE_DIR || !name) return null
  const file = path.join(TRACE_DIR, name)
  if (!existsSync(file)) return null
  try {
    return createHash('sha256').update(readFileSync(file)).digest('hex')
  } catch {
    return null
  }
}

function coverage(history) {
  const responses = history.map(row => text(row.response))
  const categories = Object.entries(COVERAGE_PATTERNS)
    .filter(([, pattern]) => responses.filter(response => pattern.test(response)).length >= 2)
    .map(([category]) => category)
  const hasNextAction = responses.some(response => PLAN_PATTERN.test(response))
  let lastPlan = -1
  responses.forEach((response, index) => { if (PLAN_PATTERN.test(response)) lastPlan = index })
  const hasExecutionAfterPlan = lastPlan >= 0 && history.slice(lastPlan + 1).some(isWrite)
  return {
    categories,
    hasNextAction,
    planPending: hasNextAction && !hasExecutionAfterPlan,
  }
}

function inspect(rows) {
  const recent = rows.slice(-8)
  let observations = 0
  let writes = 0
  let noProgress = 0
  let previousObservation = []
  let previousHash = null
  let currentHash = null
  for (const row of recent) {
    const response = text(row.response)
    const gain = novelty(response, previousObservation.slice(-4))
    if (isObservation(row)) {
      observations += 1
      previousObservation.push(response)
    }
    if (isWrite(row)) writes += 1
    currentHash = screenshotHash(row)
    const visualChanged = previousHash != null && currentHash != null ? previousHash !== currentHash : null
    const noVisualChange = visualChanged === null || visualChanged === false
    if (noVisualChange && gain < 0.35) noProgress += 1
    else noProgress = 0
    previousHash = currentHash
  }
  return { observations, writes, noProgress, currentHash, previousHash }
}

function gate(rows) {
  const recent = rows.slice(-8)
  const metrics = inspect(rows)
  const task = coverage(rows)
  const sufficient = rows.length >= 6 && task.categories.length >= 3
  const current = rows.at(-1) || {}
  const attempted = isWrite(current)
  const toolError = hasToolError(current)
  const recover = toolError || (attempted && metrics.noProgress >= 2)
  // The literal future-tense plan is useful when present, but it is not a
  // required feature: Auditor/follow-up prompts can make the model report a
  // concrete next click without repeating "I will ... update/write ...".
  // Once the generic task information is covered, the recent window is
  // observation-heavy and still has no mutation, allow a conservative
  // no-plan fallback. This prevents the Auditor from suppressing EXECUTE.
  const planReady = task.planPending && (metrics.noProgress >= 2 || metrics.observations >= 6)
  const noPlanFallback = !task.planPending && Number(current.step_num || rows.length) >= MIN_FALLBACK_STEP
    && metrics.noProgress >= 2 && metrics.observations >= 6
  const execute = !recover && sufficient && metrics.writes === 0 && (planReady || noPlanFallback)
  return {
    step: Number(current.step_num || rows.length),
    state: recover ? 'RECOVER' : execute ? 'EXECUTE' : 'OBSERVE',
    info_sufficient: sufficient,
    coverage_categories: task.categories,
    has_next_action: task.hasNextAction,
    plan_pending: task.planPending,
    recent_no_progress: metrics.noProgress,
    recent_observations: metrics.observations,
    recent_writes: metrics.writes,
    attempted_execution: attempted,
    tool_error: toolError,
    screenshot_method: 'sha256-online-adapter; offline v1 uses blurred-downsample',
    screenshot_hash_available: metrics.currentHash != null,
    recent_records: recent.length,
    execute_trigger: planReady ? 'explicit_plan' : noPlanFallback ? 'sufficient_observation_no_progress' : null,
  }
}

function readTrace() {
  if (!TRACE_DIR) return []
  const file = path.join(TRACE_DIR, 'traj.jsonl')
  if (!existsSync(file)) return []
  return readFileSync(file, 'utf8').split(/\r?\n/).filter(Boolean).flatMap(line => {
    try { return [JSON.parse(line)] } catch { return [] }
  })
}

function writeEvidence(record) {
  if (!EVIDENCE_DIR) return
  mkdirSync(EVIDENCE_DIR, { recursive: true })
  appendFileSync(path.join(EVIDENCE_DIR, 'progress_gate_v1_online.jsonl'), `${JSON.stringify(record)}\n`)
  writeFileSync(path.join(EVIDENCE_DIR, 'progress_gate_v1_online_latest.json'), `${JSON.stringify(record, null, 2)}\n`)
}

function steeringMessage(decision) {
  return [
    '<system-reminder>',
    'Progress Gate v1 online signal: EXECUTE.',
    `Completed logical step: ${decision.step}.`,
    `Covered generic information categories: ${decision.coverage_categories.join(', ')}.`,
    'The task information is sufficient and a concrete state-changing plan remains unexecuted.',
    'Stop broad inspection, re-reading, zooming, and speculative replanning.',
    'Execute the smallest concrete GUI mutation required by the existing plan now.',
    'After the mutation, use the allowed GUI observation tools to verify the visible result.',
    'The Progress Gate does not choose coordinates or edit files; you remain responsible for the computer action.',
    '</system-reminder>',
  ].join('\n')
}

export function apply(ctx) {
  let lastReadStep = 0
  let lastInjectedStep = -Infinity
  let injectionCount = 0

  ctx.on('agent/pre-step', async ({ step, signal }, next) => {
    if (step > MAX_STEPS) return { kind: 'reject' }
    const decision = await next()
    if (decision.kind === 'reject' || signal.aborted) return decision

    const rows = readTrace().filter(row => Number(row.step_num) > lastReadStep)
    if (!rows.length) return decision
    lastReadStep = Math.max(...rows.map(row => Number(row.step_num) || 0))
    const allRows = readTrace()
    const gateDecision = gate(allRows)
    const shouldInject = gateDecision.state === 'EXECUTE'
      && step - lastInjectedStep >= INJECT_COOLDOWN
    const record = {
      plugin: name,
      status: 'ok',
      harness_step: step,
      decision: gateDecision,
      injected: shouldInject,
      injection_index: shouldInject ? ++injectionCount : injectionCount,
    }
    writeEvidence(record)
    if (!shouldInject) return decision
    lastInjectedStep = step
    const messageText = steeringMessage(gateDecision)
    return {
      ...decision,
      kind: 'enter',
      messages: [
        ...(decision.messages || []),
        {
          id: randomUUID(),
          role: 'user',
          content: [{ type: 'text', text: messageText }],
          source: { kind: 'plugin', plugin: name, form: 'progress-gate-v1', step },
        },
      ],
    }
  }, { prepend: true })
}
