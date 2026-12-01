/**
 * Official AgentDebugX checkpoint adapter for DeepSeek Harness.
 *
 * This plugin is deliberately only orchestration glue.  It does not contain
 * an RCA heuristic, a recovery policy, or a Task080 answer.  At each
 * completed checkpoint it invokes the official AgentDebugX CLI through the
 * repository's thin OSWorld adapter, records the official report, and passes
 * the official suggestion back to the original Harness agent as a message.
 */

import { execFile } from 'node:child_process'
import { mkdirSync, appendFileSync, existsSync, writeFileSync } from 'node:fs'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import path from 'node:path'
import { promisify } from 'node:util'

export const name = 'osworld-agentdebugx-periodic'
export const inject = ['agents']

const execFileAsync = promisify(execFile)

const INTERVAL = Math.max(10, Number(process.env.AGENTDEBUGX_INTERVAL || 50))
const MAX_STEPS = Math.max(
  INTERVAL,
  Number(process.env.AGENTDEBUGX_MAX_STEPS || 500),
)
const MODE = process.env.AGENTDEBUGX_CHECKPOINT_MODE || 'gui-rca'
const TRACE_DIR = process.env.AGENTDEBUGX_GUI_TRACE_DIR
const EVIDENCE_DIR = process.env.AGENTDEBUGX_CHECKPOINT_OUT
const RUNNER = process.env.AGENTDEBUGX_CHECKPOINT_RUNNER
  || '/home/lzl/OSWorld-V2/scripts/python/run_agentdebugx_checkpoints.py'
const PYTHON = process.env.AGENTDEBUGX_PYTHON || 'python3'
const AGENTDEBUG_BIN = process.env.AGENTDEBUGX_BIN

function isCheckpoint(step) {
  return step > 1 && ((step - 1) % INTERVAL) === 0
}

function writeJson(file, value) {
  mkdirSync(path.dirname(file), { recursive: true })
  writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`, 'utf8')
}

function appendJsonl(file, value) {
  mkdirSync(path.dirname(file), { recursive: true })
  appendFileSync(file, `${JSON.stringify(value)}\n`, 'utf8')
}

function parseRunnerSummary(stdout) {
  // The runner prints one pretty-printed JSON object.  Accept a possible
  // informational prefix from a Python environment, but parse the complete
  // multi-line document rather than an individual closing-brace line.
  if (typeof stdout !== 'string' || !stdout.trim()) {
    throw new Error('checkpoint runner returned no stdout summary')
  }
  const lines = stdout.trim().split(/\r?\n/)
  for (let index = 0; index < lines.length; index += 1) {
    if (!lines[index].trim().startsWith('{')) continue
    try {
      const parsed = JSON.parse(lines.slice(index).join('\n'))
      if (parsed && Array.isArray(parsed.results)) return parsed
    } catch {
      // A log line may begin with a brace; continue to the next candidate.
    }
  }
  throw new Error('checkpoint runner did not return a JSON summary')
}

function loadRunnerSummary(stdout) {
  try {
    return parseRunnerSummary(stdout)
  } catch (error) {
    // The Python runner always persists summary.json.  Use it as an
    // audit-preserving fallback when the Node child-process wrapper does not
    // expose stdout (for example under a runtime-specific SEA loader).
    const summaryPath = path.join(EVIDENCE_DIR, 'summary.json')
    if (existsSync(summaryPath)) {
      const parsed = JSON.parse(readFileSync(summaryPath, 'utf8'))
      if (parsed && Array.isArray(parsed.results)) return parsed
    }
    throw error
  }
}

function reportFor(summary) {
  const result = summary.results?.[0]
  if (!result || result.status !== 'ok') return { result, report: undefined }
  const checkpoint = String(result.checkpoint).padStart(3, '0')
  const reportPath = path.join(
    EVIDENCE_DIR,
    `checkpoint_${checkpoint}`,
    'agentdebug_report.json',
  )
  if (!existsSync(reportPath)) {
    throw new Error(`official report was not written: ${reportPath}`)
  }
  return {
    result,
    report: JSON.parse(readFileSync(reportPath, 'utf8')),
  }
}

function findingMessage(checkpoint, report) {
  const findings = Array.isArray(report?.findings) ? report.findings : []
  const suggestions = Array.isArray(report?.suggestions)
    ? report.suggestions.filter(item => typeof item === 'string' && item.trim())
    : []
  if (!findings.length || !suggestions.length) return undefined

  const finding = findings[0]
  const rawFailureMode = finding?.failure_mode || finding?.failureMode
  const failureMode = rawFailureMode && typeof rawFailureMode === 'object'
    ? rawFailureMode.name || rawFailureMode.mode_id || 'unspecified'
    : rawFailureMode || 'unspecified'
  const summary = typeof report.summary === 'string' ? report.summary : 'No summary.'
  return [
    '<system-reminder>',
    'Official AgentDebugX GUI RCA checkpoint report.',
    `Completed logical step: ${checkpoint}.`,
    `Official failure mode: ${failureMode}.`,
    `Official summary: ${summary}`,
    'Official suggestions:',
    ...suggestions.map((suggestion, index) => `${index + 1}. ${suggestion}`),
    '',
    'Use this as diagnostic evidence about the current GUI state. Continue the',
    'same task with the allowed computer/read_image tools; do not restart the',
    'task and do not use shell or direct file APIs.',
    '</system-reminder>',
  ].join('\n')
}

async function diagnose(checkpoint, signal) {
  if (!TRACE_DIR || !EVIDENCE_DIR) {
    throw new Error(
      'AGENTDEBUGX_GUI_TRACE_DIR and AGENTDEBUGX_CHECKPOINT_OUT are required',
    )
  }
  const args = [
    RUNNER,
    '--source', TRACE_DIR,
    '--out', EVIDENCE_DIR,
    '--checkpoints', String(checkpoint),
    '--mode', MODE,
  ]
  if (AGENTDEBUG_BIN) args.push('--agentdebug-bin', AGENTDEBUG_BIN)
  const { stdout, stderr } = await execFileAsync(PYTHON, args, {
    cwd: process.cwd(),
    env: process.env,
    signal,
    timeout: Number(process.env.AGENTDEBUGX_CHECKPOINT_TIMEOUT_MS || 900000),
    maxBuffer: 16 * 1024 * 1024,
  })
  const summary = loadRunnerSummary(stdout)
  const { result, report } = reportFor(summary)
  if (!result || result.status !== 'ok') {
    throw new Error(
      `official checkpoint diagnosis failed: ${result?.error || 'unknown runner error'}`,
    )
  }
  return { args, stdout, stderr, result, report }
}

async function runCheckpoint(checkpoint, signal) {
  const startedAt = new Date().toISOString()
  const record = {
    checkpoint,
    started_at: startedAt,
    official: true,
    mode: MODE,
    source_trace_dir: TRACE_DIR || null,
    evidence_dir: EVIDENCE_DIR || null,
  }

  try {
    const outcome = await diagnose(checkpoint, signal)
    const messageText = findingMessage(checkpoint, outcome.report)
    Object.assign(record, {
      status: 'ok',
      runner_result: outcome.result,
      report_id: outcome.report?.report_id || null,
      report_summary: outcome.report?.summary || null,
      injected: Boolean(messageText),
    })
    if (EVIDENCE_DIR) {
      writeJson(
        path.join(EVIDENCE_DIR, `checkpoint_${String(checkpoint).padStart(3, '0')}`, 'recovery_injection.json'),
        { ...record, message: messageText || null },
      )
    }
    return { record, messageText }
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error)
    const stderr = error && typeof error === 'object' && typeof error.stderr === 'string'
      ? error.stderr.trim()
      : ''
    Object.assign(record, {
      status: 'error',
      error: stderr ? `${detail}; stderr: ${stderr}` : detail,
      injected: false,
    })
    return { record, messageText: undefined }
  }
}

export function apply(ctx) {
  ctx.on(
    'agent/pre-step',
    async ({ step, signal }, next) => {
      if (step > MAX_STEPS) return { kind: 'reject' }

      const decision = await next()
      if (decision.kind === 'reject' || signal.aborted || !isCheckpoint(step)) {
        return decision
      }

      const checkpoint = step - 1
      const outcome = await runCheckpoint(checkpoint, signal)
      const { record, messageText } = outcome
      if (EVIDENCE_DIR) {
        appendJsonl(path.join(EVIDENCE_DIR, 'recovery_injections.jsonl'), record)
      }
      if (!messageText) return decision

      const message = {
        id: randomUUID(),
        role: 'user',
        content: [{ type: 'text', text: messageText }],
        source: {
          kind: 'plugin',
          plugin: name,
          form: 'official-agentdebugx-report',
          checkpoint,
          reportId: record.report_id || undefined,
        },
      }
      return {
        ...decision,
        kind: 'enter',
        messages: [...(decision.messages || []), message],
      }
    },
    { prepend: true },
  )
}
