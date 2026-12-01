/**
 * Generic progress-gate recovery policy used by the Ours-v2 arm.
 *
 * This policy only reads the recorder's current OSWorld trajectory. It does
 * not know Task080, workbook cells, memo text, or any expected answer. When a
 * checkpoint contains no write-like GUI operation, it asks the existing agent
 * to perform one concrete state-changing GUI action and verify it.
 */

import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'

export const name = 'osworld-ours-v2-progress-gate'
export const inject = ['agents']

const INTERVAL = Math.max(10, Number(process.env.OURS_INTERVAL || 50))
const MAX_STEPS = Math.max(INTERVAL, Number(process.env.OURS_MAX_STEPS || 500))
const TRACE_DIR = process.env.OURS_TRACE_DIR
const EVIDENCE_DIR = process.env.OURS_EVIDENCE_DIR

function isCheckpoint(step) {
  return step > 1 && ((step - 1) % INTERVAL) === 0
}

function readIntervalTrace(checkpoint) {
  if (!TRACE_DIR) return []
  const file = path.join(TRACE_DIR, 'traj.jsonl')
  if (!existsSync(file)) return []
  const start = Math.max(1, checkpoint - INTERVAL + 1)
  return readFileSync(file, 'utf8')
    .split(/\r?\n/)
    .filter(Boolean)
    .map(line => {
      try { return JSON.parse(line) } catch { return undefined }
    })
    .filter(item => item && Number(item.step_num) >= start && Number(item.step_num) <= checkpoint)
}

function actionText(item) {
  return typeof item?.action === 'string' ? item.action.toLowerCase() : ''
}

function isWriteLike(item) {
  const action = actionText(item)
  return /computer\(action=.*\b(type|hotkey|key|press|drag|write|paste|keypress)\b/.test(action)
    || /\b(type|hotkey|key|press|drag|write|paste|keypress)\s*[:=]/.test(action)
}

function summary(items) {
  const computer = items.filter(item => actionText(item).includes('computer('))
  const writes = computer.filter(isWriteLike)
  const reads = items.filter(item => actionText(item).includes('read_image'))
  return {
    trace_records: items.length,
    computer_actions: computer.length,
    write_like_actions: writes.length,
    read_image_actions: reads.length,
    last_step: items.length ? Number(items[items.length - 1].step_num) : null,
  }
}

function writeJson(file, value) {
  mkdirSync(path.dirname(file), { recursive: true })
  writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`, 'utf8')
}

function gateMessage(stats) {
  return [
    '<system-reminder>',
    'Ours-v2 generic execution-progress checkpoint.',
    `The preceding ${INTERVAL} logical steps contain no detected write-like GUI action.`,
    `Trace summary: ${stats.computer_actions} computer actions, ${stats.read_image_actions} read_image actions, ${stats.write_like_actions} write-like actions.`,
    'Do not restart the task and do not use shell, filesystem, or direct file APIs.',
    'Preserve all facts already learned. Stop broad re-reading and planning now.',
    'Choose the smallest concrete GUI action that changes the task state, execute it',
    'with computer immediately, then use read_image to verify the visible result.',
    'If a write action is genuinely unsafe, make the smallest safe navigation action',
    'that directly reaches the next execution target, and then act on it.',
    '</system-reminder>',
  ].join('\n')
}

export function apply(ctx) {
  ctx.on(
    'agent/pre-step',
    async ({ step, signal }, next) => {
      if (step > MAX_STEPS) return { kind: 'reject' }
      const decision = await next()
      if (decision.kind === 'reject' || signal.aborted || !isCheckpoint(step)) return decision

      const checkpoint = step - 1
      const stats = summary(readIntervalTrace(checkpoint))
      const record = {
        checkpoint,
        policy: name,
        status: 'ok',
        stalled: stats.write_like_actions === 0,
        stats,
      }
      if (EVIDENCE_DIR) {
        const directory = path.join(EVIDENCE_DIR, `checkpoint_${String(checkpoint).padStart(3, '0')}`)
        writeJson(path.join(directory, 'ours_v2_gate.json'), record)
        appendFileSync(path.join(EVIDENCE_DIR, 'ours_v2_gates.jsonl'), `${JSON.stringify(record)}\n`)
      }
      if (!record.stalled) return decision

      const text = gateMessage(stats)
      return {
        ...decision,
        kind: 'enter',
        messages: [
          ...(decision.messages || []),
          {
            id: crypto.randomUUID(),
            role: 'user',
            content: [{ type: 'text', text }],
            source: { kind: 'plugin', plugin: name, form: 'progress-gate', checkpoint },
          },
        ],
      }
    },
    { prepend: true },
  )
}
