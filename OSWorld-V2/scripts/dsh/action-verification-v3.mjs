// Layered Action Verification v3.
// Ordinary clicks/scrolls are ignored. Triggered actions first use a cheap
// post-action screenshot fingerprint; only suspicious results call read_image.

import fs from 'node:fs'
import crypto from 'node:crypto'

export const name = 'osworld-action-verification-v3'
export const inject = ['tools']

const workspace = process.env.OSWORLD_WORKSPACE || '/tmp'
const screenshotPath = `${workspace}/osworld_screen.png`
const evidenceDir = process.env.ACTION_VERIFY_EVIDENCE_DIR
const cooldown = Math.max(0, Number(process.env.ACTION_VERIFY_COOLDOWN || 8))
const failureLimit = Math.max(1, Number(process.env.ACTION_VERIFY_FAILURE_LIMIT || 3))

function fingerprint(path) {
  try {
    const data = fs.readFileSync(path)
    // A cheap stable fingerprint; it avoids retaining image data in memory.
    const sample = Buffer.concat([data.subarray(0, 4096), data.subarray(Math.max(0, data.length - 4096))])
    return `${data.length}:${crypto.createHash('sha256').update(sample).digest('hex')}`
  } catch { return null }
}

function trigger(exec) {
  if (exec.name !== 'computer') return false
  const a = exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}
  const action = String(a.action || '').toLowerCase()
  if (action === 'type' || action === 'double_click' || action === 'drag') return true
  if (action === 'keypress' || action === 'hotkey') {
    const keys = String(a.keys || '').toLowerCase()
    return /enter|return|escape|ctrl\+s|ctrl\+v|alt\+f4|delete|backspace/.test(keys)
  }
  if (action !== 'click') return false
  const x = Number(a.x), y = Number(a.y)
  return Number.isFinite(x) && Number.isFinite(y) && (y <= 150 || y >= 900 || x <= 100 || x >= 900)
}

function failed(result) {
  if (result?.isError) return true
  const text = (result?.content || []).filter(x => x.type === 'text').map(x => x.text || '').join('\n').toLowerCase()
  return /http\s*5\d\d|command failed|timeout|error:|failed/.test(text)
}

function message(text, label) {
  return { id: crypto.randomUUID(), role: 'user', content: [{ type: 'text', text }],
    source: { kind: 'plugin', plugin: name, form: 'action-verification-v3', label } }
}

function evidence(event) {
  if (!evidenceDir) return
  try {
    fs.mkdirSync(evidenceDir, { recursive: true })
    fs.appendFileSync(`${evidenceDir}/action_verification_v3.jsonl`, JSON.stringify(event) + '\n')
  } catch { /* instrumentation must never break the agent */ }
}

export function apply(ctx) {
  const state = new Map()
  let internal = false

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (internal || exec.name !== 'computer' || exec.signal.aborted) return decision
    const key = exec.agent?.id || 'default'
    const s = state.get(key) || { actions: 0, failures: 0, lastTrigger: -Infinity, lastFingerprint: null }
    s.actions += 1
    const toolFailed = failed(result)
    s.failures = toolFailed ? s.failures + 1 : 0
    const failureEscalation = s.failures >= failureLimit
    if (!trigger(exec) && !failureEscalation) { state.set(key, s); return decision }
    const inCooldown = s.actions - s.lastTrigger <= cooldown
    if (inCooldown && !toolFailed) { state.set(key, s); return decision }
    s.lastTrigger = s.actions
    const before = s.lastFingerprint
    let after = null
    let changed = null
    let screenshotOk = false
    let readImageCalled = false
    const contexts = [...(decision.additionalContexts || [])]
    internal = true
    try {
      const shot = await ctx.tools.execute({
        callId: `action-verification-v3-screenshot-${crypto.randomUUID()}`,
        name: 'computer', arguments: { action: 'screenshot' }, agent: exec.agent, signal: exec.signal,
      })
      screenshotOk = !shot.isError
      if (screenshotOk) {
        after = fingerprint(screenshotPath)
        changed = before == null || after == null ? null : before !== after
        s.lastFingerprint = after || s.lastFingerprint
      }
      const suspicious = toolFailed || !screenshotOk || changed === false || changed === null
      if (suspicious && screenshotOk) {
        readImageCalled = true
        const image = await ctx.tools.execute({
          callId: `action-verification-v3-read-image-${crypto.randomUUID()}`,
          name: 'read_image', arguments: { file_path: screenshotPath }, agent: exec.agent, signal: exec.signal,
        })
        if (!image.isError) contexts.push(message(
          '动作验证发现结果可疑：请根据最新截图确认动作是否生效。若未生效，不要重复同一动作，先检查焦点/控件位置并选择替代操作。',
          'semantic-check-required'))
        else contexts.push(message('动作验证的 read_image 失败，请重新获取界面后再操作。', 'read-image-error'))
      } else if (screenshotOk) {
        contexts.push(message('动作后本地检查显示界面已发生变化，继续下一项任务操作。', 'local-change-confirmed'))
      } else {
        contexts.push(message('动作后无法获取新截图，暂不要重复同一动作。', 'screenshot-error'))
      }
    } finally { internal = false }
    state.set(key, s)
    evidence({ plugin: name, action: exec.arguments, tool_failed: toolFailed,
      screenshot_ok: screenshotOk, before, after, visual_changed: changed,
      read_image_called: readImageCalled, cooldown, failure_limit: failureLimit,
      consecutive_failures: s.failures, action_index: s.actions })
    return contexts.length ? { ...decision, additionalContexts: contexts } : decision
  })
}
