// Action Verification v2: post-action visual change check.
// This is deliberately separate from the current v1 plugin so live runs are
// not changed. It does not click, retry, or repair the GUI by itself.

import fs from 'node:fs'
import crypto from 'node:crypto'

export const name = 'osworld-action-verification-v2'
export const inject = ['tools']

const workspace = process.env.OSWORLD_WORKSPACE || '/tmp'
const screenshotPath = `${workspace}/osworld_screen.png`
const evidenceDir = process.env.ACTION_VERIFY_EVIDENCE_DIR
const failureLimit = Math.max(1, Number(process.env.ACTION_VERIFY_FAILURE_LIMIT || 3))

function hashFile(path) {
  try {
    return crypto.createHash('sha256').update(fs.readFileSync(path)).digest('hex')
  } catch {
    return null
  }
}

function isHighRisk(exec) {
  if (exec.name !== 'computer') return false
  const args = exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}
  const action = String(args.action || '').toLowerCase()
  if (['keypress', 'hotkey', 'type', 'double_click', 'drag'].includes(action)) return true
  if (action !== 'click') return false
  const x = Number(args.x), y = Number(args.y)
  return Number.isFinite(x) && Number.isFinite(y) && (y <= 150 || y >= 900 || x <= 100 || x >= 900)
}

function failedResult(result) {
  if (result?.isError) return true
  const text = (result?.content || []).filter(x => x.type === 'text')
    .map(x => x.text || '').join('\n').toLowerCase()
  return /http\s*5\d\d|command failed|timeout|error:|failed/.test(text)
}

function userMessage(text, label) {
  return {
    id: crypto.randomUUID(), role: 'user', content: [{ type: 'text', text }],
    source: { kind: 'plugin', plugin: name, form: 'action-verification-v2', label },
  }
}

function writeEvidence(event) {
  if (!evidenceDir) return
  try {
    fs.mkdirSync(evidenceDir, { recursive: true })
    fs.appendFileSync(`${evidenceDir}/action_verification_v2.jsonl`, `${JSON.stringify(event)}\n`)
  } catch { /* evidence must never break the agent */ }
}

export function apply(ctx) {
  const failures = new Map()
  const lastVerifiedHash = new Map()
  let internal = false

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (internal || exec.name !== 'computer' || !isHighRisk(exec) || exec.signal.aborted) return decision

    const key = exec.agent?.id || 'default'
    const toolFailed = failedResult(result)
    const failureCount = toolFailed ? (failures.get(key) || 0) + 1 : 0
    failures.set(key, failureCount)
    const beforeHash = lastVerifiedHash.get(key) || null
    const contexts = [...(decision.additionalContexts || [])]
    let afterHash = null
    let visualChanged = null
    internal = true
    try {
      const screenshot = await ctx.tools.execute({
        callId: `action-verification-v2-screenshot-${crypto.randomUUID()}`,
        name: 'computer', arguments: { action: 'screenshot' }, agent: exec.agent, signal: exec.signal,
      })
      if (!screenshot.isError) {
        const image = await ctx.tools.execute({
          callId: `action-verification-v2-read-image-${crypto.randomUUID()}`,
          name: 'read_image', arguments: { file_path: screenshotPath }, agent: exec.agent, signal: exec.signal,
        })
        afterHash = hashFile(screenshotPath)
        visualChanged = beforeHash == null || afterHash == null ? null : beforeHash !== afterHash
        if (!image.isError) {
          const suspicious = toolFailed || visualChanged === false
          contexts.push(userMessage(
            suspicious
              ? '动作验证发现：刚才动作没有产生可见界面变化或工具返回失败。不要重复同一动作；先判断目标控件是否存在/焦点是否正确，再选择替代定位或重新获取画面。'
              : '动作验证：请根据刚才的新截图确认动作结果；若界面已按预期变化，继续下一项任务操作。',
            suspicious ? 'verification-no-progress' : 'verification-ok',
          ))
        } else {
          contexts.push(userMessage('动作验证失败：read_image 未返回有效结果。暂停重复操作，先重新获取当前界面。', 'verification-read-image-error'))
        }
      } else {
        contexts.push(userMessage('动作验证失败：无法获取新截图。暂停重复操作，先恢复或重新获取 GUI 状态。', 'verification-screenshot-error'))
      }
    } finally {
      if (afterHash) lastVerifiedHash.set(key, afterHash)
      internal = false
    }
    writeEvidence({
      plugin: name, action: exec.arguments, tool_failed: toolFailed,
      consecutive_failures: failureCount, before_hash: beforeHash,
      after_hash: afterHash, visual_changed: visualChanged,
      escalation: failureCount >= failureLimit,
    })
    return contexts.length > 0 ? { ...decision, additionalContexts: contexts } : decision
  })
}
