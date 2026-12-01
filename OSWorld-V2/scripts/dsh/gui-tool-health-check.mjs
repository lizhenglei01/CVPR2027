// Read-only GUI tool health check.
// It does not retry or reset the VM; after consecutive failed computer calls it
// performs a harmless screenshot probe and reports the result to the agent.
import fs from 'node:fs'
import crypto from 'node:crypto'

export const name = 'osworld-gui-tool-health-check'
export const inject = ['tools']

const workspace = process.env.OSWORLD_WORKSPACE || '/tmp'
const evidenceDir = process.env.GUI_HEALTH_EVIDENCE_DIR
const limit = Math.max(1, Number(process.env.GUI_HEALTH_FAILURE_LIMIT || 3))
const screenshotPath = `${workspace}/osworld_screen.png`

function failed(result) {
  if (result?.isError) return true
  const text = (result?.content || []).filter(x => x.type === 'text')
    .map(x => x.text || '').join('\n').toLowerCase()
  return /http\s*5\d\d|timeout|server error|command failed|failed|error:/.test(text)
}
function writesEvidence(value) {
  if (!evidenceDir) return
  try {
    fs.mkdirSync(evidenceDir, { recursive: true })
    fs.appendFileSync(`${evidenceDir}/gui_tool_health.jsonl`, `${JSON.stringify(value)}\n`)
  } catch {}
}
function message(text, label) {
  return { id: crypto.randomUUID(), role: 'user', content: [{ type: 'text', text }],
    source: { kind: 'plugin', plugin: name, form: 'gui-tool-health', label } }
}

export function apply(ctx) {
  const counts = new Map()
  let probing = false
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (probing || exec.name !== 'computer' || exec.signal?.aborted) return decision
    const action = String(exec.arguments?.action || '').toLowerCase()
    if (!['click', 'keypress', 'hotkey', 'type', 'double_click', 'drag'].includes(action)) return decision
    const key = exec.agent?.id || 'default'
    const isFailure = failed(result)
    const count = isFailure ? (counts.get(key) || 0) + 1 : 0
    counts.set(key, count)
    if (count < limit) return decision

    let probe = { attempted: true, ok: false, error: null }
    probing = true
    try {
      const screenshot = await ctx.tools.execute({
        callId: `gui-health-screenshot-${crypto.randomUUID()}`,
        name: 'computer', arguments: { action: 'screenshot' }, agent: exec.agent, signal: exec.signal,
      })
      probe.ok = !screenshot?.isError && fs.existsSync(screenshotPath)
      if (!probe.ok) probe.error = 'screenshot probe failed'
    } catch (error) { probe.error = String(error) }
    finally { probing = false }
    writesEvidence({ plugin: name, action, consecutive_failures: count, probe, agent: key })
    const contexts = [...(decision.additionalContexts || []), message(
      probe.ok
        ? `GUI tool health: ${count} consecutive computer actions returned failure, but the harmless screenshot probe succeeded. Treat the input action as ineffective; stop repeating it, reacquire focus/target, and choose an alternative interaction.`
        : `GUI tool health: ${count} consecutive computer actions returned failure and the harmless screenshot probe also failed. Treat this as environment/tool failure; do not continue retrying the same action.`,
      probe.ok ? 'input-channel-failure' : 'environment-tool-failure')]
    counts.set(key, 0)
    return { ...decision, additionalContexts: contexts }
  })
}
