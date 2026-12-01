// Generic source-document capture ledger. It does not interpret business
// content; it only preserves ordered views and asks for a completeness status.
import fs from 'node:fs'
import path from 'node:path'
import crypto from 'node:crypto'

export const name = 'osworld-source-capture-completeness'
export const inject = ['tools']
// Never silently fall back to /tmp: the VM may expose /tmp as read-only and
// large runs must have an explicit, inspectable storage location.
const workspace = process.env.OSWORLD_WORKSPACE || process.env.OSWORLD_RUNTIME_TMP || process.cwd()
const evidenceDir = process.env.SOURCE_CAPTURE_EVIDENCE_DIR || path.join(workspace, 'source_capture_evidence')
const snapshotDir = evidenceDir && path.join(evidenceDir, 'snapshots')
const screenshotPath = path.join(workspace, 'osworld_screen.png')

function write(value) {
  try { fs.mkdirSync(evidenceDir, { recursive: true }); fs.appendFileSync(path.join(evidenceDir, 'source_capture.jsonl'), `${JSON.stringify({ ts: new Date().toISOString(), ...value })}\n`) } catch {}
}
function isCaptureAction(exec) {
  if (exec?.name !== 'computer') return false
  return ['screenshot', 'scroll', 'keypress', 'click'].includes(String(exec.arguments?.action || '').toLowerCase())
}

export function apply(ctx) {
  let sequence = 0
  let lastHash = ''
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (!isCaptureAction(exec) || result?.isError || !fs.existsSync(screenshotPath)) return decision
    try {
      const data = fs.readFileSync(screenshotPath)
      const hash = crypto.createHash('sha256').update(data).digest('hex')
      const duplicate = hash === lastHash
      lastHash = hash
      const id = String(++sequence).padStart(5, '0')
      const target = path.join(snapshotDir, `${id}.png`)
      if (!duplicate) { fs.mkdirSync(snapshotDir, { recursive: true }); fs.copyFileSync(screenshotPath, target) }
      write({
        event: 'source_view',
        sequence,
        action: exec.arguments,
        duplicate,
        screenshot: duplicate ? null : target,
        hash,
        bytes: data.length,
        step: Number(exec.step ?? exec.environmentStep ?? exec.env_step ?? 0) || null,
      })
    } catch (error) { write({ event: 'source_view_error', error: String(error) }) }
    return decision
  })
}
