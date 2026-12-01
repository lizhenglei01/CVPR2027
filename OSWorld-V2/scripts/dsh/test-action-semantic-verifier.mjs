import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'action-semantic-verifier-'))
process.env.OSWORLD_WORKSPACE = root
process.env.ACTION_SEMANTIC_VERIFIER_EVIDENCE_DIR = root
process.env.DEEPSEEK_API_KEY = 'test-key'
fs.writeFileSync(path.join(root, 'osworld_screen.png'), 'before')
const originalFetch = globalThis.fetch
globalThis.fetch = async () => ({ ok: true, async json() { return { choices: [{ message: { content: 'EFFECT_STATUS=NOT_COMPLETED\nPDF did not become foreground.' } }], usage: { total_tokens: 1 } } } })

const { apply } = await import('./action-semantic-verifier.mjs')
const handlers = new Map()
const ctx = {
  on(name, handler) { handlers.set(name, handler) },
  tools: { async execute(call) {
    if (call.name === 'computer' && call.arguments.action === 'screenshot') { fs.writeFileSync(path.join(root, 'osworld_screen.png'), 'after'); return { isError: false } }
    return { isError: false }
  } },
}
apply(ctx)
const pre = handlers.get('tools/pre-execute')
const post = handlers.get('tools/post-execute')
const next = async () => ({ additionalContexts: [] })
handlers.get('agent/assistant-stream')?.({ frame: { content: 'ACTION: click\nTARGET: PDF maximize button\nPURPOSE: maximize PDF\nEXPECTED_EFFECT: PDF becomes foreground and window is maximized' }, agent: { id: 'test' } })
// The real computer schema carries the strict target rectangle; the verifier
// must recover the expected effect from the Executor reasoning text instead.
const action = { name: 'computer', arguments: { action: 'click', target_bbox: [90, 90, 110, 110] }, agent: { id: 'test' }, signal: { aborted: false } }
const decision = await post(action, { isError: false }, next)
assert.match(decision.additionalContexts.at(-1).content[0].text, /EFFECT_STATUS=NOT_COMPLETED/)
assert.match(decision.additionalContexts.at(-1).content[0].text, /STAGE_STATUS=NO_PROGRESS/)
assert.equal((await pre(action, next)).kind, 'deny')
const recovery = { ...action, arguments: { ...action.arguments, target_bbox: [66, 108, 86, 128] } }
assert.deepEqual(await pre(recovery, next), { additionalContexts: [] })
globalThis.fetch = originalFetch
console.log('independent action semantic verifier local smoke: PASS')
