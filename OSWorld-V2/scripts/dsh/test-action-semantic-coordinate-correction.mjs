import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { execFileSync } from 'node:child_process'

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'action-coordinate-correction-'))
process.env.OSWORLD_WORKSPACE = root
process.env.ACTION_SEMANTIC_VERIFIER_EVIDENCE_DIR = root
process.env.DEEPSEEK_API_KEY = 'test-key'
process.env.ACTION_SEMANTIC_CORRECTION_MAX_ATTEMPTS = '3'
execFileSync('/usr/bin/convert', ['-size', '1920x1080', 'xc:white', path.join(root, 'osworld_screen.png')])

const originalFetch = globalThis.fetch
let calls = 0
globalThis.fetch = async () => {
  calls += 1
  const content = calls === 1
    ? 'EFFECT_STATUS=NOT_COMPLETED\nSTAGE_STATUS=NO_PROGRESS\n点击没有达到目标。'
    : '{"status":"ADJUST","direction":"左下","dx":-24,"dy":18,"x2":76,"y2":118,"confidence":0.91}'
  return { ok: true, async json() { return { choices: [{ message: { content } }], usage: { total_tokens: 1 } } } }
}

const { apply } = await import('./action-semantic-verifier.mjs')
const handlers = new Map()
const ctx = {
  on(name, handler) { handlers.set(name, handler) },
  tools: { async execute(call) {
    if (call.name === 'computer' && call.arguments.action === 'screenshot') return { isError: false }
    return { isError: false }
  } },
}
apply(ctx)
const pre = handlers.get('tools/pre-execute')
const post = handlers.get('tools/post-execute')
const next = async () => ({ additionalContexts: [] })
handlers.get('agent/assistant-stream')?.({ frame: { content: 'ACTION: click\nTARGET: close button\nPURPOSE: close dialog\nEXPECTED_EFFECT: dialog disappears' }, agent: { id: 'test' } })

const action = { name: 'computer', arguments: { action: 'click', target_bbox: [90, 90, 110, 110], target: 'close button', purpose: 'close dialog', expected_effect: 'dialog disappears' }, agent: { id: 'test' }, signal: { aborted: false } }
await pre(action, next)
const decision = await post(action, { isError: false }, next)
const feedback = decision.additionalContexts.at(-1).content[0].text
assert.match(feedback, /X1=100[、，,]\s*Y1=100/)
assert.match(feedback, /X2=76、Y2=118/)
assert.equal(calls, 2)
assert.equal((await pre(action, next)).kind, 'deny')
const executorReguess = { ...action, arguments: { ...action.arguments, target_bbox: [650, 548, 670, 568] } }
const blockedReguess = await pre(executorReguess, next)
assert.equal(blockedReguess.kind, 'deny')
assert.match(blockedReguess.reason, /COORDINATE_CORRECTION_REQUIRED/)
const corrected = { ...action, arguments: { ...action.arguments, target_bbox: [66, 108, 86, 128] } }
assert.deepEqual(await pre(corrected, next), { additionalContexts: [] })
globalThis.fetch = originalFetch
console.log('coordinate correction local smoke: PASS')
