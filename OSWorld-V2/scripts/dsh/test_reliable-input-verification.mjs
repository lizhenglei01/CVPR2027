import assert from 'node:assert/strict'
import { apply } from './reliable-input-verification.mjs'

// Contract smoke for the real plugin event protocol. This does not start a VM,
// call DeepSeek, or write task artifacts; it verifies only the write barrier
// and the recovery transition.
const handlers = new Map()
const toolCalls = []
const ctx = {
  on(name, handler) { handlers.set(name, handler) },
  tools: {
    async execute(call) {
      toolCalls.push(call)
      return call.name === 'computer' ? { isError: false } : { isError: false, content: [{ type: 'text', text: 'screenshot read' }] }
    },
  },
}
apply(ctx)

const post = handlers.get('tools/post-execute')
const pre = handlers.get('tools/pre-execute')
const stream = handlers.get('agent/assistant-stream')
assert.ok(post && pre && stream, 'plugin did not register the expected handlers')

const next = async () => ({ additionalContexts: [] })
const businessInput = (text) => ({ name: 'computer', arguments: { action: 'type', text }, agent: {} })
const recoveryAction = { name: 'computer', arguments: { action: 'click', x: 10, y: 10 }, agent: {} }

// A real business input creates a read-back request.
let decision = await post(businessInput('1.4M'), { isError: false }, next)
assert.equal(decision.additionalContexts.length, 1)
assert.match(decision.additionalContexts[0].content[0].text, /INPUT_STATUS=EXACT/)

// Corruption blocks the next business write.
stream({ frame: { content: 'INPUT_STATUS=CORRUPTED\nThe target contains duplicated characters.' } })
const denied = await pre(businessInput('1.5M'), next)
assert.equal(denied.kind, 'deny')

// A recovery/navigation action arms exactly one retry.
const recovery = await pre(recoveryAction, next)
assert.deepEqual(recovery, { additionalContexts: [] })
const retry = await pre(businessInput('1.5M'), next)
assert.deepEqual(retry, { additionalContexts: [] })

// The retry also creates a read-back request; EXACT clears the barrier.
decision = await post(businessInput('1.5M'), { isError: false }, next)
assert.equal(decision.additionalContexts.length, 1)
stream({ frame: { content: 'INPUT_STATUS=EXACT\nThe visible target matches exactly.' } })
const allowed = await pre(businessInput('1.6M'), next)
assert.deepEqual(allowed, { additionalContexts: [] })
assert.equal(toolCalls.filter(call => call.name === 'computer').length, 2, 'each write should request one screenshot')
console.log('reliable input barrier smoke: PASS')
