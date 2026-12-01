import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'action-loop-v1-'))
process.env.OSWORLD_WORKSPACE = root
process.env.ACTION_LOOP_EVIDENCE_DIR = root
process.env.ACTION_LOOP_REQUIRE_INTENT = '1'
process.env.OSWORLD_SEMANTIC_ROUTE_FILE = path.join(root, 'semantic_route.json')
process.env.OSWORLD_SEMANTIC_GATE_FILE = path.join(root, 'semantic_gate.json')
fs.writeFileSync(path.join(root, 'osworld_screen.png'), 'screen-a')
const { apply } = await import('./action-loop-v1.mjs')

const handlers = new Map()
const calls = []
const ctx = {
  on(name, handler) { handlers.set(name, handler) },
  tools: { async execute(call) {
    calls.push(call)
    if (call.name === 'computer' && call.arguments.action === 'screenshot') {
      fs.writeFileSync(path.join(root, 'osworld_screen.png'), calls.length === 1 ? 'screen-b' : 'screen-b')
      return { isError: false }
    }
    return { isError: false, expected_effect_met: true }
  } },
}
apply(ctx)
const pre = handlers.get('tools/pre-execute')
const post = handlers.get('tools/post-execute')
assert.ok(pre && post)
const next = async () => ({ additionalContexts: [] })
const click = { name: 'computer', arguments: { action: 'click', target_bbox: [490, 490, 510, 510], target: 'target button', purpose: 'open target', expected_effect: 'target panel becomes visible' }, agent: { id: 'test' } }
handlers.get('agent/assistant-stream')?.({ frame: { content: 'LOCAL_PLAN: locate -> confirm -> change -> verify\nLOCAL_STAGE: LOCATE_TARGET\nSTAGE_GOAL: target panel is visible\nACTION: click\nTARGET: target button\nPURPOSE: open target\nEXPECTED_EFFECT: target panel becomes visible' }, agent: { id: 'test' } })

// First action: the host first injects current skill context, then allows the
// same action to be submitted. This is intentional: skills must be visible
// before execution, never only after a failure.
const firstPre = await pre(click, next)
if (firstPre.kind === 'deny') {
  assert.match(firstPre.reason, /SKILL_CONTEXT_REQUIRED/)
}
assert.deepEqual(await pre(click, next), { additionalContexts: [] })
let decision = await post(click, { isError: false, expected_effect_met: true, stage_status: 'PROGRESS' }, next)
assert.match(decision.additionalContexts[0].content[0].text, /ACTION_SUCCESS/)
assert.match(decision.additionalContexts[0].content[0].text, /当前阶段结果：PROGRESS/)
const firstEvidence = JSON.parse(fs.readFileSync(path.join(root, 'action_loop_v1.jsonl'), 'utf8').split('\n')[0])
assert.match(firstEvidence.expected_effect, /target panel becomes visible/)

// The host releases semantic steps one at a time.  The second step is in the
// route file but is not included in the first-step context until the gate file
// records an independent ACHIEVED result.
fs.writeFileSync(process.env.OSWORLD_SEMANTIC_ROUTE_FILE, JSON.stringify({ steps: [
  { step_id: 'S1', goal: '打开目标页面', completion_criteria: '目标页面成为当前页面' },
  { step_id: 'S2', goal: '定位目标控件', completion_criteria: '目标控件清晰可见' },
] }))
const routeAction = { name: 'computer', arguments: { action: 'click', target_bbox: [490, 490, 510, 510], target: '目标页面', purpose: '打开当前语义步骤目标', expected_effect: '目标页面成为当前页面' }, agent: { id: 'route-test' } }
const routeFirst = await pre(routeAction, next)
assert.match(routeFirst.additionalContexts.at(-1).content[0].text, /打开目标页面/)
assert.doesNotMatch(routeFirst.additionalContexts.at(-1).content[0].text, /定位目标控件/)
await post(routeAction, { isError: false, expected_effect_met: true, stage_status: 'PROGRESS' }, next)
fs.writeFileSync(process.env.OSWORLD_SEMANTIC_GATE_FILE, JSON.stringify({ verification_id: 'v1', stage_status: 'ACHIEVED' }))
const routeSecond = await pre({ ...routeAction, arguments: { ...routeAction.arguments, purpose: '继续当前语义步骤' } }, next)
assert.match(routeSecond.additionalContexts.at(-1).content[0].text, /定位目标控件/)
fs.writeFileSync(process.env.OSWORLD_SEMANTIC_GATE_FILE, JSON.stringify({ verification_id: 'v2', stage_status: 'ACHIEVED' }))
const routeComplete = await pre({ ...routeAction, arguments: { ...routeAction.arguments, purpose: '不应提前执行下一大步骤' } }, next)
assert.equal(routeComplete.kind, 'deny')
assert.match(routeComplete.reason, /SEMANTIC_ROUTE_COMPLETE/)
// A fresh Harness semantic step replaces the prior one-step projection.
// Long-lived action-loop process state must reset its local cursor on the new
// stable ID instead of inheriting semanticIndex=2 from the previous route.
fs.writeFileSync(process.env.OSWORLD_SEMANTIC_ROUTE_FILE, JSON.stringify({ steps: [
  { step_id: 'S0003', goal: '打开下一份任务资料', completion_criteria: '文档内容可读' },
], current_index: 0 }))
const nextStepAction = { ...routeAction, arguments: { ...routeAction.arguments, purpose: '打开下一份任务资料' } }
let nextHarnessStep = await pre(nextStepAction, next)
if (nextHarnessStep.kind === 'deny' && /SKILL_CONTEXT_REQUIRED/.test(nextHarnessStep.reason || '')) nextHarnessStep = await pre(nextStepAction, next)
assert.notEqual(nextHarnessStep.kind, 'deny')
assert.match(nextHarnessStep.additionalContexts.at(-1).content[0].text, /打开下一份任务资料/)
fs.unlinkSync(process.env.OSWORLD_SEMANTIC_ROUTE_FILE)

// A coordinate-only click is no longer accepted. The executor must provide
// the target button rectangle; the host computes the center point.
const missingBbox = { name: 'computer', arguments: { action: 'click', x: 700, y: 700 }, agent: { id: 'test' } }
const bboxDenied = await pre(missingBbox, next)
assert.equal(bboxDenied.kind, 'deny')
assert.match(bboxDenied.reason, /TARGET_BBOX_REQUIRED/)

// A generic contract fixture must block an unauthorized probe write before it
// reaches the GUI. These names are test data only, not task-specific rules.
handlers.get('agent/assistant-stream')?.({ frame: { content: 'PERSISTENT_STATE={"active_subgoal_id":"fixture-subgoal","subgoals":[{"id":"fixture-subgoal","status":"MUTATING","target_scope":["FixtureSheet!A1"],"expected_values":[{"target":"FixtureSheet!A1","expected_value":"EXPECTED_VALUE"}],"allowed_actions":["type"],"forbidden_actions":["PROBE_VALUE"]}]}' }, agent: { id: 'test' } })
const blockedAction = { name: 'computer', arguments: { action: 'type', target: 'FixtureSheet!A1', purpose: 'probe write', expected_effect: 'target cell displays the submitted value', text: 'PROBE_VALUE' }, agent: { id: 'test' } }
let blocked = await pre(blockedAction, next)
if (blocked.kind === 'deny' && /SKILL_CONTEXT_REQUIRED/.test(blocked.reason || '')) blocked = await pre(blockedAction, next)
assert.equal(blocked.kind, 'deny')
assert.match(blocked.reason, /MUTATION_BLOCKED/)
const allowedAction = { name: 'computer', arguments: { action: 'type', target: 'FixtureSheet!A1', purpose: 'write the contracted value', expected_effect: 'target cell displays EXPECTED_VALUE', text: 'EXPECTED_VALUE' }, agent: { id: 'test' } }
let allowed = await pre(allowedAction, next)
if (allowed.kind === 'deny' && /SKILL_CONTEXT_REQUIRED/.test(allowed.reason || '')) allowed = await pre(allowedAction, next)
assert.deepEqual(allowed, { additionalContexts: [] })
assert.ok(fs.readFileSync(path.join(root, 'action_loop_v1.jsonl'), 'utf8').includes('MUTATION_BLOCKED'))
console.log('action loop v1 local smoke: PASS')
