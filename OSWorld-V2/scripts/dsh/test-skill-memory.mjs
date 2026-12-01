import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { librarySummary, recordSkillOutcome, retrieveSkills } from './skill-memory.mjs'

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'osworld-skill-memory-'))
const file = path.join(dir, 'skill-library.json')

recordSkillOutcome(file, {
  action: { action: 'keypress', target: '启动阻塞弹窗', purpose: '关闭临时弹窗', expected_effect: '弹窗消失' },
  expected_effect: '弹窗消失', effect_status: 'NOT_COMPLETED', stage_status: 'NO_PROGRESS',
  source_task: '049', oracle: { before: { active_window: 'WPS' } },
})
let library = JSON.parse(fs.readFileSync(file, 'utf8'))
assert.equal(library.skills.length, 0)
assert.equal(library.failure_experiences.length, 1)

// 局部语义阶段已经完成，但所属大步骤仍只是“有进展”时，
// 也应先生成候选技能；这不代表大步骤已经完成。
const localStageFile = path.join(dir, 'local-stage-skill-library.json')
recordSkillOutcome(localStageFile, {
  action: { action: 'click', target: '阻塞弹窗关闭按钮', purpose: '关闭当前阻塞弹窗', expected_effect: '弹窗消失' },
  expected_effect: '弹窗消失', effect_status: 'COMPLETED', stage_status: 'PROGRESS',
  local_stage_completed: true, source_task: '049',
})
const localStageLibrary = JSON.parse(fs.readFileSync(localStageFile, 'utf8'))
assert.equal(localStageLibrary.skills.length, 1)
assert.equal(localStageLibrary.skills[0].status, 'CANDIDATE')

const route = [
  { action: 'keypress', target: '启动阻塞弹窗', purpose: '关闭临时弹窗', expected_effect: '弹窗消失', local_stage: 'LOCATE_TARGET' },
  { action: 'click', target: '弹窗关闭按钮', purpose: '关闭临时弹窗', expected_effect: '弹窗消失', local_stage: 'CONFIRM_PROBLEM' },
]
for (const task of ['049', '080', '101', '102', '103']) {
  recordSkillOutcome(file, {
    action: route.at(-1), expected_effect: '弹窗消失', effect_status: 'COMPLETED', stage_status: 'ACHIEVED',
    source_task: task, trajectory: route, oracle: { before: { active_window: 'WPS', blocking_dialog: 'System Check' } },
  })
}

library = JSON.parse(fs.readFileSync(file, 'utf8'))
assert.equal(library.skills.length, 1)
assert.equal(library.skills[0].status, 'TRUSTED')
assert.equal(library.skills[0].procedure.length, 2)
assert.equal(JSON.stringify(library.skills).includes('"x"'), false)
assert.equal(JSON.stringify(library.skills).includes('"y"'), false)

const hints = retrieveSkills(file, { goal: '关闭启动临时弹窗', expected_effect: '弹窗消失' })
assert.equal(hints.length, 1)
assert.equal(hints[0].status, 'TRUSTED')
assert.equal(hints[0].procedure.length, 2)
assert.equal(librarySummary(file).lifecycle.TRUSTED, 1)

console.log(JSON.stringify({ ok: true, summary: librarySummary(file), retrieved: hints.map(item => ({ id: item.skill_id, status: item.status, procedure: item.procedure.length })) }))
