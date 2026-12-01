// Build a persistent skill library from verified action evidence without
// running a VM. Usage:
//   node build-skill-library.mjs --output FILE --input 049:PATH --input 080:PATH
import fs from 'node:fs'
import path from 'node:path'
import { librarySummary, recordSkillOutcome } from './skill-memory.mjs'

function argValues(argv, name) {
  const out = []
  for (let i = 0; i < argv.length; i += 1) if (argv[i] === name && argv[i + 1]) out.push(argv[++i])
  return out
}
function parseInput(value) {
  const split = String(value).indexOf(':')
  if (split <= 0) throw new Error(`输入必须是任务号:文件路径，收到 ${value}`)
  return { task: String(value).slice(0, split), file: String(value).slice(split + 1) }
}
function readRows(file) {
  return fs.readFileSync(file, 'utf8').split(/\r?\n/).filter(Boolean).map((line, index) => {
    try { return JSON.parse(line) } catch { return { invalid: true, line: index + 1 } }
  })
}

const argv = process.argv.slice(2)
const output = argv[argv.indexOf('--output') + 1]
const inputs = argValues(argv, '--input').map(parseInput)
if (!output || !inputs.length) {
  console.error('用法：node build-skill-library.mjs --output FILE --input 049:PATH --input 080:PATH')
  process.exit(2)
}

try { fs.unlinkSync(output) } catch { /* start a fresh offline snapshot */ }
const stats = { files: 0, rows: 0, invalid: 0, semantic_judgments: 0, completed: 0, not_completed: 0, uncertain: 0, achieved: 0 }
for (const input of inputs) {
  stats.files += 1
  for (const row of readRows(input.file)) {
    if (row.invalid) { stats.invalid += 1; continue }
    if (row.event !== 'semantic_judgment') continue
    stats.rows += 1; stats.semantic_judgments += 1
    if (row.effect_status === 'COMPLETED') stats.completed += 1
    else if (row.effect_status === 'NOT_COMPLETED') stats.not_completed += 1
    else stats.uncertain += 1
    if (row.stage_status === 'ACHIEVED') stats.achieved += 1
    recordSkillOutcome(output, {
      action: row.action || {},
      expected_effect: row.expected_effect || row.action?.expected_effect || '',
      effect_status: row.effect_status,
      stage_status: row.stage_status,
      oracle: { before: row.oracle_before || null, after: row.oracle_after || null, guidance: row.oracle_guidance || null },
      source_task: input.task,
      // Offline evidence is action-level. Online runs build the full semantic
      // route trace; this fallback still imports verified reusable methods.
      trajectory: [row.action || {}],
    })
  }
}
const summary = { ...stats, library: librarySummary(output), output: path.resolve(output) }
console.log(JSON.stringify(summary, null, 2))
