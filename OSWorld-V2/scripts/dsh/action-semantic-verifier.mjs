// Independent action-effect verifier.
// This is a separate DeepSeek API call, not an instruction appended to the
// executor's reasoning context. It has no GUI tools and cannot modify state.
import fs from 'node:fs'
import crypto from 'node:crypto'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { readUiState, summarizeUiDelta, oracleFeedback, oracleEnabled, makeWindowCrop } from './ui-state-oracle.mjs'
import { recordSkillOutcome } from './skill-memory.mjs'
import { normalizeTargetBbox, mapWindowCropBboxToScreen, WINDOW_CROP_BBOX_SPACE } from './target-bbox.mjs'

export const name = 'osworld-action-semantic-verifier'
export const inject = ['tools']

// The patch is shared by the three official LongHorizon role processes.  Only
// the GUI Executor is allowed to create action judgments; Manager and Auditor
// must remain independent and must not receive a synthetic execution result.
const verifierRole = process.env.ACTION_SEMANTIC_VERIFIER_ROLE || ''
// Standalone local tests and the original DSH patch have no role variable;
// keep those enabled.  The LongHorizon adapter explicitly sets manager or
// auditor, which disables the verifier in those independent contexts.
const verifierEnabled = !verifierRole || verifierRole === 'gui_executor' || verifierRole === 'executor'

const execFileAsync = promisify(execFile)

const workspace = process.env.OSWORLD_WORKSPACE || process.env.OSWORLD_RUNTIME_TMP || '/tmp'
const screenshotPath = `${workspace}/osworld_screen.png`
const mcpWindowStateFile = process.env.OSWORLD_MCP_WINDOW_STATE_FILE || `${workspace}/mcp_window_state.json`
const evidenceDir = process.env.ACTION_SEMANTIC_VERIFIER_EVIDENCE_DIR
const semanticGateFile = process.env.OSWORLD_SEMANTIC_GATE_FILE || `${workspace}/semantic_gate.json`
const skillLibraryFile = process.env.OSWORLD_SKILL_LIBRARY_FILE || `${workspace}/skill_library.json`
const model = process.env.ACTION_SEMANTIC_VERIFIER_MODEL || 'deepseek-v4-flash-vision-exp'
const baseUrl = (process.env.ACTION_SEMANTIC_VERIFIER_BASE_URL || 'https://api.deepseek.com').replace(/\/$/, '')
const apiKey = process.env.ACTION_SEMANTIC_VERIFIER_API_KEY || process.env.DEEPSEEK_API_KEY
const timeoutMs = Math.max(3000, Number(process.env.ACTION_SEMANTIC_VERIFIER_TIMEOUT_MS || 30000))
const correctionEnabled = !/^(0|false|no)$/i.test(String(process.env.ACTION_SEMANTIC_COORD_CORRECTION_ENABLED || 'true'))
const correctionMaxAttempts = Math.max(1, Number(process.env.ACTION_SEMANTIC_COORD_CORRECTION_MAX_ATTEMPTS || 3))
const correctionMaxDelta = Math.max(1, Number(process.env.ACTION_SEMANTIC_COORD_CORRECTION_MAX_DELTA || 160))
const requireTargetBbox = !/^(0|false|no|off)$/i.test(String(process.env.ACTION_LOOP_REQUIRE_TARGET_BBOX || 'true'))
const SCREEN_W = Number(process.env.OSWORLD_SCREEN_W || 1920)
const SCREEN_H = Number(process.env.OSWORLD_SCREEN_H || 1080)
const CROP_SCALE = 3
const NEXT_STAGE = {
  LOCATE_TARGET: 'CONFIRM_PROBLEM',
  CONFIRM_PROBLEM: 'CHOOSE_OPERATION',
  CHOOSE_OPERATION: 'APPLY_CHANGE',
  APPLY_CHANGE: 'VERIFY_RESULT',
  VERIFY_RESULT: 'VERIFY_RESULT',
  RECOVER: 'LOCATE_TARGET',
}

function argsOf(exec) { return exec?.arguments && typeof exec.arguments === 'object' ? exec.arguments : {} }
function stateChanging(exec) {
  if (exec?.name !== 'computer') return false
  return !['screenshot', 'read', 'observe'].includes(String(argsOf(exec).action || '').toLowerCase())
}
function textOfFrame(frame) {
  if (typeof frame === 'string') return frame
  if (!frame || typeof frame !== 'object') return ''
  if (typeof frame.text === 'string') return frame.text
  if (typeof frame.content === 'string') return frame.content
  if (Array.isArray(frame.content)) return frame.content.map(textOfFrame).join('\n')
  if (frame.message) return textOfFrame(frame.message)
  if (frame.data) return textOfFrame(frame.data)
  return ''
}
function intentFields(raw) {
  const text = String(raw || '')
  const labels = 'ACTION|TARGET|PURPOSE|EXPECTED_EFFECT|动作|目标|目的|预期(?:变化|效果)'
  const pick = (label) => {
    const pattern = new RegExp(`(?:^|[\\n\\s])[*_\`#>\\-]*(?:${label})\\s*[:=：]\\s*(.*?)(?=\\s+(?:${labels})\\s*[:=：]|\\n|$)`, 'is')
    return text.match(pattern)?.[1]?.replace(/[>*_`]+$/g, '').trim().slice(0, 800) || ''
  }
  return { target: pick('TARGET|目标'), purpose: pick('PURPOSE|目的'), expected_effect: pick('EXPECTED_EFFECT|预期(?:变化|效果)') }
}
function effect(exec, intent = {}) { return String(argsOf(exec).expected_effect || intent.expected_effect || '').trim() }
function writeSemanticGate(value) {
  try {
    fs.mkdirSync(workspace, { recursive: true })
    fs.writeFileSync(semanticGateFile, `${JSON.stringify(value, null, 2)}\n`)
  } catch { /* verification evidence must not break the GUI loop */ }
}
function currentSemanticStep() {
  const routeFile = process.env.OSWORLD_SEMANTIC_ROUTE_FILE || `${workspace}/semantic_route.json`
  try {
    const route = JSON.parse(fs.readFileSync(routeFile, 'utf8'))
    const index = Number.isInteger(route?.current_index) ? route.current_index : 0
    return route?.steps?.[index] || null
  } catch { return null }
}
function imageData(path) { try { return `data:image/png;base64,${fs.readFileSync(path).toString('base64')}` } catch { return null } }
function mcpWindowState() {
  try { return JSON.parse(fs.readFileSync(mcpWindowStateFile, 'utf8')) } catch { return null }
}
function hostActionForEvidence(exec) {
  const raw = argsOf(exec)
  const normalized = normalizeTargetBbox(raw)
  if (!normalized.ok) return { ...raw }
  let action = normalized.action
  if (normalized.space === WINDOW_CROP_BBOX_SPACE) {
    const state = mcpWindowState()
    const mapped = mapWindowCropBboxToScreen(action, state?.window || {})
    if (mapped.ok) {
      action = {
        ...mapped.action,
        mcp_window_crop_preview_path: state?.crop?.preview_path || null,
        mcp_window_crop_native_path: state?.crop?.native_path || null,
        mcp_window_crop_size: state?.crop?.native_size || null,
        mcp_window_geometry: state?.window || null,
      }
    }
  }
  return action
}
function realCoord(value, size) {
  const n = Math.max(0, Math.min(1000, Number(value) || 0))
  return Math.round(n * (size - 1) / 1000)
}
async function makeMarkedEvidence(action, sourcePath) {
  const x = Number(action?.x), y = Number(action?.y)
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null
  const rx = realCoord(x, SCREEN_W)
  const ry = realCoord(y, SCREEN_H)
  const halfW = 150, halfH = 100
  const left = Math.max(0, Math.min(SCREEN_W - 2 * halfW, rx - halfW))
  const top = Math.max(0, Math.min(SCREEN_H - 2 * halfH, ry - halfH))
  const markedPath = `${workspace}/semantic_marked_${crypto.randomUUID()}.png`
  const cropPath = `${workspace}/semantic_crop_${crypto.randomUUID()}.png`
  const windowCropMarkedPath = `${workspace}/semantic_window_crop_marked_${crypto.randomUUID()}.png`
  try {
    const bbox = action.target_bbox
    const bboxArgs = bbox && typeof bbox === 'object'
      ? ['-fill', 'none', '-stroke', '#00aaff', '-strokewidth', '5', '-draw', `rectangle ${realCoord(bbox.x1, SCREEN_W)},${realCoord(bbox.y1, SCREEN_H)} ${realCoord(bbox.x2, SCREEN_W)},${realCoord(bbox.y2, SCREEN_H)}`]
      : []
    await execFileAsync('/usr/bin/convert', [
      sourcePath, '-fill', 'none', '-stroke', '#ff2020', '-strokewidth', '4',
      '-draw', `circle ${rx},${ry} ${rx + 14},${ry}`,
      '-fill', '#ff2020', '-stroke', 'none',
      '-draw', `line ${rx - 24},${ry} ${rx + 24},${ry}`,
      '-draw', `line ${rx},${ry - 24} ${rx},${ry + 24}`,
      ...bboxArgs,
      markedPath,
    ], { timeout: 10000 })
    await execFileAsync('/usr/bin/convert', [
      sourcePath, '-crop', `${2 * halfW}x${2 * halfH}+${left}+${top}`,
      '-resize', `${CROP_SCALE * 100}%`, '-fill', 'none', '-stroke', '#ff2020',
      '-strokewidth', '6',
      '-draw', `circle ${(rx - left) * CROP_SCALE},${(ry - top) * CROP_SCALE} ${(rx - left + 18) * CROP_SCALE},${(ry - top) * CROP_SCALE}`,
      '-fill', '#ff2020', '-stroke', 'none',
      '-draw', `line ${(rx - left - 30) * CROP_SCALE},${(ry - top) * CROP_SCALE} ${(rx - left + 30) * CROP_SCALE},${(ry - top) * CROP_SCALE}`,
      '-draw', `line ${(rx - left) * CROP_SCALE},${(ry - top - 30) * CROP_SCALE} ${(rx - left) * CROP_SCALE},${(ry - top + 30) * CROP_SCALE}`,
      cropPath,
    ], { timeout: 10000 })
    if (bboxArgs.length) {
      const bx1 = realCoord(bbox.x1, SCREEN_W)
      const by1 = realCoord(bbox.y1, SCREEN_H)
      const bx2 = realCoord(bbox.x2, SCREEN_W)
      const by2 = realCoord(bbox.y2, SCREEN_H)
      await execFileAsync('/usr/bin/convert', [cropPath, '-fill', 'none', '-stroke', '#00aaff', '-strokewidth', '6', '-draw', `rectangle ${(bx1 - left) * CROP_SCALE},${(by1 - top) * CROP_SCALE} ${(bx2 - left) * CROP_SCALE},${(by2 - top) * CROP_SCALE}`, cropPath], { timeout: 10000 })
    }
    let windowCropMarked = null
    const sourceBbox = action.source_target_bbox
    const windowCropPath = action.mcp_window_crop_preview_path
    if (sourceBbox?.coordinate_space === 'window_crop_normalized_0_1000' && windowCropPath) {
      const size = await execFileAsync('/usr/bin/identify', ['-format', '%w %h', windowCropPath], { timeout: 5000 })
      const [cropW, cropH] = String(size.stdout || '').trim().split(/\s+/).map(Number)
      if (Number.isFinite(cropW) && Number.isFinite(cropH) && cropW > 1 && cropH > 1) {
        const bx1 = Number(sourceBbox.x1) * cropW / 1000
        const by1 = Number(sourceBbox.y1) * cropH / 1000
        const bx2 = Number(sourceBbox.x2) * cropW / 1000
        const by2 = Number(sourceBbox.y2) * cropH / 1000
        const cx = (bx1 + bx2) / 2
        const cy = (by1 + by2) / 2
        await execFileAsync('/usr/bin/convert', [
          windowCropPath,
          '-fill', 'none', '-stroke', '#00aaff', '-strokewidth', '8',
          '-draw', `rectangle ${bx1},${by1} ${bx2},${by2}`,
          '-fill', 'none', '-stroke', '#ff2020', '-strokewidth', '6',
          '-draw', `circle ${cx},${cy} ${cx + 18},${cy}`,
          '-fill', '#ff2020', '-stroke', 'none',
          '-draw', `line ${cx - 30},${cy} ${cx + 30},${cy}`,
          '-draw', `line ${cx},${cy - 30} ${cx},${cy + 30}`,
          windowCropMarkedPath,
        ], { timeout: 10000 })
        windowCropMarked = imageData(windowCropMarkedPath)
      }
    }
    return { marked: imageData(markedPath), crop: imageData(cropPath), window_crop_marked: windowCropMarked,
      marked_path: markedPath, crop_path: cropPath, window_crop_marked_path: windowCropMarked ? windowCropMarkedPath : null,
      desktop_point: { x: rx, y: ry }, crop_box: { left, top, width: 2 * halfW, height: 2 * halfH }, target_bbox: bbox || null, source_target_bbox: sourceBbox || null, window_crop_path: windowCropPath || null }
  } catch {
    return null
  }
}
function actionSignature(action) {
  if (!action || typeof action !== 'object') return ''
  return JSON.stringify({ action: action.action, x: action.x, y: action.y, text: action.text, keys: action.keys, direction: action.direction, scroll_y: action.scroll_y })
}
function correctionKey(action) {
  const a = argsOf({ arguments: action })
  return JSON.stringify({
    action: a.action,
    target: String(a.target || '').trim().toLowerCase(),
    purpose: String(a.purpose || '').trim().toLowerCase(),
  })
}
function coordinateAction(action) {
  const type = String(action?.action || '').toLowerCase()
  return ['click', 'double_click'].includes(type) && Number.isFinite(Number(action?.x)) && Number.isFinite(Number(action?.y))
}
function matchesCorrection(action, pending) {
  const correction = pending?.correction
  if (!correction || correction.status !== 'ADJUST' || correction.confidence < 0.45) return true
  // A crop-relative box is converted to a full-screen point by the action
  // loop after this verifier's pre-hook. Do not reject it here as if it were
  // already a final screen coordinate.
  if (String(action?.target_bbox_space || action?.target_bbox?.coordinate_space || '') === 'window_crop_normalized_0_1000') return true
  if (!coordinateAction(action) || !coordinateAction(pending.action)) return false
  if (String(action.action).toLowerCase() !== String(pending.action.action).toLowerCase()) return false
  return Number(action.x) === Number(correction.x2) && Number(action.y) === Number(correction.y2)
}
function boundedCorrection(value, fallback = 0) {
  const n = Number(value)
  if (!Number.isFinite(n)) return fallback
  return Math.max(-correctionMaxDelta, Math.min(correctionMaxDelta, Math.round(n)))
}
function parseCoordinateCorrection(raw, action) {
  const text = String(raw || '')
  const candidates = [...text.matchAll(/\{[\s\S]*?\}/g)].map(m => m[0])
  for (const candidate of candidates.reverse()) {
    try {
      const parsed = JSON.parse(candidate)
      const x1 = Number(action?.x), y1 = Number(action?.y)
      // The correction model estimates only the offset.  Never trust a
      // model-supplied absolute coordinate because preview pixels and the
      // normalized computer protocol can be confused.
      if (!Number.isFinite(Number(parsed.dx)) || !Number.isFinite(Number(parsed.dy))) continue
      const dx = boundedCorrection(parsed.dx)
      const dy = boundedCorrection(parsed.dy)
      const x2 = Math.max(0, Math.min(1000, Math.round(x1 + dx)))
      const y2 = Math.max(0, Math.min(1000, Math.round(y1 + dy)))
      const status = String(parsed.status || '').toUpperCase()
      if (!['ADJUST', 'KEEP', 'UNCERTAIN'].includes(status)) continue
      return { status, direction: String(parsed.direction || ''), dx, dy, x2, y2, confidence: Math.max(0, Math.min(1, Number(parsed.confidence) || 0)) }
    } catch {}
  }
  return null
}
function message(text, image, label) {
  const content = [{ type: 'text', text }]
  if (image) content.push({ type: 'image_url', image_url: { url: image } })
  return { id: crypto.randomUUID(), role: 'user', content, source: { kind: 'plugin', plugin: name, form: 'action-semantic-verifier', label } }
}
async function imageMessage(ctx, text, filePath, label, exec) {
  if (!filePath) return null
  try {
    const image = await ctx.tools.execute({
      callId: `action-semantic-read-image-${crypto.randomUUID()}`,
      name: 'read_image',
      arguments: { file_path: filePath },
      agent: exec?.agent,
      signal: exec?.signal,
    })
    const content = Array.isArray(image?.content) ? image.content : []
    if (image?.isError || !content.some(block => block?.type === 'image')) return null
    return { id: crypto.randomUUID(), role: 'user', content: [{ type: 'text', text }, ...content],
      source: { kind: 'plugin', plugin: name, form: 'action-semantic-verifier', label } }
  } catch {
    return null
  }
}
async function evidenceMessage(ctx, text, images, label, exec) {
  const content = [{ type: 'text', text }]
  for (const [name, filePath] of Object.entries(images || {})) {
    if (!filePath) continue
    try {
      const image = await ctx.tools.execute({
        callId: `action-semantic-evidence-image-${crypto.randomUUID()}`,
        name: 'read_image', arguments: { file_path: filePath }, agent: exec?.agent, signal: exec?.signal,
      })
      const blocks = Array.isArray(image?.content) ? image.content.filter(block => block?.type === 'image') : []
      if (!image?.isError && blocks.length) content.push({ type: 'text', text: `${name}：` }, ...blocks)
    } catch {}
  }
  return { id: crypto.randomUUID(), role: 'user', content, source: { kind: 'plugin', plugin: name, form: 'action-semantic-verifier', label } }
}
function record(event) {
  if (!evidenceDir) return
  try { fs.mkdirSync(evidenceDir, { recursive: true }); fs.appendFileSync(`${evidenceDir}/action_semantic_verifier.jsonl`, `${JSON.stringify({ timestamp: new Date().toISOString(), plugin: name, ...event })}\n`) } catch {}
}
function normalizeStageStatus(value) {
  const text = String(value || '').trim().toUpperCase()
  if (/^(ACHIEVED|COMPLETED|DONE|已完成)$/.test(text)) return 'ACHIEVED'
  if (/^(PROGRESS|IN_PROGRESS|有进展)$/.test(text)) return 'PROGRESS'
  if (/^(NO_PROGRESS|NOT_COMPLETED|FAILED|无进展)$/.test(text)) return 'NO_PROGRESS'
  if (/^(REGRESSED|BACKSLID|发生倒退)$/.test(text)) return 'REGRESSED'
  if (/^(UNCERTAIN|不确定)$/.test(text)) return 'UNCERTAIN'
  return null
}
function parseJudgment(raw) {
  const effectMatches = [...String(raw || '').matchAll(/EFFECT_STATUS\s*=\s*(COMPLETED|NOT_COMPLETED|UNCERTAIN)\b/gi)]
  const stageMatches = [...String(raw || '').matchAll(/STAGE_STATUS\s*=\s*(ACHIEVED|COMPLETED|DONE|PROGRESS|IN_PROGRESS|NO_PROGRESS|NOT_COMPLETED|FAILED|REGRESSED|BACKSLID|UNCERTAIN|已完成|有进展|无进展|发生倒退|不确定)\b/gi)]
  const effectStatus = effectMatches.at(-1)?.[1]?.toUpperCase() || null
  const explicitStage = normalizeStageStatus(stageMatches.at(-1)?.[1])
  const stageStatus = explicitStage || (effectStatus === 'COMPLETED' ? 'PROGRESS' : effectStatus === 'NOT_COMPLETED' ? 'NO_PROGRESS' : 'UNCERTAIN')
  return { effectStatus, stageStatus }
}
function textOfResponse(data) {
  const m = data?.choices?.[0]?.message || {}
  let raw = m.content || m.reasoning_content || ''
  if (Array.isArray(raw)) raw = raw.map(x => typeof x === 'string' ? x : x?.text || '').join('')
  return String(raw)
}
async function independentJudge(action, expected, beforeImage, afterImage, evidence = null, oracle = null) {
  if (!apiKey) return { effectStatus: 'UNCERTAIN', stageStatus: 'UNCERTAIN', raw: 'ACTION_SEMANTIC_VERIFIER_API_KEY/DEEPSEEK_API_KEY missing', usage: {} }
  const currentStage = String(action?.local_stage || action?.stage || '未提供')
  const semanticStep = currentSemanticStep()
  const semanticText = semanticStep
    ? `\n宿主当前唯一语义步骤：${semanticStep.step_id || '未命名'}\n语义步骤目标：${semanticStep.goal}\n语义步骤完成条件：${semanticStep.completion_criteria || '由当前子任务合同和真实界面证据确认'}\nSTAGE_STATUS 必须判断这个语义步骤是否完成，而不是只判断这一个点击是否有画面变化。`
    : ''
  const prompt = `你是独立的 GUI 动作和阶段验证器。你不能执行动作，也不能规划具体坐标。只根据动作、当前语义阶段、预期效果、动作前截图和动作后截图判断。\n\n动作：${JSON.stringify(action)}\n当前局部动作阶段：${currentStage}\n预期效果：${expected}${semanticText}\n\n严格输出两行：\nEFFECT_STATUS=COMPLETED|NOT_COMPLETED|UNCERTAIN\nSTAGE_STATUS=ACHIEVED|PROGRESS|NO_PROGRESS|REGRESSED|UNCERTAIN\n随后用不超过三句话说明可见证据。\n\n动作效果判定：预期效果明确发生才是 COMPLETED；明确没有达到才是 NOT_COMPLETED；无法确认才是 UNCERTAIN。\n阶段判定：动作有效但语义步骤目标还未完全达成时用 PROGRESS；语义步骤目标已经达成用 ACHIEVED；动作没有带来目标进展用 NO_PROGRESS；界面或目标状态退回用 REGRESSED；证据不足用 UNCERTAIN。动作 COMPLETED 不等于语义步骤 ACHIEVED。不要因为工具没有报错就判定成功。`
  const content = [{ type: 'text', text: prompt }]
  if (beforeImage) content.push({ type: 'text', text: '动作前截图：' }, { type: 'image_url', image_url: { url: beforeImage } })
  if (afterImage) content.push({ type: 'text', text: '动作后截图：' }, { type: 'image_url', image_url: { url: afterImage } })
  if (evidence?.marked) content.push({ type: 'text', text: '动作坐标标记图：' }, { type: 'image_url', image_url: { url: evidence.marked } })
  if (evidence?.crop) content.push({ type: 'text', text: '动作坐标局部放大图：' }, { type: 'image_url', image_url: { url: evidence.crop } })
  if (evidence?.window_crop_marked) content.push({ type: 'text', text: 'MCP 局部窗口图（蓝框=模型识别按钮，红十字=宿主映射后的点击中心）：' }, { type: 'image_url', image_url: { url: evidence.window_crop_marked } })
  if (oracle) content.push({ type: 'text', text: `只读界面状态证据（不是模型自述）：${JSON.stringify(oracle)}` })
  const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(`${baseUrl}/chat/completions`, { method: 'POST', headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json' }, body: JSON.stringify({ model, messages: [{ role: 'user', content }], temperature: 0, max_tokens: 256, thinking: { type: 'disabled' } }), signal: controller.signal })
    if (!response.ok) throw new Error(`semantic verifier HTTP ${response.status}`)
    const data = await response.json(); const raw = textOfResponse(data)
    const judgment = parseJudgment(raw)
    return { ...judgment, raw, usage: data.usage || {} }
  } catch (error) { return { effectStatus: 'UNCERTAIN', stageStatus: 'UNCERTAIN', raw: `semantic verifier error: ${String(error?.message || error)}`, usage: {} } }
  finally { clearTimeout(timer) }
}
async function coordinateCorrection(action, expected, beforeImage, afterImage, evidence = null, attempt = 1) {
  if (!correctionEnabled || !coordinateAction(action) || !evidence?.marked || !evidence?.crop || !apiKey) return null
  const prompt = `你是 GUI 点击坐标偏移估计器，不负责重新规划任务，也不负责直接给出新的绝对坐标。\n\n红色十字明确标记了原始点击位置 X1、Y1；请只估计目标控件相对这个红色十字的偏移量。\n\n动作目标：${String(action.target || '')}\n动作目的：${String(action.purpose || '')}\n预期效果：${expected}\n原始红色十字坐标：X1=${Number(action.x)}, Y1=${Number(action.y)}（动作协议坐标范围为 0 到 1000）\n当前是第 ${attempt} 次渐进修正。\n\n只输出一行 JSON：{"status":"ADJUST|KEEP|UNCERTAIN","direction":"左|右|上|下|左上|左下|右上|右下|命中|无法判断","dx":整数,"dy":整数,"confidence":0到1}\n\n严格规则：\n1. 你只估计偏移量 ΔX=dx、ΔY=dy，不重新预测完整坐标。\n2. dx、dy 必须表示“从红色十字 X1、Y1 到目标中心”需要移动的相对量。\n3. 最终坐标由程序计算：X2=X1+dx，Y2=Y1+dy；不要输出或依赖 x2、y2。\n4. 不要把截图预览像素当成动作坐标。\n5. 如果目标窗口或目标控件认错，返回 UNCERTAIN，不要微调。\n6. 不要因为动作没有生效就随意改变目标。`
  const content = [{ type: 'text', text: prompt }]
  if (beforeImage) content.push({ type: 'text', text: '动作前截图：' }, { type: 'image_url', image_url: { url: beforeImage } })
  if (afterImage) content.push({ type: 'text', text: '动作后截图：' }, { type: 'image_url', image_url: { url: afterImage } })
  content.push({ type: 'text', text: '红色标记完整截图：' }, { type: 'image_url', image_url: { url: evidence.marked } })
  content.push({ type: 'text', text: '红色标记局部放大截图：' }, { type: 'image_url', image_url: { url: evidence.crop } })
  if (evidence.window_crop_marked) content.push({ type: 'text', text: 'MCP 局部窗口图（蓝框=模型识别按钮，红十字=宿主映射后的点击中心）：' }, { type: 'image_url', image_url: { url: evidence.window_crop_marked } })
  const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(`${baseUrl}/chat/completions`, { method: 'POST', headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json' }, body: JSON.stringify({ model, messages: [{ role: 'user', content }], temperature: 0, max_tokens: 180, thinking: { type: 'disabled' } }), signal: controller.signal })
    if (!response.ok) throw new Error(`coordinate correction HTTP ${response.status}`)
    const data = await response.json(); const raw = textOfResponse(data)
    return { ...parseCoordinateCorrection(raw, action), raw, usage: data.usage || {} }
  } catch (error) {
    return { status: 'UNCERTAIN', direction: '无法判断', dx: 0, dy: 0, x2: Number(action.x), y2: Number(action.y), confidence: 0, raw: `coordinate correction error: ${String(error?.message || error)}`, usage: {} }
  } finally { clearTimeout(timer) }
}
async function capture(ctx, exec) {
  const shot = await ctx.tools.execute({ callId: `action-semantic-screenshot-${crypto.randomUUID()}`, name: 'computer', arguments: { action: 'screenshot' }, agent: exec.agent, signal: exec.signal })
  if (shot?.isError) return { ok: false, image: null }
  return { ok: true, image: imageData(screenshotPath) }
}

export function apply(ctx) {
  if (!verifierEnabled) return
  const state = new Map(); let internal = false
  const rememberIntent = (frame, agentId = 'default') => {
    const fields = intentFields(textOfFrame(frame))
    if (!fields.expected_effect && !fields.target && !fields.purpose) return
    const key = agentId || 'default'
    const current = state.get(key) || { currentStage: 'LOCATE_TARGET', trace: [] }
    current.trace ||= []
    current.intent = fields
    state.set(key, current)
  }
  ctx.on('agent/assistant-stream', ({ frame, agent }) => rememberIntent(frame, agent?.id))
  ctx.on('session/event', (_session, event) => {
    if (event?.type === 'assistant/message' || event?.type === 'assistant/attempt') rememberIntent(event.data, event.data?.agent?.id)
  })
  ctx.on('tools/pre-execute', async (exec, next) => {
    if (internal || !stateChanging(exec) || exec.signal?.aborted) return next()
    const bboxResult = normalizeTargetBbox(argsOf(exec))
    const normalizedAction = bboxResult.ok ? bboxResult.action : argsOf(exec)
    if (!bboxResult.ok && ['click', 'double_click'].includes(String(argsOf(exec).action || '').toLowerCase()) && requireTargetBbox) {
      const action = argsOf(exec)
      let windowCrop = null
      if (oracleEnabled) {
        try {
          const ui = await readUiState()
          windowCrop = await makeWindowCrop(action, ui, screenshotPath, workspace)
        } catch {}
      }
      record({ event: 'TARGET_BBOX_REQUIRED', action, reason: bboxResult.reason, local_crop_attached: Boolean(windowCrop?.image), local_crop_path: windowCrop?.preview_path || null, local_crop_size: windowCrop?.native_size || null, selected_window: windowCrop?.window || null })
      const contexts = [message(
        `TARGET_BBOX_REQUIRED\n请只输出目标控件本身的四角框，不要输出 x/y。MCP 已提供下方局部窗口图。target_bbox 必须使用该局部图坐标 0-1000 归一化，并同时填写 target_bbox_space=window_crop_normalized_0_1000；宿主会把局部框映射到完整屏幕并点击框中心。框不能包含窗口空白或整个弹窗。原因：${bboxResult.reason}。`, null, 'target-bbox-required')]
      const cropContext = await imageMessage(ctx,
        'MCP_WINDOW_CROP_INPUT\n这是 MCP 刚刚截取的目标窗口局部图。请在此图中识别目标按钮四个角，并输出局部图 0-1000 归一化框。',
        windowCrop?.preview_path || windowCrop?.native_path, 'mcp-window-crop-input', exec)
      if (cropContext) contexts.push(cropContext)
      return { kind: 'deny', reason: 'TARGET_BBOX_REQUIRED\n已先提供 MCP 局部窗口图；请基于该图重新提交按钮四角框。', additionalContexts: contexts }
    }
    const key = exec.agent?.id || 'default'
    const s = state.get(key) || { currentStage: 'LOCATE_TARGET' }
    // Capture the first action boundary too; otherwise the first action would
    // have no independent before-state for the verifier.
    if (oracleEnabled && !s.oracleBefore) s.oracleBefore = await readUiState()
    if (!s.pending) { state.set(key, s); return next() }
    const status = s.pending.status
    if (status === 'COMPLETED') { s.pending = null; state.set(key, s); return next() }
    if ((status === 'NOT_COMPLETED' || status === 'UNCERTAIN') && s.pending.correction?.status === 'ADJUST' && s.pending.correction.confidence >= 0.45 && !matchesCorrection(normalizedAction, s.pending)) {
      const correction = s.pending.correction
      record({
        event: 'COORDINATE_CORRECTION_REQUIRED',
        verification_id: s.pending.id,
        original_action: s.pending.action,
        attempted_action: normalizedAction,
        required_offset: { dx: correction.dx, dy: correction.dy },
        required_coordinate: { x: correction.x2, y: correction.y2 },
      })
      return { kind: 'deny', reason: `COORDINATE_CORRECTION_REQUIRED\n红色十字位置是原始坐标 X1=${s.pending.action.x}、Y1=${s.pending.action.y}。本次只允许使用偏移量 ΔX=${correction.dx}、ΔY=${correction.dy} 计算出的坐标 X2=${correction.x2}、Y2=${correction.y2}；当前动作坐标不匹配，未发送到 GUI。`, additionalContexts: [message(
        `COORDINATE_CORRECTION_REQUIRED\n不要重新根据截图预览估计完整坐标。只使用控制器给出的偏移量计算结果：X2=${correction.x2}、Y2=${correction.y2}，并只重新提出这一个动作。`, null, 'coordinate-correction-required')] }
    }
    if ((status === 'NOT_COMPLETED' || status === 'UNCERTAIN') && actionSignature(normalizedAction) !== actionSignature(s.pending.action)) {
      record({ event: 'semantic_recovery_action_allowed', verification_id: s.pending.id, status, attempted_action: normalizedAction })
      s.pending = null; state.set(key, s); return next()
    }
    s.suppressPostAction = actionSignature(argsOf(exec))
    if (oracleEnabled) s.oracleBefore = await readUiState()
    state.set(key, s)
    record({ event: 'semantic_action_blocked', verification_id: s.pending.id, status: status || 'PENDING', attempted_action: argsOf(exec) })
    return { kind: 'deny', reason: `动作语义验证状态为 ${status || 'PENDING'}，当前动作被阻止。请先处理上一个动作的验证结果，不要直接继续或原样重复。`, additionalContexts: [message('ACTION_SEMANTIC_BLOCKED\n上一个动作的预期效果尚未确认。请先重新定位或换策略，再提出一个单一动作。', null, 'semantic-action-blocked')] }
  })
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next(); const key = exec.agent?.id || 'default'; const existing = state.get(key)
    if (existing?.suppressPostAction === actionSignature(argsOf(exec))) { existing.suppressPostAction = null; state.set(key, existing); return decision }
    const intent = existing?.intent || {}
    if (internal || !stateChanging(exec) || exec.signal?.aborted || !effect(exec, intent)) return decision
    // DSH keeps the live execution arguments immutable. Rebuild the
    // host-owned mapped action for evidence and judging.
    const preparedAction = hostActionForEvidence(exec)
    const beforeImage = imageData(screenshotPath)
    const markedEvidence = await makeMarkedEvidence(preparedAction, screenshotPath)
    let after
    internal = true; try { after = await capture(ctx, exec) } finally { internal = false }
    const oracleAfter = oracleEnabled ? await readUiState() : null
    const oracleDelta = oracleEnabled ? summarizeUiDelta(existing?.oracleBefore, oracleAfter) : { comparable: false }
    const oracleGuidance = oracleEnabled ? oracleFeedback(preparedAction, existing?.oracleBefore, oracleAfter) : null
    const resultOfJudge = await independentJudge(preparedAction, effect(exec, intent), beforeImage, after.image, markedEvidence, {
      before: existing?.oracleBefore || null, after: oracleAfter, delta: oracleDelta, guidance: oracleGuidance,
    })
    const id = crypto.randomUUID(); const s = state.get(key) || { currentStage: 'LOCATE_TARGET', correctionStates: new Map(), trace: [] }
    s.trace ||= []
    if (!(s.correctionStates instanceof Map)) s.correctionStates = new Map()
    const stageBefore = s.currentStage || 'LOCATE_TARGET'
    if (resultOfJudge.stageStatus === 'ACHIEVED') s.currentStage = NEXT_STAGE[stageBefore] || stageBefore
    else if (resultOfJudge.stageStatus === 'REGRESSED') s.currentStage = 'RECOVER'
    const actionArgs = preparedAction
    const correctionAction = {
      ...actionArgs,
      target: actionArgs.target || intent.target,
      purpose: actionArgs.purpose || intent.purpose,
      expected_effect: effect(exec, intent),
      local_stage: stageBefore,
    }
    // Preserve the semantic method for the current step. The skill layer
    // strips coordinates; this is not a replayable coordinate script.
    s.trace.push(correctionAction)
    const traceEntry = s.trace[s.trace.length - 1]
    traceEntry.effect_status = resultOfJudge.effectStatus
    traceEntry.stage_status = resultOfJudge.stageStatus
    const correctionId = correctionKey(correctionAction)
    const previousCorrection = s.correctionStates.get(correctionId) || { attempts: 0, lastPoint: null }
    let correction = null
    if ((resultOfJudge.effectStatus === 'NOT_COMPLETED' || resultOfJudge.effectStatus === 'UNCERTAIN') && coordinateAction(actionArgs) && markedEvidence?.marked && markedEvidence?.crop) {
      if (previousCorrection.attempts < correctionMaxAttempts) {
        correction = await coordinateCorrection(correctionAction, effect(exec, intent), beforeImage, after.image, markedEvidence, previousCorrection.attempts + 1)
        if (correction?.status === 'ADJUST' && correction.confidence >= 0.45) {
          previousCorrection.attempts += 1
          previousCorrection.lastPoint = { x: correction.x2, y: correction.y2 }
          s.correctionStates.set(correctionId, previousCorrection)
        } else if (correction) {
          previousCorrection.attempts += 1
          s.correctionStates.set(correctionId, previousCorrection)
        }
      }
    }
    s.pending = { id, action: actionArgs, expected_effect: effect(exec, intent), status: resultOfJudge.effectStatus, stage_status: resultOfJudge.stageStatus, stage_before: stageBefore, stage_after: s.currentStage, correction }; state.set(key, s)
    record({ event: 'semantic_judgment', verification_id: id, action: argsOf(exec), expected_effect: effect(exec, intent), effect_status: resultOfJudge.effectStatus, stage_status: resultOfJudge.stageStatus, stage_before: stageBefore, stage_after: s.currentStage, raw: resultOfJudge.raw.slice(0, 12000), usage: resultOfJudge.usage, screenshot_ok: after.ok, marked_evidence: Boolean(markedEvidence?.marked), crop_evidence: Boolean(markedEvidence?.crop), window_crop_marked_evidence: Boolean(markedEvidence?.window_crop_marked), source_target_bbox: markedEvidence?.source_target_bbox || null, screen_target_bbox: markedEvidence?.target_bbox || null, window_crop_path: markedEvidence?.window_crop_path || null, desktop_point: markedEvidence?.desktop_point || null, crop_box: markedEvidence?.crop_box || null, independent_call: true, oracle_enabled: oracleEnabled, oracle_before: oracleEnabled ? (existing?.oracleBefore || null) : null, oracle_after: oracleEnabled ? oracleAfter : null, oracle_delta: oracleDelta, oracle_guidance: oracleGuidance })
    writeSemanticGate({
      verification_id: id,
      effect_status: resultOfJudge.effectStatus,
      stage_status: resultOfJudge.stageStatus,
      stage_before: stageBefore,
      stage_after: s.currentStage,
      timestamp: new Date().toISOString(),
    })
    const localStageCompleted = resultOfJudge.effectStatus === 'COMPLETED'
      && Boolean(String(correctionAction.local_stage || '').trim())
      && resultOfJudge.stageStatus !== 'REGRESSED'
    const recordedSkill = recordSkillOutcome(skillLibraryFile, {
      action: actionArgs,
      expected_effect: effect(exec, intent),
      effect_status: resultOfJudge.effectStatus,
      stage_status: resultOfJudge.stageStatus,
      local_stage_completed: localStageCompleted,
      oracle: { before: existing?.oracleBefore || null, after: oracleAfter, guidance: oracleGuidance },
      source_task: process.env.OSWORLD_TASK_ID || null,
      trajectory: s.trace,
    })
    if (recordedSkill) {
      record({
        event: 'SKILL_CANDIDATE_CREATED_OR_UPDATED',
        skill_id: recordedSkill.skill_id,
        status: recordedSkill.status,
        boundary: localStageCompleted && resultOfJudge.stageStatus !== 'ACHIEVED' ? 'LOCAL_STAGE' : 'SEMANTIC_STEP',
        local_stage: correctionAction.local_stage || null,
        source_task: process.env.OSWORLD_TASK_ID || null,
      })
    }
    if (resultOfJudge.stageStatus === 'ACHIEVED') s.trace = []
    state.set(key, s)
    const correctionFeedback = correction?.status === 'ADJUST' && correction.confidence >= 0.45
      ? `\n坐标偏移估计结果：红色十字就是原始坐标 X1=${actionArgs.x}、Y1=${actionArgs.y}；模型只估计偏移量 ΔX=${correction.dx}、ΔY=${correction.dy}。控制器计算出的唯一新坐标为 X2=${correction.x2}、Y2=${correction.y2}；不得重新根据预览图计算，也不得原样重复。`
      : correction?.status === 'UNCERTAIN'
        ? '\n坐标渐进修正：无法确认是局部点偏，禁止盲目微调；请重新识别目标窗口或目标控件。'
        : previousCorrection.attempts >= correctionMaxAttempts
          ? `\n坐标渐进修正已达到 ${correctionMaxAttempts} 次上限，禁止继续微调；请重新进行全屏目标定位。`
          : ''
    const feedback = `动作语义验证结果\nEFFECT_STATUS=${resultOfJudge.effectStatus}\nSTAGE_STATUS=${resultOfJudge.stageStatus}\n当前阶段：${stageBefore} → ${s.currentStage}\n验证器说明：${resultOfJudge.raw.slice(0, 1500)}\n真实界面反馈：${JSON.stringify(oracleGuidance || {})}\n动作 COMPLETED 但阶段可能只是 PROGRESS；只有 STAGE_STATUS=ACHIEVED 才能进入下一阶段。PROGRESS 留在当前阶段继续；NO_PROGRESS/REGRESSED 换策略；UNCERTAIN 先重新观察。${correctionFeedback}`
    const images = resultOfJudge.effectStatus === 'COMPLETED' && resultOfJudge.stageStatus === 'ACHIEVED'
      ? {}
      : { MCP局部窗口标记图: markedEvidence?.window_crop_marked_path, 坐标标记图: markedEvidence?.marked_path, 坐标局部放大图: markedEvidence?.crop_path }
    return { ...(decision || {}), additionalContexts: [...(decision?.additionalContexts || []), await evidenceMessage(ctx, feedback, images, 'semantic-judgment', exec)] }
  })
}
