// Opt-in pre-click verification for ambiguous/high-risk GUI targets.
// The plugin does not decide the target itself. It previews the proposed
// coordinate (move -> screenshot -> read_image), blocks the first click, and
// asks the agent to confirm/re-issue it. A re-issued identical action is then
// allowed to reach the real computer tool.

import crypto from 'node:crypto'
import fs from 'node:fs'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'

export const name = 'osworld-preclick-verification'
export const inject = ['tools']

const execFileAsync = promisify(execFile)

const workspace = process.env.OSWORLD_WORKSPACE || process.env.OSWORLD_RUNTIME_TMP || process.cwd()
const screenshotPath = `${workspace}/osworld_screen.png`
const previewPath = `${workspace}/osworld_preclick_marked.png`
const cropPath = `${workspace}/osworld_precClick_crop.png`
const evidenceDir = process.env.PRECLICK_EVIDENCE_DIR
const SCREEN_W = Number(process.env.OSWORLD_SCREEN_W || 1920)
const SCREEN_H = Number(process.env.OSWORLD_SCREEN_H || 1080)
const CROP_SCALE = 3

function realCoord(value, size) {
  const n = Math.max(0, Math.min(1000, Number(value) || 0))
  return Math.round(n * (size - 1) / 1000)
}

async function makeMarkedPreview(x, y) {
  const rx = realCoord(x, SCREEN_W)
  const ry = realCoord(y, SCREEN_H)
  const halfW = 150
  const halfH = 100
  const left = Math.max(0, Math.min(SCREEN_W - 2 * halfW, rx - halfW))
  const top = Math.max(0, Math.min(SCREEN_H - 2 * halfH, ry - halfH))
  try {
    await execFileAsync('/usr/bin/convert', [
      screenshotPath,
      '-fill', 'none',
      '-stroke', '#ff2020',
      '-strokewidth', '4',
      '-draw', `circle ${rx},${ry} ${rx + 14},${ry}`,
      '-fill', '#ff2020',
      '-stroke', 'none',
      '-draw', `line ${rx - 24},${ry} ${rx + 24},${ry}`,
      '-draw', `line ${rx},${ry - 24} ${rx},${ry + 24}`,
      previewPath,
    ], { timeout: 10000 })
    await execFileAsync('/usr/bin/convert', [
      screenshotPath,
      '-crop', `${2 * halfW}x${2 * halfH}+${left}+${top}`,
      '-resize', '300%',
      '-fill', 'none',
      '-stroke', '#ff2020',
      '-strokewidth', '6',
      '-draw', `circle ${(rx - left) * CROP_SCALE},${(ry - top) * CROP_SCALE} ${(rx - left + 18) * CROP_SCALE},${(ry - top) * CROP_SCALE}`,
      '-fill', '#ff2020',
      '-stroke', 'none',
      '-draw', `line ${(rx - left - 30) * CROP_SCALE},${(ry - top) * CROP_SCALE} ${(rx - left + 30) * CROP_SCALE},${(ry - top) * CROP_SCALE}`,
      '-draw', `line ${(rx - left) * CROP_SCALE},${(ry - top - 30) * CROP_SCALE} ${(rx - left) * CROP_SCALE},${(ry - top + 30) * CROP_SCALE}`,
      cropPath,
    ], { timeout: 10000 })
    return { marked: previewPath, crop: cropPath, x: rx, y: ry, crop_box: { left, top, width: 2 * halfW, height: 2 * halfH } }
  } catch {
    return { marked: null, crop: null, x: rx, y: ry, crop_box: { left, top, width: 2 * halfW, height: 2 * halfH } }
  }
}

function highRisk(exec) {
  if (exec?.name !== 'computer') return false
  const a = exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}
  const action = String(a.action || '').toLowerCase()
  if (action === 'double_click' || action === 'drag') return true
  if (action !== 'click') return false
  const x = Number(a.x), y = Number(a.y)
  return Number.isFinite(x) && Number.isFinite(y) && (x <= 100 || x >= 900 || y <= 150 || y >= 900)
}

function key(exec) {
  const a = exec.arguments || {}
  return JSON.stringify({ action: a.action, x: a.x, y: a.y, button: a.button || 'left' })
}

function message(content, label) {
  return { id: crypto.randomUUID(), role: 'user', content, source: { kind: 'plugin', plugin: name, form: 'preclick-verification', label } }
}

function record(event) {
  if (!evidenceDir) return
  try {
    fs.mkdirSync(evidenceDir, { recursive: true })
    fs.appendFileSync(`${evidenceDir}/preclick_verification.jsonl`, `${JSON.stringify({
      timestamp: new Date().toISOString(),
      ...event,
    })}\n`)
  } catch {}
}

async function readImage(ctx, path, exec) {
  if (!path) return null
  try {
    const image = await ctx.tools.execute({
      callId: `preclick-read-${crypto.randomUUID()}`,
      name: 'read_image',
      arguments: { file_path: path },
      agent: exec.agent,
      signal: exec.signal,
    })
    return image?.isError ? null : image
  } catch {
    return null
  }
}

export function apply(ctx) {
  const pending = new Map()
  let internal = false

  ctx.on('tools/pre-execute', async (exec, next) => {
    if (internal || !highRisk(exec) || exec.signal?.aborted) return next()
    const agentKey = exec.agent?.id || 'default'
    const actionKey = key(exec)

    // The model has seen the preview and deliberately re-issued the same
    // action. Allow exactly this one execution; a different action starts a
    // fresh preview instead of inheriting approval.
    if (pending.get(agentKey) === actionKey) {
      pending.delete(agentKey)
      return next()
    }

    let screenshot = null
    let image = null
    internal = true
    try {
      await ctx.tools.execute({
        callId: `preclick-move-${crypto.randomUUID()}`,
        name: 'computer',
        arguments: { action: 'move', x: Number(exec.arguments?.x), y: Number(exec.arguments?.y) },
        agent: exec.agent,
        signal: exec.signal,
      })
      screenshot = await ctx.tools.execute({
        callId: `preclick-screenshot-${crypto.randomUUID()}`,
        name: 'computer',
        arguments: { action: 'screenshot' },
        agent: exec.agent,
        signal: exec.signal,
      })
      if (!screenshot.isError) {
        image = await ctx.tools.execute({
          callId: `preclick-read-image-${crypto.randomUUID()}`,
          name: 'read_image',
          arguments: { file_path: screenshotPath },
          agent: exec.agent,
          signal: exec.signal,
        })
      }
    } catch (error) {
      image = { isError: true, content: [{ type: 'text', text: String(error?.message || error) }] }
    } finally {
      internal = false
    }

    const preview = await makeMarkedPreview(exec.arguments?.x, exec.arguments?.y)
    const markedImage = await readImage(ctx, preview.marked, exec)
    const cropImage = await readImage(ctx, preview.crop, exec)
    pending.set(agentKey, actionKey)
    record({
      event: 'preclick_review',
      action: exec.arguments,
      normalized_point: { x: Number(exec.arguments?.x), y: Number(exec.arguments?.y) },
      desktop_point: { x: preview.x, y: preview.y },
      crop_box: preview.crop_box,
      marked_preview: preview.marked,
      local_crop: preview.crop,
    })
    const contexts = []
    if (image && !image.isError) contexts.push(message(image.content, 'preclick-original-image'))
    if (markedImage && !markedImage.isError) contexts.push(message(markedImage.content, 'preclick-marked-preview'))
    if (cropImage && !cropImage.isError) contexts.push(message(cropImage.content, 'preclick-local-crop'))
    contexts.push(message([
      { type: 'text', text: `PRECLICK_REVIEW_REQUIRED\nCoordinate protocol: x/y are independent normalized values in [0,1000], not screenshot pixels. The proposed high-risk GUI action was blocked before execution: ${JSON.stringify(exec.arguments)}.\nThe original screenshot, a full-screen marked preview, and a 3x local crop around the proposed point are attached. First classify the error: WINDOW_WRONG, REGION_WRONG, NEAR_MISS, or TARGET_CONFIRMED. If the window or broad region is wrong, use the original/full marked screenshot to re-localize. If the window and region are correct but the point is slightly off, use the local crop to choose a new coordinate. If correct, re-issue the exact same action. If incorrect, issue a corrected normalized coordinate; it will receive a new preview. Never repeat the old coordinate after a failed review.` },
    ], 'preclick-instruction'))
    return {
      kind: 'deny',
      reason: 'Pre-click verification blocked this high-risk action once. Inspect the preview screenshot and re-issue the same action only if its target is correct.',
      additionalContexts: contexts,
    }
  })
}
