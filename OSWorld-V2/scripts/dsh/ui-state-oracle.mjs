// Read-only UI state bridge. It never replays GUI actions.
// The fields mirror LongHorizon's computer MCP `ui_state` action.
import fs from 'node:fs'
import crypto from 'node:crypto'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'

const enabled = /^(1|true|yes|on)$/i.test(String(process.env.OSWORLD_UI_ORACLE_ENABLED || ''))
const vmUrl = String(process.env.OSWORLD_VM_URL || '').replace(/\/$/, '')
const timeoutMs = Math.max(200, Number(process.env.OSWORLD_UI_ORACLE_TIMEOUT_MS || 1500))
const execFileAsync = promisify(execFile)

async function executeVm(command, timeout = timeoutMs) {
  const response = await fetch(`${vmUrl}/execute`, {
    method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ command: ['bash', '-lc', command], shell: false, timeout: Math.ceil(timeout / 1000) }),
  })
  if (!response.ok) throw new Error(`vm_http_${response.status}`)
  return response.json()
}

function parseShellGeometry(raw) {
  const values = {}
  for (const line of String(raw || '').split(/\r?\n/)) {
    const match = line.match(/^\s*(X|Y|WIDTH|HEIGHT)=(-?\d+)/i)
    if (match) values[match[1].toLowerCase()] = Number(match[2])
  }
  const result = { x: values.x, y: values.y, width: values.width, height: values.height }
  return Object.values(result).every(Number.isFinite) && result.width > 0 && result.height > 0 ? result : null
}

function applyGeometry(window, geometry, screenWidth, screenHeight) {
  if (!geometry) return window
  const norm = (value, size) => Math.max(0, Math.min(1000, Math.round(value * 1000 / Math.max(1, size - 1))))
  return {
    ...window,
    x: geometry.x, y: geometry.y, width: geometry.width, height: geometry.height,
    geometry_source: 'xdotool_getwindowgeometry',
    normalized_range: {
      x1: norm(geometry.x, screenWidth), y1: norm(geometry.y, screenHeight),
      x2: norm(geometry.x + geometry.width, screenWidth), y2: norm(geometry.y + geometry.height, screenHeight),
    },
  }
}

function unavailable(reason) { return { available: false, reason } }

function normalizeWindowId(value) {
  const match = String(value || '').match(/^0x([0-9a-f]+)$/i)
  return match ? `0x${Number.parseInt(match[1], 16).toString(16)}` : String(value || '').toLowerCase()
}

function parseWindows(raw, screenWidth = 1920, screenHeight = 1080) {
  return String(raw || '').split('|').map(line => line.trim()).filter(Boolean).flatMap(line => {
    const parts = line.split(/\s+/)
    if (parts.length < 9) return []
    const [id, desktop, x, y, width, height, wmClass, host, ...title] = parts
    const numbers = [x, y, width, height].map(Number)
    if (numbers.some(value => !Number.isFinite(value))) return []
    const [px, py, pw, ph] = numbers
    const norm = (value, size) => Math.max(0, Math.min(1000, Math.round(value * 1000 / Math.max(1, size - 1))))
    return [{
      id: normalizeWindowId(id), desktop, class: wmClass, title: title.join(' '),
      x: px, y: py, width: pw, height: ph,
      normalized_range: { x1: norm(px, screenWidth), y1: norm(py, screenHeight), x2: norm(px + pw, screenWidth), y2: norm(py + ph, screenHeight) },
    }]
  })
}

async function readUiState() {
  if (!enabled) return unavailable('disabled')
  if (!vmUrl) return unavailable('missing_vm_url')
  const command = [
    'active_id=$(xdotool getactivewindow 2>/dev/null || true)',
    'active_title=$(xdotool getwindowname "$active_id" 2>/dev/null || true)',
    'active_geo=$(xdotool getwindowgeometry --shell "$active_id" 2>/dev/null | tr "\\n" ";" || true)',
    'mouse=$(xdotool getmouselocation --shell 2>/dev/null | tr "\\n" ";" || true)',
    'windows=$(wmctrl -lGx 2>/dev/null | tr "\\n" "|" || true)',
    'stacking=$(xprop -root _NET_CLIENT_LIST_STACKING 2>/dev/null | sed "s/.*# //" || true)',
    'screen=$(xdpyinfo 2>/dev/null | awk "/dimensions:/{print $2; exit}" || true)',
    'printf "ACTIVE_ID=%s\\nACTIVE_TITLE=%s\\nACTIVE_GEOMETRY=%s\\nMOUSE=%s\\nSCREEN=%s\\nWINDOWS=%s\\nSTACKING=%s\\n" "$active_id" "$active_title" "$active_geo" "$mouse" "$screen" "$windows" "$stacking"',
  ].join('; ')
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(`${vmUrl}/execute`, {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ command: ['bash', '-lc', command], shell: false, timeout: Math.ceil(timeoutMs / 1000) }),
      signal: controller.signal,
    })
    if (!response.ok) return unavailable(`http_${response.status}`)
    const payload = await response.json()
    const values = {}
    for (const line of String(payload?.output || '').split(/\r?\n/)) {
      const match = line.match(/^([A-Z_]+)=(.*)$/)
      if (match) values[match[1].toLowerCase()] = match[2]
    }
    const screenMatch = String(values.screen || '').match(/(\d+)x(\d+)/)
    const screenWidth = Number(screenMatch?.[1] || 1920)
    const screenHeight = Number(screenMatch?.[2] || 1080)
    const windows = parseWindows(values.windows, screenWidth, screenHeight)
    const stacking = (String(values.stacking || '').match(/0x[0-9a-f]+/gi) || []).map(normalizeWindowId)
    const topToBottom = [...stacking].reverse()
    for (const window of windows) {
      const index = topToBottom.findIndex(id => id === normalizeWindowId(window.id))
      window.stack_index_top_first = index >= 0 ? index : null
    }
    const state = {
      available: true, source: 'longhorizon-compatible-vm-ui-state',
      active_window_id: normalizeWindowId(values.active_id || ''), active_window: values.active_title || '',
      active_geometry: values.active_geometry || '', cursor: values.mouse || '',
      screen_size: values.screen || '', visible_windows: values.windows || '', windows,
      stacking_top_to_bottom: topToBottom,
    }
    return state
  } catch (error) {
    return unavailable(error?.name === 'AbortError' ? 'timeout' : String(error?.message || error))
  } finally { clearTimeout(timer) }
}

function summarizeUiDelta(before, after) {
  if (!before?.available || !after?.available) return { comparable: false }
  const fields = ['active_window_id', 'active_window', 'active_geometry', 'screen_size']
  const changed_fields = fields.filter(field => String(before[field] || '') !== String(after[field] || ''))
  return { comparable: true, changed_fields, active_window_changed: changed_fields.includes('active_window_id') || changed_fields.includes('active_window') }
}

function oracleFeedback(action, before, after) {
  if (!after?.available) return { status: 'UNKNOWN', facts: [], suggestions: ['真实界面状态不可用，先重新获取界面状态'] }
  const text = `${action?.target || ''} ${action?.purpose || ''} ${action?.expected_effect || ''}`.toLowerCase()
  const beforeWindows = String(before?.visible_windows || '')
  const afterWindows = String(after.visible_windows || '')
  const facts = [`当前前台窗口：${after.active_window || '未知'}`]
  const suggestions = []
  if (before?.available && beforeWindows !== afterWindows) facts.push('可见窗口列表发生变化')
  if (before?.available && String(before.active_window || '') !== String(after.active_window || '')) facts.push(`前台窗口已从“${before.active_window || '未知'}”变为“${after.active_window || '未知'}”`)
  if (/关闭|消失|弹窗|dialog|close/i.test(text) && beforeWindows === afterWindows) {
    suggestions.push('目标弹窗状态没有证据表明已关闭；不要继续后续步骤，先重新定位关闭控件')
  }
  if (/切换|激活|前台|switch|focus/i.test(text) && before?.available && String(before.active_window || '') === String(after.active_window || '')) {
    suggestions.push('前台窗口没有切换成功；请重新定位目标窗口，不要重复原坐标')
  }
  if (/pdf|阅读器|document|文档/i.test(text) && !/pdf|evince|document|阅读/i.test(String(after.active_window || '') + afterWindows)) {
    suggestions.push('当前界面没有发现目标文档窗口，可能点到了其他应用')
  }
  if (/wps|presentation|spreadsheet|workbook|演示|表格|工作簿/i.test(text) && !/wps|office|presentation|spreadsheet|workbook/i.test(String(after.active_window || '') + afterWindows)) {
    suggestions.push('当前界面没有发现目标办公窗口，可能点到了其他应用')
  }
  return { status: suggestions.length ? 'NOT_CONFIRMED' : 'STATE_CHANGED_OR_NO_CONTRADICTION', facts, suggestions }
}

async function makeWindowCrop(action, state, sourcePath, workspace) {
  if (!state?.available || !Array.isArray(state.windows) || !sourcePath || !workspace) return null
  const query = `${action?.target || ''} ${action?.purpose || ''} ${action?.expected_effect || ''}`.toLowerCase()
  const terms = query.split(/[^a-z0-9\u4e00-\u9fff]+/i).filter(term => term.length >= 2)
  const dialogQuery = /弹窗|对话框|提示|关闭|确定|dialog|popup|close|ok|alert/i.test(query)
  const ranked = state.windows.map(window => {
    const haystack = `${window.title} ${window.class}`.toLowerCase()
    const score = terms.reduce((total, term) => total + (haystack.includes(term) ? 1 : 0), 0)
    const area = Math.max(1, Number(window.width) * Number(window.height))
    // 对“关闭弹窗/确认提示”这类目标，优先选择真正的对话框窗口。
    // WPS 主窗口通常也包含 WPS/Office 关键词，单靠文字匹配会把它误选出来。
    const dialogBoost = dialogQuery && /(^|\.)et(\.|$)|dialog|popup|alert|提示|system\s*check/i.test(haystack) ? 100 : 0
    return { window, score: score + dialogBoost, area }
  }).sort((a, b) => dialogQuery && a.score === b.score ? a.area - b.area : b.score - a.score)
  const selected = ranked[0]?.window || state.windows.find(window => window.id === state.active_window_id)
  if (!selected) return null
  // wmctrl 对部分 WPS 子窗口返回的是窗口管理器坐标，和实际 X
  // 屏幕坐标不一致（典型表现是同一窗口的 X/Y 恰好约为两倍）。
  // 只对最终选中的窗口重新读取真实几何信息，避免修改窗口排序逻辑。
  let selectedWindow = selected
  try {
    const geometryPayload = await executeVm(`xdotool getwindowgeometry --shell ${selected.id} 2>/dev/null || true`, 2000)
    const geometry = parseShellGeometry(geometryPayload?.output)
    if (geometry) {
      const screenMatch = String(state.screen_size || '').match(/(\d+)x(\d+)/)
      selectedWindow = applyGeometry(selected, geometry, Number(screenMatch?.[1] || 1920), Number(screenMatch?.[2] || 1080))
    }
  } catch {}
  const x = Math.max(0, Math.round(selectedWindow.x)); const y = Math.max(0, Math.round(selectedWindow.y))
  const width = Math.max(1, Math.round(selectedWindow.width)); const height = Math.max(1, Math.round(selectedWindow.height))
  const cropId = crypto.randomUUID()
  const nativeTempPath = `${workspace}/oracle_window_crop_native_${cropId}.png`
  const previewTempPath = `${workspace}/oracle_window_crop_preview_${cropId}.png`
  const xwdTempPath = `${workspace}/oracle_window_capture_${cropId}.xwd`
  let captureError = null
  try {
    let captureMethod = 'screen_crop_fallback'
    const focusTarget = !/^(0|false|no|off)$/i.test(String(process.env.OSWORLD_UI_ORACLE_FOCUS_TARGET || '1'))
    if (focusTarget && selected.id && vmUrl) {
      // 模态窗口可能拒绝 windowactivate --sync；不能因为聚焦失败就阻止
      // 后面的 xwd。用短超时尝试激活，随后无论结果如何都继续按窗口编号抓图。
      await executeVm(`timeout 1s xdotool windowactivate --sync ${selected.id} 2>/dev/null || true; xdotool windowfocus ${selected.id} 2>/dev/null || true; xdotool windowraise ${selected.id} 2>/dev/null || true`, 2000).catch(error => {
        captureError = `window_focus_failed:${String(error?.message || error)}`
      })
      await new Promise(resolve => setTimeout(resolve, 180))
    }
    if (focusTarget && selected.id && vmUrl) {
      let payload
      try {
        payload = await executeVm(`xwd -id ${selected.id} -silent 2>/dev/null | base64 -w0`, 10000)
      } catch (error) {
        captureError = captureError || `xwd_failed:${String(error?.message || error)}`
      }
      const encoded = String(payload?.output || '').replace(/\s+/g, '')
      const xwd = Buffer.from(encoded, 'base64')
      if (xwd.length > 32) {
        fs.writeFileSync(xwdTempPath, xwd)
        try {
          await execFileAsync('/usr/bin/convert', [xwdTempPath, nativeTempPath], { timeout: 10000 })
          captureMethod = 'xwindow_exact'
        } catch (error) {
          captureError = captureError || `xwd_convert_failed:${String(error?.message || error)}`
        }
      } else if (!captureError) {
        captureError = 'xwd_empty_or_invalid'
      }
    }
    if (captureMethod === 'screen_crop_fallback') {
      await execFileAsync('/usr/bin/convert', [sourcePath, '-crop', `${width}x${height}+${x}+${y}`, '-strip', nativeTempPath], { timeout: 10000 })
    }
    await execFileAsync('/usr/bin/convert', [nativeTempPath, '-resize', '150%', '-strip', previewTempPath], { timeout: 10000 })
    const image = `data:image/png;base64,${fs.readFileSync(previewTempPath).toString('base64')}`
    const evidenceDir = process.env.ACTION_LOOP_EVIDENCE_DIR
    let nativePath = nativeTempPath
    let previewPath = previewTempPath
    if (evidenceDir) {
      fs.mkdirSync(evidenceDir, { recursive: true })
      nativePath = `${evidenceDir}/mcp_window_crop_${cropId}_native.png`
      previewPath = `${evidenceDir}/mcp_window_crop_${cropId}_preview.png`
      fs.copyFileSync(nativeTempPath, nativePath)
      fs.copyFileSync(previewTempPath, previewPath)
    }
    try { fs.unlinkSync(nativeTempPath); fs.unlinkSync(previewTempPath); fs.unlinkSync(xwdTempPath) } catch {}
    return { window: selectedWindow, image, native_path: nativePath, preview_path: previewPath, native_size: { width, height }, capture_method: captureMethod, capture_error: captureError, focused_before_capture: focusTarget }
  } catch (error) {
    try { fs.unlinkSync(nativeTempPath); fs.unlinkSync(previewTempPath); fs.unlinkSync(xwdTempPath) } catch {}
    return { window: selectedWindow, capture_method: null, capture_error: captureError || String(error?.message || error), focused_before_capture: focusTarget }
  }
}

export { readUiState, summarizeUiDelta, oracleFeedback, makeWindowCrop }
export const oracleEnabled = enabled
