// Shared target-box protocol for model-visible window crops.
// A model may identify a control in either the full desktop image or the
// MCP-provided window crop.  Only the host converts a crop box to a desktop
// box and derives the final click center.

export const SCREEN_W = Number(process.env.OSWORLD_SCREEN_W || 1920)
export const SCREEN_H = Number(process.env.OSWORLD_SCREEN_H || 1080)

export const SCREEN_BBOX_SPACE = 'screen_normalized_0_1000'
export const WINDOW_CROP_BBOX_SPACE = 'window_crop_normalized_0_1000'

function finite(value) { return Number.isFinite(Number(value)) }

export function clickAction(action = {}) {
  return ['click', 'double_click'].includes(String(action.action || '').toLowerCase())
}

export function parseTargetBbox(raw) {
  if (raw == null) return { ok: false, reason: 'missing_target_bbox' }
  if (typeof raw === 'string') {
    const text = raw.trim()
    try { raw = JSON.parse(text) } catch {
      const numbers = text.match(/-?\d+(?:\.\d+)?/g)
      if (numbers?.length === 4) raw = numbers
    }
  }
  const values = Array.isArray(raw) ? raw : [raw?.x1, raw?.y1, raw?.x2, raw?.y2]
  if (values.length !== 4 || values.some(value => !finite(value))) return { ok: false, reason: 'invalid_target_bbox' }
  const [x1, y1, x2, y2] = values.map(Number)
  if (!(x1 >= 0 && y1 >= 0 && x2 <= 1000 && y2 <= 1000 && x1 < x2 && y1 < y2)) {
    return { ok: false, reason: 'target_bbox_out_of_bounds' }
  }
  return { ok: true, bbox: { x1, y1, x2, y2 } }
}

export function normalizeTargetBbox(action = {}) {
  if (!clickAction(action)) return { ok: true, action }
  const parsed = parseTargetBbox(action.target_bbox ?? action.button_bbox ?? action.control_bbox)
  if (!parsed.ok) return parsed
  const space = String(action.target_bbox_space || action.bbox_coordinate_space || action.target_bbox?.coordinate_space || SCREEN_BBOX_SPACE)
  if (![SCREEN_BBOX_SPACE, WINDOW_CROP_BBOX_SPACE].includes(space)) {
    return { ok: false, reason: 'unsupported_target_bbox_space' }
  }
  // ToolExecution.arguments is deliberately deep-frozen by DSH.  Keep this
  // helper pure and return a host-owned action copy instead of mutating the
  // model-owned execution object.
  const normalized = { ...action }
  normalized.target_bbox = { ...parsed.bbox, coordinate_space: space }
  normalized.target_bbox_space = space
  normalized.source_target_bbox = { ...parsed.bbox, coordinate_space: space }
  if (space === SCREEN_BBOX_SPACE) {
    const x = Math.round((parsed.bbox.x1 + parsed.bbox.x2) / 2)
    const y = Math.round((parsed.bbox.y1 + parsed.bbox.y2) / 2)
    normalized.x = x
    normalized.y = y
    normalized.bbox_center = { x, y }
    normalized.coordinate_source = 'host_screen_bbox_center'
  } else {
    delete normalized.x
    delete normalized.y
    normalized.coordinate_source = 'model_window_crop_bbox_pending_mapping'
  }
  return { ok: true, action: normalized, bbox: parsed.bbox, space }
}

function screenNormalized(pixel, size) {
  return Math.max(0, Math.min(1000, Math.round(pixel * 1000 / Math.max(1, size - 1))))
}

// Convert a normalized box in the exact MCP window crop to a normalized box
// in the full desktop. The window geometry is in physical screen pixels.
export function mapWindowCropBboxToScreen(action = {}, windowGeometry = {}, screenWidth = SCREEN_W, screenHeight = SCREEN_H) {
  const space = String(action.target_bbox_space || action.target_bbox?.coordinate_space || '')
  if (space !== WINDOW_CROP_BBOX_SPACE) return { ok: true, action }
  const bbox = action.source_target_bbox || action.target_bbox
  const values = [bbox?.x1, bbox?.y1, bbox?.x2, bbox?.y2]
  if (values.some(value => !finite(value))) return { ok: false, reason: 'missing_source_target_bbox' }
  const wx = Number(windowGeometry.x), wy = Number(windowGeometry.y)
  const ww = Number(windowGeometry.width), wh = Number(windowGeometry.height)
  if (![wx, wy, ww, wh].every(Number.isFinite) || ww <= 1 || wh <= 1) {
    return { ok: false, reason: 'missing_window_geometry_for_bbox_mapping' }
  }
  const toScreen = (x, y) => ({
    x: wx + Number(x) * (ww - 1) / 1000,
    y: wy + Number(y) * (wh - 1) / 1000,
  })
  const topLeft = toScreen(bbox.x1, bbox.y1)
  const bottomRight = toScreen(bbox.x2, bbox.y2)
  const screenBbox = {
    x1: screenNormalized(topLeft.x, screenWidth),
    y1: screenNormalized(topLeft.y, screenHeight),
    x2: screenNormalized(bottomRight.x, screenWidth),
    y2: screenNormalized(bottomRight.y, screenHeight),
    coordinate_space: SCREEN_BBOX_SPACE,
  }
  if (!(screenBbox.x1 < screenBbox.x2 && screenBbox.y1 < screenBbox.y2)) {
    return { ok: false, reason: 'mapped_target_bbox_collapsed' }
  }
  const mapped = { ...action }
  const x = Math.round((screenBbox.x1 + screenBbox.x2) / 2)
  const y = Math.round((screenBbox.y1 + screenBbox.y2) / 2)
  mapped.target_bbox = screenBbox
  mapped.screen_target_bbox = screenBbox
  mapped.x = x
  mapped.y = y
  mapped.bbox_center = { x, y }
  mapped.coordinate_source = 'host_window_crop_bbox_to_screen_center'
  mapped.bbox_mapping = {
    source: { ...bbox, coordinate_space: WINDOW_CROP_BBOX_SPACE },
    window: { x: wx, y: wy, width: ww, height: wh },
    screen: { width: screenWidth, height: screenHeight },
    target: screenBbox,
  }
  return { ok: true, action: mapped, screenBbox }
}
