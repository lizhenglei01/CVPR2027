// Lightweight, opt-in GUI action verification for the DeepSeek Harness.
// It verifies only high-risk computer actions or repeated tool failures.
// Ordinary clicks remain unverified to avoid multiplying screenshots/tokens.

export const name = 'osworld-action-verification'
export const inject = ['tools']

const workspace = process.env.OSWORLD_WORKSPACE || '/tmp'
const screenshotPath = `${workspace}/osworld_screen.png`
const failureLimit = Math.max(1, Number(process.env.ACTION_VERIFY_FAILURE_LIMIT || 3))

// A click in window chrome (title bar, tabs, close/menu area) can change the
// visible application. A normal cell click does not trigger verification.
function isHighRiskComputerAction(exec) {
  if (exec.name !== 'computer') return false
  const args = exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}
  const action = String(args.action || '').toLowerCase()
  if (['keypress', 'hotkey', 'type', 'double_click', 'drag'].includes(action)) return true
  if (action !== 'click') return false
  const x = Number(args.x)
  const y = Number(args.y)
  return Number.isFinite(x) && Number.isFinite(y) && (y <= 150 || y >= 900 || x <= 100 || x >= 900)
}

function resultFailed(result) {
  if (result?.isError) return true
  const text = (result?.content || [])
    .filter(block => block.type === 'text')
    .map(block => block.text || '')
    .join('\n')
    .toLowerCase()
  return /http\s*500|command failed|error:|timeout|failed/.test(text)
}

function messageFromContent(content, label) {
  return {
    id: crypto.randomUUID(),
    role: 'user',
    content,
    source: {
      kind: 'plugin',
      plugin: name,
      form: 'action-verification',
      label,
    },
  }
}

export function apply(ctx) {
  const consecutiveFailures = new Map()
  let internalVerification = false

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (internalVerification || exec.name !== 'computer') return decision

    const key = exec.agent?.id || 'default'
    const failed = resultFailed(result)
    const failures = failed
      ? (consecutiveFailures.get(key) || 0) + 1
      : 0
    consecutiveFailures.set(key, failures)

    const shouldVerify = isHighRiskComputerAction(exec) || failures >= failureLimit
    if (!shouldVerify || exec.signal.aborted) return decision

    const contexts = [...(decision.additionalContexts || [])]
    internalVerification = true
    try {
      const screenshot = await ctx.tools.execute({
        callId: `action-verification-screenshot-${crypto.randomUUID()}`,
        name: 'computer',
        arguments: { action: 'screenshot' },
        agent: exec.agent,
        signal: exec.signal,
      })

      if (!screenshot.isError) {
        const image = await ctx.tools.execute({
          callId: `action-verification-read-image-${crypto.randomUUID()}`,
          name: 'read_image',
          arguments: { file_path: screenshotPath },
          agent: exec.agent,
          signal: exec.signal,
        })
        if (!image.isError) {
          contexts.push(messageFromContent(image.content, failed
            ? `failed-computer-action-${failures}`
            : 'high-risk-computer-action'))
        } else {
          contexts.push(messageFromContent([
            { type: 'text', text: `Action verification failed: read_image returned an error after ${exec.name}.` },
          ], 'verification-error'))
        }
      } else {
        contexts.push(messageFromContent([
          { type: 'text', text: `Action verification could not capture a fresh screenshot after ${exec.name}; the screenshot action returned an error.` },
        ], 'verification-error'))
      }
    } catch (error) {
      contexts.push(messageFromContent([
        { type: 'text', text: `Action verification plugin error: ${String(error?.message || error)}` },
      ], 'verification-error'))
    } finally {
      internalVerification = false
    }

    return contexts.length > 0 ? { ...decision, additionalContexts: contexts } : decision
  })
}
