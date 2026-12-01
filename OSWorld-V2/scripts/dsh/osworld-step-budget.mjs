/** Enforce the shared OSWorld logical-step budget for every experiment arm. */

export const name = 'osworld-shared-step-budget'
export const inject = ['agents']

const MAX_STEPS = Math.max(1, Number(process.env.OSWORLD_MAX_STEPS || 500))

export function apply(ctx) {
  ctx.on(
    'agent/pre-step',
    async ({ step }, next) => {
      if (step > MAX_STEPS) return { kind: 'reject' }
      return next()
    },
    { prepend: true },
  )
}
