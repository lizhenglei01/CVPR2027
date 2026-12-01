export const name = 'osworld-action-semantic-verifier-prompt'
export const inject = ['agents']

export function apply(ctx) {
  ctx.on('agent/created', ({ agent }) => {
    agent?.setSystemPromptAppend?.(`\n动作语义验证约束：每个动作后，先读取动作验证器提供的最新截图和判断。必须区分两层结果：EFFECT_STATUS=COMPLETED|NOT_COMPLETED|UNCERTAIN，以及 STAGE_STATUS=ACHIEVED|PROGRESS|NO_PROGRESS|REGRESSED|UNCERTAIN。动作 COMPLETED 不等于阶段 ACHIEVED；PROGRESS 时保持当前阶段继续，ACHIEVED 才能进入下一阶段，NO_PROGRESS/REGRESSED 时换策略，UNCERTAIN 时先重新观察。NOT_COMPLETED 或 UNCERTAIN 时不得原样重复。截图发生变化不等于预期效果完成。`)
  })
}
