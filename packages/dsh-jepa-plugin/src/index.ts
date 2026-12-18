import { randomUUID } from 'node:crypto'
import { JepaWorldModelClient } from './client.ts'
import { toolExecutionToAction } from './policy.ts'
import type {
  AgentLike,
  CordisContextLike,
  JepaPluginConfig,
  PostToolDecision,
  PreToolDecision,
  SurpriseReport,
  ToolExecutionLike,
  ToolExecutionResultLike,
  UserMessage,
} from './types.ts'

export const name = 'jepa-world-model'
export const inject = ['agents', 'workingDirectory'] as const

const CONTEXT_SOURCE = { kind: 'jepa-world-model' } as const

function resolveSessionId(agent: AgentLike | undefined): string {
  return agent?.session.header?.id ?? agent?.session.id ?? agent?.id ?? 'default'
}

function resolveRepoRoot(ctx: CordisContextLike, agent: AgentLike | undefined): string {
  if (agent && ctx.workingDirectory) {
    const wd = ctx.workingDirectory.get(agent.session)
    if (wd) return wd
  }
  return process.cwd()
}

function createTextMessage(text: string): UserMessage {
  return Object.freeze({
    id: randomUUID(),
    role: 'user' as const,
    content: [{ type: 'text' as const, text }],
    source: CONTEXT_SOURCE,
  })
}

export function apply(ctx: CordisContextLike, config: JepaPluginConfig = {}): void {
  const client = new JepaWorldModelClient({
    baseUrl: config.serverUrl ?? process.env.JEPA_SERVER_URL ?? 'http://127.0.0.1:8765',
    timeoutMs: config.timeoutMs ?? 8000,
    failMode: config.failMode ?? 'open',
  })
  const injectOnStart = config.injectOnStart ?? true
  const maxStopSteers = config.maxStopSteersPerTurn ?? 1

  ctx.logger?.info?.(`jepa-world-model: mounted (serverUrl=${client.baseUrl})`)

  const lastSurprises = new Map<string, SurpriseReport>()
  const stopSteerCounts = new Map<string, number>()

  ctx.on('agent/created', async ({ agent }: { agent: AgentLike }) => {
    const sessionId = resolveSessionId(agent)
    const repoRoot = resolveRepoRoot(ctx, agent)
    try {
      const encoded = await client.encode({ sessionId, repoRoot, includeBrief: true })
      const text = encoded.focused_brief || encoded.summary
      if (injectOnStart && text) {
        agent.inject(createTextMessage(text))
      }
    } catch (error: unknown) {
      ctx.logger?.warn(`jepa-world-model: encode on agent/created failed: ${String(error)}`)
    }
  })

  ctx.on('tools/pre-execute', async (exec: ToolExecutionLike, next: () => Promise<PreToolDecision>): Promise<PreToolDecision> => {
    const action = toolExecutionToAction(exec)
    const sessionId = resolveSessionId(exec.agent)
    const repoRoot = resolveRepoRoot(ctx, exec.agent)

    // System 1 fast path: read-only tools mark inspected files and pass immediately
    if (action.kind === 'read') {
      if (action.target_files.length > 0) {
        void client
          .markInspected({ sessionId, repoRoot, files: action.target_files })
          .catch(() => undefined)
      }
      return next()
    }

    try {
      const { decision } = await client.predict({ sessionId, repoRoot, action })
      if (decision.decision === 'deny' || decision.decision === 'probe') {
        return {
          kind: 'deny',
          reason: decision.reason,
          info: { name: 'JepaGateError', code: 'JEPA_GATE_DENIED' },
        }
      }
      if (decision.decision === 'ask') {
        return {
          kind: 'ask',
          reason: decision.reason,
        }
      }
      return next()
    } catch (error: unknown) {
      ctx.logger?.warn(`jepa-world-model: pre-execute failed (${client.failMode}): ${String(error)}`)
      if (client.failMode === 'closed') {
        return {
          kind: 'deny',
          reason: `JEPA World Model unavailable in strict failMode=closed: ${String(error)}`,
          info: { name: 'JepaUnavailableError', code: 'JEPA_UNAVAILABLE' },
        }
      }
      return next()
    }
  })

  ctx.on(
    'tools/post-execute',
    async (
      exec: ToolExecutionLike,
      result: Readonly<ToolExecutionResultLike>,
      next: () => Promise<PostToolDecision>,
    ): Promise<PostToolDecision> => {
      const action = toolExecutionToAction(exec)
      if (action.kind === 'read') {
        return next()
      }

      const sessionId = resolveSessionId(exec.agent)
      const repoRoot = resolveRepoRoot(ctx, exec.agent)
      const outputText = result.content.map(c => c.text).join('\n').slice(0, 500)

      let surprise: SurpriseReport | undefined
      try {
        const res = await client.calibrate({
          sessionId,
          repoRoot,
          actionId: action.action_id,
          outcome: {
            tool_name: exec.name,
            is_error: result.isError,
            exit_code: result.isError ? 1 : 0,
            changed_files: action.target_files,
            broken_files: [],
            test_results: {},
            output_summary: result.error?.message ?? outputText,
          },
        })
        surprise = res.surprise
        lastSurprises.set(sessionId, surprise)
        if (surprise.recommended_action === 'continue') {
          stopSteerCounts.delete(sessionId)
        }
      } catch (error: unknown) {
        ctx.logger?.warn(`jepa-world-model: post-execute calibrate failed: ${String(error)}`)
        return next()
      }

      if (surprise.recommended_action === 'rollback') {
        const msg = `[JEPA Surprise=${surprise.surprise_score.toFixed(2)} | ROLLBACK] ${surprise.lesson_learned ?? surprise.discrepancies.join('; ')}`
        return {
          kind: 'block',
          feedback: [{ type: 'text', text: msg }],
          info: { name: 'JepaSurpriseError', code: 'JEPA_SURPRISE_ROLLBACK' },
          additionalContexts: [createTextMessage(msg)],
        }
      }

      const downstream = await next()
      if (surprise.recommended_action === 'replan') {
        const msg = createTextMessage(
          `[JEPA Surprise=${surprise.surprise_score.toFixed(2)} | REPLAN] ${surprise.lesson_learned ?? surprise.discrepancies.join('; ')}`,
        )
        return {
          ...downstream,
          additionalContexts: [msg, ...(downstream.additionalContexts ?? [])],
        }
      }

      return downstream
    },
  )

  ctx.on('agent/turn-stopping', async ({ agent }: { agent: AgentLike }): Promise<void> => {
    const sessionId = resolveSessionId(agent)
    const last = lastSurprises.get(sessionId)
    if (!last || last.recommended_action !== 'rollback') {
      return
    }
    const count = stopSteerCounts.get(sessionId) ?? 0
    if (count >= maxStopSteers) {
      return
    }
    stopSteerCounts.set(sessionId, count + 1)
    agent.steer(
      createTextMessage(
        `JEPA World Model detected an unresolved rollback-level surprise (${last.surprise_score.toFixed(2)}: ${last.surprise_type}). Verify affected callers or revert before finishing.`,
      ),
    )
  })
}

export { JepaWorldModelClient } from './client.ts'
export { classifyTool, extractCommand, extractTargetFiles, toolExecutionToAction } from './policy.ts'
export type * from './types.ts'
