import { randomUUID } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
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
import {
  DEFAULT_WORLD_V3_ASK_THRESHOLD,
  DEFAULT_WORLD_V3_BLOCK_THRESHOLD,
  DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD,
  evaluateWorldV3WriteDecision,
} from './v3_decision.ts'
import {
  AtomicSnapshotStore,
  BasePngCache,
  DEFAULT_DEFECT_PROMPT,
  DEFAULT_GOAL_PROMPT,
  DEFAULT_VISUAL_EXTENSIONS,
  extractActionDiff,
  isVisualFile,
  resolveAbsoluteFilePath,
} from './visual_loop.ts'

const MAX_INLINE_BASE64_IMAGE_BYTES = 4 * 1024 * 1024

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
    authToken: config.authToken,
  })
  const injectOnStart = config.injectOnStart ?? true
  const maxStopSteers = config.maxStopSteersPerTurn ?? 1
  const enableVisualGuard = config.enableVisualGuard ?? true
  const visualExtensions = config.visualExtensions ?? DEFAULT_VISUAL_EXTENSIONS
  const goalPrompt = config.defaultGoalPrompt ?? DEFAULT_GOAL_PROMPT
  const defectPrompt = config.defaultDefectPrompt ?? DEFAULT_DEFECT_PROMPT
  const lambdaPeak = config.defaultLambdaPeak ?? 0.0
  const enablePhysicalRollback = config.enablePhysicalRollback ?? true
  const verifyOnTurnStop = config.verifyOnTurnStop ?? true
  const enableWorldV3Guard = config.enableWorldV3Guard ?? true
  const worldV3FallbackToLegacyVisual = config.worldV3FallbackToLegacyVisual ?? true
  const worldV3BlockRiskThreshold = config.worldV3BlockRiskThreshold ?? DEFAULT_WORLD_V3_BLOCK_THRESHOLD
  const worldV3AskRiskThreshold = config.worldV3AskRiskThreshold ?? DEFAULT_WORLD_V3_ASK_THRESHOLD
  const worldV3OodEpiThreshold = config.worldV3OodEpiThreshold ?? DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD
  const probeDom0 = config.probeDom0
  const onDecisionTelemetry = config.onDecisionTelemetry

  ctx.logger?.info?.(`jepa-world-model: mounted (serverUrl=${client.baseUrl})`)

  const lastSurprises = new Map<string, SurpriseReport>()
  const stopSteerCounts = new Map<string, number>()
  const snapshotStore = new AtomicSnapshotStore(config.snapshotDir)
  const basePngCache = new BasePngCache({ renderer: config.renderBasePng })
  const pendingVisualVerify = new Map<string, Map<string, string>>() // sessionId -> (absFilePath -> reason)
  const lastTurnVisualFile = new Map<string, string>() // sessionId -> most recently edited visual file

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

    // Capture atomic pre-write snapshots for real physical rollback on write actions
    if (enablePhysicalRollback && action.kind === 'write' && action.target_files.length > 0) {
      for (let i = 0; i < action.target_files.length; i++) {
        const absFile = resolveAbsoluteFilePath(action.target_files[i], repoRoot)
        try {
          snapshotStore.capture(`${exec.callId}::${i}`, absFile)
        } catch {
          // ignore snapshot capture failures on virtual/mock paths
        }
      }
    }

    try {
      const { decision } = await client.predict({
        sessionId,
        repoRoot,
        action,
        skipLegacyPatchGuard: enableWorldV3Guard && action.kind === 'write',
      })
      if (decision.decision === 'deny' || decision.decision === 'probe') {
        if (enablePhysicalRollback && action.kind === 'write') {
          for (let i = 0; i < action.target_files.length; i++) {
            snapshotStore.discard(`${exec.callId}::${i}`)
          }
        }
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

      // Modality routing: keep shell commands on P2 + deterministic L1 (never send to V3.0c)
      if (action.kind === 'shell') {
        onDecisionTelemetry?.({
          kind: 'shell_bypassed_to_p2',
          action: 'allow',
          toolName: exec.name,
        })
        return next()
      }

      // Default V3.0c unified write-action decision gate
      if (action.kind === 'write') {
        const uiTarget = action.target_files.find(f => isVisualFile(f, visualExtensions))
        const primaryTarget = uiTarget ?? action.target_files[0] ?? ''
        const absTargetFile = primaryTarget ? resolveAbsoluteFilePath(primaryTarget, repoRoot) : ''
        const isVisual = Boolean(uiTarget)
        const diffText = extractActionDiff(action.raw_arguments, absTargetFile, repoRoot)
        let v3Handled = false

        if (enableWorldV3Guard && diffText.trim().length > 0) {
          let dom0: readonly number[] | null = null
          let currentImageBase64: string | undefined
          if (isVisual) {
            if (probeDom0 && absTargetFile) {
              dom0 = await probeDom0(absTargetFile).catch(() => null)
            }
            if (enableVisualGuard && absTargetFile && existsSync(absTargetFile)) {
              const basePng = await basePngCache.ensureBasePng(absTargetFile).catch(() => null)
              if (basePng && existsSync(basePng)) {
                try {
                  const buf = readFileSync(basePng)
                  if (buf.length > 0 && buf.length <= MAX_INLINE_BASE64_IMAGE_BYTES) {
                    currentImageBase64 = buf.toString('base64')
                  }
                } catch {
                  // ignore base PNG read errors
                }
              }
            }
          }
          const eventModality = dom0 ? 'dom' : currentImageBase64 ? 'visual' : 'code'
          try {
            const v3Res = await client.worldV3Predict({
              diff: diffText,
              name: primaryTarget || exec.name,
              ...(dom0 ? { dom0 } : {}),
              ...(currentImageBase64 ? { currentImageBase64 } : {}),
              eventModality,
            })
            if (!('skipped' in v3Res && v3Res.skipped)) {
              v3Handled = true
              const evalRes = evaluateWorldV3WriteDecision(v3Res, {
                blockThreshold: worldV3BlockRiskThreshold,
                askThreshold: worldV3AskRiskThreshold,
                oodEpiThreshold: worldV3OodEpiThreshold,
                isVisual,
              })
              onDecisionTelemetry?.({
                kind: 'v3_write',
                action: evalRes.action,
                toolName: exec.name,
                targetFile: primaryTarget || undefined,
                checkpointVersion: v3Res.checkpoint_version ?? v3Res.model_version,
                eventModality: v3Res.event_modality,
                neuralRisk: v3Res.neural_risk,
                combinedRisk: v3Res.combined_risk,
                epiStd: v3Res.epi_std,
                l1Flags: v3Res.l1_flags,
                hardBlock: v3Res.hard_block,
                needsPostVerify: evalRes.needsPostVerify,
                latencyMs: v3Res.latency_ms,
              })
              if (evalRes.action === 'deny') {
                for (let i = 0; i < action.target_files.length; i++) {
                  snapshotStore.discard(`${exec.callId}::${i}`)
                }
                return {
                  kind: 'deny',
                  reason: evalRes.reason,
                  info: { name: 'JepaWorldV3GateError', code: 'JEPA_WORLD_V3_DENIED' },
                }
              }
              if (isVisual && absTargetFile && evalRes.needsPostVerify) {
                let q = pendingVisualVerify.get(sessionId)
                if (!q) {
                  q = new Map<string, string>()
                  pendingVisualVerify.set(sessionId, q)
                }
                q.set(
                  absTargetFile,
                  `v3 epi=${v3Res.epi_std.toFixed(4)} risk=${v3Res.combined_risk.toFixed(4)}`,
                )
              }
              if (evalRes.action === 'ask') {
                return {
                  kind: 'ask',
                  reason: evalRes.reason,
                }
              }
            }
          } catch (v3Err: unknown) {
            ctx.logger?.warn(`jepa-world-model: world-v3/predict unavailable, falling back: ${String(v3Err)}`)
            onDecisionTelemetry?.({
              kind: 'v3_fallback_legacy',
              action: 'allow',
              toolName: exec.name,
              targetFile: primaryTarget || undefined,
            })
            if (!worldV3FallbackToLegacyVisual && client.failMode === 'closed') {
              for (let i = 0; i < action.target_files.length; i++) {
                snapshotStore.discard(`${exec.callId}::${i}`)
              }
              return {
                kind: 'deny',
                reason: `JEPA World V3 unavailable in strict failMode=closed: ${String(v3Err)}`,
                info: { name: 'JepaUnavailableError', code: 'JEPA_UNAVAILABLE' },
              }
            }
          }
        }

        // Legacy Tier 0 + Tier 1 zero-browser visual imagination fallback on UI file edits
        if (!v3Handled && worldV3FallbackToLegacyVisual && enableVisualGuard && action.target_files.length > 0 && uiTarget) {
          const absUiFile = resolveAbsoluteFilePath(uiTarget, repoRoot)
          if (existsSync(absUiFile)) {
            const visDiff = extractActionDiff(action.raw_arguments, absUiFile, repoRoot)
            const basePng = await basePngCache.ensureBasePng(absUiFile)
            if (basePng && visDiff.trim().length > 0) {
              try {
                const im = await client.imagineVisual({
                  currentImagePath: basePng,
                  diff: visDiff,
                  goalPrompt,
                  defectPrompt,
                  lambdaPeak,
                })
                if (im.verdict === 'IMAGINED_DEGRADATION') {
                  for (let i = 0; i < action.target_files.length; i++) {
                    snapshotStore.discard(`${exec.callId}::${i}`)
                  }
                  const peakInfo = im.patch_delta_peak !== undefined ? `, peak=${im.patch_delta_peak.toFixed(2)}` : ''
                  return {
                    kind: 'deny',
                    reason:
                      `[RTX4060 Spatial-JEPA ${im.model_version} BLOCK energy_delta=${im.energy_delta >= 0 ? '+' : ''}${im.energy_delta.toFixed(4)}` +
                      `${peakInfo}, ${im.latency_ms}ms] Predicted visual degradation before write (0 browser renders).`,
                    info: { name: 'JepaVisualGateError', code: 'JEPA_VISUAL_DEGRADATION' },
                  }
                }
                if (im.needs_browser_verify) {
                  let q = pendingVisualVerify.get(sessionId)
                  if (!q) {
                    q = new Map<string, string>()
                    pendingVisualVerify.set(sessionId, q)
                  }
                  q.set(absUiFile, `ambiguous energy_delta=${im.energy_delta.toFixed(4)}`)
                }
              } catch (visErr: unknown) {
                ctx.logger?.warn(`jepa-world-model: imagine-visual skipped: ${String(visErr)}`)
              }
            }
          }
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

      const discardSnapshots = () => {
        if (!enablePhysicalRollback || action.kind !== 'write') return
        for (let i = 0; i < action.target_files.length; i++) {
          snapshotStore.discard(`${exec.callId}::${i}`)
        }
      }

      const rollbackSnapshots = (): string[] => {
        if (!enablePhysicalRollback || action.kind !== 'write') return []
        const restoredFiles: string[] = []
        for (let i = 0; i < action.target_files.length; i++) {
          const out = snapshotStore.rollback(`${exec.callId}::${i}`)
          if (out.restored) {
            restoredFiles.push(out.filePath)
          }
        }
        return restoredFiles
      }

      if (enableVisualGuard && action.kind === 'write' && action.target_files.length > 0 && !result.isError) {
        const uiTarget = action.target_files.find(f => isVisualFile(f, visualExtensions))
        if (uiTarget) {
          const absUiFile = resolveAbsoluteFilePath(uiTarget, repoRoot)
          lastTurnVisualFile.set(sessionId, absUiFile)
          const queuedReason = pendingVisualVerify.get(sessionId)?.get(absUiFile)
          if (queuedReason && existsSync(absUiFile)) {
            pendingVisualVerify.get(sessionId)?.delete(absUiFile)
            try {
              const markup = readFileSync(absUiFile, 'utf8')
              const gv = await client.guardVisual({ markup, prompt: goalPrompt })
              if (gv.verdict === 'POOR_VISUAL') {
                const restored = rollbackSnapshots()
                const crit = gv.visual_critiques.length > 0 ? gv.visual_critiques.join('; ') : 'poor rendered visual integrity'
                const rbTag = restored.length > 0 ? ` | ROLLED_BACK=${restored.length} file(s)` : ''
                const msg = `[JEPA Visual Tier-2 VERIFY FAIL score=${gv.visual_score.toFixed(3)}${rbTag}] ${crit} (triggered by ${queuedReason})`
                return {
                  kind: 'block',
                  feedback: [{ type: 'text', text: msg }],
                  info: { name: 'JepaVisualVerifyError', code: 'JEPA_VISUAL_ROLLBACK' },
                  additionalContexts: [createTextMessage(msg)],
                }
              }
            } catch (visErr: unknown) {
              ctx.logger?.warn(`jepa-world-model: tier-2 guard-visual failed: ${String(visErr)}`)
            }
          }
        }
      }

      if (surprise.recommended_action === 'rollback') {
        const restored = rollbackSnapshots()
        const rbNote = restored.length > 0 ? ` [PHYSICAL ROLLBACK restored ${restored.length} file(s)]` : ''
        const msg = `[JEPA Surprise=${surprise.surprise_score.toFixed(2)} | ROLLBACK${rbNote}] ${surprise.lesson_learned ?? surprise.discrepancies.join('; ')}`
        return {
          kind: 'block',
          feedback: [{ type: 'text', text: msg }],
          info: { name: 'JepaSurpriseError', code: 'JEPA_SURPRISE_ROLLBACK' },
          additionalContexts: [createTextMessage(msg)],
        }
      }

      discardSnapshots()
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

    // Tier-2 end-of-turn visual sanity check if a UI file was touched and not yet verified
    if (enableVisualGuard && verifyOnTurnStop) {
      const uiFile = lastTurnVisualFile.get(sessionId)
      if (uiFile && existsSync(uiFile) && pendingVisualVerify.get(sessionId)?.has(uiFile)) {
        pendingVisualVerify.get(sessionId)?.delete(uiFile)
        try {
          const markup = readFileSync(uiFile, 'utf8')
          const gv = await client.guardVisual({ markup, prompt: goalPrompt })
          if (gv.verdict === 'POOR_VISUAL') {
            agent.steer(
              createTextMessage(
                `JEPA Tier-2 end-of-turn visual check flagged ${uiFile} (score=${gv.visual_score.toFixed(3)}: ${gv.visual_critiques.join('; ')}). Fix before finishing.`,
              ),
            )
            return
          }
        } catch (visErr: unknown) {
          ctx.logger?.warn(`jepa-world-model: turn-stopping guard-visual skipped: ${String(visErr)}`)
        }
      }
    }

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
export {
  DecisionTelemetryCollector,
  DEFAULT_WORLD_V3_ASK_THRESHOLD,
  DEFAULT_WORLD_V3_BLOCK_THRESHOLD,
  DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD,
  evaluateWorldV3WriteDecision,
  planSequenceWithV3,
  rankAndSelectPatchWithV3,
} from './v3_decision.ts'
export {
  AtomicSnapshotStore,
  BasePngCache,
  buildCompactUnifiedDiff,
  extractActionDiff,
  extractActionDiffForVisual,
  isVisualFile,
} from './visual_loop.ts'
export type * from './types.ts'
