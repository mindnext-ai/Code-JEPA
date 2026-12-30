import { randomUUID } from 'node:crypto'
import { existsSync, readFileSync, realpathSync } from 'node:fs'
import path from 'node:path'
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
  WorldV3DecisionTelemetry,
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

const SERVER_MAX_JSON_BODY_BYTES = 2 * 1024 * 1024
const MAX_INLINE_BASE64_IMAGE_BYTES = 1_200_000
const JSON_REQUEST_OVERHEAD_BYTES = 16_384
const DEFAULT_DOM_PROBE_TIMEOUT_MS = 3000
const MAX_V30_TEXT_FIELD_CHARS = 96_000

function readCurrentCodeBundle(
  targetFiles: readonly string[],
  repoRoot: string,
  allowedRoots: readonly string[],
): string | undefined {
  const parts: string[] = []
  let totalChars = 0
  let totalBytes = 0
  const seen = new Set<string>()
  for (const tf of targetFiles) {
    const absFile = resolveAbsoluteFilePath(tf, repoRoot)
    const norm = normalizePathKey(absFile)
    if (seen.has(norm) || !isPathWithinAllowedRoots(absFile, allowedRoots) || !existsSync(absFile)) {
      continue
    }
    seen.add(norm)
    try {
      const content = readFileSync(absFile, 'utf8')
      if (content.length === 0) {
        continue
      }
      const rel = path.relative(repoRoot, absFile).replaceAll('\\', '/') || path.basename(absFile)
      const entry = `=== FILE: ${rel} ===\n${content}`
      const sep = parts.length > 0 ? 1 : 0
      const entryBytes = Buffer.byteLength(entry, 'utf8')
      if (
        totalChars + sep + entry.length > MAX_V30_TEXT_FIELD_CHARS ||
        totalBytes + sep + entryBytes > MAX_V30_TEXT_FIELD_CHARS
      ) {
        continue
      }
      parts.push(entry)
      totalChars += sep + entry.length
      totalBytes += sep + entryBytes
    } catch {
      // ignore unreadable or binary files
    }
  }
  return parts.length > 0 ? parts.join('\n') : undefined
}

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

function resolveCanonicalPath(targetPath: string): string {
  const abs = path.resolve(targetPath)
  try {
    if (existsSync(abs)) {
      return realpathSync(abs)
    }
  } catch {
    // fall back to lexical resolution
  }
  return abs
}

function normalizePathKey(targetPath: string): string {
  const resolved = resolveCanonicalPath(targetPath)
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved
}

function isPathWithinAllowedRoots(absPath: string, roots: readonly string[]): boolean {
  if (!absPath || roots.length === 0) return false
  const target = normalizePathKey(absPath)
  for (const root of roots) {
    if (!root) continue
    const base = normalizePathKey(root)
    const rel = path.relative(base, target)
    if (rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel))) {
      return true
    }
  }
  return false
}

async function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    return promise
  }
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(() => reject(new Error(`DOM probe timed out after ${timeoutMs}ms`)), timeoutMs)
      }),
    ])
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer)
    }
  }
}

interface PendingVisualVerifyEntry {
  readonly sessionId: string
  readonly absFilePath: string
  readonly normPath: string
  readonly reason: string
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
  const domNeuralOnlyPolicy = config.domNeuralOnlyPolicy ?? 'ask_verify'
  const probeDom0 = config.probeDom0
  const domProbeTimeoutMs = config.domProbeTimeoutMs ?? DEFAULT_DOM_PROBE_TIMEOUT_MS
  const allowedImageRoots = config.allowedImageRoots
  const autoReadCurrentCode = config.autoReadCurrentCode ?? true
  const useAttributionGate = config.useAttributionGate ?? false
  const onDecisionTelemetry = config.onDecisionTelemetry

  ctx.logger?.info?.(`jepa-world-model: mounted (serverUrl=${client.baseUrl})`)

  const lastSurprises = new Map<string, SurpriseReport>()
  const stopSteerCounts = new Map<string, number>()
  const snapshotStore = new AtomicSnapshotStore(config.snapshotDir)
  const basePngCache = new BasePngCache({ renderer: config.renderBasePng })
  const pendingVisualVerifyByCall = new Map<string, PendingVisualVerifyEntry>()
  const latestWriteCallByFile = new Map<string, string>()

  const safeEmitTelemetry = (event: WorldV3DecisionTelemetry): void => {
    if (!onDecisionTelemetry) return
    try {
      onDecisionTelemetry(event)
    } catch (telemetryErr: unknown) {
      ctx.logger?.warn(`jepa-world-model: telemetry callback failed: ${String(telemetryErr)}`)
    }
  }

  const discardCallSnapshots = (callId: string, fileCount: number): void => {
    if (!enablePhysicalRollback) return
    for (let i = 0; i < fileCount; i++) {
      snapshotStore.discard(`${callId}::${i}`)
    }
  }

  const cancelPendingPrediction = async (sessionId: string, repoRoot: string, actionId: string): Promise<void> => {
    try {
      await client.cancelPrediction({ sessionId, repoRoot, actionId })
    } catch {
      // best-effort cleanup; never override pre-execution deny/ask decision
    }
  }

  const recordAllowedWriteFiles = (callId: string, targetFiles: readonly string[], repoRoot: string): void => {
    for (const f of targetFiles) {
      const absFile = resolveAbsoluteFilePath(f, repoRoot)
      latestWriteCallByFile.set(normalizePathKey(absFile), callId)
    }
  }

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

    // Extract write diff metadata BEFORE calling /predict so skip_legacy_patch_guard is only
    // sent when V3.0c will actually attempt to evaluate this write.
    const uiTarget =
      action.kind === 'write'
        ? action.target_files.find(f => isVisualFile(f, visualExtensions))
        : undefined
    const primaryTarget =
      action.kind === 'write' ? (uiTarget ?? action.target_files[0] ?? '') : ''
    const absTargetFile =
      action.kind === 'write' && primaryTarget
        ? resolveAbsoluteFilePath(primaryTarget, repoRoot)
        : ''
    const isVisual = Boolean(uiTarget)
    const diffText =
      action.kind === 'write'
        ? extractActionDiff(action.raw_arguments, absTargetFile, repoRoot)
        : ''
    const willAttemptV3 =
      enableWorldV3Guard && action.kind === 'write' && diffText.trim().length > 0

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
        skipLegacyPatchGuard: willAttemptV3,
      })
      if (decision.decision === 'deny' || decision.decision === 'probe') {
        if (action.kind === 'write') {
          discardCallSnapshots(exec.callId, action.target_files.length)
        }
        return {
          kind: 'deny',
          reason: decision.reason,
          info: { name: 'JepaGateError', code: 'JEPA_GATE_DENIED' },
        }
      }
      if (decision.decision === 'ask') {
        if (action.kind === 'write') {
          discardCallSnapshots(exec.callId, action.target_files.length)
        }
        return {
          kind: 'ask',
          reason: decision.reason,
        }
      }

      // Modality routing: keep shell commands on P2 + deterministic L1 (never send to V3.0c)
      if (action.kind === 'shell') {
        safeEmitTelemetry({
          kind: 'shell_bypassed_to_p2',
          action: 'allow',
          toolName: exec.name,
        })
        return next()
      }

      // Default V3.0c unified write-action decision gate
      if (action.kind === 'write') {
        const trustedRoots =
          allowedImageRoots && allowedImageRoots.length > 0 ? allowedImageRoots : [repoRoot]
        const visualPathAllowed =
          isVisual && absTargetFile.length > 0 && isPathWithinAllowedRoots(absTargetFile, trustedRoots)

        if (willAttemptV3) {
          let dom0: readonly number[] | null = null
          let currentImageBase64: string | undefined

          if (isVisual && absTargetFile && !visualPathAllowed) {
            ctx.logger?.warn(
              `jepa-world-model: skipped visual render/upload outside allowed roots: ${absTargetFile}`,
            )
          }

          const currentCode = autoReadCurrentCode
            ? readCurrentCodeBundle(action.target_files, repoRoot, trustedRoots)
            : undefined
          const rawSpecText = config.resolveSpecText?.(exec) ?? config.defaultSpecText
          const specText =
            rawSpecText && rawSpecText.length > MAX_V30_TEXT_FIELD_CHARS
              ? rawSpecText.slice(0, MAX_V30_TEXT_FIELD_CHARS)
              : rawSpecText

          if (visualPathAllowed) {
            if (probeDom0) {
              try {
                dom0 = await withTimeout(probeDom0(absTargetFile), domProbeTimeoutMs)
              } catch (probeErr: unknown) {
                ctx.logger?.warn(`jepa-world-model: probeDom0 skipped: ${String(probeErr)}`)
                dom0 = null
              }
            }
            if (enableVisualGuard && existsSync(absTargetFile)) {
              const basePng = await basePngCache.ensureBasePng(absTargetFile).catch(() => null)
              if (basePng && existsSync(basePng)) {
                try {
                  const buf = readFileSync(basePng)
                  const estBodyBytes =
                    Buffer.byteLength(diffText, 'utf8') +
                    (currentCode ? Buffer.byteLength(currentCode, 'utf8') : 0) +
                    (specText ? Buffer.byteLength(specText, 'utf8') : 0) +
                    Math.ceil(buf.length / 3) * 4 +
                    JSON_REQUEST_OVERHEAD_BYTES
                  if (
                    buf.length > 0 &&
                    buf.length <= MAX_INLINE_BASE64_IMAGE_BYTES &&
                    estBodyBytes <= SERVER_MAX_JSON_BODY_BYTES
                  ) {
                    currentImageBase64 = buf.toString('base64')
                  } else if (buf.length > 0) {
                    ctx.logger?.warn(
                      `jepa-world-model: omitted oversized base64 screenshot (${buf.length} raw bytes, est body ${estBodyBytes} bytes)`,
                    )
                  }
                } catch {
                  // ignore base PNG read errors
                }
              }
            }
          }

          const eventModality = dom0 ? 'dom' : currentImageBase64 ? 'visual' : 'code'
          let v3Result: Awaited<ReturnType<JepaWorldModelClient['worldV3Predict']>> | null = null
          let v3Error: unknown = null

          try {
            v3Result = await client.worldV3Predict({
              diff: diffText,
              name: primaryTarget || exec.name,
              ...(currentCode ? { currentCode } : {}),
              ...(specText ? { specText } : {}),
              ...(dom0 ? { dom0 } : {}),
              ...(currentImageBase64 ? { currentImageBase64 } : {}),
              eventModality,
            })
          } catch (err: unknown) {
            v3Error = err
          }

          if (v3Result && !('skipped' in v3Result && v3Result.skipped)) {
            const evalRes = evaluateWorldV3WriteDecision(v3Result, {
              blockThreshold: worldV3BlockRiskThreshold,
              askThreshold: worldV3AskRiskThreshold,
              oodEpiThreshold: worldV3OodEpiThreshold,
              isVisual,
              domNeuralOnlyPolicy,
              useAttributionGate,
            })
            safeEmitTelemetry({
              kind: 'v3_write',
              action: evalRes.action,
              toolName: exec.name,
              targetFile: primaryTarget || undefined,
              checkpointVersion: v3Result.checkpoint_version ?? v3Result.model_version,
              eventModality: v3Result.event_modality,
              neuralRisk: v3Result.neural_risk,
              combinedRisk: v3Result.combined_risk,
              epiStd: v3Result.epi_std,
              l1Flags: v3Result.l1_flags,
              ...(evalRes.violationCodes ? { violationCodes: evalRes.violationCodes } : {}),
              hardBlock: v3Result.hard_block,
              oodFlagged: evalRes.oodFlagged,
              needsPostVerify: evalRes.needsPostVerify,
              latencyMs: v3Result.latency_ms,
            })

            if (evalRes.action === 'deny') {
              discardCallSnapshots(exec.callId, action.target_files.length)
              await cancelPendingPrediction(sessionId, repoRoot, action.action_id)
              return {
                kind: 'deny',
                reason: evalRes.reason,
                info: { name: 'JepaWorldV3GateError', code: 'JEPA_WORLD_V3_DENIED' },
              }
            }
            if (evalRes.action === 'ask') {
              discardCallSnapshots(exec.callId, action.target_files.length)
              await cancelPendingPrediction(sessionId, repoRoot, action.action_id)
              return {
                kind: 'ask',
                reason: evalRes.reason,
              }
            }

            // Allowed write: track latest call per file and bind any post-verify to this exact callId
            recordAllowedWriteFiles(exec.callId, action.target_files, repoRoot)
            if (isVisual && absTargetFile && evalRes.needsPostVerify) {
              pendingVisualVerifyByCall.set(exec.callId, {
                sessionId,
                absFilePath: absTargetFile,
                normPath: normalizePathKey(absTargetFile),
                reason: `v3 epi=${v3Result.epi_std.toFixed(4)} risk=${v3Result.combined_risk.toFixed(4)}`,
              })
            }
            return next()
          }

          // V3 returned skipped or threw an error
          const fallbackReason =
            v3Error !== null
              ? String(v3Error)
              : `world-v3/predict skipped: ${v3Result && 'reason' in v3Result ? v3Result.reason : 'unknown'}`
          ctx.logger?.warn(`jepa-world-model: world-v3/predict unavailable, falling back: ${fallbackReason}`)
          safeEmitTelemetry({
            kind: 'v3_fallback_legacy',
            action: client.failMode === 'closed' ? 'deny' : 'allow',
            toolName: exec.name,
            targetFile: primaryTarget || undefined,
          })

          if (client.failMode === 'closed') {
            discardCallSnapshots(exec.callId, action.target_files.length)
            await cancelPendingPrediction(sessionId, repoRoot, action.action_id)
            return {
              kind: 'deny',
              reason: `JEPA World V3 unavailable in strict failMode=closed: ${fallbackReason}`,
              info: { name: 'JepaUnavailableError', code: 'JEPA_UNAVAILABLE' },
            }
          }

          // Fail-open fallback 1: legacy Tier 0 + Tier 1 visual imagination for allowed visual files
          if (worldV3FallbackToLegacyVisual && enableVisualGuard && visualPathAllowed && existsSync(absTargetFile)) {
            const basePng = await basePngCache.ensureBasePng(absTargetFile).catch(() => null)
            if (basePng) {
              try {
                const im = await client.imagineVisual({
                  currentImagePath: basePng,
                  diff: diffText,
                  goalPrompt,
                  defectPrompt,
                  lambdaPeak,
                })
                if (im.verdict === 'IMAGINED_DEGRADATION') {
                  discardCallSnapshots(exec.callId, action.target_files.length)
                  await cancelPendingPrediction(sessionId, repoRoot, action.action_id)
                  const peakInfo = im.patch_delta_peak !== undefined ? `, peak=${im.patch_delta_peak.toFixed(2)}` : ''
                  return {
                    kind: 'deny',
                    reason:
                      `[RTX4060 Spatial-JEPA ${im.model_version} BLOCK energy_delta=${im.energy_delta >= 0 ? '+' : ''}${im.energy_delta.toFixed(4)}` +
                      `${peakInfo}, ${im.latency_ms}ms] Predicted visual degradation before write (0 browser renders).`,
                    info: { name: 'JepaVisualGateError', code: 'JEPA_VISUAL_DEGRADATION' },
                  }
                }
                recordAllowedWriteFiles(exec.callId, action.target_files, repoRoot)
                if (im.needs_browser_verify) {
                  pendingVisualVerifyByCall.set(exec.callId, {
                    sessionId,
                    absFilePath: absTargetFile,
                    normPath: normalizePathKey(absTargetFile),
                    reason: `ambiguous energy_delta=${im.energy_delta.toFixed(4)}`,
                  })
                }
                return next()
              } catch (visErr: unknown) {
                ctx.logger?.warn(`jepa-world-model: imagine-visual fallback skipped: ${String(visErr)}`)
              }
            }
          }

          // Fail-open fallback 2: legacy /guard-diff so code writes are not left unscored when V3 skips/fails
          try {
            const gd = await client.guardDiff({ diff: diffText, name: primaryTarget || exec.name })
            if (gd && !('skipped' in gd && (gd as unknown as { skipped?: boolean }).skipped)) {
              if (gd.blocked || gd.verdict === 'HIGH_RISK') {
                discardCallSnapshots(exec.callId, action.target_files.length)
                await cancelPendingPrediction(sessionId, repoRoot, action.action_id)
                return {
                  kind: 'deny',
                  reason: `[RTX4060 Legacy /guard-diff BLOCK risk=${gd.regression_risk.toFixed(4)} flags=${JSON.stringify(gd.structural_flags)}] High regression risk detected during V3 fallback.`,
                  info: { name: 'JepaLegacyGuardError', code: 'JEPA_LEGACY_GUARD_DENIED' },
                }
              }
            }
          } catch (gdErr: unknown) {
            ctx.logger?.warn(`jepa-world-model: legacy /guard-diff fallback unavailable: ${String(gdErr)}`)
          }

          recordAllowedWriteFiles(exec.callId, action.target_files, repoRoot)
          return next()
        }

        // V3 disabled or no extractable diff (legacy patch guard remained enabled on /predict).
        // Still allow legacy visual imagination guard on allowed visual paths.
        if (worldV3FallbackToLegacyVisual && enableVisualGuard && visualPathAllowed && existsSync(absTargetFile) && diffText.trim().length > 0) {
          const basePng = await basePngCache.ensureBasePng(absTargetFile).catch(() => null)
          if (basePng) {
            try {
              const im = await client.imagineVisual({
                currentImagePath: basePng,
                diff: diffText,
                goalPrompt,
                defectPrompt,
                lambdaPeak,
              })
              if (im.verdict === 'IMAGINED_DEGRADATION') {
                discardCallSnapshots(exec.callId, action.target_files.length)
                await cancelPendingPrediction(sessionId, repoRoot, action.action_id)
                const peakInfo = im.patch_delta_peak !== undefined ? `, peak=${im.patch_delta_peak.toFixed(2)}` : ''
                return {
                  kind: 'deny',
                  reason:
                    `[RTX4060 Spatial-JEPA ${im.model_version} BLOCK energy_delta=${im.energy_delta >= 0 ? '+' : ''}${im.energy_delta.toFixed(4)}` +
                    `${peakInfo}, ${im.latency_ms}ms] Predicted visual degradation before write (0 browser renders).`,
                  info: { name: 'JepaVisualGateError', code: 'JEPA_VISUAL_DEGRADATION' },
                }
              }
              recordAllowedWriteFiles(exec.callId, action.target_files, repoRoot)
              if (im.needs_browser_verify) {
                pendingVisualVerifyByCall.set(exec.callId, {
                  sessionId,
                  absFilePath: absTargetFile,
                  normPath: normalizePathKey(absTargetFile),
                  reason: `ambiguous energy_delta=${im.energy_delta.toFixed(4)}`,
                })
              }
              return next()
            } catch (visErr: unknown) {
              ctx.logger?.warn(`jepa-world-model: imagine-visual skipped: ${String(visErr)}`)
            }
          }
        }

        recordAllowedWriteFiles(exec.callId, action.target_files, repoRoot)
      }

      return next()
    } catch (error: unknown) {
      if (action.kind === 'write') {
        discardCallSnapshots(exec.callId, action.target_files.length)
      }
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

      const rollbackSnapshots = (): string[] => {
        if (!enablePhysicalRollback || action.kind !== 'write') return []
        const restoredFiles: string[] = []
        for (let i = 0; i < action.target_files.length; i++) {
          const absFile = resolveAbsoluteFilePath(action.target_files[i], repoRoot)
          const latestCallId = latestWriteCallByFile.get(normalizePathKey(absFile))
          if (latestCallId && latestCallId !== exec.callId) {
            ctx.logger?.warn(
              `jepa-world-model: skipped rollback of ${absFile} for call ${exec.callId} (superseded by ${latestCallId})`,
            )
            snapshotStore.discard(`${exec.callId}::${i}`)
            continue
          }
          const out = snapshotStore.rollback(`${exec.callId}::${i}`)
          if (out.restored) {
            restoredFiles.push(out.filePath)
          }
        }
        return restoredFiles
      }

      const pendingEntry = pendingVisualVerifyByCall.get(exec.callId)
      if (pendingEntry) {
        pendingVisualVerifyByCall.delete(exec.callId)
        const latestCallId = latestWriteCallByFile.get(pendingEntry.normPath)
        const superseded = Boolean(latestCallId && latestCallId !== exec.callId)
        if (
          enableVisualGuard &&
          action.kind === 'write' &&
          !result.isError &&
          !superseded &&
          existsSync(pendingEntry.absFilePath)
        ) {
          try {
            const markup = readFileSync(pendingEntry.absFilePath, 'utf8')
            const gv = await client.guardVisual({ markup, prompt: goalPrompt })
            if (gv.verdict === 'POOR_VISUAL') {
              const restored = rollbackSnapshots()
              const crit = gv.visual_critiques.length > 0 ? gv.visual_critiques.join('; ') : 'poor rendered visual integrity'
              const rbTag = restored.length > 0 ? ` | ROLLED_BACK=${restored.length} file(s)` : ''
              const msg = `[JEPA Visual Tier-2 VERIFY FAIL score=${gv.visual_score.toFixed(3)}${rbTag}] ${crit} (triggered by ${pendingEntry.reason})`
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

      discardCallSnapshots(exec.callId, action.target_files.length)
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

    // Tier-2 end-of-turn visual sanity check for any remaining unverified visual calls in this session
    if (enableVisualGuard && verifyOnTurnStop) {
      for (const [callId, entry] of [...pendingVisualVerifyByCall.entries()]) {
        if (entry.sessionId !== sessionId) continue
        pendingVisualVerifyByCall.delete(callId)
        if (!existsSync(entry.absFilePath)) continue
        try {
          const markup = readFileSync(entry.absFilePath, 'utf8')
          const gv = await client.guardVisual({ markup, prompt: goalPrompt })
          if (gv.verdict === 'POOR_VISUAL') {
            agent.steer(
              createTextMessage(
                `JEPA Tier-2 end-of-turn visual check flagged ${entry.absFilePath} (score=${gv.visual_score.toFixed(3)}: ${gv.visual_critiques.join('; ')}). Fix before finishing.`,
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
