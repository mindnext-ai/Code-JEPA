import type { JepaWorldModelClient } from './client.ts'
import type {
  VisualPlanCandidate,
  WorldV3CandidateSelectionResult,
  WorldV3DecisionTelemetry,
  WorldV3PlanSelectionResult,
  WorldV3PredictResult,
  WorldV3WriteDecisionEvaluation,
} from './types.ts'

export const DEFAULT_WORLD_V3_BLOCK_THRESHOLD = 0.72
export const DEFAULT_WORLD_V3_ASK_THRESHOLD = 0.55
// 512-d `z_shared` ensemble RMS delta-norm units (not scalar probability std);
// calibrated strictly on training-split ~p90–p95 (train_dom p90=2.93, p95=3.21; train_code p95=2.81).
export const DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD = 3.0

export interface WorldV3DecisionOptions {
  readonly blockThreshold?: number
  readonly askThreshold?: number
  readonly oodEpiThreshold?: number
  readonly isVisual?: boolean
  readonly domNeuralOnlyPolicy?: 'deny' | 'ask_verify'
  readonly useAttributionGate?: boolean
}

export interface WorldV3SharedContext {
  readonly currentCode?: string
  readonly specText?: string
  readonly dom0?: readonly number[]
  readonly term0?: string
  readonly currentImagePath?: string
  readonly currentImageBase64?: string
  readonly visGlobal?: readonly number[]
  readonly eventModality?: string
}

export function evaluateWorldV3WriteDecision(
  result: WorldV3PredictResult,
  options: WorldV3DecisionOptions = {},
): WorldV3WriteDecisionEvaluation {
  const blockThreshold = options.blockThreshold ?? DEFAULT_WORLD_V3_BLOCK_THRESHOLD
  const askThreshold = options.askThreshold ?? DEFAULT_WORLD_V3_ASK_THRESHOLD
  const oodEpiThreshold = options.oodEpiThreshold ?? DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD
  const isVisual = options.isVisual ?? false
  const domNeuralOnlyPolicy = options.domNeuralOnlyPolicy ?? 'ask_verify'
  const useAttributionGate = options.useAttributionGate ?? false

  const attr = result.attribution
  const violationCodes = attr?.violation_codes ? [...attr.violation_codes] : []
  const repairDirectives = attr?.repair_directives ? [...attr.repair_directives] : []
  const effectiveRisk =
    useAttributionGate && typeof attr?.attributed_combined_risk === 'number'
      ? Math.max(result.combined_risk, attr.attributed_combined_risk)
      : result.combined_risk
  const repairSuffix =
    repairDirectives.length > 0
      ? ` [Violations: ${violationCodes.join(', ')}] Repair: ${repairDirectives.slice(0, 3).join('; ')}`
      : ''

  const ckpt = result.checkpoint_version ?? result.model_version
  const oodFlagged = result.epi_std >= oodEpiThreshold
  const summary =
    `risk=${effectiveRisk.toFixed(4)} neural=${result.neural_risk.toFixed(4)} ` +
    `mod=${result.event_modality} epi=${result.epi_std.toFixed(4)} ` +
    `flags=${JSON.stringify(result.l1_flags)} ${result.latency_ms}ms`

  if (result.hard_block || effectiveRisk >= blockThreshold) {
    if (
      domNeuralOnlyPolicy === 'ask_verify'
      && result.event_modality === 'dom'
      && !result.hard_block
      && result.l1_flags.length === 0
      && (!useAttributionGate || (attr?.n_violations ?? 0) === 0)
    ) {
      return {
        action: 'ask',
        needsPostVerify: true,
        oodFlagged,
        ...(violationCodes.length > 0 ? { violationCodes } : {}),
        ...(repairDirectives.length > 0 ? { repairDirectives } : {}),
        reason: `[RTX4060 Omni-V3 ${ckpt} DOM_VERIFY ${summary}] Unflagged neural DOM alert routed to confirmation and post-write verification.${repairSuffix}`,
      }
    }
    return {
      action: 'deny',
      needsPostVerify: false,
      oodFlagged,
      ...(violationCodes.length > 0 ? { violationCodes } : {}),
      ...(repairDirectives.length > 0 ? { repairDirectives } : {}),
      reason: `[RTX4060 Omni-V3 ${ckpt} BLOCK ${summary}] Predicted high regression risk before write.${repairSuffix}`,
    }
  }

  if (effectiveRisk >= askThreshold || result.l1_flags.length > 0 || (useAttributionGate && (attr?.n_violations ?? 0) > 0)) {
    return {
      action: 'ask',
      needsPostVerify: isVisual || oodFlagged,
      oodFlagged,
      ...(violationCodes.length > 0 ? { violationCodes } : {}),
      ...(repairDirectives.length > 0 ? { repairDirectives } : {}),
      reason: `[RTX4060 Omni-V3 ${ckpt} CONFIRM ${summary}] Elevated regression risk or structural flag detected.${repairSuffix}`,
    }
  }

  if (oodFlagged) {
    return {
      action: 'allow',
      needsPostVerify: true,
      oodFlagged: true,
      reason: `[RTX4060 Omni-V3 ${ckpt} OOD_VERIFY ${summary}] Elevated epistemic uncertainty; post-write verification scheduled.`,
    }
  }

  return {
    action: 'allow',
    needsPostVerify: false,
    oodFlagged: false,
    reason: `[RTX4060 Omni-V3 ${ckpt} ALLOW ${summary}] Low predicted regression risk.`,
  }
}

export class DecisionTelemetryCollector {
  totalWrites = 0
  v3Evaluated = 0
  v3FallbackLegacy = 0
  v3Denied = 0
  v3Asked = 0
  v3Allowed = 0
  v3OodFlagged = 0
  shellBypassedToP2 = 0
  readonly latenciesMs: number[] = []

  record(event: WorldV3DecisionTelemetry): void {
    if (event.kind === 'shell_bypassed_to_p2') {
      this.shellBypassedToP2 += 1
      return
    }
    this.totalWrites += 1
    if (event.kind === 'v3_fallback_legacy') {
      this.v3FallbackLegacy += 1
      return
    }
    this.v3Evaluated += 1
    if (event.action === 'deny') this.v3Denied += 1
    else if (event.action === 'ask') this.v3Asked += 1
    else this.v3Allowed += 1
    if (event.oodFlagged === true) this.v3OodFlagged += 1
    if (typeof event.latencyMs === 'number' && Number.isFinite(event.latencyMs)) {
      this.latenciesMs.push(event.latencyMs)
    }
  }

  p95LatencyMs(): number {
    if (this.latenciesMs.length === 0) return 0
    const sorted = [...this.latenciesMs].sort((a, b) => a - b)
    const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * 0.95) - 1))
    return Number(sorted[idx].toFixed(2))
  }

  snapshot() {
    return {
      totalWrites: this.totalWrites,
      v3Evaluated: this.v3Evaluated,
      v3FallbackLegacy: this.v3FallbackLegacy,
      v3Denied: this.v3Denied,
      v3Asked: this.v3Asked,
      v3Allowed: this.v3Allowed,
      v3OodFlagged: this.v3OodFlagged,
      shellBypassedToP2: this.shellBypassedToP2,
      p95LatencyMs: this.p95LatencyMs(),
    }
  }
}

export async function rankAndSelectPatchWithV3(
  client: JepaWorldModelClient,
  patches: ReadonlyArray<{
    readonly name: string
    readonly diff: string
    readonly current_code?: string
    readonly spec_text?: string
    readonly dom_0?: readonly number[]
    readonly term_0?: string
    readonly current_image_path?: string
    readonly current_image_base64?: string
    readonly vis_global?: readonly number[]
    readonly event_modality?: string
  }>,
  sharedContext?: WorldV3SharedContext,
  options: {
    readonly blockThreshold?: number
    readonly askThreshold?: number
    readonly oodEpiThreshold?: number
    readonly allowBlockedFallback?: boolean
    readonly useAttributionGate?: boolean
  } = {},
): Promise<WorldV3CandidateSelectionResult> {
  const blockThreshold = options.blockThreshold ?? DEFAULT_WORLD_V3_BLOCK_THRESHOLD
  const askThreshold = options.askThreshold ?? DEFAULT_WORLD_V3_ASK_THRESHOLD
  const oodEpiThreshold = options.oodEpiThreshold ?? DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD
  const useAttributionGate = options.useAttributionGate ?? false

  if (patches.length === 0) {
    return {
      selected: null,
      ranked: [],
      rejected: [],
      allBlocked: false,
      needsVerification: false,
      reason: 'No candidate patches provided.',
    }
  }

  const res = await client.worldV3RankPatches(patches, sharedContext)
  const riskOf = (item: WorldV3PredictResult): number =>
    useAttributionGate && typeof item.attribution?.attributed_combined_risk === 'number'
      ? Math.max(item.combined_risk, item.attribution.attributed_combined_risk)
      : item.combined_risk
  const rankedRaw = res.ranked ?? []
  const ranked = useAttributionGate
    ? [...rankedRaw]
        .sort((a, b) => riskOf(a) - riskOf(b))
        .map((item, idx) => ({ ...item, rank: idx + 1 }))
    : rankedRaw
  const eligible: WorldV3PredictResult[] = []
  const rejected: WorldV3PredictResult[] = []
  for (const item of ranked) {
    if (item.hard_block || riskOf(item) >= blockThreshold) {
      rejected.push(item)
    } else {
      eligible.push(item)
    }
  }

  if (eligible.length > 0) {
    const top = eligible[0]
    const topRisk = riskOf(top)
    const needsVerification =
      top.epi_std >= oodEpiThreshold || topRisk >= askThreshold || top.l1_flags.length > 0
    return {
      selected: top,
      ranked,
      rejected,
      allBlocked: false,
      needsVerification,
      reason: `Selected lowest-risk eligible candidate '${top.name}' (risk=${topRisk.toFixed(4)}, epi=${top.epi_std.toFixed(4)}).`,
    }
  }

  const fallback = options.allowBlockedFallback && ranked.length > 0 ? ranked[0] : null
  const blockedDirs: string[] = []
  for (const item of rejected) {
    for (const d of item.attribution?.repair_directives ?? []) {
      const ds = String(d)
      if (!blockedDirs.includes(ds)) {
        blockedDirs.push(ds)
      }
    }
  }
  return {
    selected: fallback,
    ranked,
    rejected,
    allBlocked: ranked.length > 0,
    needsVerification: true,
    ...(blockedDirs.length > 0 ? { repairDirectives: blockedDirs.slice(0, 6) } : {}),
    reason:
      ranked.length > 0
        ? `All ${ranked.length} candidate patch(es) exceeded risk threshold or triggered hard_block.`
        : 'No candidate patches scored by V3.0.',
  }
}

export async function planSequenceWithV3(
  client: JepaWorldModelClient,
  candidateDiffs: ReadonlyArray<VisualPlanCandidate>,
  sharedContext?: WorldV3SharedContext,
  options: {
    readonly horizon?: number
    readonly beamWidth?: number
    readonly allowRepeat?: boolean
    readonly topK?: number
    readonly blockThreshold?: number
    readonly askThreshold?: number
    readonly oodEpiThreshold?: number
  } = {},
): Promise<WorldV3PlanSelectionResult> {
  const blockThreshold = options.blockThreshold ?? DEFAULT_WORLD_V3_BLOCK_THRESHOLD
  const askThreshold = options.askThreshold ?? DEFAULT_WORLD_V3_ASK_THRESHOLD
  const oodEpiThreshold = options.oodEpiThreshold ?? DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD

  const response = await client.worldV3Plan({
    candidateDiffs,
    horizon: options.horizon ?? 2,
    beamWidth: options.beamWidth ?? 4,
    allowRepeat: options.allowRepeat ?? false,
    topK: options.topK ?? 5,
    currentCode: sharedContext?.currentCode,
    specText: sharedContext?.specText,
    dom0: sharedContext?.dom0,
    term0: sharedContext?.term0,
    currentImagePath: sharedContext?.currentImagePath,
    currentImageBase64: sharedContext?.currentImageBase64,
    visGlobal: sharedContext?.visGlobal,
    eventModality: sharedContext?.eventModality,
  })

  const best = response.best_plan
  const hasL1Flags = Boolean(best && best.l1_flags.length > 0)
  const approved = Boolean(best && !best.any_hard_block && !hasL1Flags && best.max_risk < blockThreshold && !response.incomplete)
  const needsVerification = Boolean(
    !best ||
      response.incomplete ||
      hasL1Flags ||
      best.max_risk >= askThreshold ||
      best.step_epis.some(e => e >= oodEpiThreshold),
  )

  let reason: string
  if (!best) {
    reason = 'Planner returned no feasible action sequence.'
  } else if (response.incomplete) {
    reason = `Plan [${best.actions.join(' -> ')}] is incomplete (${best.steps_planned ?? best.actions.length}/${response.requested_horizon ?? response.horizon} steps).`
  } else if (best.any_hard_block || best.max_risk >= blockThreshold) {
    reason = `Best plan [${best.actions.join(' -> ')}] rejected (max_risk=${best.max_risk.toFixed(4)}, hard_block=${best.any_hard_block}).`
  } else if (hasL1Flags) {
    reason = `Plan [${best.actions.join(' -> ')}] carries L1 flags (${JSON.stringify(best.l1_flags)}) and requires verification.`
  } else {
    reason = `Approved plan [${best.actions.join(' -> ')}] (score=${best.plan_score.toFixed(4)}, max_risk=${best.max_risk.toFixed(4)}).`
  }

  return {
    selectedPlan: best,
    response,
    approved,
    needsVerification,
    reason,
  }
}
