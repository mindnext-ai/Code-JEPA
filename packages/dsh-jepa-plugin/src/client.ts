import type {
  AbstractAction,
  CalibrateResponse,
  EncodeResponse,
  FailMode,
  ForkPlanResponse,
  GuardDiffRankResponse,
  GuardDiffResult,
  GuardVisualResult,
  ImagineVisualResult,
  PlanVisualResponse,
  PredictResponse,
  RoutedGuardDiffRankResponse,
  RoutedGuardDiffResult,
  ShadowCandidateInput,
  ShadowEvalResponse,
  VisualPlanCandidate,
  WorldV3PlanResponse,
  WorldV3PredictRankResponse,
  WorldV3PredictResponse,
} from './types.ts'

export interface JepaClientOptions {
  readonly baseUrl: string
  readonly timeoutMs?: number
  readonly failMode?: FailMode
  readonly authToken?: string
}

export class JepaWorldModelClient {
  readonly baseUrl: string
  readonly timeoutMs: number
  readonly failMode: FailMode
  private readonly authToken: string | undefined

  constructor(options: JepaClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, '')
    this.timeoutMs = options.timeoutMs ?? 8000
    this.failMode = options.failMode ?? 'open'
    const resolvedToken = options.authToken ?? process.env.JEPA_GUARD_API_TOKEN
    this.authToken = resolvedToken && resolvedToken.trim().length > 0 ? resolvedToken.trim() : undefined
  }

  private buildHeaders(hasJsonBody: boolean): Record<string, string> {
    const headers: Record<string, string> = {}
    if (hasJsonBody) {
      headers['Content-Type'] = 'application/json'
    }
    if (this.authToken) {
      headers.Authorization = `Bearer ${this.authToken}`
    }
    return headers
  }

  async health(): Promise<Record<string, unknown>> {
    const res = await fetch(`${this.baseUrl}/health`, {
      method: 'GET',
      headers: this.buildHeaders(false),
      signal: AbortSignal.timeout(this.timeoutMs),
    })
    if (!res.ok) {
      throw new Error(`JEPA health check failed: HTTP ${res.status}`)
    }
    return (await res.json()) as Record<string, unknown>
  }

  async encode(params: {
    readonly sessionId: string
    readonly repoRoot: string
    readonly goal?: string
    readonly invariants?: string[]
    readonly includeBrief?: boolean
  }): Promise<EncodeResponse> {
    return this.post<EncodeResponse>('/encode', {
      session_id: params.sessionId,
      repo_root: params.repoRoot,
      goal: params.goal ?? '',
      invariants: params.invariants ?? [],
      include_brief: params.includeBrief ?? false,
    })
  }

  async markInspected(params: {
    readonly sessionId: string
    readonly repoRoot: string
    readonly files: string[]
  }): Promise<Record<string, unknown>> {
    return this.post<Record<string, unknown>>('/inspect', {
      session_id: params.sessionId,
      repo_root: params.repoRoot,
      files: params.files,
    })
  }

  async predict(params: {
    readonly sessionId: string
    readonly repoRoot: string
    readonly action: AbstractAction
    readonly skipLegacyPatchGuard?: boolean
  }): Promise<PredictResponse> {
    return this.post<PredictResponse>('/predict', {
      session_id: params.sessionId,
      repo_root: params.repoRoot,
      action: params.action,
      ...(params.skipLegacyPatchGuard === true ? { skip_legacy_patch_guard: true } : {}),
    })
  }

  async planFork(params: {
    readonly sessionId: string
    readonly repoRoot: string
    readonly actions: AbstractAction[]
  }): Promise<ForkPlanResponse> {
    return this.post<ForkPlanResponse>('/plan-fork', {
      session_id: params.sessionId,
      repo_root: params.repoRoot,
      actions: params.actions,
    })
  }

  async shadowEval(params: {
    readonly sessionId: string
    readonly repoRoot: string
    readonly candidates: ShadowCandidateInput[]
    readonly autoApply?: boolean
  }): Promise<ShadowEvalResponse> {
    return this.post<ShadowEvalResponse>('/shadow-eval', {
      session_id: params.sessionId,
      repo_root: params.repoRoot,
      candidates: params.candidates,
      auto_apply: params.autoApply ?? false,
    })
  }

  async calibrate(params: {
    readonly sessionId: string
    readonly repoRoot: string
    readonly actionId: string
    readonly outcome: {
      readonly tool_name: string
      readonly is_error: boolean
      readonly exit_code: number | null
      readonly changed_files: string[]
      readonly broken_files: string[]
      readonly test_results: Record<string, string>
      readonly output_summary: string
    }
  }): Promise<CalibrateResponse> {
    return this.post<CalibrateResponse>('/calibrate', {
      session_id: params.sessionId,
      repo_root: params.repoRoot,
      action_id: params.actionId,
      outcome: params.outcome,
    })
  }

  async cancelPrediction(params: {
    readonly sessionId: string
    readonly repoRoot: string
    readonly actionId: string
  }): Promise<{ readonly ok: boolean; readonly cancelled: boolean; readonly action_id?: string }> {
    return this.post<{ readonly ok: boolean; readonly cancelled: boolean; readonly action_id?: string }>(
      '/cancel-prediction',
      {
        session_id: params.sessionId,
        repo_root: params.repoRoot,
        action_id: params.actionId,
      },
    )
  }

  async guardDiff(params: {
    readonly diff: string
    readonly name?: string
    readonly blockThreshold?: number
  }): Promise<GuardDiffResult> {
    return this.post<GuardDiffResult>('/guard-diff', {
      diff: params.diff,
      name: params.name ?? 'diff',
      block_threshold: params.blockThreshold ?? 0.72,
    })
  }

  async rankPatches(patches: ReadonlyArray<{ readonly name: string; readonly diff: string }>): Promise<GuardDiffRankResponse> {
    return this.post<GuardDiffRankResponse>('/guard-diff', { patches })
  }

  async guardDiffRouted(params: {
    readonly diff: string
    readonly name?: string
    readonly dom0?: readonly number[]
  }): Promise<RoutedGuardDiffResult> {
    return this.post<RoutedGuardDiffResult>('/guard-diff-v29', {
      diff: params.diff,
      name: params.name ?? 'diff',
      ...(params.dom0 ? { dom_0: params.dom0 } : {}),
    })
  }

  async rankPatchesRouted(
    patches: ReadonlyArray<{ readonly name: string; readonly diff: string; readonly dom_0?: readonly number[] }>,
    dom0?: readonly number[],
  ): Promise<RoutedGuardDiffRankResponse> {
    return this.post<RoutedGuardDiffRankResponse>('/guard-diff-v29', {
      patches,
      ...(dom0 ? { dom_0: dom0 } : {}),
    })
  }

  async worldV3Predict(params: {
    readonly diff: string
    readonly currentCode?: string
    readonly specText?: string
    readonly name?: string
    readonly dom0?: readonly number[]
    readonly term0?: string
    readonly termNum?: readonly number[]
    readonly termActNum?: readonly number[]
    readonly currentImagePath?: string
    readonly currentImageBase64?: string
    readonly visGlobal?: readonly number[]
    readonly eventModality?: string
  }): Promise<WorldV3PredictResponse> {
    return this.post<WorldV3PredictResponse>('/world-v3/predict', {
      diff: params.diff,
      name: params.name ?? 'diff',
      ...(params.currentCode ? { current_code: params.currentCode } : {}),
      ...(params.specText ? { spec_text: params.specText } : {}),
      ...(params.dom0 ? { dom_0: params.dom0 } : {}),
      ...(params.term0 ? { term_0: params.term0 } : {}),
      ...(params.termNum !== undefined ? { term_num: params.termNum } : {}),
      ...(params.termActNum !== undefined ? { term_act_num: params.termActNum } : {}),
      ...(params.currentImagePath ? { current_image_path: params.currentImagePath } : {}),
      ...(params.currentImageBase64 ? { current_image_base64: params.currentImageBase64 } : {}),
      ...(params.visGlobal ? { vis_global: params.visGlobal } : {}),
      ...(params.eventModality ? { event_modality: params.eventModality } : {}),
    })
  }

  async worldV3RankPatches(
    patches: ReadonlyArray<{
      readonly name: string
      readonly diff: string
      readonly current_code?: string
      readonly spec_text?: string
      readonly dom_0?: readonly number[]
      readonly term_0?: string
      readonly term_num?: readonly number[]
      readonly term_act_num?: readonly number[]
      readonly current_image_path?: string
      readonly current_image_base64?: string
      readonly vis_global?: readonly number[]
      readonly event_modality?: string
    }>,
    sharedContext?: {
      readonly currentCode?: string
      readonly specText?: string
      readonly dom0?: readonly number[]
      readonly term0?: string
      readonly termNum?: readonly number[]
      readonly termActNum?: readonly number[]
      readonly currentImagePath?: string
      readonly currentImageBase64?: string
      readonly visGlobal?: readonly number[]
      readonly eventModality?: string
    },
  ): Promise<WorldV3PredictRankResponse> {
    return this.post<WorldV3PredictRankResponse>('/world-v3/predict', {
      patches,
      ...(sharedContext?.currentCode ? { current_code: sharedContext.currentCode } : {}),
      ...(sharedContext?.specText ? { spec_text: sharedContext.specText } : {}),
      ...(sharedContext?.dom0 ? { dom_0: sharedContext.dom0 } : {}),
      ...(sharedContext?.term0 ? { term_0: sharedContext.term0 } : {}),
      ...(sharedContext?.termNum !== undefined ? { term_num: sharedContext.termNum } : {}),
      ...(sharedContext?.termActNum !== undefined ? { term_act_num: sharedContext.termActNum } : {}),
      ...(sharedContext?.currentImagePath ? { current_image_path: sharedContext.currentImagePath } : {}),
      ...(sharedContext?.currentImageBase64 ? { current_image_base64: sharedContext.currentImageBase64 } : {}),
      ...(sharedContext?.visGlobal ? { vis_global: sharedContext.visGlobal } : {}),
      ...(sharedContext?.eventModality ? { event_modality: sharedContext.eventModality } : {}),
    })
  }

  async worldV3Plan(params: {
    readonly candidateDiffs: ReadonlyArray<VisualPlanCandidate>
    readonly currentCode?: string
    readonly specText?: string
    readonly dom0?: readonly number[]
    readonly term0?: string
    readonly termNum?: readonly number[]
    readonly currentImagePath?: string
    readonly currentImageBase64?: string
    readonly visGlobal?: readonly number[]
    readonly horizon?: number
    readonly beamWidth?: number
    readonly allowRepeat?: boolean
    readonly topK?: number
    readonly eventModality?: string
  }): Promise<WorldV3PlanResponse> {
    return this.post<WorldV3PlanResponse>('/world-v3/plan', {
      candidate_diffs: params.candidateDiffs,
      horizon: params.horizon ?? 2,
      beam_width: params.beamWidth ?? 4,
      allow_repeat: params.allowRepeat ?? false,
      top_k: params.topK ?? 5,
      ...(params.currentCode ? { current_code: params.currentCode } : {}),
      ...(params.specText ? { spec_text: params.specText } : {}),
      ...(params.dom0 ? { dom_0: params.dom0 } : {}),
      ...(params.term0 ? { term_0: params.term0 } : {}),
      ...(params.termNum !== undefined ? { term_num: params.termNum } : {}),
      ...(params.currentImagePath ? { current_image_path: params.currentImagePath } : {}),
      ...(params.currentImageBase64 ? { current_image_base64: params.currentImageBase64 } : {}),
      ...(params.visGlobal ? { vis_global: params.visGlobal } : {}),
      ...(params.eventModality ? { event_modality: params.eventModality } : {}),
    })
  }

  async guardVisual(params: {
    readonly markup?: string
    readonly imagePath?: string
    readonly prompt?: string
    readonly width?: number
    readonly height?: number
  }): Promise<GuardVisualResult> {
    return this.post<GuardVisualResult>('/guard-visual', {
      markup: params.markup ?? '',
      image_path: params.imagePath ?? '',
      prompt: params.prompt ?? '',
      width: params.width ?? 800,
      height: params.height ?? 600,
    })
  }

  async imagineVisual(params: {
    readonly currentImagePath: string
    readonly diff: string
    readonly goalPrompt?: string
    readonly defectPrompt?: string
    readonly lambdaPeak?: number
  }): Promise<ImagineVisualResult> {
    return this.post<ImagineVisualResult>('/imagine-visual', {
      current_image_path: params.currentImagePath,
      diff: params.diff,
      ...(params.goalPrompt ? { goal_prompt: params.goalPrompt } : {}),
      ...(params.defectPrompt ? { defect_prompt: params.defectPrompt } : {}),
      ...(params.lambdaPeak !== undefined ? { lambda_peak: params.lambdaPeak } : {}),
    })
  }

  async planVisual(params: {
    readonly currentImagePath: string
    readonly candidateDiffs: ReadonlyArray<VisualPlanCandidate>
    readonly horizon?: number
    readonly beamWidth?: number
    readonly gamma?: number
    readonly lambdaPeak?: number
    readonly allowRepeat?: boolean
    readonly topK?: number
    readonly goalPrompt?: string
    readonly defectPrompt?: string
  }): Promise<PlanVisualResponse> {
    return this.post<PlanVisualResponse>('/plan-visual', {
      current_image_path: params.currentImagePath,
      candidate_diffs: params.candidateDiffs,
      horizon: params.horizon ?? 2,
      beam_width: params.beamWidth ?? 4,
      gamma: params.gamma ?? 0.9,
      ...(params.lambdaPeak !== undefined ? { lambda_peak: params.lambdaPeak } : {}),
      allow_repeat: params.allowRepeat ?? false,
      top_k: params.topK ?? 5,
      ...(params.goalPrompt ? { goal_prompt: params.goalPrompt } : {}),
      ...(params.defectPrompt ? { defect_prompt: params.defectPrompt } : {}),
    })
  }

  async guardOmni(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.post<Record<string, unknown>>('/guard-omni', payload)
  }

  private async post<T>(path: string, body: unknown, callerSignal?: AbortSignal): Promise<T> {
    const timeoutSignal = AbortSignal.timeout(this.timeoutMs)
    const signal = callerSignal ? AbortSignal.any([callerSignal, timeoutSignal]) : timeoutSignal
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: 'POST',
      headers: this.buildHeaders(true),
      body: JSON.stringify(body),
      signal,
    })
    if (!res.ok) {
      const detail = await res.text().catch(() => '')
      throw new Error(`JEPA World Model POST ${path} failed (${res.status}): ${detail}`)
    }
    return (await res.json()) as T
  }
}
