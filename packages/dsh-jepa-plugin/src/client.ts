import type {
  AbstractAction,
  CalibrateResponse,
  EncodeResponse,
  FailMode,
  ForkPlanResponse,
  GuardDiffRankResponse,
  GuardDiffResult,
  GuardVisualResult,
  PredictResponse,
  ShadowCandidateInput,
  ShadowEvalResponse,
} from './types.ts'

export interface JepaClientOptions {
  readonly baseUrl: string
  readonly timeoutMs?: number
  readonly failMode?: FailMode
}

export class JepaWorldModelClient {
  readonly baseUrl: string
  readonly timeoutMs: number
  readonly failMode: FailMode

  constructor(options: JepaClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, '')
    this.timeoutMs = options.timeoutMs ?? 8000
    this.failMode = options.failMode ?? 'open'
  }

  async health(): Promise<Record<string, unknown>> {
    const res = await fetch(`${this.baseUrl}/health`, {
      method: 'GET',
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
  }): Promise<PredictResponse> {
    return this.post<PredictResponse>('/predict', {
      session_id: params.sessionId,
      repo_root: params.repoRoot,
      action: params.action,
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

  async guardOmni(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.post<Record<string, unknown>>('/guard-omni', payload)
  }

  private async post<T>(path: string, body: unknown, callerSignal?: AbortSignal): Promise<T> {
    const timeoutSignal = AbortSignal.timeout(this.timeoutMs)
    const signal = callerSignal ? AbortSignal.any([callerSignal, timeoutSignal]) : timeoutSignal
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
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
