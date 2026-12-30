/**
 * Cross-language types matching schema/*.json and DeepSeek Harness contracts
 * (verified against vendor/deepseek-harness/packages/core/tools/src/contracts.ts).
 */

export type ActionKind = 'read' | 'write' | 'shell' | 'other'
export type GateActionDecision = 'allow' | 'deny' | 'probe' | 'ask'
export type FailMode = 'open' | 'closed'

export interface ContentBlock {
  readonly type: 'text'
  readonly text: string
}

export interface UserMessage {
  readonly id: string
  readonly role: 'user'
  readonly content: ContentBlock[]
  readonly source: { readonly kind: string }
}

export interface ToolErrorInfo {
  readonly name: string
  readonly code: string
  readonly reason?: string
}

export type PreToolDecision =
  | { readonly kind: 'allow' }
  | { readonly kind: 'deny'; readonly reason: string; readonly info?: ToolErrorInfo }
  | { readonly kind: 'cancel' }
  | { readonly kind: 'ask'; readonly reason?: string }

export type PostToolDecision =
  | { readonly kind: 'accept'; readonly content?: ContentBlock[]; readonly additionalContexts?: UserMessage[] }
  | { readonly kind: 'block'; readonly feedback: ContentBlock[]; readonly info?: ToolErrorInfo; readonly additionalContexts?: UserMessage[] }

export interface AbstractAction {
  readonly action_id: string
  readonly tool_name: string
  readonly kind: ActionKind
  readonly summary: string
  readonly target_files: string[]
  readonly target_symbols: string[]
  readonly command: string | null
  readonly raw_arguments: Record<string, unknown>
}

export interface PredictedDelta {
  readonly action_id: string
  readonly affected_files: string[]
  readonly affected_symbols: string[]
  readonly expected_test_delta: Record<string, string>
  readonly invariant_risks: string[]
  readonly safety_risk: number
  readonly blast_radius_score: number
  readonly goal_distance: number
  readonly uncertainty: number
  readonly recalled_memories: string[]
  readonly rationale: string
  readonly provider_used: string
}

export interface CostBreakdown {
  readonly safety_component: number
  readonly blast_component: number
  readonly goal_component: number
  readonly uncertainty_component: number
  readonly total_energy: number
}

export interface GateDecision {
  readonly decision: GateActionDecision
  readonly energy: number
  readonly components: CostBreakdown
  readonly reason: string
  readonly suggested_probe: string | null
  readonly selected_action_id: string | null
  readonly candidates: Record<string, unknown>[]
}

export interface PredictResponse {
  readonly action: AbstractAction
  readonly prediction: PredictedDelta
  readonly decision: GateDecision
}

export interface SurpriseReport {
  readonly action_id: string
  readonly surprise_score: number
  readonly surprise_type: string
  readonly recommended_action: 'continue' | 'replan' | 'rollback'
  readonly discrepancies: string[]
  readonly lesson_learned: string | null
}

export interface CalibrateResponse {
  readonly surprise: SurpriseReport
  readonly memory_entry: Record<string, unknown> | null
}

export interface EncodeResponse {
  readonly world_state: Record<string, unknown>
  readonly summary: string
  readonly focused_brief?: string
  readonly surfaced_files?: string[]
}

export interface ShadowCandidateInput {
  readonly candidate_id: string
  readonly summary: string
  readonly file_edits: Record<string, string>
}

export interface ShadowOutcome {
  readonly candidate_id: string
  readonly summary: string
  readonly syntax_ok: boolean
  readonly all_passed: boolean
  readonly passed_tests: string[]
  readonly failed_tests: string[]
  readonly regressed_tests: string[]
  readonly energy: number
  readonly elapsed_ms: number
  readonly error_summary: string
  readonly file_edits_count: number
}

export interface ShadowEvalResponse {
  readonly winner_id: string | null
  readonly applied: boolean
  readonly outcomes: ShadowOutcome[]
  readonly total_elapsed_ms: number
}

export interface ForkPlanResponse {
  readonly selected_action: AbstractAction
  readonly selected_prediction: PredictedDelta
  readonly decision: GateDecision
  readonly ranked_candidates: Record<string, unknown>[]
}

export interface OmniCodeRadar {
  readonly logic_regression: number
  readonly security_vuln: number
  readonly perf_resource: number
  readonly breaking_api_infra: number
  readonly benign_refactor: number
}

export interface GuardDiffResult {
  readonly ok?: boolean
  readonly name: string
  readonly verdict: 'SAFE' | 'MEDIUM_RISK' | 'HIGH_RISK'
  readonly regression_risk: number
  readonly struct_risk: number
  readonly semantic_1tok_risk: number
  readonly omni_radar?: OmniCodeRadar | null
  readonly latent_delta_norm: number
  readonly language: string
  readonly files: string[]
  readonly added: number
  readonly deleted: number
  readonly structural_flags: string[]
  readonly latency_ms: number
  readonly blocked?: boolean
  readonly threshold?: number
  readonly rank?: number
}

export interface GuardVisualResult {
  readonly ok?: boolean
  readonly verdict: 'STRONG' | 'ACCEPTABLE' | 'POOR_VISUAL'
  readonly visual_score: number
  readonly visual_risk: number
  readonly prompt_alignment: number
  readonly prompt_cosine: number
  readonly visual_aesthetics: number
  readonly visual_integrity: number
  readonly visual_critiques: string[]
  readonly latency_ms: number
  readonly name?: string
  readonly rank?: number
}

export interface ImagineVisualResult {
  readonly ok?: boolean
  readonly mode: string
  readonly model_version: string
  readonly predicted_energy: number
  readonly energy_delta: number
  readonly predicted_goal_cosine: number
  readonly predicted_defect_cosine: number
  readonly latent_delta_norm: number
  readonly patch_delta_peak?: number
  readonly patch_delta_mean?: number
  readonly hunks_used?: number
  readonly needs_browser_verify: boolean
  readonly verdict: 'IMAGINED_DEGRADATION' | 'IMAGINED_OK'
  readonly latency_ms: number
}

export interface VisualPlanCandidate {
  readonly name: string
  readonly diff: string
  readonly spec_text?: string
  readonly term_act_num?: readonly number[]
}

export interface VisualPlanItem {
  readonly actions: string[]
  readonly action_indices: number[]
  readonly total_cost: number
  readonly final_energy: number
  readonly step_energies: number[]
  readonly step_peaks: number[]
  readonly step_goal_cos: number[]
  readonly step_defect_cos: number[]
}

export interface PlanVisualResponse {
  readonly ok?: boolean
  readonly mode: string
  readonly model_version: string
  readonly horizon: number
  readonly beam_width: number
  readonly lambda_peak?: number
  readonly n_candidates: number
  readonly best_plan: VisualPlanItem | null
  readonly plans: VisualPlanItem[]
  readonly latency_ms: number
}

export interface GuardDiffRankResponse {
  readonly ok: boolean
  readonly ranked: GuardDiffResult[]
}

export interface RoutedGuardDiffResult {
  readonly ok?: boolean
  readonly skipped?: boolean
  readonly reason?: string
  readonly name: string
  readonly model_version: string
  readonly expert_used: 'v2.9c_dom_calibrated' | 'v2.8b_multihunk_6' | 'v2.7c_short_single'
  readonly has_dom: boolean
  readonly n_files: number
  readonly diff_len: number
  readonly neural_risk_raw: number
  readonly neural_risk: number
  readonly temperature_applied: number
  readonly l1_penalty: number
  readonly l1_flags: string[]
  readonly hard_block: boolean
  readonly combined_risk: number
  readonly epi_std: number
  readonly decision: 'allow' | 'ask' | 'deny'
  readonly latency_ms: number
  readonly rank?: number
}

export interface RoutedGuardDiffRankResponse {
  readonly ok: boolean
  readonly ranked: RoutedGuardDiffResult[]
}

export interface WorldV3PredictSkippedResult {
  readonly ok: boolean
  readonly skipped: true
  readonly reason: string
}

export interface WorldV3ViolationDetail {
  readonly code: string
  readonly severity: 'critical' | 'high' | string
  readonly targets: string[]
  readonly directive: string
}

export interface WorldV3ViolationAttribution {
  readonly n_violations: number
  readonly n_critical: number
  readonly severity: 'none' | 'high' | 'critical' | string
  readonly attribution_risk: number
  readonly attributed_combined_risk?: number
  readonly attributed_decision?: 'allow' | 'ask' | 'deny'
  readonly violation_codes: string[]
  readonly violated_items: Record<string, unknown>
  readonly violations: WorldV3ViolationDetail[]
  readonly repair_directives: string[]
  readonly repair_prompt: string
}

export interface WorldV3PredictResult {
  readonly ok?: boolean
  readonly skipped?: false
  readonly reason?: string
  readonly name: string
  readonly model_version: string
  readonly checkpoint_version?: string
  readonly event_modality: string
  readonly modalities_present: string[]
  readonly neural_risk: number
  readonly combined_risk: number
  readonly value_cur: number
  readonly value_next: number
  readonly epi_std: number
  readonly pred_err: number
  readonly event_temp: number
  readonly l1_penalty: number
  readonly l1_flags: string[]
  readonly hard_block: boolean
  readonly decision: 'allow' | 'ask' | 'deny'
  readonly attribution?: WorldV3ViolationAttribution
  readonly latency_ms: number
  readonly rank?: number
}

export type WorldV3PredictResponse = WorldV3PredictResult | WorldV3PredictSkippedResult

export interface WorldV3PredictRankResponse {
  readonly ok: boolean
  readonly ranked: WorldV3PredictResult[]
}

export interface WorldV3PlanItem {
  readonly actions: string[]
  readonly action_indices: number[]
  readonly steps_planned?: number
  readonly requested_horizon?: number
  readonly effective_horizon?: number
  readonly incomplete?: boolean
  readonly plan_score: number
  readonly final_value: number
  readonly max_risk: number
  readonly mean_risk: number
  readonly step_risks: number[]
  readonly step_neural_risks: number[]
  readonly step_values: number[]
  readonly step_epis: number[]
  readonly l1_flags: string[]
  readonly any_hard_block: boolean
}

export interface WorldV3PlanResponse {
  readonly ok?: boolean
  readonly mode: string
  readonly model_version: string
  readonly checkpoint_version?: string
  readonly event_modality: string
  readonly modalities_present: string[]
  readonly horizon: number
  readonly beam_width: number
  readonly requested_horizon?: number
  readonly requested_beam_width?: number
  readonly steps_planned?: number
  readonly incomplete?: boolean
  readonly n_candidates: number
  readonly best_plan: WorldV3PlanItem | null
  readonly plans: WorldV3PlanItem[]
  readonly latency_ms: number
}

export interface AgentLike {
  readonly id?: string
  readonly session: {
    readonly id?: string
    readonly header?: { readonly id?: string }
  }
  inject(message: UserMessage): void
  steer(message: UserMessage): void
}

export interface ToolExecutionLike {
  readonly callId: string
  readonly name: string
  readonly arguments: unknown
  readonly agent?: AgentLike
  readonly signal: AbortSignal
}

export interface ToolExecutionResultLike {
  readonly isError: boolean
  readonly content: readonly ContentBlock[]
  readonly error?: { readonly message: string }
}

export interface CordisContextLike {
  readonly logger?: {
    warn(message: string): void
    info?(message: string): void
  }
  readonly workingDirectory?: {
    get(session: unknown): string | undefined
  }
  on(event: string, listener: (...args: any[]) => any): () => void
}

export interface WorldV3DecisionTelemetry {
  readonly kind: 'v3_write' | 'v3_fallback_legacy' | 'shell_bypassed_to_p2'
  readonly action: 'allow' | 'ask' | 'deny'
  readonly toolName: string
  readonly targetFile?: string
  readonly checkpointVersion?: string
  readonly eventModality?: string
  readonly neuralRisk?: number
  readonly combinedRisk?: number
  readonly epiStd?: number
  readonly l1Flags?: readonly string[]
  readonly violationCodes?: readonly string[]
  readonly hardBlock?: boolean
  readonly oodFlagged?: boolean
  readonly needsPostVerify?: boolean
  readonly latencyMs?: number
}

export interface WorldV3WriteDecisionEvaluation {
  readonly action: 'allow' | 'ask' | 'deny'
  readonly needsPostVerify: boolean
  readonly oodFlagged: boolean
  readonly violationCodes?: string[]
  readonly repairDirectives?: string[]
  readonly reason: string
}

export interface WorldV3CandidateSelectionResult {
  readonly selected: WorldV3PredictResult | null
  readonly ranked: WorldV3PredictResult[]
  readonly rejected: WorldV3PredictResult[]
  readonly allBlocked: boolean
  readonly needsVerification: boolean
  readonly repairDirectives?: string[]
  readonly reason: string
}

export interface WorldV3PlanSelectionResult {
  readonly selectedPlan: WorldV3PlanItem | null
  readonly response: WorldV3PlanResponse
  readonly approved: boolean
  readonly needsVerification: boolean
  readonly reason: string
}

export interface JepaPluginConfig {
  readonly serverUrl?: string
  readonly timeoutMs?: number
  readonly failMode?: FailMode
  readonly authToken?: string
  readonly injectOnStart?: boolean
  readonly maxStopSteersPerTurn?: number
  readonly enableVisualGuard?: boolean
  readonly visualExtensions?: readonly string[]
  readonly defaultGoalPrompt?: string
  readonly defaultDefectPrompt?: string
  readonly defaultLambdaPeak?: number
  readonly enablePhysicalRollback?: boolean
  readonly snapshotDir?: string
  readonly verifyOnTurnStop?: boolean
  readonly renderBasePng?: (filePath: string, outPngPath: string) => Promise<boolean>
  readonly enableWorldV3Guard?: boolean
  readonly worldV3FallbackToLegacyVisual?: boolean
  readonly worldV3BlockRiskThreshold?: number
  readonly worldV3AskRiskThreshold?: number
  readonly worldV3OodEpiThreshold?: number
  readonly domNeuralOnlyPolicy?: 'deny' | 'ask_verify'
  readonly probeDom0?: (filePath: string) => Promise<readonly number[] | null>
  readonly domProbeTimeoutMs?: number
  readonly allowedImageRoots?: readonly string[]
  readonly defaultSpecText?: string
  readonly resolveSpecText?: (exec: ToolExecutionLike) => string | undefined
  readonly autoReadCurrentCode?: boolean
  readonly useAttributionGate?: boolean
  readonly onDecisionTelemetry?: (event: WorldV3DecisionTelemetry) => void
}
