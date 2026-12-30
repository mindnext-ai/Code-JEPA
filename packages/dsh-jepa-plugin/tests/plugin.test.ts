import assert from 'node:assert/strict'
import http from 'node:http'
import test from 'node:test'
import { apply, classifyTool, extractTargetFiles } from '../src/index.ts'
import type {
  AgentLike,
  CordisContextLike,
  PostToolDecision,
  PreToolDecision,
  ToolExecutionLike,
  ToolExecutionResultLike,
  UserMessage,
} from '../src/types.ts'

class MockCordisContext implements CordisContextLike {
  readonly listeners = new Map<string, Array<(...args: any[]) => any>>()
  readonly warnings: string[] = []
  readonly logger = {
    warn: (msg: string) => {
      this.warnings.push(msg)
    },
  }
  readonly workingDirectory = {
    get: (_session: unknown) => '/repo',
  }

  on(event: string, listener: (...args: any[]) => any): () => void {
    const arr = this.listeners.get(event) ?? []
    arr.push(listener)
    this.listeners.set(event, arr)
    return () => {
      const cur = this.listeners.get(event) ?? []
      this.listeners.set(event, cur.filter(fn => fn !== listener))
    }
  }

  async emitAgentCreated(agent: AgentLike): Promise<void> {
    for (const fn of this.listeners.get('agent/created') ?? []) {
      await fn({ agent })
    }
  }

  async runPreExecute(exec: ToolExecutionLike): Promise<PreToolDecision> {
    const fns = this.listeners.get('tools/pre-execute') ?? []
    let idx = 0
    const next = async (): Promise<PreToolDecision> => {
      if (idx >= fns.length) return { kind: 'allow' }
      const fn = fns[idx++]
      return fn(exec, next)
    }
    return next()
  }

  async runPostExecute(
    exec: ToolExecutionLike,
    result: ToolExecutionResultLike,
  ): Promise<PostToolDecision> {
    const fns = this.listeners.get('tools/post-execute') ?? []
    let idx = 0
    const next = async (): Promise<PostToolDecision> => {
      if (idx >= fns.length) return { kind: 'accept' }
      const fn = fns[idx++]
      return fn(exec, result, next)
    }
    return next()
  }

  async runTurnStopping(agent: AgentLike): Promise<void> {
    for (const fn of this.listeners.get('agent/turn-stopping') ?? []) {
      await fn({ agent })
    }
  }
}

function makeAgent(): { agent: AgentLike; injected: UserMessage[]; steered: UserMessage[] } {
  const injected: UserMessage[] = []
  const steered: UserMessage[] = []
  const agent: AgentLike = {
    id: 'sess-1',
    session: { id: 'sess-1', header: { id: 'sess-1' } },
    inject: msg => injected.push(msg),
    steer: msg => steered.push(msg),
  }
  return { agent, injected, steered }
}

test('dsh-jepa-plugin full lifecycle against World Model HTTP server', async () => {
  let predictMode: 'probe' | 'ask' | 'allow' = 'probe'
  let calibrateMode: 'continue' | 'replan' | 'rollback' = 'replan'
  const seenPaths: string[] = []

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', chunk => chunks.push(chunk as Buffer))
    req.on('end', () => {
      seenPaths.push(req.url ?? '')
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/encode') {
        res.end(JSON.stringify({ world_state: {}, summary: '[JEPA World State z_t]' }))
        return
      }
      if (req.url === '/inspect') {
        res.end(JSON.stringify({ world_state: {} }))
        return
      }
      if (req.url === '/predict') {
        const decision =
          predictMode === 'probe'
            ? { decision: 'probe', energy: 0.4, components: {}, reason: 'Inspect caller.py first', suggested_probe: 'caller.py', selected_action_id: 'c1', candidates: [] }
            : predictMode === 'ask'
              ? { decision: 'ask', energy: 0.65, components: {}, reason: 'Confirm high-energy change', suggested_probe: null, selected_action_id: 'c1', candidates: [] }
              : { decision: 'allow', energy: 0.15, components: {}, reason: 'Safe edit', suggested_probe: null, selected_action_id: 'c1', candidates: [] }
        res.end(JSON.stringify({ action: {}, prediction: {}, decision }))
        return
      }
      if (req.url === '/calibrate') {
        const surprise =
          calibrateMode === 'rollback'
            ? { action_id: 'c1', surprise_score: 0.85, surprise_type: 'UNMODELED_DEPENDENCY', recommended_action: 'rollback', discrepancies: ['billing.py broke'], lesson_learned: 'billing.py depends on auth.py' }
            : calibrateMode === 'replan'
              ? { action_id: 'c1', surprise_score: 0.45, surprise_type: 'CAUSAL_MISPREDICTION', recommended_action: 'replan', discrepancies: ['test failed'], lesson_learned: 'check edge case' }
              : { action_id: 'c1', surprise_score: 0.0, surprise_type: 'NONE', recommended_action: 'continue', discrepancies: [], lesson_learned: null }
        res.end(JSON.stringify({ surprise, memory_entry: null }))
        return
      }
      res.statusCode = 404
      res.end('{}')
    })
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const addr = server.address() as { port: number }
  const serverUrl = `http://127.0.0.1:${addr.port}`

  try {
    const ctx = new MockCordisContext()
    apply(ctx, { serverUrl, maxStopSteersPerTurn: 1 })
    const { agent, injected, steered } = makeAgent()

    // 1. agent/created injects compact World State summary with valid UserMessage identity
    await ctx.emitAgentCreated(agent)
    assert.equal(injected.length, 1)
    assert.ok(typeof injected[0].id === 'string' && injected[0].id.length > 0)
    assert.equal(injected[0].role, 'user')
    assert.match(injected[0].content[0].text, /JEPA World State/)

    // 2. System 1 read-only tool bypasses gate
    const readDecision = await ctx.runPreExecute({
      callId: 'c-read',
      name: 'read_file',
      arguments: { path: 'auth.py' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(readDecision.kind, 'allow')

    // 3. System 2 write tool maps probe -> deny
    predictMode = 'probe'
    const probeDecision = await ctx.runPreExecute({
      callId: 'c-write-1',
      name: 'edit_file',
      arguments: { path: 'auth.py' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(probeDecision.kind, 'deny')
    if (probeDecision.kind === 'deny') {
      assert.match(probeDecision.reason, /Inspect caller\.py first/)
    }

    // 4. ask -> ask, allow -> allow
    predictMode = 'ask'
    const askDecision = await ctx.runPreExecute({
      callId: 'c-write-2',
      name: 'edit_file',
      arguments: { path: 'auth.py' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(askDecision.kind, 'ask')

    predictMode = 'allow'
    const allowDecision = await ctx.runPreExecute({
      callId: 'c-write-3',
      name: 'edit_file',
      arguments: { path: 'auth.py' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(allowDecision.kind, 'allow')

    // 5. Post-execute replan attaches additionalContext
    calibrateMode = 'replan'
    const replanPost = await ctx.runPostExecute(
      { callId: 'c-write-3', name: 'edit_file', arguments: { path: 'auth.py' }, agent, signal: new AbortController().signal },
      { isError: false, content: [{ type: 'text', text: 'edited' }] },
    )
    assert.equal(replanPost.kind, 'accept')
    assert.equal(replanPost.additionalContexts?.length, 1)

    // 6. Post-execute rollback blocks and Turn-stopping steers at most once
    calibrateMode = 'rollback'
    const rollbackPost = await ctx.runPostExecute(
      { callId: 'c-write-4', name: 'edit_file', arguments: { path: 'auth.py' }, agent, signal: new AbortController().signal },
      { isError: true, content: [{ type: 'text', text: 'failed' }] },
    )
    assert.equal(rollbackPost.kind, 'block')

    await ctx.runTurnStopping(agent)
    await ctx.runTurnStopping(agent)
    assert.equal(steered.length, 1)
    assert.ok(typeof steered[0].id === 'string' && steered[0].id.length > 0)
    assert.equal(steered[0].role, 'user')
    assert.match(steered[0].content[0].text, /rollback-level surprise/)
    assert.ok(seenPaths.includes('/encode'))
    assert.ok(seenPaths.includes('/predict'))
    assert.ok(seenPaths.includes('/calibrate'))
  } finally {
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('dsh-jepa-plugin fails open when World Model server is unreachable', async () => {
  const ctx = new MockCordisContext()
  apply(ctx, { serverUrl: 'http://127.0.0.1:1', timeoutMs: 200, failMode: 'open' })
  const { agent } = makeAgent()

  const decision = await ctx.runPreExecute({
    callId: 'c-failopen',
    name: 'edit_file',
    arguments: { path: 'auth.py' },
    agent,
    signal: new AbortController().signal,
  })
  assert.equal(decision.kind, 'allow')
  assert.ok(ctx.warnings.length >= 1)
})

test('dsh-jepa-plugin classifies verified dsh tool names and extracts apply_patch paths', () => {
  assert.equal(classifyTool('read', { path: 'a.py' }), 'read')
  assert.equal(classifyTool('glob', { pattern: '**/*.py' }), 'read')
  assert.equal(classifyTool('grep', { pattern: 'foo' }), 'read')
  assert.equal(classifyTool('todo_write', { todos: [] }), 'read')
  assert.equal(classifyTool('str_replace_editor', { command: 'view', path: 'a.py' }), 'read')

  assert.equal(classifyTool('edit', { path: 'a.py' }), 'write')
  assert.equal(classifyTool('write', { path: 'a.py' }), 'write')
  assert.equal(classifyTool('apply_patch', { patch: '*** Update File: src/app.ts' }), 'write')
  assert.equal(classifyTool('str_replace_editor', { command: 'str_replace', path: 'a.py' }), 'write')
  assert.equal(classifyTool('pwsh', { command: 'python -m unittest' }), 'shell')

  const extracted = extractTargetFiles({
    patch: '*** Begin Patch\n*** Update File: core/auth.py\n*** Add File: tests/test_auth.py\n*** End Patch',
  })
  assert.deepEqual(extracted, ['core/auth.py', 'tests/test_auth.py'])
})

test('dsh-jepa-plugin client calls /guard-diff for single diff & multi-candidate patch ranking', async () => {
  const { JepaWorldModelClient } = await import('../src/client.ts')
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', c => chunks.push(c))
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/guard-diff' && Array.isArray(body.patches)) {
        res.end(
          JSON.stringify({
            ok: true,
            ranked: [
              { name: 'good.patch', rank: 1, verdict: 'SAFE', regression_risk: 0.08, struct_risk: 0.05, semantic_1tok_risk: 0.2, latent_delta_norm: 2.1, language: 'python', files: ['a.py'], added: 3, deleted: 1, structural_flags: [], latency_ms: 21.4 },
              { name: 'bad.patch', rank: 2, verdict: 'HIGH_RISK', regression_risk: 0.81, struct_risk: 0.84, semantic_1tok_risk: 0.65, latent_delta_norm: 4.5, language: 'python', files: ['a.py'], added: 1, deleted: 3, structural_flags: ['net_guard_removal'], latency_ms: 22.1 },
            ],
          }),
        )
        return
      }
      if (req.url === '/guard-diff') {
        res.end(
          JSON.stringify({
            ok: true,
            name: body.name ?? 'diff',
            verdict: 'HIGH_RISK',
            regression_risk: 0.84,
            struct_risk: 0.88,
            semantic_1tok_risk: 0.61,
            latent_delta_norm: 4.2,
            language: 'python',
            files: ['auth.py'],
            added: 0,
            deleted: 4,
            structural_flags: ['net_guard_removal'],
            latency_ms: 24.5,
            blocked: true,
            threshold: 0.72,
          }),
        )
        return
      }
      res.statusCode = 404
      res.end(JSON.stringify({ error: 'not found' }))
    })
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const addr = server.address() as { port: number }
  try {
    const client = new JepaWorldModelClient({ baseUrl: `http://127.0.0.1:${addr.port}` })
    const single = await client.guardDiff({ diff: '- if x is None: raise ValueError()', name: 'drop-guard' })
    assert.equal(single.blocked, true)
    assert.equal(single.verdict, 'HIGH_RISK')
    assert.ok(single.structural_flags.includes('net_guard_removal'))

    const ranked = await client.rankPatches([
      { name: 'bad.patch', diff: '- guard' },
      { name: 'good.patch', diff: '+ guard' },
    ])
    assert.equal(ranked.ok, true)
    assert.equal(ranked.ranked[0].name, 'good.patch')
    assert.equal(ranked.ranked[0].rank, 1)
  } finally {
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('dsh-jepa-plugin visual loop: /imagine-visual gate, /plan-visual, Tier-2 verify & physical rollback', async () => {
  const fs = await import('node:fs')
  const os = await import('node:os')
  const path = await import('node:path')
  const { JepaWorldModelClient } = await import('../src/client.ts')
  const { buildCompactUnifiedDiff, isVisualFile } = await import('../src/visual_loop.ts')

  assert.equal(isVisualFile('app/dashboard.html'), true)
  assert.equal(isVisualFile('scripts/server.py'), false)
  const d = buildCompactUnifiedDiff('a\nb\nc\n', 'a\nB\nc\n', 'demo.html')
  assert.match(d, /-b\n\+B/)

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jepa-vis-test-'))
  const htmlFile = path.join(tmpDir, 'index.html')
  const newFile = path.join(tmpDir, 'new_card.html')
  const origHtml = '<html><head><style>.card{color:#fff;}</style></head><body><div class="card">OK</div></body></html>'
  fs.writeFileSync(htmlFile, origHtml, 'utf8')

  let imagineMode: 'degrade' | 'ambiguous' = 'degrade'
  let calibrateMode: 'continue' | 'rollback' = 'continue'
  const hits: string[] = []

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', c => chunks.push(c))
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>
      hits.push(req.url ?? '')
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/predict') {
        res.end(JSON.stringify({
          action: {},
          prediction: {},
          decision: { decision: 'allow', energy: 0.1, components: {}, reason: 'ok', suggested_probe: null, selected_action_id: 'a1', candidates: [] },
        }))
        return
      }
      if (req.url === '/imagine-visual') {
        assert.ok(typeof body.defect_prompt === 'string' && body.defect_prompt.length > 0)
        res.end(JSON.stringify(
          imagineMode === 'degrade'
            ? {
                ok: true, mode: 'zero_browser_true_jepa_imagination', model_version: 'v2.5_rollout_mpc',
                predicted_energy: 0.05, energy_delta: 0.08, predicted_goal_cosine: 0.25, predicted_defect_cosine: 0.30,
                latent_delta_norm: 3.1, patch_delta_peak: 16.4, patch_delta_mean: 4.2, hunks_used: 12,
                needs_browser_verify: false, verdict: 'IMAGINED_DEGRADATION', latency_ms: 42.1,
              }
            : {
                ok: true, mode: 'zero_browser_true_jepa_imagination', model_version: 'v2.5_rollout_mpc',
                predicted_energy: -0.02, energy_delta: 0.004, predicted_goal_cosine: 0.31, predicted_defect_cosine: 0.29,
                latent_delta_norm: 1.2, patch_delta_peak: 5.0, patch_delta_mean: 1.1, hunks_used: 1,
                needs_browser_verify: true, verdict: 'IMAGINED_OK', latency_ms: 35.0,
              },
        ))
        return
      }
      if (req.url === '/plan-visual') {
        res.end(JSON.stringify({
          ok: true, mode: 'zero_browser_spatial_latent_mpc', model_version: 'v2.5_rollout_mpc',
          horizon: 2, beam_width: 4, lambda_peak: body.lambda_peak ?? 0, n_candidates: 2,
          best_plan: {
            actions: ['polish_card', 'polish_top'], action_indices: [0, 1], total_cost: -0.14,
            final_energy: -0.06, step_energies: [-0.08, -0.06], step_peaks: [4.2, 3.1],
            step_goal_cos: [0.34, 0.35], step_defect_cos: [0.26, 0.29],
          },
          plans: [], latency_ms: 21.3,
        }))
        return
      }
      if (req.url === '/guard-visual') {
        res.end(JSON.stringify({
          ok: true, verdict: 'POOR_VISUAL', visual_score: 0.22, visual_risk: 0.78,
          prompt_alignment: 0.2, prompt_cosine: 0.12, visual_aesthetics: 0.2, visual_integrity: 0.15,
          visual_critiques: ['missing styles detected'], latency_ms: 910.0,
        }))
        return
      }
      if (req.url === '/calibrate') {
        res.end(JSON.stringify({
          surprise: calibrateMode === 'rollback'
            ? { action_id: 'a1', surprise_score: 0.9, surprise_type: 'BROKEN', recommended_action: 'rollback', discrepancies: ['syntax error'], lesson_learned: 'reverted' }
            : { action_id: 'a1', surprise_score: 0.05, surprise_type: 'NONE', recommended_action: 'continue', discrepancies: [], lesson_learned: null },
          memory_entry: null,
        }))
        return
      }
      res.statusCode = 404
      res.end('{}')
    })
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const addr = server.address() as { port: number }
  const serverUrl = `http://127.0.0.1:${addr.port}`

  try {
    // 1. Direct client.planVisual check
    const client = new JepaWorldModelClient({ baseUrl: serverUrl })
    const planned = await client.planVisual({
      currentImagePath: 'base.png',
      candidateDiffs: [{ name: 'polish_card', diff: '+.card{}' }, { name: 'polish_top', diff: '+.top{}' }],
      horizon: 2,
      beamWidth: 4,
      lambdaPeak: 0.002,
    })
    assert.equal(planned.model_version, 'v2.5_rollout_mpc')
    assert.deepEqual(planned.best_plan?.actions, ['polish_card', 'polish_top'])

    // 2. Plugin full Tier 0 -> Tier 1 -> Tier 2 -> Tier 3 atomic rollback
    const ctx = new MockCordisContext()
    apply(ctx, {
      serverUrl,
      snapshotDir: path.join(tmpDir, 'snaps'),
      allowedImageRoots: [tmpDir],
      renderBasePng: async (_fp, outPng) => {
        fs.mkdirSync(path.dirname(outPng), { recursive: true })
        fs.writeFileSync(outPng, Buffer.from('fake-png'))
        return true
      },
    })
    const { agent } = makeAgent()

    // Tier 1 blocks degrading edit BEFORE write
    imagineMode = 'degrade'
    const blockedPre = await ctx.runPreExecute({
      callId: 'v-1',
      name: 'write_file',
      arguments: { path: htmlFile, content: '<html><body>unstyled</body></html>' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(blockedPre.kind, 'deny')
    if (blockedPre.kind === 'deny') {
      assert.equal(blockedPre.info?.code, 'JEPA_VISUAL_DEGRADATION')
    }

    // Tier 1 flags ambiguous -> Tier 2 /guard-visual fails -> Tier 3 physically restores origHtml!
    imagineMode = 'ambiguous'
    const okPre = await ctx.runPreExecute({
      callId: 'v-2',
      name: 'write_file',
      arguments: { path: htmlFile, content: '<html><body>broken-after-write</body></html>' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(okPre.kind, 'allow')
    fs.writeFileSync(htmlFile, '<html><body>broken-after-write</body></html>', 'utf8')
    const tier2Post = await ctx.runPostExecute(
      { callId: 'v-2', name: 'write_file', arguments: { path: htmlFile, content: '<html><body>broken-after-write</body></html>' }, agent, signal: new AbortController().signal },
      { isError: false, content: [{ type: 'text', text: 'wrote file' }] },
    )
    assert.equal(tier2Post.kind, 'block')
    assert.equal(fs.readFileSync(htmlFile, 'utf8'), origHtml)

    // Physical rollback removes newly created file on surprise=rollback
    calibrateMode = 'rollback'
    await ctx.runPreExecute({
      callId: 'v-3',
      name: 'write_file',
      arguments: { path: newFile, content: '<html>new</html>' },
      agent,
      signal: new AbortController().signal,
    })
    fs.writeFileSync(newFile, '<html>new</html>', 'utf8')
    const rbNew = await ctx.runPostExecute(
      { callId: 'v-3', name: 'write_file', arguments: { path: newFile, content: '<html>new</html>' }, agent, signal: new AbortController().signal },
      { isError: true, content: [{ type: 'text', text: 'err' }] },
    )
    assert.equal(rbNew.kind, 'block')
    assert.equal(fs.existsSync(newFile), false)

    assert.ok(hits.includes('/plan-visual'))
    assert.ok(hits.includes('/imagine-visual'))
    assert.ok(hits.includes('/guard-visual'))
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true })
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('dsh-jepa-plugin client calls /guard-diff-v29 tri-expert router with & without dom_0', async () => {
  const { JepaWorldModelClient } = await import('../src/client.ts')
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', c => chunks.push(c))
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/guard-diff-v29' && Array.isArray(body.patches)) {
        const hasDom = Array.isArray(body.dom_0) && body.dom_0.length === 16
        res.end(
          JSON.stringify({
            ok: true,
            ranked: [
              {
                name: 'clean.patch', rank: 1, model_version: 'v2.9c_tri_expert_routed_plus_l1',
                expert_used: hasDom ? 'v2.9c_dom_calibrated' : 'v2.7c_short_single',
                has_dom: hasDom, n_files: 1, diff_len: 42,
                neural_risk_raw: 0.01, neural_risk: 0.06, temperature_applied: hasDom ? 2.5475 : 1.0,
                l1_penalty: 0, l1_flags: [], hard_block: false, combined_risk: 0.06,
                epi_std: 0.02, decision: 'allow', latency_ms: 12.1,
              },
              {
                name: 'broken.patch', rank: 2, model_version: 'v2.9c_tri_expert_routed_plus_l1',
                expert_used: hasDom ? 'v2.9c_dom_calibrated' : 'v2.8b_multihunk_6',
                has_dom: hasDom, n_files: 2, diff_len: 2200,
                neural_risk_raw: 0.99, neural_risk: 0.86, temperature_applied: hasDom ? 2.5475 : 1.0,
                l1_penalty: 0.55, l1_flags: ['silent_except'], hard_block: false, combined_risk: 0.86,
                epi_std: 0.04, decision: 'deny', latency_ms: 15.2,
              },
            ],
          }),
        )
        return
      }
      if (req.url === '/guard-diff-v29') {
        const hasDom = Array.isArray(body.dom_0) && body.dom_0.length === 16
        res.end(
          JSON.stringify({
            ok: true,
            name: body.name ?? 'diff',
            model_version: 'v2.9c_tri_expert_routed_plus_l1',
            expert_used: hasDom ? 'v2.9c_dom_calibrated' : 'v2.7c_short_single',
            has_dom: hasDom, n_files: 1, diff_len: String(body.diff ?? '').length,
            neural_risk_raw: hasDom ? 0.99 : 0.12,
            neural_risk: hasDom ? 0.86 : 0.12,
            temperature_applied: hasDom ? 2.5475 : 1.0,
            l1_penalty: 0, l1_flags: [], hard_block: false,
            combined_risk: hasDom ? 0.86 : 0.12,
            epi_std: 0.03, decision: hasDom ? 'deny' : 'allow', latency_ms: 11.4,
          }),
        )
        return
      }
      res.statusCode = 404
      res.end(JSON.stringify({ error: 'not found' }))
    })
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const addr = server.address() as { port: number }
  try {
    const client = new JepaWorldModelClient({ baseUrl: `http://127.0.0.1:${addr.port}` })
    const dom0 = new Array<number>(16).fill(0.1)

    const withDom = await client.guardDiffRouted({ diff: '--- a/index.html\n+++ b/index.html\n-ok\n+err', name: 'ui-edit', dom0 })
    assert.equal(withDom.expert_used, 'v2.9c_dom_calibrated')
    assert.equal(withDom.has_dom, true)
    assert.equal(withDom.temperature_applied, 2.5475)
    assert.equal(withDom.decision, 'deny')

    const noDom = await client.guardDiffRouted({ diff: '--- a/app.py\n+++ b/app.py\n-a=1\n+a=2', name: 'py-edit' })
    assert.equal(noDom.expert_used, 'v2.7c_short_single')
    assert.equal(noDom.has_dom, false)
    assert.equal(noDom.decision, 'allow')

    const ranked = await client.rankPatchesRouted([
      { name: 'broken.patch', diff: '- guard' },
      { name: 'clean.patch', diff: '+ guard' },
    ], dom0)
    assert.equal(ranked.ok, true)
    assert.equal(ranked.ranked[0].name, 'clean.patch')
    assert.equal(ranked.ranked[0].expert_used, 'v2.9c_dom_calibrated')
  } finally {
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('dsh-jepa-plugin client calls /world-v3/predict and /world-v3/plan', async () => {
  const { JepaWorldModelClient } = await import('../src/client.ts')
  const captured: Array<{ url: string; body: Record<string, unknown> }> = []
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', c => chunks.push(c))
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>
      captured.push({ url: req.url ?? '', body })
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/world-v3/predict' && Array.isArray(body.patches)) {
        res.end(JSON.stringify({
          ok: true,
          ranked: [
            {
              name: 'clean.patch', rank: 1, model_version: 'v3.0_omni_world_model',
              event_modality: 'dom', modalities_present: ['code', 'dom'],
              neural_risk: 0.02, combined_risk: 0.02, value_cur: 0.7, value_next: 0.85,
              epi_std: 0.03, pred_err: 0.1, event_temp: 1.0,
              l1_penalty: 0, l1_flags: [], hard_block: false, decision: 'allow', latency_ms: 18.2,
            },
            {
              name: 'bad.patch', rank: 2, model_version: 'v3.0_omni_world_model',
              event_modality: 'dom', modalities_present: ['code', 'dom'],
              neural_risk: 0.91, combined_risk: 0.91, value_cur: 0.7, value_next: 0.2,
              epi_std: 0.05, pred_err: 0.25, event_temp: 1.0,
              l1_penalty: 0.45, l1_flags: ['css_clip'], hard_block: false, decision: 'deny', latency_ms: 19.1,
            },
          ],
        }))
        return
      }
      if (req.url === '/world-v3/predict') {
        const hasAny = Boolean(body.diff || body.current_code || body.dom_0 || body.term_0 || body.current_image_path || body.current_image_base64 || body.vis_global)
        if (!hasAny) {
          res.end(JSON.stringify({ ok: true, skipped: true, reason: 'empty_inputs' }))
          return
        }
        res.end(JSON.stringify({
          ok: true, name: body.name ?? 'diff', model_version: 'v3.0_omni_world_model',
          checkpoint_version: 'v3.0c_dom_adapter',
          event_modality: 'dom', modalities_present: ['code', 'dom'],
          neural_risk: 0.04, combined_risk: 0.04, value_cur: 0.65, value_next: 0.82,
          epi_std: 0.02, pred_err: 0.09, event_temp: 1.0,
          l1_penalty: 0, l1_flags: [], hard_block: false, decision: 'allow', latency_ms: 17.4,
        }))
        return
      }
      if (req.url === '/world-v3/plan') {
        res.end(JSON.stringify({
          ok: true, mode: 'zero_browser_omni_v3_beam_mpc', model_version: 'v3.0_omni_world_model',
          checkpoint_version: 'v3.0c_dom_adapter',
          event_modality: 'dom', modalities_present: ['code', 'dom'],
          horizon: Number(body.horizon ?? 2), beam_width: Number(body.beam_width ?? 4),
          requested_horizon: Number(body.horizon ?? 2), requested_beam_width: Number(body.beam_width ?? 4),
          steps_planned: 2, incomplete: false, n_candidates: 3,
          best_plan: {
            actions: ['clean_border', 'clean_badge'], action_indices: [0, 1],
            steps_planned: 2, requested_horizon: Number(body.horizon ?? 2), effective_horizon: Number(body.horizon ?? 2), incomplete: false,
            plan_score: 0.81, final_value: 0.86, max_risk: 0.03, mean_risk: 0.02,
            step_risks: [0.01, 0.03], step_neural_risks: [0.01, 0.03],
            step_values: [0.80, 0.86], step_epis: [0.02, 0.03], l1_flags: [], any_hard_block: false,
          },
          plans: [], latency_ms: 28.5,
        }))
        return
      }
      res.statusCode = 404
      res.end(JSON.stringify({ error: 'not found' }))
    })
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const addr = server.address() as { port: number }
  try {
    const client = new JepaWorldModelClient({ baseUrl: `http://127.0.0.1:${addr.port}` })
    const dom0 = new Array<number>(20).fill(0.1)
    const currentCode = '--- a/ui.html\n+++ b/ui.html\n@@ -1 +1 @@\n-<h1>Old</h1>\n+<h1>Current</h1>'

    const single = await client.worldV3Predict({
      diff: '--- a/ui.html\n+++ b/ui.html\n-a\n+b',
      currentCode,
      name: 'ui',
      dom0,
      eventModality: 'dom',
    })
    assert.ok(!('skipped' in single && single.skipped))
    assert.equal(single.model_version, 'v3.0_omni_world_model')
    assert.equal(single.checkpoint_version, 'v3.0c_dom_adapter')
    assert.equal(single.event_modality, 'dom')
    assert.equal(single.decision, 'allow')
    assert.equal(captured[0].url, '/world-v3/predict')
    assert.equal(captured[0].body.name, 'ui')
    assert.equal(captured[0].body.current_code, currentCode)
    assert.equal(captured[0].body.diff, '--- a/ui.html\n+++ b/ui.html\n-a\n+b')
    assert.deepEqual(captured[0].body.dom_0, dom0)
    assert.equal(captured[0].body.event_modality, 'dom')

    const emptyRes = await client.worldV3Predict({ diff: '' })
    assert.equal(emptyRes.ok, true)
    assert.equal(emptyRes.skipped, true)

    const patchList = [
      { name: 'bad.patch', diff: '--- a/ui.html\n+++ b/ui.html\n+overflow:hidden;' },
      { name: 'clean.patch', diff: '--- a/ui.html\n+++ b/ui.html\n+padding:24px;' },
    ]
    const ranked = await client.worldV3RankPatches(patchList, { currentCode, dom0 })
    assert.equal(ranked.ok, true)
    assert.equal(ranked.ranked[0].name, 'clean.patch')
    assert.equal(ranked.ranked[0].rank, 1)
    assert.equal(captured[2].url, '/world-v3/predict')
    assert.deepEqual(captured[2].body.patches, patchList)
    assert.equal(captured[2].body.current_code, currentCode)
    assert.deepEqual(captured[2].body.dom_0, dom0)

    const candidateDiffs = [
      { name: 'clean_border', diff: '-1px\n+2px' },
      { name: 'clean_badge', diff: '-<h1>A</h1>\n+<h1>A LIVE</h1>' },
      { name: 'bad_clip', diff: '+max-height:22px;overflow:hidden;' },
    ]
    const plan = await client.worldV3Plan({
      candidateDiffs,
      currentCode,
      dom0,
      horizon: 2,
      beamWidth: 4,
      allowRepeat: false,
      topK: 3,
    })
    assert.equal(plan.mode, 'zero_browser_omni_v3_beam_mpc')
    assert.equal(plan.checkpoint_version, 'v3.0c_dom_adapter')
    assert.deepEqual(plan.best_plan?.actions, ['clean_border', 'clean_badge'])
    assert.equal(plan.best_plan?.any_hard_block, false)
    assert.equal(plan.incomplete, false)
    assert.equal(captured[3].url, '/world-v3/plan')
    assert.deepEqual(captured[3].body.candidate_diffs, candidateDiffs)
    assert.equal(captured[3].body.current_code, currentCode)
    assert.deepEqual(captured[3].body.dom_0, dom0)
    assert.equal(captured[3].body.horizon, 2)
    assert.equal(captured[3].body.beam_width, 4)
    assert.equal(captured[3].body.allow_repeat, false)
    assert.equal(captured[3].body.top_k, 3)

    const termNum = [0.25, 0.5, 1.0]
    const termActNum = [0.1, 0.9]
    await client.worldV3Predict({
      diff: 'pytest -q',
      name: 'term-step',
      term0: 'tests failed: 1',
      termNum,
      termActNum,
    })
    assert.deepEqual(captured[4].body.term_num, termNum)
    assert.deepEqual(captured[4].body.term_act_num, termActNum)

    await client.worldV3RankPatches(
      [{ name: 'cmd1', diff: 'pytest -q', term_act_num: termActNum }],
      { term0: 'failed', termNum },
    )
    assert.deepEqual(captured[5].body.term_num, termNum)
    assert.deepEqual((captured[5].body.patches as Array<Record<string, unknown>>)[0].term_act_num, termActNum)

    await client.worldV3Plan({
      candidateDiffs: [{ name: 'run_tests', diff: 'pytest -q', term_act_num: termActNum }],
      term0: 'failed',
      termNum,
      horizon: 2,
    })
    assert.deepEqual(captured[6].body.term_num, termNum)
    assert.deepEqual((captured[6].body.candidate_diffs as Array<Record<string, unknown>>)[0].term_act_num, termActNum)
  } finally {
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('dsh-jepa-plugin default V3.0c write gate routes code/UI, skips legacy patch guard, and isolates shell to P2', async () => {
  const fs = await import('node:fs')
  const os = await import('node:os')
  const path = await import('node:path')
  const { DecisionTelemetryCollector } = await import('../src/index.ts')

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jepa-v3-gate-'))
  const pyFile = path.join(tmpDir, 'service.py')
  const htmlFile = path.join(tmpDir, 'page.html')
  fs.writeFileSync(pyFile, 'def f(x):\n    return x\n', 'utf8')
  fs.writeFileSync(htmlFile, '<html><body><h1>OK</h1></body></html>', 'utf8')

  let v3Mode: 'allow' | 'ask' | 'deny' | 'ood' = 'allow'
  const seenPredictBodies: Array<Record<string, unknown>> = []
  const seenV3Bodies: Array<Record<string, unknown>> = []
  let guardVisualHits = 0
  let imagineVisualHits = 0

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', c => chunks.push(c))
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/predict') {
        seenPredictBodies.push(body)
        res.end(JSON.stringify({
          action: {},
          prediction: {},
          decision: { decision: 'allow', energy: 0.1, components: {}, reason: 'ok', suggested_probe: null, selected_action_id: 'a1', candidates: [] },
        }))
        return
      }
      if (req.url === '/world-v3/predict') {
        seenV3Bodies.push(body)
        const base = {
          ok: true,
          name: body.name ?? 'diff',
          model_version: 'v3.0_omni_world_model',
          checkpoint_version: 'v3.0c_dom_adapter',
          event_modality: body.event_modality ?? 'code',
          modalities_present: body.dom_0 ? ['dom'] : ['code'],
          value_cur: 0.5,
          value_next: 0.6,
          pred_err: 0.05,
          event_temp: 0.4356,
          l1_penalty: 0,
          l1_flags: [],
          hard_block: false,
          latency_ms: 14.2,
        }
        if (v3Mode === 'deny') {
          const isDom = (body.event_modality ?? 'code') === 'dom'
          res.end(JSON.stringify({
            ...base,
            neural_risk: 0.91,
            combined_risk: 0.91,
            epi_std: 0.03,
            l1_penalty: isDom ? 0.45 : 0,
            l1_flags: isDom ? ['css_clip'] : [],
            decision: 'deny',
          }))
        } else if (v3Mode === 'ask') {
          res.end(JSON.stringify({ ...base, neural_risk: 0.61, combined_risk: 0.61, epi_std: 0.04, l1_flags: ['silent_except'], decision: 'ask' }))
        } else if (v3Mode === 'ood') {
          res.end(JSON.stringify({ ...base, neural_risk: 0.22, combined_risk: 0.22, epi_std: 3.45, decision: 'allow' }))
        } else {
          res.end(JSON.stringify({ ...base, neural_risk: 0.08, combined_risk: 0.08, epi_std: 0.02, decision: 'allow' }))
        }
        return
      }
      if (req.url === '/imagine-visual') {
        imagineVisualHits += 1
        res.end(JSON.stringify({ ok: true, verdict: 'IMAGINED_OK', energy_delta: 0, needs_browser_verify: false, model_version: 'v2.5', latency_ms: 1 }))
        return
      }
      if (req.url === '/guard-visual') {
        guardVisualHits += 1
        res.end(JSON.stringify({
          ok: true, verdict: 'POOR_VISUAL', visual_score: 0.15, visual_risk: 0.85,
          prompt_alignment: 0.1, prompt_cosine: 0.1, visual_aesthetics: 0.1, visual_integrity: 0.1,
          visual_critiques: ['clipped container'], latency_ms: 20,
        }))
        return
      }
      if (req.url === '/calibrate') {
        res.end(JSON.stringify({
          surprise: { action_id: 'a1', surprise_score: 0.0, surprise_type: 'NONE', recommended_action: 'continue', discrepancies: [], lesson_learned: null },
          memory_entry: null,
        }))
        return
      }
      res.statusCode = 404
      res.end('{}')
    })
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const addr = server.address() as { port: number }
  const serverUrl = `http://127.0.0.1:${addr.port}`
  const collector = new DecisionTelemetryCollector()
  const dom0 = new Array<number>(20).fill(0.1)

  try {
    const ctx = new MockCordisContext()
    apply(ctx, {
      serverUrl,
      snapshotDir: path.join(tmpDir, 'snaps'),
      allowedImageRoots: [tmpDir],
      probeDom0: async () => dom0,
      onDecisionTelemetry: ev => collector.record(ev),
      renderBasePng: async (_fp, outPng) => {
        fs.mkdirSync(path.dirname(outPng), { recursive: true })
        fs.writeFileSync(outPng, Buffer.from('fake-png-bytes'))
        return true
      },
    })
    const { agent } = makeAgent()

    // 1. Code write: allow, skip_legacy_patch_guard=true sent to /predict
    v3Mode = 'allow'
    const pyAllow = await ctx.runPreExecute({
      callId: 'w-py-1',
      name: 'write_file',
      arguments: { path: pyFile, content: 'def f(x):\n    return x + 1\n' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(pyAllow.kind, 'allow')
    assert.equal(seenPredictBodies[0].skip_legacy_patch_guard, true)
    assert.equal(seenV3Bodies[0].event_modality, 'code')

    // 2. Code write: ask
    v3Mode = 'ask'
    const pyAsk = await ctx.runPreExecute({
      callId: 'w-py-2',
      name: 'write_file',
      arguments: { path: pyFile, content: 'def f(x):\n    try: return x\n    except: pass\n' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(pyAsk.kind, 'ask')

    // 3. Code write: deny cleans up snapshot and reports JEPA_WORLD_V3_DENIED
    v3Mode = 'deny'
    const pyDeny = await ctx.runPreExecute({
      callId: 'w-py-3',
      name: 'write_file',
      arguments: { path: pyFile, content: 'def f(x):\n    raise RuntimeError()\n' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(pyDeny.kind, 'deny')
    if (pyDeny.kind === 'deny') {
      assert.equal(pyDeny.info?.code, 'JEPA_WORLD_V3_DENIED')
    }

    // 4. Visual HTML write uses probeDom0 + currentImageBase64 (never currentImagePath)
    const htmlDeny = await ctx.runPreExecute({
      callId: 'w-html-1',
      name: 'write_file',
      arguments: { path: htmlFile, content: '<html><body style="max-height:20px;overflow:hidden">bad</body></html>' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(htmlDeny.kind, 'deny')
    const lastV3 = seenV3Bodies[seenV3Bodies.length - 1]
    assert.equal(lastV3.event_modality, 'dom')
    assert.deepEqual(lastV3.dom_0, dom0)
    assert.equal(typeof lastV3.current_image_base64, 'string')
    assert.equal(lastV3.current_image_path, undefined)
    assert.equal(imagineVisualHits, 0)

    // 5. Elevated epistemic uncertainty queues Tier-2 /guard-visual & rolls back on POOR_VISUAL
    v3Mode = 'ood'
    const origHtml = fs.readFileSync(htmlFile, 'utf8')
    const htmlOod = await ctx.runPreExecute({
      callId: 'w-html-2',
      name: 'write_file',
      arguments: { path: htmlFile, content: '<html><body>ood-edit</body></html>' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(htmlOod.kind, 'allow')
    fs.writeFileSync(htmlFile, '<html><body>ood-edit</body></html>', 'utf8')
    const postVerify = await ctx.runPostExecute(
      { callId: 'w-html-2', name: 'write_file', arguments: { path: htmlFile, content: '<html><body>ood-edit</body></html>' }, agent, signal: new AbortController().signal },
      { isError: false, content: [{ type: 'text', text: 'wrote' }] },
    )
    assert.equal(postVerify.kind, 'block')
    assert.equal(guardVisualHits, 1)
    assert.equal(fs.readFileSync(htmlFile, 'utf8'), origHtml)

    // 6. Shell command bypasses /world-v3/predict completely
    const v3CountBeforeShell = seenV3Bodies.length
    const shellDec = await ctx.runPreExecute({
      callId: 's-1',
      name: 'pwsh',
      arguments: { command: 'python -m unittest' },
      agent,
      signal: new AbortController().signal,
    })
    assert.equal(shellDec.kind, 'allow')
    assert.equal(seenV3Bodies.length, v3CountBeforeShell)
    assert.equal(seenPredictBodies[seenPredictBodies.length - 1].skip_legacy_patch_guard, undefined)

    const snap = collector.snapshot()
    assert.equal(snap.v3Evaluated, 5)
    assert.equal(snap.v3Denied, 2)
    assert.equal(snap.v3Asked, 1)
    assert.equal(snap.v3Allowed, 2)
    assert.equal(snap.v3OodFlagged, 1)
    assert.equal(snap.shellBypassedToP2, 1)
    assert.equal(snap.p95LatencyMs, 14.2)
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true })
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('dsh-jepa-plugin rankAndSelectPatchWithV3, planSequenceWithV3, and Bearer authToken headers', async () => {
  const { JepaWorldModelClient, planSequenceWithV3, rankAndSelectPatchWithV3 } = await import('../src/index.ts')
  const authHeaders: string[] = []
  let rankMode: 'mixed' | 'all_blocked' = 'mixed'
  let planMode: 'ok' | 'incomplete' = 'ok'

  const server = http.createServer((req, res) => {
    authHeaders.push(String(req.headers.authorization ?? ''))
    const chunks: Buffer[] = []
    req.on('data', c => chunks.push(c))
    req.on('end', () => {
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/health') {
        res.end(JSON.stringify({ status: 'ok', rtx4060_guard: { v30_checkpoint: 'v3.0c_dom_adapter' } }))
        return
      }
      if (req.url === '/world-v3/predict') {
        if (rankMode === 'all_blocked') {
          res.end(JSON.stringify({
            ok: true,
            ranked: [
              {
                name: 'bad1', rank: 1, model_version: 'v3.0_omni_world_model', checkpoint_version: 'v3.0c_dom_adapter',
                event_modality: 'code', modalities_present: ['code'], neural_risk: 0.9, combined_risk: 0.9,
                value_cur: 0.5, value_next: 0.2, epi_std: 0.05, pred_err: 0.1, event_temp: 1.0,
                l1_penalty: 0.9, l1_flags: ['syntax_break'], hard_block: true, decision: 'deny', latency_ms: 10,
              },
            ],
          }))
          return
        }
        res.end(JSON.stringify({
          ok: true,
          ranked: [
            {
              name: 'blocked_first', rank: 1, model_version: 'v3.0_omni_world_model', checkpoint_version: 'v3.0c_dom_adapter',
              event_modality: 'code', modalities_present: ['code'], neural_risk: 0.1, combined_risk: 0.95,
              value_cur: 0.5, value_next: 0.4, epi_std: 0.02, pred_err: 0.1, event_temp: 1.0,
              l1_penalty: 0.95, l1_flags: ['hard_contract'], hard_block: true, decision: 'deny', latency_ms: 10,
            },
            {
              name: 'safe_second', rank: 2, model_version: 'v3.0_omni_world_model', checkpoint_version: 'v3.0c_dom_adapter',
              event_modality: 'code', modalities_present: ['code'], neural_risk: 0.12, combined_risk: 0.12,
              value_cur: 0.5, value_next: 0.7, epi_std: 0.04, pred_err: 0.05, event_temp: 1.0,
              l1_penalty: 0, l1_flags: [], hard_block: false, decision: 'allow', latency_ms: 11,
            },
          ],
        }))
        return
      }
      if (req.url === '/world-v3/plan') {
        res.end(JSON.stringify({
          ok: true, mode: 'zero_browser_omni_v3_beam_mpc', model_version: 'v3.0_omni_world_model',
          checkpoint_version: 'v3.0c_dom_adapter', event_modality: 'dom', modalities_present: ['dom'],
          horizon: 2, beam_width: 4, requested_horizon: 2, requested_beam_width: 4,
          steps_planned: planMode === 'ok' ? 2 : 1, incomplete: planMode !== 'ok', n_candidates: 2,
          best_plan: {
            actions: planMode === 'ok' ? ['a', 'b'] : ['a'], action_indices: planMode === 'ok' ? [0, 1] : [0],
            steps_planned: planMode === 'ok' ? 2 : 1, requested_horizon: 2, effective_horizon: 2,
            incomplete: planMode !== 'ok', plan_score: 0.3, final_value: 0.7,
            max_risk: 0.05, mean_risk: 0.04, step_risks: [0.03, 0.05], step_neural_risks: [0.03, 0.05],
            step_values: [0.6, 0.7], step_epis: [0.02, 0.03], l1_flags: [], any_hard_block: false,
          },
          plans: [], latency_ms: 18,
        }))
        return
      }
      res.statusCode = 404
      res.end('{}')
    })
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const addr = server.address() as { port: number }
  try {
    const client = new JepaWorldModelClient({
      baseUrl: `http://127.0.0.1:${addr.port}`,
      authToken: 'test-secret-token',
    })
    await client.health()

    rankMode = 'mixed'
    const sel = await rankAndSelectPatchWithV3(client, [
      { name: 'blocked_first', diff: '-x\n+y' },
      { name: 'safe_second', diff: '-x\n+x' },
    ])
    assert.equal(sel.allBlocked, false)
    assert.equal(sel.selected?.name, 'safe_second')
    assert.equal(sel.rejected.length, 1)

    rankMode = 'all_blocked'
    const selBlocked = await rankAndSelectPatchWithV3(client, [{ name: 'bad1', diff: '-x' }])
    assert.equal(selBlocked.allBlocked, true)
    assert.equal(selBlocked.selected, null)
    assert.equal(selBlocked.needsVerification, true)

    planMode = 'ok'
    const planOk = await planSequenceWithV3(client, [{ name: 'a', diff: '+a' }, { name: 'b', diff: '+b' }])
    assert.equal(planOk.approved, true)
    assert.equal(planOk.needsVerification, false)

    planMode = 'incomplete'
    const planInc = await planSequenceWithV3(client, [{ name: 'a', diff: '+a' }])
    assert.equal(planInc.approved, false)
    assert.equal(planInc.needsVerification, true)

    assert.ok(authHeaders.length >= 5)
    assert.ok(authHeaders.every(h => h === 'Bearer test-secret-token'))
  } finally {
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('dsh-jepa-plugin Sourcery hardening: closed mode, dual-gate fallback, oversized PNG, telemetry isolation, allowed roots, timeout, ask cleanup, concurrent rollback, and thresholds', async () => {
  const fs = await import('node:fs')
  const os = await import('node:os')
  const path = await import('node:path')
  const {
    DecisionTelemetryCollector,
    evaluateWorldV3WriteDecision,
    planSequenceWithV3,
    JepaWorldModelClient,
  } = await import('../src/index.ts')

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jepa-hardening-'))
  const outsideDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jepa-outside-'))
  const pyFile = path.join(tmpDir, 'app.py')
  const htmlFile = path.join(tmpDir, 'view.html')
  const outsideHtml = path.join(outsideDir, 'secret.html')
  const snapDir = path.join(tmpDir, 'snaps')
  const origHtml = '<html><body>initial</body></html>'
  fs.writeFileSync(pyFile, 'def f():\n    return 1\n', 'utf8')
  fs.writeFileSync(htmlFile, origHtml, 'utf8')
  fs.writeFileSync(outsideHtml, '<html><body>outside</body></html>', 'utf8')

  let v3Mode: 'error' | 'skipped' | 'deny' | 'ask' | 'allow_ood' = 'error'
  let guardDiffBlocked = true
  const cancelledIds: string[] = []
  const seenPredictPayloads: Array<Record<string, unknown>> = []
  const seenV3Payloads: Array<Record<string, unknown>> = []
  let guardDiffHits = 0
  let renderCalls = 0
  let pngSizeBytes = 64

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', c => chunks.push(c))
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/predict') {
        seenPredictPayloads.push(body)
        res.end(JSON.stringify({
          action: {}, prediction: {},
          decision: { decision: 'allow', energy: 0.1, components: {}, reason: 'ok', suggested_probe: null, selected_action_id: 'a', candidates: [] },
        }))
        return
      }
      if (req.url === '/cancel-prediction') {
        cancelledIds.push(String(body.action_id ?? ''))
        res.end(JSON.stringify({ ok: true, cancelled: true, action_id: body.action_id }))
        return
      }
      if (req.url === '/guard-diff') {
        guardDiffHits += 1
        res.end(JSON.stringify({
          ok: true, name: body.name ?? 'diff', verdict: guardDiffBlocked ? 'HIGH_RISK' : 'SAFE',
          regression_risk: guardDiffBlocked ? 0.92 : 0.05, struct_risk: 0.1, semantic_1tok_risk: 0.1,
          latent_delta_norm: 1.0, language: 'python', files: ['app.py'], added: 1, deleted: 1,
          structural_flags: guardDiffBlocked ? ['silent_except'] : [], latency_ms: 5, blocked: guardDiffBlocked,
        }))
        return
      }
      if (req.url === '/world-v3/predict') {
        seenV3Payloads.push(body)
        if (v3Mode === 'error') {
          res.statusCode = 500
          res.end(JSON.stringify({ error: 'v3 down' }))
          return
        }
        if (v3Mode === 'skipped') {
          res.end(JSON.stringify({ ok: true, skipped: true, reason: 'empty_inputs' }))
          return
        }
        const base = {
          ok: true, name: body.name ?? 'diff', model_version: 'v3.0_omni_world_model',
          checkpoint_version: 'v3.0c_dom_adapter', event_modality: body.event_modality ?? 'code',
          modalities_present: ['code'], value_cur: 0.5, value_next: 0.5, pred_err: 0.1,
          event_temp: 1.0, l1_penalty: 0, l1_flags: [], hard_block: false, latency_ms: 8.5,
        }
        if (v3Mode === 'deny') {
          res.end(JSON.stringify({ ...base, neural_risk: 0.9, combined_risk: 0.9, epi_std: 1.5, decision: 'deny' }))
        } else if (v3Mode === 'ask') {
          res.end(JSON.stringify({ ...base, neural_risk: 0.6, combined_risk: 0.6, epi_std: 1.5, decision: 'ask' }))
        } else {
          res.end(JSON.stringify({ ...base, neural_risk: 0.1, combined_risk: 0.1, epi_std: 3.6, decision: 'allow' }))
        }
        return
      }
      if (req.url === '/guard-visual') {
        res.end(JSON.stringify({
          ok: true, verdict: 'POOR_VISUAL', visual_score: 0.1, visual_risk: 0.9,
          prompt_alignment: 0.1, prompt_cosine: 0.1, visual_aesthetics: 0.1, visual_integrity: 0.1,
          visual_critiques: ['broken'], latency_ms: 10,
        }))
        return
      }
      if (req.url === '/calibrate') {
        res.end(JSON.stringify({
          surprise: { action_id: body.action_id, surprise_score: 0.0, surprise_type: 'NONE', recommended_action: 'continue', discrepancies: [], lesson_learned: null },
          memory_entry: null,
        }))
        return
      }
      if (req.url === '/world-v3/plan') {
        res.end(JSON.stringify({
          ok: true, mode: 'zero_browser_omni_v3_beam_mpc', model_version: 'v3.0_omni_world_model',
          checkpoint_version: 'v3.0c_dom_adapter', event_modality: 'dom', modalities_present: ['dom'],
          horizon: 2, beam_width: 4, requested_horizon: 2, requested_beam_width: 4,
          steps_planned: 2, incomplete: false, n_candidates: 2,
          best_plan: {
            actions: ['a', 'b'], action_indices: [0, 1], steps_planned: 2, requested_horizon: 2,
            effective_horizon: 2, incomplete: false, plan_score: 0.1, final_value: 0.8,
            max_risk: 0.1, mean_risk: 0.08, step_risks: [0.05, 0.1], step_neural_risks: [0.05, 0.1],
            step_values: [0.7, 0.8], step_epis: [1.5, 1.6], l1_flags: ['silent_except'], any_hard_block: false,
          },
          plans: [], latency_ms: 12,
        }))
        return
      }
      res.statusCode = 404
      res.end('{}')
    })
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const addr = server.address() as { port: number }
  const serverUrl = `http://127.0.0.1:${addr.port}`
  const { agent } = makeAgent()

  try {
    // 1. failMode='closed' denies on V3 failure even when worldV3FallbackToLegacyVisual=true & cancels prediction
    const ctxClosed = new MockCordisContext()
    apply(ctxClosed, {
      serverUrl, failMode: 'closed', worldV3FallbackToLegacyVisual: true,
      snapshotDir: snapDir, allowedImageRoots: [tmpDir],
      renderBasePng: async (_fp, out) => { fs.mkdirSync(path.dirname(out), { recursive: true }); fs.writeFileSync(out, Buffer.alloc(64, 1)); return true },
    })
    v3Mode = 'error'
    const closedPy = await ctxClosed.runPreExecute({
      callId: 'closed-py', name: 'write_file', arguments: { path: pyFile, content: 'def f():\n    return 2\n' },
      agent, signal: new AbortController().signal,
    })
    assert.equal(closedPy.kind, 'deny')
    if (closedPy.kind === 'deny') assert.equal(closedPy.info?.code, 'JEPA_UNAVAILABLE')
    assert.ok(cancelledIds.includes('closed-py'))

    // 2. Empty diff does NOT send skip_legacy_patch_guard=true; V3 skipped falls back to /guard-diff
    const ctxFallback = new MockCordisContext()
    apply(ctxFallback, { serverUrl, failMode: 'open', snapshotDir: snapDir, allowedImageRoots: [tmpDir] })
    await ctxFallback.runPreExecute({
      callId: 'empty-diff', name: 'write_file', arguments: { path: pyFile },
      agent, signal: new AbortController().signal,
    })
    assert.equal(seenPredictPayloads[seenPredictPayloads.length - 1].skip_legacy_patch_guard, undefined)

    v3Mode = 'skipped'
    guardDiffBlocked = true
    const fbDeny = await ctxFallback.runPreExecute({
      callId: 'skip-fb', name: 'write_file', arguments: { path: pyFile, content: 'def f():\n    return 3\n' },
      agent, signal: new AbortController().signal,
    })
    assert.equal(fbDeny.kind, 'deny')
    if (fbDeny.kind === 'deny') assert.equal(fbDeny.info?.code, 'JEPA_LEGACY_GUARD_DENIED')
    assert.ok(guardDiffHits >= 1)
    assert.ok(cancelledIds.includes('skip-fb'))

    // 3. Telemetry callback throwing cannot turn V3 deny/ask into allow
    const ctxThrowTel = new MockCordisContext()
    apply(ctxThrowTel, {
      serverUrl, failMode: 'open', snapshotDir: snapDir, allowedImageRoots: [tmpDir],
      onDecisionTelemetry: () => { throw new Error('telemetry boom') },
    })
    v3Mode = 'deny'
    const denyDespiteTel = await ctxThrowTel.runPreExecute({
      callId: 'tel-deny', name: 'write_file', arguments: { path: pyFile, content: 'def f():\n    return 4\n' },
      agent, signal: new AbortController().signal,
    })
    assert.equal(denyDespiteTel.kind, 'deny')
    assert.ok(cancelledIds.includes('tel-deny'))

    // 4. Visual file outside allowedImageRoots is NOT rendered or uploaded; oversized PNG is omitted; stuck probeDom0 times out
    const ctxGuards = new MockCordisContext()
    apply(ctxGuards, {
      serverUrl, failMode: 'open', snapshotDir: snapDir, allowedImageRoots: [tmpDir],
      domProbeTimeoutMs: 50,
      probeDom0: () => new Promise(() => {}), // never settles
      renderBasePng: async (_fp, out) => {
        renderCalls += 1
        fs.mkdirSync(path.dirname(out), { recursive: true })
        fs.writeFileSync(out, Buffer.alloc(pngSizeBytes, 7))
        return true
      },
    })
    v3Mode = 'allow_ood'
    const beforeOutRenders = renderCalls
    await ctxGuards.runPreExecute({
      callId: 'outside-vis', name: 'write_file', arguments: { path: outsideHtml, content: '<html><body>x</body></html>' },
      agent, signal: new AbortController().signal,
    })
    assert.equal(renderCalls, beforeOutRenders)
    assert.equal(seenV3Payloads[seenV3Payloads.length - 1].current_image_base64, undefined)

    pngSizeBytes = 1_500_000 // > 1.2 MB inline cap
    const t0 = Date.now()
    await ctxGuards.runPreExecute({
      callId: 'big-png', name: 'write_file', arguments: { path: htmlFile, content: '<html><body>big</body></html>' },
      agent, signal: new AbortController().signal,
    })
    assert.ok(Date.now() - t0 < 2000)
    assert.equal(seenV3Payloads[seenV3Payloads.length - 1].current_image_base64, undefined)

    // 5. Ask discards snapshot, cancels prediction, and leaves no stale pendingVisualVerify
    v3Mode = 'ask'
    const askDec = await ctxGuards.runPreExecute({
      callId: 'ask-vis', name: 'write_file', arguments: { path: htmlFile, content: '<html><body>asked</body></html>' },
      agent, signal: new AbortController().signal,
    })
    assert.equal(askDec.kind, 'ask')
    assert.ok(cancelledIds.includes('ask-vis'))
    const postAsk = await ctxGuards.runPostExecute(
      { callId: 'ask-vis', name: 'write_file', arguments: { path: htmlFile, content: '<html><body>asked</body></html>' }, agent, signal: new AbortController().signal },
      { isError: false, content: [{ type: 'text', text: 'noop' }] },
    )
    assert.equal(postAsk.kind, 'accept')

    // 6. Concurrent writes to the same visual file: superseded earlier call must NOT roll back newer write
    const ctxConc = new MockCordisContext()
    apply(ctxConc, {
      serverUrl, failMode: 'open', snapshotDir: snapDir, allowedImageRoots: [tmpDir],
      renderBasePng: async (_fp, out) => { fs.mkdirSync(path.dirname(out), { recursive: true }); fs.writeFileSync(out, Buffer.alloc(32, 2)); return true },
    })
    v3Mode = 'allow_ood'
    await ctxConc.runPreExecute({
      callId: 'conc-1', name: 'write_file', arguments: { path: htmlFile, content: '<html><body>v1</body></html>' },
      agent, signal: new AbortController().signal,
    })
    await ctxConc.runPreExecute({
      callId: 'conc-2', name: 'write_file', arguments: { path: htmlFile, content: '<html><body>v2</body></html>' },
      agent, signal: new AbortController().signal,
    })
    fs.writeFileSync(htmlFile, '<html><body>v2</body></html>', 'utf8')
    await ctxConc.runPostExecute(
      { callId: 'conc-1', name: 'write_file', arguments: { path: htmlFile, content: '<html><body>v2</body></html>' }, agent, signal: new AbortController().signal },
      { isError: false, content: [{ type: 'text', text: 'done' }] },
    )
    assert.equal(fs.readFileSync(htmlFile, 'utf8'), '<html><body>v2</body></html>')

    // 7. Threshold loosening, planner soft L1 flags, and OOD telemetry counting
    const evalLoosened = evaluateWorldV3WriteDecision(
      {
        name: 'x', model_version: 'v3.0_omni_world_model', checkpoint_version: 'v3.0c_dom_adapter',
        event_modality: 'code', modalities_present: ['code'], neural_risk: 0.78, combined_risk: 0.78,
        value_cur: 0.5, value_next: 0.4, epi_std: 1.5, pred_err: 0.1, event_temp: 1.0,
        l1_penalty: 0, l1_flags: [], hard_block: false, decision: 'deny', latency_ms: 5,
      },
      { blockThreshold: 0.9, askThreshold: 0.85, oodEpiThreshold: 3.0, isVisual: true },
    )
    assert.equal(evalLoosened.action, 'allow')

    // Default domNeuralOnlyPolicy='ask_verify' downgrades unflagged neural-only DOM denies to ask+verify
    const unflaggedDomDeny = {
      name: 'ui-feat', model_version: 'v3.0_omni_world_model', checkpoint_version: 'v3.0e_dom_fp_fix',
      event_modality: 'dom', modalities_present: ['code', 'dom'], neural_risk: 0.95, combined_risk: 0.95,
      value_cur: 0.5, value_next: 0.4, epi_std: 1.8, pred_err: 0.1, event_temp: 1.0,
      l1_penalty: 0, l1_flags: [], hard_block: false, decision: 'deny' as const, latency_ms: 12,
    }
    const defaultEscalated = evaluateWorldV3WriteDecision(unflaggedDomDeny)
    assert.equal(defaultEscalated.action, 'ask')
    assert.equal(defaultEscalated.needsPostVerify, true)
    assert.equal(evaluateWorldV3WriteDecision(unflaggedDomDeny, { domNeuralOnlyPolicy: 'deny' }).action, 'deny')
    const escalated = evaluateWorldV3WriteDecision(unflaggedDomDeny, { domNeuralOnlyPolicy: 'ask_verify' })
    assert.equal(escalated.action, 'ask')
    assert.equal(escalated.needsPostVerify, true)
    assert.equal(
      evaluateWorldV3WriteDecision({ ...unflaggedDomDeny, l1_flags: ['css_clip'] }).action,
      'deny',
    )
    assert.equal(
      evaluateWorldV3WriteDecision({ ...unflaggedDomDeny, hard_block: true }).action,
      'deny',
    )

    const tc = new DecisionTelemetryCollector()
    tc.record({ kind: 'v3_write', action: 'ask', toolName: 'write_file', needsPostVerify: true, oodFlagged: false, latencyMs: 10 })
    assert.equal(tc.snapshot().v3OodFlagged, 0)
    tc.record({ kind: 'v3_write', action: 'allow', toolName: 'write_file', needsPostVerify: true, oodFlagged: true, latencyMs: 12 })
    assert.equal(tc.snapshot().v3OodFlagged, 1)

    const jClient = new JepaWorldModelClient({ baseUrl: serverUrl })
    const flaggedPlan = await planSequenceWithV3(jClient, [{ name: 'a', diff: '+a' }, { name: 'b', diff: '+b' }])
    assert.equal(flaggedPlan.approved, false)
    assert.equal(flaggedPlan.needsVerification, true)
    assert.match(flaggedPlan.reason, /silent_except/)
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true })
    fs.rmSync(outsideDir, { recursive: true, force: true })
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('dsh-jepa-plugin V3.6 autoReadCurrentCode, specText forwarding, and attribution repair directives', async () => {
  const fs = await import('node:fs')
  const os = await import('node:os')
  const path = await import('node:path')
  const { apply } = await import('../src/index.ts')
  const { JepaWorldModelClient } = await import('../src/client.ts')
  const { evaluateWorldV3WriteDecision, rankAndSelectPatchWithV3, planSequenceWithV3 } = await import('../src/v3_decision.ts')

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jepa-v36-plugin-'))
  const pyFile = path.join(tmpDir, 'service.py')
  fs.writeFileSync(pyFile, 'def compute(x: int) -> int:\n    raise NotImplementedError\n', 'utf8')

  const seenBodies: Array<{ url: string; body: Record<string, unknown> }> = []
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', c => chunks.push(c))
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>
      seenBodies.push({ url: req.url ?? '', body })
      res.setHeader('Content-Type', 'application/json')
      if (req.url === '/predict') {
        res.end(JSON.stringify({ ok: true, decision: { decision: 'allow', reason: 'ok' } }))
        return
      }
      if (req.url === '/world-v3/predict' && Array.isArray(body.patches)) {
        const blockedCase = body.spec_text === 'Spec B'
        res.end(JSON.stringify({
          ok: true,
          ranked: [{
            name: 'p1', rank: 1, model_version: 'v3.0_omni_world_model',
            checkpoint_version: 'v3.5_spec_contract_aware',
            event_modality: 'code', modalities_present: ['code'],
            neural_risk: 0.1, combined_risk: 0.1, value_cur: 0.5, value_next: 0.7,
            epi_std: 0.2, pred_err: 0.1, event_temp: 1.0,
            l1_penalty: 0, l1_flags: [], hard_block: false, decision: 'allow', latency_ms: 9,
            ...(blockedCase ? {
              attribution: {
                n_violations: 1, n_critical: 0, severity: 'high', attribution_risk: 0.76,
                attributed_combined_risk: 0.76, attributed_decision: 'deny',
                violation_codes: ['SPEC_MISSING_ERROR_GUARD'],
                violated_items: { spec_missing_exceptions: ['ValueError'] },
                violations: [{
                  code: 'SPEC_MISSING_ERROR_GUARD', severity: 'high',
                  targets: ['ValueError'], directive: 'Add explicit ValueError guard.',
                }],
                repair_directives: ['Add explicit ValueError guard.'],
                repair_prompt: '- [SPEC_MISSING_ERROR_GUARD] Add explicit ValueError guard.',
              },
            } : {}),
          }],
        }))
        return
      }
      if (req.url === '/world-v3/predict') {
        res.end(JSON.stringify({
          ok: true,
          name: body.name ?? 'diff',
          model_version: 'v3.0_omni_world_model',
          checkpoint_version: 'v3.5_spec_contract_aware',
          event_modality: 'code', modalities_present: ['code'],
          neural_risk: 0.22, combined_risk: 0.22, value_cur: 0.5, value_next: 0.4,
          epi_std: 0.5, pred_err: 0.1, event_temp: 1.0,
          l1_penalty: 0, l1_flags: [], hard_block: false, decision: 'allow',
          attribution: {
            n_violations: 1, n_critical: 0, severity: 'high', attribution_risk: 0.76,
            attributed_combined_risk: 0.76, attributed_decision: 'deny',
            violation_codes: ['SPEC_MISSING_ERROR_GUARD'],
            violated_items: { spec_missing_exceptions: ['ValueError'] },
            violations: [{
              code: 'SPEC_MISSING_ERROR_GUARD', severity: 'high',
              targets: ['ValueError'], directive: 'Add explicit ValueError guard.',
            }],
            repair_directives: ['Add explicit ValueError guard.'],
            repair_prompt: '- [SPEC_MISSING_ERROR_GUARD] Add explicit ValueError guard.',
          },
          latency_ms: 10,
        }))
        return
      }
      if (req.url === '/world-v3/plan') {
        res.end(JSON.stringify({
          ok: true, mode: 'zero_browser_omni_v3_beam_mpc',
          model_version: 'v3.0_omni_world_model', checkpoint_version: 'v3.5_spec_contract_aware',
          event_modality: 'code', modalities_present: ['code'],
          horizon: 2, beam_width: 4, n_candidates: 2, incomplete: false,
          best_plan: {
            actions: ['a', 'b'], action_indices: [0, 1], plan_score: 0.7, final_value: 0.8,
            max_risk: 0.1, mean_risk: 0.08, step_risks: [0.1, 0.06], step_neural_risks: [0.1, 0.06],
            step_values: [0.7, 0.8], step_epis: [0.2, 0.2], l1_flags: [], any_hard_block: false,
          },
          plans: [], latency_ms: 12,
        }))
        return
      }
      if (req.url === '/cancel-prediction') {
        res.end(JSON.stringify({ ok: true }))
        return
      }
      res.statusCode = 404
      res.end(JSON.stringify({ error: 'not found' }))
    })
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const serverUrl = `http://127.0.0.1:${(server.address() as { port: number }).port}`

  try {
    const handlers = new Map<string, (...args: any[]) => any>()
    apply(
      {
        workingDirectory: { get: () => tmpDir },
        on: (ev, fn) => { handlers.set(ev, fn); return () => handlers.delete(ev) },
      },
      {
        serverUrl,
        defaultSpecText: 'Raise `ValueError` on negative x.',
        autoReadCurrentCode: true,
        enablePhysicalRollback: false,
      },
    )

    const pre = handlers.get('tools/pre-execute')!
    await pre(
      {
        callId: 'c-v36-1',
        name: 'write_file',
        agent: { session: { id: 's-v36' }, inject() {}, steer() {} },
        arguments: { path: 'service.py', content: 'def compute(x: int) -> int:\n    return x * 2\n' },
        signal: new AbortController().signal,
      },
      async () => ({ kind: 'allow' }),
    )

    const wp = seenBodies.find(x => x.url === '/world-v3/predict')!
    assert.ok(String(wp.body.current_code ?? '').includes('=== FILE: service.py ==='))
    assert.equal(wp.body.spec_text, 'Raise `ValueError` on negative x.')

    // Verify evaluation with useAttributionGate=true escalates risk & appends repair directive
    const samplePred = {
      name: 'service.py', model_version: 'v3.0_omni_world_model', checkpoint_version: 'v3.5_spec_contract_aware',
      event_modality: 'code', modalities_present: ['code'],
      neural_risk: 0.22, combined_risk: 0.22, value_cur: 0.5, value_next: 0.4,
      epi_std: 0.5, pred_err: 0.1, event_temp: 1.0,
      l1_penalty: 0, l1_flags: [], hard_block: false, decision: 'allow' as const,
      attribution: {
        n_violations: 1, n_critical: 1, severity: 'critical', attribution_risk: 0.88,
        attributed_combined_risk: 0.88, attributed_decision: 'deny' as const,
        violation_codes: ['SPEC_UNFULFILLED_STUB'],
        violated_items: { spec_stub: true },
        violations: [{ code: 'SPEC_UNFULFILLED_STUB', severity: 'critical', targets: ['NotImplementedError'], directive: 'Replace NotImplementedError stub.' }],
        repair_directives: ['Replace NotImplementedError stub.'],
        repair_prompt: '- [SPEC_UNFULFILLED_STUB] Replace NotImplementedError stub.',
      },
      latency_ms: 10,
    }
    const baseEval = evaluateWorldV3WriteDecision(samplePred)
    assert.equal(baseEval.action, 'allow')
    const attrEval = evaluateWorldV3WriteDecision(samplePred, { useAttributionGate: true })
    assert.equal(attrEval.action, 'deny')
    assert.deepEqual(attrEval.violationCodes, ['SPEC_UNFULFILLED_STUB'])
    assert.deepEqual(attrEval.repairDirectives, ['Replace NotImplementedError stub.'])
    assert.match(attrEval.reason, /Replace NotImplementedError stub\./)

    const client = new JepaWorldModelClient({ baseUrl: serverUrl })
    await rankAndSelectPatchWithV3(client, [{ name: 'p1', diff: '+x' }], { specText: 'Spec R' })
    assert.equal(seenBodies.at(-1)?.body.spec_text, 'Spec R')
    await planSequenceWithV3(client, [{ name: 'a', diff: '+a' }, { name: 'b', diff: '+b' }], { specText: 'Spec P' })
    assert.equal(seenBodies.at(-1)?.body.spec_text, 'Spec P')

    // P1-1: >96 KB currentCode is skipped (never triggers server 100 KB 400) & >96 KB specText is capped
    const hugeFile = path.join(tmpDir, 'huge.py')
    fs.writeFileSync(hugeFile, 'x = 1\n'.repeat(18_000), 'utf8')
    seenBodies.length = 0
    const telemetryEvents: Array<Record<string, unknown>> = []
    const handlersCap = new Map<string, (...args: any[]) => any>()
    apply(
      {
        workingDirectory: { get: () => tmpDir },
        on: (ev, fn) => { handlersCap.set(ev, fn); return () => handlersCap.delete(ev) },
      },
      {
        serverUrl,
        defaultSpecText: 'S'.repeat(105_000),
        autoReadCurrentCode: true,
        useAttributionGate: true,
        enablePhysicalRollback: false,
        onDecisionTelemetry: ev => telemetryEvents.push(ev as unknown as Record<string, unknown>),
      },
    )
    const preCap = handlersCap.get('tools/pre-execute')!
    const capRes = await preCap(
      {
        callId: 'c-v36-cap',
        name: 'write_file',
        agent: { session: { id: 's-v36-cap' }, inject() {}, steer() {} },
        arguments: { path: 'huge.py', content: 'x = 2\n' },
        signal: new AbortController().signal,
      },
      async () => ({ kind: 'allow' }),
    )
    const wpCap = seenBodies.find(x => x.url === '/world-v3/predict')!
    assert.equal(wpCap.body.current_code, undefined)
    assert.equal(String(wpCap.body.spec_text ?? '').length, 96_000)
    // P2-1: config.useAttributionGate=true escalates risk=0.22 -> deny and logs violationCodes
    assert.equal(capRes.kind, 'deny')
    assert.deepEqual(telemetryEvents[0]?.violationCodes, ['SPEC_MISSING_ERROR_GUARD'])

    // P2-1: rankAndSelectPatchWithV3 surfaces repairDirectives when allBlocked=true
    const rankBlocked = await rankAndSelectPatchWithV3(
      client,
      [{ name: 'p1', diff: '+x' }],
      { specText: 'Spec B' },
      { useAttributionGate: true },
    )
    assert.equal(rankBlocked.allBlocked, true)
    assert.deepEqual(rankBlocked.repairDirectives, ['Add explicit ValueError guard.'])
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true })
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})
