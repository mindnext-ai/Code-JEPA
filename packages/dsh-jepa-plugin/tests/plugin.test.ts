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
