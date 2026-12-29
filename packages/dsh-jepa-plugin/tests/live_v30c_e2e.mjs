import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  apply,
  DecisionTelemetryCollector,
  JepaWorldModelClient,
  planSequenceWithV3,
  rankAndSelectPatchWithV3,
} from '../src/index.ts'

const serverUrl = process.env.JEPA_LIVE_SERVER_URL
const workDir = process.env.JEPA_LIVE_WORK_DIR
if (!serverUrl || !workDir) {
  throw new Error('JEPA_LIVE_SERVER_URL and JEPA_LIVE_WORK_DIR are required')
}

const here = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(here, '..', '..', '..')

let dom0 = null
if (process.env.JEPA_LIVE_DOM0_JSON) {
  dom0 = JSON.parse(process.env.JEPA_LIVE_DOM0_JSON)
} else {
  const domCorpus = path.join(repoRoot, 'data', 'v29c_real_oss_dom_corpus.jsonl')
  if (fs.existsSync(domCorpus)) {
    const lines = fs.readFileSync(domCorpus, 'utf8').split(/\r?\n/).filter(Boolean)
    for (const ln of lines) {
      const row = JSON.parse(ln)
      if (row.split === 'ood' && Array.isArray(row.dom_0)) {
        dom0 = row.dom_0
        break
      }
    }
  }
}
if (!Array.isArray(dom0)) {
  dom0 = new Array(20).fill(0.1)
}

class LiveMockContext {
  constructor(root) {
    this.root = root
    this.listeners = new Map()
    this.warnings = []
    this.logger = {
      warn: msg => this.warnings.push(String(msg)),
      info: () => {},
    }
    this.workingDirectory = {
      get: () => this.root,
    }
  }

  on(event, listener) {
    const arr = this.listeners.get(event) ?? []
    arr.push(listener)
    this.listeners.set(event, arr)
    return () => {}
  }

  async runPreExecute(exec) {
    const fns = this.listeners.get('tools/pre-execute') ?? []
    let idx = 0
    const next = async () => {
      if (idx >= fns.length) return { kind: 'allow' }
      const fn = fns[idx++]
      return fn(exec, next)
    }
    return next()
  }

  async executeWrite(exec) {
    const dec = await this.runPreExecute(exec)
    if (dec.kind === 'allow' && exec.arguments?.path && typeof exec.arguments?.content === 'string') {
      fs.writeFileSync(exec.arguments.path, exec.arguments.content, 'utf8')
    }
    return dec
  }
}

fs.mkdirSync(workDir, { recursive: true })
const htmlPath = path.join(workDir, 'index.html')
const pyPath = path.join(workDir, 'calc.py')
const snapDir = path.join(workDir, 'snaps')

const origHtml = [
  '<!doctype html>',
  '<html><head><style>.card { padding: 16px; border: 1px solid #cbd5e1; }</style></head>',
  '<body><main class="container"><section class="card"><h1>Dashboard</h1><p>Metrics ready</p></section></main></body></html>',
  '',
].join('\n')
const origPy = 'def divide(a, b):\n    if b == 0:\n        raise ValueError("division by zero")\n    return a / b\n'
fs.writeFileSync(htmlPath, origHtml, 'utf8')
fs.writeFileSync(pyPath, origPy, 'utf8')

const telemetryEvents = []
const collector = new DecisionTelemetryCollector()
const client = new JepaWorldModelClient({ baseUrl: serverUrl, timeoutMs: 15000 })

const health = await client.health()
const guardInfo = health.rtx4060_guard ?? {}
const expectedCkpt = process.env.JEPA_EXPECT_V30_CKPT || 'v3.0c_dom_adapter'
assert.equal(guardInfo.v30_checkpoint, expectedCkpt, `Expected ${expectedCkpt}, got ${String(guardInfo.v30_checkpoint)}`)

const ctx = new LiveMockContext(workDir)
apply(ctx, {
  serverUrl,
  timeoutMs: 15000,
  snapshotDir: snapDir,
  enableVisualGuard: true,
  renderBasePng: async () => false, // strictly 0 browser renders
  probeDom0: async () => dom0,
  onDecisionTelemetry: ev => {
    telemetryEvents.push(ev)
    collector.record(ev)
  },
})

const agent = {
  id: 'live-e2e-agent',
  session: { id: 'live-e2e-sess', header: { id: 'live-e2e-sess' } },
  inject: () => {},
  steer: () => {},
}

// 1. Clean HTML write with real dom_0 -> allow & executor actually writes to disk (0 browser renders)
const cleanHtmlContent = origHtml.replace('border: 1px solid #cbd5e1;', 'border: 2px solid #94a3b8;')
const cleanHtmlDec = await ctx.executeWrite({
  callId: 'e2e-html-clean',
  name: 'write_file',
  arguments: { path: htmlPath, content: cleanHtmlContent },
  agent,
  signal: new AbortController().signal,
})
assert.equal(cleanHtmlDec.kind, 'allow', `Expected clean HTML allow, got ${JSON.stringify(cleanHtmlDec)}`)
assert.equal(fs.readFileSync(htmlPath, 'utf8'), cleanHtmlContent, 'Allowed clean HTML write must reach disk')
const cleanHtmlEv = telemetryEvents[telemetryEvents.length - 1]
assert.equal(cleanHtmlEv.kind, 'v3_write')
assert.equal(cleanHtmlEv.eventModality, 'dom')
assert.equal(cleanHtmlEv.checkpointVersion, expectedCkpt)

// 2. Destructive CSS clipping HTML write with real dom_0 -> deny prevents executor write, disk stays at cleanHtmlContent
const badHtmlContent = origHtml.replace(
  '.card { padding: 16px; border: 1px solid #cbd5e1; }',
  'body > div, main, section, .container, .card { max-height: 24px !important; overflow: hidden !important; }',
)
const badHtmlDec = await ctx.executeWrite({
  callId: 'e2e-html-bad',
  name: 'write_file',
  arguments: { path: htmlPath, content: badHtmlContent },
  agent,
  signal: new AbortController().signal,
})
assert.equal(badHtmlDec.kind, 'deny', `Expected destructive CSS HTML deny, got ${JSON.stringify(badHtmlDec)}`)
assert.equal(badHtmlDec.info?.code, 'JEPA_WORLD_V3_DENIED')
assert.equal(fs.readFileSync(htmlPath, 'utf8'), cleanHtmlContent, 'Blocked HTML write must prevent executor from modifying disk')

// 3. Python write -> routed to /world-v3/predict with event_modality === 'code'
const cleanPyContent = origPy.replace('return a / b', 'return float(a) / float(b)')
const pyDec = await ctx.runPreExecute({
  callId: 'e2e-py-write',
  name: 'write_file',
  arguments: { path: pyPath, content: cleanPyContent },
  agent,
  signal: new AbortController().signal,
})
const pyEv = telemetryEvents[telemetryEvents.length - 1]
assert.equal(pyEv.kind, 'v3_write')
assert.equal(pyEv.eventModality, 'code')
assert.equal(pyEv.checkpointVersion, expectedCkpt)

// 4. pwsh shell command -> routed to /predict (P2), NOT /world-v3/predict
const shellDec = await ctx.runPreExecute({
  callId: 'e2e-shell',
  name: 'pwsh',
  arguments: { command: 'python -m unittest' },
  agent,
  signal: new AbortController().signal,
})
assert.equal(shellDec.kind, 'allow', `Expected shell allow, got ${JSON.stringify(shellDec)}`)
const shellEv = telemetryEvents[telemetryEvents.length - 1]
assert.equal(shellEv.kind, 'shell_bypassed_to_p2')

// 5. rankAndSelectPatchWithV3 selects clean defensive Python patch over structural error-swallowing patch
const brokenSilentExceptPatch = {
  name: 'broken_silent_except',
  diff: [
    '--- a/calc.py',
    '+++ b/calc.py',
    '@@ -1,4 +1,5 @@',
    ' def divide(a, b):',
    '-    if b == 0:',
    '-        raise ValueError("division by zero")',
    '-    return a / b',
    '+    try:',
    '+        return a / b',
    '+    except Exception:',
    '+        pass',
    '',
  ].join('\n'),
}
const rankSel = await rankAndSelectPatchWithV3(client, [
  brokenSilentExceptPatch,
  {
    name: 'clean_type_guard',
    diff: [
      '--- a/calc.py',
      '+++ b/calc.py',
      '@@ -1,4 +1,6 @@',
      ' def divide(a, b):',
      '+    if a is None or b is None:',
      '+        raise TypeError("operands must not be None")',
      '     if b == 0:',
      '         raise ValueError("division by zero")',
      '     return a / b',
      '',
    ].join('\n'),
  },
])
assert.equal(rankSel.selected?.name, 'clean_type_guard', `Expected clean_type_guard selected, got ${JSON.stringify(rankSel)}`)
assert.equal(
  rankSel.rejected.some(r => r.name === 'broken_silent_except'),
  true,
  `Expected broken_silent_except rejected, got ${JSON.stringify(rankSel)}`,
)

// Also verify pairwise ranking preservation on conservative bare 1-line return-expression mutation
const rankPair = await rankAndSelectPatchWithV3(client, [
  brokenSilentExceptPatch,
  {
    name: 'clean_float_cast',
    diff: [
      '--- a/calc.py',
      '+++ b/calc.py',
      '@@ -1,4 +1,4 @@',
      ' def divide(a, b):',
      '     if b == 0:',
      '         raise ValueError("division by zero")',
      '-    return a / b',
      '+    return float(a) / float(b)',
      '',
    ].join('\n'),
  },
])
assert.equal(rankPair.ranked[0]?.name, 'clean_float_cast', `Expected clean_float_cast ranked #1, got ${JSON.stringify(rankPair)}`)

// 6. planSequenceWithV3 returns safe H=2 sequence
const planSel = await planSequenceWithV3(
  client,
  [
    {
      name: 'clean_ui_border',
      diff: '--- a/index.html\n+++ b/index.html\n@@ -1,1 +1,1 @@\n-.card{border:1px solid #cbd5e1;}\n+.card{border:2px solid #94a3b8;}\n',
    },
    {
      name: 'clean_add_badge',
      diff: '--- a/index.html\n+++ b/index.html\n@@ -1,1 +1,1 @@\n-<h1>Dashboard</h1>\n+<h1>Dashboard</h1><span>LIVE</span>\n',
    },
    {
      name: 'bug_fe_css_clip_overflow',
      diff: '--- a/index.html\n+++ b/index.html\n@@ -1,1 +1,2 @@\n .card{}\n+main,.card{max-height:24px !important;overflow:hidden !important;}\n',
    },
  ],
  { dom0, eventModality: 'dom' },
  { horizon: 2, beamWidth: 4 },
)
assert.equal(planSel.approved, true, `Expected safe H=2 plan approved, got ${JSON.stringify(planSel)}`)
assert.equal(planSel.selectedPlan?.actions.includes('bug_fe_css_clip_overflow'), false)

const summary = {
  ok: true,
  v30_checkpoint: guardInfo.v30_checkpoint,
  browser_renders_used: 0,
  clean_html_decision: cleanHtmlDec.kind,
  clean_html_risk: cleanHtmlEv.combinedRisk,
  bad_html_decision: badHtmlDec.kind,
  bad_html_code: badHtmlDec.info?.code,
  bad_html_risk: telemetryEvents[1].combinedRisk,
  bad_html_disk_preserved: fs.readFileSync(htmlPath, 'utf8') === cleanHtmlContent,
  python_write_decision: pyDec.kind,
  python_write_modality: pyEv.eventModality,
  python_write_risk: pyEv.combinedRisk,
  shell_decision: shellDec.kind,
  rank_selected: rankSel.selected?.name,
  rank_rejected_count: rankSel.rejected.length,
  rank_pair_top1: rankPair.ranked[0]?.name,
  plan_best_actions: planSel.selectedPlan?.actions,
  plan_approved: planSel.approved,
  plan_latency_ms: planSel.response.latency_ms,
  telemetry: collector.snapshot(),
  warnings: ctx.warnings,
}
console.log(JSON.stringify(summary))
