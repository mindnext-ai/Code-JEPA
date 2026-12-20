// Zero-dependency Edge CDP multimodal probe (Node 24 native WebSocket, NO Playwright required).
// Usage: node scripts/v27_cdp_probe.mjs --url http://127.0.0.1:PORT/page.html --out-png out.png [--width 1280] [--height 800] [--probe-js "..."]
// Outputs a single JSON object to stdout containing DOM telemetry, interaction results, and console/page errors.

import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'

const EDGE_CANDIDATES = [
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
]

function parseArgs(argv) {
  const out = { url: '', outPng: '', width: 1280, height: 800, timeoutMs: 15000, probeClick: true }
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--url') out.url = argv[++i] ?? ''
    else if (a === '--out-png') out.outPng = argv[++i] ?? ''
    else if (a === '--width') out.width = Number(argv[++i] ?? 1280)
    else if (a === '--height') out.height = Number(argv[++i] ?? 800)
    else if (a === '--timeout-ms') out.timeoutMs = Number(argv[++i] ?? 15000)
    else if (a === '--no-click') out.probeClick = false
  }
  return out
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer()
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      const port = addr.port
      srv.close(() => resolve(port))
    })
    srv.on('error', reject)
  })
}

async function waitForTargets(port, deadline) {
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`)
      if (res.ok) {
        const list = await res.json()
        const page = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl)
        if (page) return page
      }
    } catch {
      // retry until ready
    }
    await new Promise(r => setTimeout(r, 120))
  }
  throw new Error(`Timed out waiting for Edge CDP endpoint on port ${port}`)
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl)
    this.nextId = 1
    this.pending = new Map()
    this.consoleErrors = []
    this.pageErrors = []
    this.ws.addEventListener('message', ev => {
      const msg = JSON.parse(String(ev.data))
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id)
        this.pending.delete(msg.id)
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)))
        else resolve(msg.result)
        return
      }
      if (msg.method === 'Runtime.exceptionThrown') {
        const d = msg.params?.exceptionDetails
        this.pageErrors.push(String(d?.exception?.description || d?.text || 'exception').slice(0, 300))
      } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params?.type === 'error') {
        const txt = (msg.params.args ?? []).map(a => String(a.value ?? a.description ?? '')).join(' ')
        this.consoleErrors.push(txt.slice(0, 300))
      }
    })
  }

  open() {
    if (this.ws.readyState === WebSocket.OPEN) return Promise.resolve()
    return new Promise((resolve, reject) => {
      this.ws.addEventListener('open', () => resolve(), { once: true })
      this.ws.addEventListener('error', e => reject(new Error(String(e))), { once: true })
    })
  }

  send(method, params = {}) {
    const id = this.nextId++
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject })
      this.ws.send(JSON.stringify({ id, method, params }))
    })
  }

  close() {
    try {
      this.ws.close()
    } catch {
      // ignore
    }
  }
}

const DOM_SNAPSHOT_EXPR = `(() => {
  const body = document.body || document.documentElement;
  const cs = body ? getComputedStyle(body) : null;
  const all = document.querySelectorAll('*');
  const btns = document.querySelectorAll('button, [role="button"], input[type="button"], input[type="submit"]');
  const inputs = document.querySelectorAll('input, select, textarea');
  const links = document.querySelectorAll('a[href]');
  const svgs = document.querySelectorAll('svg, canvas');
  const h1 = document.querySelector('h1');
  let hiddenCount = 0;
  let visibleBoxes = 0;
  let clippedElementCount = 0;
  for (const el of all) {
    const s = getComputedStyle(el);
    if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity) === 0) hiddenCount++;
    const r = el.getBoundingClientRect();
    if (r.width > 8 && r.height > 8) {
      visibleBoxes++;
      const oy = s.overflowY || s.overflow || '';
      if ((oy === 'hidden' || oy === 'clip') && el.scrollHeight > el.clientHeight + 6 && el !== body && el !== document.documentElement) {
        clippedElementCount++;
      }
    }
  }
  const text = (body ? (body.innerText || '') : '').trim();
  const docEl = document.documentElement;
  const scrollH = Math.max(docEl?.scrollHeight || 0, body?.scrollHeight || 0);
  const clientH = window.innerHeight || 800;
  const htmlCs = docEl ? getComputedStyle(docEl) : null;
  const overflowHidden = Boolean(
    (cs && cs.overflow === 'hidden' && scrollH > clientH + 20) ||
    (htmlCs && htmlCs.overflow === 'hidden' && scrollH > clientH + 20) ||
    clippedElementCount > 0
  );
  return {
    title: document.title || '',
    h1_text: (h1?.innerText || '').trim().slice(0, 120),
    node_count: all.length,
    visible_boxes: visibleBoxes,
    hidden_count: hiddenCount,
    clipped_element_count: clippedElementCount,
    button_count: btns.length,
    input_count: inputs.length,
    link_count: links.length,
    svg_canvas_count: svgs.length,
    script_count: document.querySelectorAll('script').length,
    style_count: document.querySelectorAll('style, link[rel="stylesheet"]').length,
    visible_text_len: text.length,
    visible_text_sample: text.slice(0, 300),
    body_bg: cs ? cs.backgroundColor : '',
    body_color: cs ? cs.color : '',
    scroll_height: scrollH,
    client_height: clientH,
    overflow_clipped: overflowHidden,
    has_probe_hook: typeof window.__jepa_probe_state === 'function',
  };
})()`

const INTERACTION_EXPR = `(() => {
  const beforeText = (document.body?.innerText || '').trim();
  const probeBefore = typeof window.__jepa_probe_state === 'function' ? JSON.stringify(window.__jepa_probe_state()) : null;
  const targets = Array.from(document.querySelectorAll('[data-jepa-probe], button, [role="button"], input[type="checkbox"]')).slice(0, 3);
  let clicked = 0;
  for (const el of targets) {
    try { el.click(); clicked++; } catch (e) {}
  }
  const afterText = (document.body?.innerText || '').trim();
  const probeAfter = typeof window.__jepa_probe_state === 'function' ? JSON.stringify(window.__jepa_probe_state()) : null;
  return {
    clicked_count: clicked,
    dom_text_changed: beforeText !== afterText,
    probe_state_before: probeBefore,
    probe_state_after: probeAfter,
    probe_state_changed: probeBefore !== null && probeBefore !== probeAfter,
    after_text_sample: afterText.slice(0, 300),
  };
})()`

async function main() {
  const args = parseArgs(process.argv)
  if (!args.url) throw new Error('Missing --url')
  const edge = EDGE_CANDIDATES.find(p => existsSync(p))
  if (!edge) throw new Error('Microsoft Edge executable not found')

  const port = await getFreePort()
  const userDataDir = mkdtempSync(path.join(os.tmpdir(), 'v27-cdp-'))
  const proc = spawn(
    edge,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-extensions',
      '--disable-sync',
      `--remote-debugging-port=${port}`,
      `--user-data-dir=${userDataDir}`,
      `--window-size=${args.width},${args.height}`,
      'about:blank',
    ],
    { stdio: 'ignore' },
  )

  let cdp = null
  try {
    const deadline = Date.now() + args.timeoutMs
    const target = await waitForTargets(port, deadline)
    cdp = new CDPClient(target.webSocketDebuggerUrl)
    await cdp.open()
    await cdp.send('Page.enable')
    await cdp.send('Runtime.enable')
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: args.width,
      height: args.height,
      deviceScaleFactor: 1,
      mobile: false,
    })

    await cdp.send('Page.navigate', { url: args.url })
    await new Promise(r => setTimeout(r, 600))

    const snapRes = await cdp.send('Runtime.evaluate', { expression: DOM_SNAPSHOT_EXPR, returnByValue: true })
    const dom = snapRes?.result?.value ?? {}

    if (args.outPng) {
      mkdirSync(path.dirname(args.outPng), { recursive: true })
      const shot = await cdp.send('Page.captureScreenshot', { format: 'png' })
      if (shot?.data) {
        writeFileSync(args.outPng, Buffer.from(shot.data, 'base64'))
      }
    }

    let interaction = { clicked_count: 0, dom_text_changed: false, probe_state_changed: false }
    if (args.probeClick) {
      const intRes = await cdp.send('Runtime.evaluate', { expression: INTERACTION_EXPR, returnByValue: true })
      interaction = intRes?.result?.value ?? interaction
      await new Promise(r => setTimeout(r, 100))
    }

    console.log(JSON.stringify({
      ok: true,
      url: args.url,
      png_saved: Boolean(args.outPng && existsSync(args.outPng)),
      dom,
      interaction,
      console_errors: cdp.consoleErrors,
      page_errors: cdp.pageErrors,
    }))
  } finally {
    if (cdp) cdp.close()
    try { proc.kill('SIGKILL') } catch { /* ignore */ }
    await new Promise(r => setTimeout(r, 200))
    try { rmSync(userDataDir, { recursive: true, force: true }) } catch { /* ignore */ }
  }
}

main().catch(err => {
  console.log(JSON.stringify({ ok: false, error: String(err) }))
  process.exit(1)
})
