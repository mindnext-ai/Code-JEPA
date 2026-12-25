import { createHash } from 'node:crypto'
import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, rmSync, unlinkSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)

export const DEFAULT_VISUAL_EXTENSIONS = ['.html', '.htm', '.svg', '.css', '.jsx', '.tsx', '.vue'] as const
export const DEFAULT_GOAL_PROMPT = 'modern polished SaaS dashboard UI with colorful charts, KPI cards, and data table'
export const DEFAULT_DEFECT_PROMPT = 'broken blank empty dashboard box, clipped cut off page, or raw unstyled plain white HTML wireframe'

const EDGE_CANDIDATES = [
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
]

export interface FileSnapshot {
  readonly filePath: string
  readonly existed: boolean
  readonly content: Buffer | null
  readonly backupPath: string | null
  readonly capturedAt: number
}

export interface RollbackOutcome {
  readonly restored: boolean
  readonly filePath: string
  readonly mode: 'restored_bytes' | 'removed_new_file' | 'skipped'
  readonly error?: string
}

export interface PendingVisualCheck {
  readonly filePath: string
  readonly reason: string
  readonly queuedAt: number
}

export function isVisualFile(filePath: string, extensions: readonly string[] = DEFAULT_VISUAL_EXTENSIONS): boolean {
  const ext = path.extname(filePath).toLowerCase()
  return extensions.includes(ext)
}

export function resolveAbsoluteFilePath(filePath: string, repoRoot: string): string {
  return path.isAbsolute(filePath) ? filePath : path.resolve(repoRoot, filePath)
}

export function findEdgeExecutable(): string | null {
  for (const candidate of EDGE_CANDIDATES) {
    if (existsSync(candidate)) return candidate
  }
  return null
}

/**
 * Default zero-VRAM Tier-0 screenshot capture using local headless Edge (`--disable-gpu`).
 */
export async function defaultRenderBasePng(filePath: string, outPngPath: string): Promise<boolean> {
  const ext = path.extname(filePath).toLowerCase()
  if (ext !== '.html' && ext !== '.htm' && ext !== '.svg') {
    return false
  }
  const edge = findEdgeExecutable()
  if (!edge || !existsSync(filePath)) {
    return false
  }
  mkdirSync(path.dirname(outPngPath), { recursive: true })
  const url = pathToFileURL(path.resolve(filePath)).href
  try {
    await execFileAsync(
      edge,
      [
        '--headless',
        '--disable-gpu',
        '--hide-scrollbars',
        '--force-device-scale-factor=1',
        '--window-size=1280,800',
        `--screenshot=${outPngPath}`,
        url,
      ],
      { timeout: 15000 },
    )
    return existsSync(outPngPath)
  } catch {
    return false
  }
}

/**
 * Compact pure-JS line diff for pre-execute `/imagine-visual` calls on full-file writes
 * when the caller does not already supply a unified diff string.
 */
export function buildCompactUnifiedDiff(oldText: string, newText: string, fileName: string): string {
  if (oldText === newText) return ''
  const oldLines = oldText.length > 0 ? oldText.replace(/\r\n/g, '\n').split('\n') : []
  const newLines = newText.length > 0 ? newText.replace(/\r\n/g, '\n').split('\n') : []

  // Trim identical prefix & suffix to isolate the edited hunk without O(N*M) DP overhead on large SPAs
  let prefix = 0
  const minLen = Math.min(oldLines.length, newLines.length)
  while (prefix < minLen && oldLines[prefix] === newLines[prefix]) {
    prefix++
  }
  let suffix = 0
  while (
    suffix < oldLines.length - prefix &&
    suffix < newLines.length - prefix &&
    oldLines[oldLines.length - 1 - suffix] === newLines[newLines.length - 1 - suffix]
  ) {
    suffix++
  }

  const ctx = 2
  const startOld = Math.max(0, prefix - ctx)
  const endOld = Math.min(oldLines.length, oldLines.length - suffix + ctx)
  const startNew = Math.max(0, prefix - ctx)
  const endNew = Math.min(newLines.length, newLines.length - suffix + ctx)

  const out: string[] = [
    `--- a/${fileName}`,
    `+++ b/${fileName}`,
    `@@ -${startOld + 1},${Math.max(0, endOld - startOld)} +${startNew + 1},${Math.max(0, endNew - startNew)} @@`,
  ]
  for (let i = startOld; i < prefix; i++) {
    out.push(` ${oldLines[i]}`)
  }
  for (let i = prefix; i < oldLines.length - suffix; i++) {
    out.push(`-${oldLines[i]}`)
  }
  for (let i = prefix; i < newLines.length - suffix; i++) {
    out.push(`+${newLines[i]}`)
  }
  for (let i = newLines.length - suffix; i < endNew; i++) {
    out.push(` ${newLines[i]}`)
  }
  return out.join('\n') + '\n'
}

export function extractActionDiff(
  rawArgs: Record<string, unknown>,
  absFilePath: string,
  repoRoot: string,
): string {
  for (const key of ['diff', 'patch', 'input']) {
    const val = rawArgs[key]
    if (typeof val === 'string' && (val.includes('@@') || val.includes('\n+') || val.includes('\n-'))) {
      return val
    }
  }
  if (!absFilePath) {
    return ''
  }
  const relName = path.relative(repoRoot, absFilePath).replace(/\\/g, '/') || path.basename(absFilePath)
  const oldStr = rawArgs.old_str ?? rawArgs.Target ?? rawArgs.TargetContent
  const newStr = rawArgs.new_str ?? rawArgs.Replacement ?? rawArgs.ReplacementContent
  if (typeof oldStr === 'string' && typeof newStr === 'string' && oldStr !== newStr) {
    if (existsSync(absFilePath)) {
      const cur = readFileSync(absFilePath, 'utf8')
      if (cur.includes(oldStr)) {
        const next = cur.replace(oldStr, newStr)
        return buildCompactUnifiedDiff(cur, next, relName)
      }
    }
    return buildCompactUnifiedDiff(oldStr, newStr, relName)
  }
  const fullContent = rawArgs.content ?? rawArgs.CodeContent ?? rawArgs.file_text
  if (typeof fullContent === 'string') {
    const prev = existsSync(absFilePath) ? readFileSync(absFilePath, 'utf8') : ''
    return buildCompactUnifiedDiff(prev, fullContent, relName)
  }
  return ''
}

export const extractActionDiffForVisual = extractActionDiff

export class AtomicSnapshotStore {
  private readonly dir: string
  private readonly snapshots = new Map<string, FileSnapshot>()

  constructor(snapshotDir?: string) {
    this.dir = snapshotDir ?? path.join(os.tmpdir(), 'dsh-jepa-snapshots')
  }

  capture(key: string, absFilePath: string): FileSnapshot {
    const existed = existsSync(absFilePath)
    let content: Buffer | null = null
    let backupPath: string | null = null
    if (existed) {
      content = readFileSync(absFilePath)
      mkdirSync(this.dir, { recursive: true })
      const digest = createHash('sha256').update(`${key}:${absFilePath}`).digest('hex').slice(0, 16)
      backupPath = path.join(this.dir, `${digest}.bak`)
      writeFileSync(backupPath, content)
    }
    const snap: FileSnapshot = {
      filePath: absFilePath,
      existed,
      content,
      backupPath,
      capturedAt: Date.now(),
    }
    this.snapshots.set(key, snap)
    return snap
  }

  rollback(key: string): RollbackOutcome {
    const snap = this.snapshots.get(key)
    if (!snap) {
      return { restored: false, filePath: '', mode: 'skipped' }
    }
    this.snapshots.delete(key)
    try {
      if (snap.existed) {
        const data = snap.content ?? (snap.backupPath && existsSync(snap.backupPath) ? readFileSync(snap.backupPath) : null)
        if (data === null) {
          return { restored: false, filePath: snap.filePath, mode: 'skipped', error: 'Snapshot bytes missing' }
        }
        mkdirSync(path.dirname(snap.filePath), { recursive: true })
        writeFileSync(snap.filePath, data)
        if (snap.backupPath) {
          try {
            unlinkSync(snap.backupPath)
          } catch {
            // best-effort cleanup
          }
        }
        return { restored: true, filePath: snap.filePath, mode: 'restored_bytes' }
      }
      if (existsSync(snap.filePath)) {
        rmSync(snap.filePath, { force: true })
        return { restored: true, filePath: snap.filePath, mode: 'removed_new_file' }
      }
      return { restored: false, filePath: snap.filePath, mode: 'skipped' }
    } catch (error: unknown) {
      return { restored: false, filePath: snap.filePath, mode: 'skipped', error: String(error) }
    }
  }

  discard(key: string): void {
    const snap = this.snapshots.get(key)
    if (!snap) return
    this.snapshots.delete(key)
    if (snap.backupPath && existsSync(snap.backupPath)) {
      try {
        unlinkSync(snap.backupPath)
      } catch {
        // best-effort cleanup
      }
    }
  }
}

export class BasePngCache {
  private readonly dir: string
  private readonly cache = new Map<string, string>()
  private readonly renderer: (filePath: string, outPngPath: string) => Promise<boolean>

  constructor(options?: {
    readonly cacheDir?: string
    readonly renderer?: (filePath: string, outPngPath: string) => Promise<boolean>
  }) {
    this.dir = options?.cacheDir ?? path.join(os.tmpdir(), 'dsh-jepa-base-pngs')
    this.renderer = options?.renderer ?? defaultRenderBasePng
  }

  async ensureBasePng(absFilePath: string): Promise<string | null> {
    if (!existsSync(absFilePath)) return null
    const raw = readFileSync(absFilePath)
    const hash = createHash('sha256').update(raw).digest('hex').slice(0, 16)
    const cacheKey = `${path.resolve(absFilePath)}::${hash}`
    const cached = this.cache.get(cacheKey)
    if (cached && existsSync(cached)) {
      return cached
    }
    const pngPath = path.join(this.dir, `${hash}.png`)
    if (existsSync(pngPath)) {
      this.cache.set(cacheKey, pngPath)
      return pngPath
    }
    const ok = await this.renderer(absFilePath, pngPath)
    if (!ok) return null
    this.cache.set(cacheKey, pngPath)
    return pngPath
  }
}
