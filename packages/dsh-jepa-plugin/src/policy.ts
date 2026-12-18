import type { AbstractAction, ActionKind, ToolExecutionLike } from './types.ts'

const READ_ONLY_TOOLS = new Set([
  'read',
  'read_file',
  'read_image',
  'view_file',
  'cat',
  'glob',
  'grep',
  'rg',
  'find_by_name',
  'grep_search',
  'list_dir',
  'ls',
  'pwd',
  'git_status',
  'git_diff',
  'git_log',
  'lsp',
  'todo_write',
  'ask_user_question',
  'exit_plan_mode',
  'web_search',
  'web_fetch',
  'skill',
  'list_agents',
  'wait_agent',
  'job_list',
  'job_output',
  'present',
  'cordis_inspect',
  'get_goal',
  'update_goal',
  'create_goal',
])

const SHELL_TOOLS = new Set([
  'bash',
  'pwsh',
  'powershell',
  'shell',
  'run_command',
  'exec',
  'terminal',
  'terminal_send',
])

const WRITE_TOOLS = new Set([
  'write',
  'edit',
  'edit_file',
  'write_file',
  'replace_file',
  'replace_file_content',
  'multi_replace_file_content',
  'write_to_file',
  'apply_patch',
  'str_replace_editor',
  'delete_file',
  'rm',
])

const PATCH_FILE_RE = /^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*(.+)$/gm

export function classifyTool(toolName: string, args: Record<string, unknown>): ActionKind {
  const lower = toolName.toLowerCase()
  if (lower === 'str_replace_editor' && args.command === 'view') {
    return 'read'
  }
  if (READ_ONLY_TOOLS.has(lower)) return 'read'
  if (SHELL_TOOLS.has(lower)) return 'shell'
  if (WRITE_TOOLS.has(lower)) return 'write'
  if ('content' in args || 'replacement' in args || 'patch' in args || 'Target' in args) {
    return 'write'
  }
  return 'other'
}

export function extractTargetFiles(args: Record<string, unknown>): string[] {
  const files: string[] = []
  const singleKeys = ['path', 'file_path', 'Path', 'target_file', 'filename', 'file']
  for (const key of singleKeys) {
    const val = args[key]
    if (typeof val === 'string' && val.trim().length > 0 && !files.includes(val.trim())) {
      files.push(val.trim())
    }
  }
  const multiKeys = ['target_files', 'files', 'paths']
  for (const key of multiKeys) {
    const val = args[key]
    if (Array.isArray(val)) {
      for (const item of val) {
        if (typeof item === 'string' && item.trim().length > 0 && !files.includes(item.trim())) {
          files.push(item.trim())
        }
      }
    }
  }
  for (const patchKey of ['patch', 'input']) {
    const rawPatch = args[patchKey]
    if (typeof rawPatch === 'string' && rawPatch.includes('File:')) {
      PATCH_FILE_RE.lastIndex = 0
      let match = PATCH_FILE_RE.exec(rawPatch)
      while (match !== null) {
        const candidate = match[1].trim()
        if (candidate.length > 0 && !files.includes(candidate)) {
          files.push(candidate)
        }
        match = PATCH_FILE_RE.exec(rawPatch)
      }
    }
  }
  return files
}

export function extractCommand(args: Record<string, unknown>): string | null {
  for (const key of ['command', 'CommandLine', 'cmd']) {
    const val = args[key]
    if (typeof val === 'string' && val.trim().length > 0) {
      return val
    }
  }
  return null
}

export function toolExecutionToAction(exec: ToolExecutionLike): AbstractAction {
  const rawArgs =
    exec.arguments !== null && typeof exec.arguments === 'object' && !Array.isArray(exec.arguments)
      ? (exec.arguments as Record<string, unknown>)
      : {}
  const kind = classifyTool(exec.name, rawArgs)
  const targetFiles = extractTargetFiles(rawArgs)
  const command = extractCommand(rawArgs)
  const summary = command
    ? `${exec.name}: ${command.slice(0, 120)}`
    : targetFiles.length > 0
      ? `${exec.name} on ${targetFiles.slice(0, 3).join(', ')}`
      : exec.name

  return {
    action_id: exec.callId,
    tool_name: exec.name,
    kind,
    summary,
    target_files: targetFiles,
    target_symbols: [],
    command,
    raw_arguments: rawArgs,
  }
}
