param(
    [string]$Profile = "web",
    [int]$WebPort = 3080,
    [int]$JepaPort = 8765,
    [string]$DshPackage = "@deepseek-ai/dsh@latest",
    [switch]$CpuOnly,
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonSrc = Join-Path $RepoRoot "packages\world-model\src"
$EnvFile = Join-Path $RepoRoot ".env"
$JepaPatch = Join-Path $RepoRoot "packages\dsh-jepa-plugin\jepa.cordis.patch.yml"
$NervPatch = Join-Path $RepoRoot "packages\dsh-jepa-plugin\nerv-base.cordis.patch.yml"
$TorchPython = Join-Path $RepoRoot ".venv-torch\Scripts\python.exe"
$GpuGuardServer = Join-Path $RepoRoot "scripts\rtx4060_jepa_guard_server.py"

$env:PYTHONPATH = if ($env:PYTHONPATH) { "$PythonSrc;$($env:PYTHONPATH)" } else { $PythonSrc }
$env:JEPA_SERVER_URL = "http://127.0.0.1:$JepaPort"

if (-not $CpuOnly -and (Test-Path $TorchPython) -and (Test-Path $GpuGuardServer)) {
    Write-Host "[1/3] Starting RTX 4060 Unified JEPA Guard Server on http://127.0.0.1:$JepaPort ..."
    $ServerExe = $TorchPython
    $ServerArgs = @("-u", $GpuGuardServer, "--host", "127.0.0.1", "--port", "$JepaPort")
} else {
    Write-Host "[1/3] Starting CPU Python JEPA World Model server on http://127.0.0.1:$JepaPort ..."
    $ServerExe = "python"
    $ServerArgs = @("-m", "jepa_world_model.server", "--host", "127.0.0.1", "--port", "$JepaPort")
}
if (Test-Path $EnvFile) {
    $ServerArgs += @("--env-file", $EnvFile)
}
$ServerProc = Start-Process -FilePath $ServerExe -ArgumentList $ServerArgs -PassThru -NoNewWindow

try {
    $Ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        if ($ServerProc.HasExited) {
            throw "Python JEPA World Model server exited unexpectedly (code $($ServerProc.ExitCode))."
        }
        try {
            $Health = Invoke-RestMethod -Uri "http://127.0.0.1:$JepaPort/health" -TimeoutSec 2
            if ($Health.status -eq "ok") {
                $Ready = $true
                Write-Host "      World Model ready (provider=$($Health.provider), model=$($Health.default_model))."
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $Ready) {
        throw "Timed out waiting for JEPA World Model server /health on port $JepaPort."
    }

    Write-Host "[2/3] Launching DeepSeek Harness ($Profile) with JEPA + Nerv-Base patches ..."
    $DshArgs = @("--yes", $DshPackage, $Profile, "--patch", $JepaPatch, "--patch", $NervPatch)
    if ($Profile -eq "web") {
        $DshArgs += @("--port", "$WebPort")
        if ($NoOpen) {
            $DshArgs += "--no-open"
        }
    }
    Push-Location $RepoRoot
    try {
        & npx @DshArgs
    } finally {
        Pop-Location
    }
} finally {
    if ($ServerProc -and -not $ServerProc.HasExited) {
        Write-Host "[3/3] Stopping Python JEPA World Model server (PID $($ServerProc.Id)) ..."
        Stop-Process -Id $ServerProc.Id -Force -ErrorAction SilentlyContinue
    }
}
