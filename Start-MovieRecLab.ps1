param([ValidateSet('1m','small')][string]$Dataset = '1m', [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = '1' }
if (-not $env:MKL_NUM_THREADS) { $env:MKL_NUM_THREADS = '1' }
$root = $PSScriptRoot
$statePath = Join-Path $root 'configs/release.local.json'
$processPath = Join-Path $root 'configs/services.local.json'
if (-not (Test-Path -LiteralPath $statePath)) { throw 'Run scripts/finalize-project.py first. See docs/本机启动与验收.md.' }
$selection = (Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json).$Dataset
if (-not $selection.ranking_model_run) { throw 'Compatible model rebuild has not finished for this dataset.' }
$ports = @(Get-NetTCPConnection -LocalPort 8000,5173 -State Listen -ErrorAction SilentlyContinue)
if ($ports.Count -gt 0) {
    if (-not (Test-Path -LiteralPath $processPath)) { throw 'Ports are occupied by another service; inspect before starting.' }
    $saved = Get-Content -Raw -LiteralPath $processPath | ConvertFrom-Json
    if ($saved.dataset -ne $Dataset) { throw 'Stop the running dataset before switching.' }
    $health = Invoke-RestMethod 'http://127.0.0.1:8000/api/health'
    if ($health.prepare_run -ne $selection.prepare_run -or $health.ranking_model_run -ne $selection.ranking_model_run) {
        throw 'Running backend differs from the selected release.'
    }
    if ($ports.Count -lt 2) { throw 'Only part of the application is running. Stop and restart it.' }
} else {
    $logDir = Join-Path $env:LOCALAPPDATA 'MovieRecLab/logs'
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    $config = Join-Path $root $(if ($Dataset -eq 'small') {'configs/small.local.yaml'} else {'configs/base.yaml'})
    $backendArgs = @('-m','moviereclab.cli','serve','--config',$config,'--prepare-run',$selection.prepare_run,
        '--model-run',$selection.popularity,'--itemcf-model-run',$selection.itemcf,
        '--mf-model-run',$selection.mf,'--ranking-model-run',$selection.ranking_model_run)
    $backend = Start-Process -FilePath (Join-Path $root 'backend/.venv/Scripts/python.exe') -ArgumentList $backendArgs `
        -WorkingDirectory (Join-Path $root 'backend') -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDir 'backend.log') -RedirectStandardError (Join-Path $logDir 'backend-error.log')
    $frontend = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',
        (Join-Path $root 'scripts/start-local.ps1'),'-Service','Frontend') -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDir 'frontend.log') -RedirectStandardError (Join-Path $logDir 'frontend-error.log')
    @{dataset=$Dataset; processes=@(@{id=$backend.Id; started=$backend.StartTime.ToUniversalTime().ToString('o')},
        @{id=$frontend.Id; started=$frontend.StartTime.ToUniversalTime().ToString('o')})} |
        ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $processPath -Encoding UTF8
    $ready = $false
    for ($attempt=0; $attempt -lt 90; $attempt++) {
        try {
            $health = Invoke-RestMethod 'http://127.0.0.1:8000/api/health'
            $web = Invoke-WebRequest 'http://127.0.0.1:5173' -UseBasicParsing
            if ($web.StatusCode -eq 200) { $ready=$true; break }
        } catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) { throw "Startup timed out. Logs: $logDir. Use Stop-MovieRecLab.ps1 before retrying." }
    foreach ($key in @('model_status','itemcf_status','mf_status','ranking_status')) {
        if ($health.$key -ne 'loaded') { throw "Model unavailable: $key. Check backend logs and rebuild the release." }
    }
}
if (-not $NoBrowser) {
    Start-Process 'http://127.0.0.1:5173/'
    Start-Process 'http://127.0.0.1:5173/admin'
}
Write-Host 'User: http://127.0.0.1:5173/   Admin: http://127.0.0.1:5173/admin'
