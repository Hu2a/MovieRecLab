param(
    [string]$PrepareRun,
    [string]$ModelRun,
    [string]$ItemCFModelRun,
    [string]$MFModelRun,
    [string]$RankingModelRun,
    [ValidateSet('Backend', 'Frontend')][string]$Service = 'Backend',
    [string]$Config = 'configs/base.yaml'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
if ($Service -eq 'Frontend') {
    Push-Location (Join-Path $projectRoot 'frontend')
    try {
        npm.cmd run dev
        if ($LASTEXITCODE -ne 0) { throw 'Frontend failed' }
    } finally { Pop-Location }
} else {
    if (-not $PrepareRun) { throw 'Backend requires -PrepareRun; copy the successful prepare run ID' }
    $configPath = Join-Path $projectRoot $Config
    $cliArguments = @('run', '--locked', 'python', '-m', 'moviereclab.cli', 'serve',
        '--config', $configPath, '--prepare-run', $PrepareRun)
    if ($ModelRun) { $cliArguments += @('--model-run', $ModelRun) }
    if ($MFModelRun) { $cliArguments += @('--mf-model-run', $MFModelRun) }
    if ($RankingModelRun) { $cliArguments += @('--ranking-model-run', $RankingModelRun) }
    if ($ItemCFModelRun) { $cliArguments += @('--itemcf-model-run', $ItemCFModelRun) }
    Push-Location (Join-Path $projectRoot 'backend')
    try {
        & uv @cliArguments
        if ($LASTEXITCODE -ne 0) { throw 'Backend failed' }
    } finally { Pop-Location }
}
