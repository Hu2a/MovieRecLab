$ErrorActionPreference = 'Stop'
$processPath = Join-Path $PSScriptRoot 'configs/services.local.json'
if (-not (Test-Path -LiteralPath $processPath)) { Write-Host 'No managed services recorded.'; return }
$saved = Get-Content -Raw -LiteralPath $processPath | ConvertFrom-Json
foreach ($entry in $saved.processes) {
    $process = Get-Process -Id $entry.id -ErrorAction SilentlyContinue
    if ($process -and $process.StartTime.ToUniversalTime().ToString('o') -eq $entry.started) {
        & taskkill.exe /PID $entry.id /T /F | Out-Null
    }
}
Remove-Item -LiteralPath $processPath
Write-Host 'Managed services stopped.'
