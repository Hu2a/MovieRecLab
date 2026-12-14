param(
    [ValidateSet('Start','Status','Stop')][string]$Action='Start',
    [ValidateSet('1m','small')][string]$Dataset='1m',
    [ValidateRange(1,100000)][int]$Limit=10000
)
$ErrorActionPreference='Stop'
$jobPath=Join-Path $PSScriptRoot 'configs/metadata-job.local.json'
$job=$null
$process=$null
if (Test-Path -LiteralPath $jobPath) {
    $job=Get-Content -Raw -LiteralPath $jobPath | ConvertFrom-Json
    $candidate=Get-Process -Id $job.id -ErrorAction SilentlyContinue
    if ($candidate -and $candidate.StartTime.ToUniversalTime().ToString('o') -eq $job.started) { $process=$candidate }
}
if ($Action -eq 'Status') {
    if ($process) { Write-Host "Metadata sync running: PID $($job.id), dataset $($job.dataset). Log: $($job.log)" }
    elseif ($job) { Write-Host "Sync process finished. Inspect log and error log: $($job.log)" }
    else { Write-Host 'No metadata sync job recorded.' }
    return
}
if ($Action -eq 'Stop') {
    if ($process) { & taskkill.exe /PID $job.id /T /F | Out-Null }
    if (Test-Path -LiteralPath $jobPath) { Remove-Item -LiteralPath $jobPath }
    Write-Host 'Metadata sync stopped. Downloaded files and database records retained.'
    return
}
if ($process) { Write-Host 'A metadata sync is already running; use -Action Status.'; return }
$config=Join-Path $PSScriptRoot $(if ($Dataset -eq 'small') {'configs/small.local.yaml'} else {'configs/base.yaml'})
$logDir=Join-Path $env:LOCALAPPDATA 'MovieRecLab/logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log=Join-Path $logDir "metadata-$Dataset.log"
$sync=Start-Process -FilePath (Join-Path $PSScriptRoot 'backend/.venv/Scripts/python.exe') `
    -ArgumentList @('-m','moviereclab.metadata','--config',$config,'--limit',"$Limit") `
    -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError (Join-Path $logDir "metadata-$Dataset-error.log")
@{id=$sync.Id;started=$sync.StartTime.ToUniversalTime().ToString('o');dataset=$Dataset;log=$log} |
    ConvertTo-Json | Set-Content -LiteralPath $jobPath -Encoding UTF8
Write-Host 'Metadata sync started. View coverage and pending matches in /admin; use -Action Status or -Action Stop.'
