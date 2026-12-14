param([ValidateSet('All', 'Day01', 'Day02', 'Day03', 'Day04', 'Day05', 'Day06', 'Day07', 'Day08', 'Day09')][string]$Day = 'All')
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '../backend')
try {
    $marker = switch ($Day) {
        'Day01' { 'learning and not day02 and not day03 and not day04 and not day05 and not day06 and not day07 and not day08 and not day09' }
        'Day02' { 'learning and day02' }
        'Day04' { 'learning and day04' }
        'Day05' { 'learning and day05' }
        'Day06' { 'learning and day06' }
        'Day07' { 'learning and day07' }
        'Day09' { 'learning and day09' }
        'Day08' { 'learning and day08' }
        'Day03' { 'learning and day03' }
        default { 'learning' }
    }
    uv run --locked pytest -m $marker --tb=short
    if ($LASTEXITCODE -ne 0) { throw 'Learning acceptance incomplete; inspect TODOs and failed assertions' }
} finally { Pop-Location }
