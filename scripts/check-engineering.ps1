$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '../backend')
try {
    uv run --locked python -m moviereclab.cli smoke
    if ($LASTEXITCODE -ne 0) { throw 'Environment smoke failed' }
    uv run --locked ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff failed' }
    uv run --locked pytest
    if ($LASTEXITCODE -ne 0) { throw 'Engineering tests failed' }
} finally { Pop-Location }
