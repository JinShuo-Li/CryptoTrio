param([switch]$RemoveOldWeights, [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv-qwen35\Scripts\python.exe'
Write-Host 'Plan: verify the downloaded 9B model with three replies capped at 64 tokens, then activate it.'
Write-Host "Remove old 1.7B weight shards after success: $RemoveOldWeights"
Write-Host 'This is a loading check, not a batch experiment. Close the chat service first.'
if ($DryRun) { return }
if (-not (Test-Path -LiteralPath $python)) { throw 'The Qwen3.5 environment is missing.' }
Push-Location $repo
try {
    $report = Join-Path $repo 'outputs\qwen35-loading-check.json'
    if (-not (Test-Path -LiteralPath $report)) {
        & $python -B -X utf8 -u scripts/validate_qwen35.py
        if ($LASTEXITCODE -ne 0) { throw 'Loading check failed. The active model and old weights are unchanged.' }
    }
    $activationArgs = @('-B', '-X', 'utf8', 'scripts/activate_qwen35.py')
    if ($RemoveOldWeights) { $activationArgs += '--remove-old-weights' }
    & $python @activationArgs
    if ($LASTEXITCODE -ne 0) { throw 'Activation failed; read the error above.' }
    Write-Host 'Qwen3.5-9B activated. Start a manual batch when ready.'
} finally { Pop-Location }
