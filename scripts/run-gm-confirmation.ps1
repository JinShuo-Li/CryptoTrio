param(
    [ValidateRange(128, 1024)][int]$MaxNewTokens = 512,
    [int]$Seed = 20261021,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'native-log.ps1')
$model = Get-Content -LiteralPath (Join-Path $repo 'models\model-lock.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$envName = if ($model.python_environment) { $model.python_environment } else { '.venv' }
if ($envName -notin @('.venv', '.venv-qwen35')) { throw 'Unknown model environment' }
$python = Join-Path $repo "$envName\Scripts\python.exe"
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$batch = Join-Path $repo "outputs\confirmation-$stamp"
Write-Host "Model: $($model.model_id)"
Write-Host 'Plan: 60 calibration plain + 20 evaluation plain + 20 marked per mechanism = 140 outputs.'
Write-Host 'Mechanisms: tournament, league, hybrid (fixed 80:20). Thresholds freeze before marked generation.'
Write-Host "Token cap: $MaxNewTokens; output: $batch"
Write-Host 'Connect AC power, close other model jobs, and prevent sleep. Allow roughly 2-4 hours.'
if ($DryRun) { return }
if (-not (Test-Path -LiteralPath $python)) { throw 'Python environment not found' }
Push-Location $repo
try {
    # Preparation creates the fresh output directory before native logs are opened.
    & $python -B -X utf8 scripts/gm_confirmation.py prepare --batch $batch --seed $Seed --token-cap $MaxNewTokens
    if ($LASTEXITCODE -ne 0) { throw 'Plan preparation failed' }
    $manifest = Join-Path $batch 'prompts.jsonl'
    Invoke-LoggedNative -Executable $python -Arguments @('-B','-X','utf8','-u','scripts/gm_reproduce.py','generate','--mechanism','tournament','--mode','plain','--prompts',$manifest,'--limit','80','--seed',"$Seed",'--max-new-tokens',"$MaxNewTokens",'--output',(Join-Path $batch 'plain')) -LogPath (Join-Path $batch 'plain.log')
    Invoke-LoggedNative -Executable $python -Arguments @('-B','-X','utf8','scripts/gm_confirmation.py','calibrate','--batch',$batch) -LogPath (Join-Path $batch 'calibration.log')
    foreach ($mechanism in @('tournament','league','hybrid')) {
        Invoke-LoggedNative -Executable $python -Arguments @('-B','-X','utf8','scripts/gm_confirmation.py','check','--batch',$batch) -LogPath (Join-Path $batch "$mechanism-plan-check.log")
        Write-Host "Starting $mechanism : 20 marked evaluation responses."
        Invoke-LoggedNative -Executable $python -Arguments @('-B','-X','utf8','-u','scripts/gm_reproduce.py','generate','--mechanism',$mechanism,'--mode','watermarked','--prompts',$manifest,'--limit','20','--seed',"$Seed",'--max-new-tokens',"$MaxNewTokens",'--output',(Join-Path $batch $mechanism)) -LogPath (Join-Path $batch "$mechanism.log")
    }
    Invoke-LoggedNative -Executable $python -Arguments @('-B','-X','utf8','scripts/gm_confirmation.py','evaluate','--batch',$batch) -LogPath (Join-Path $batch 'confirmation.log')
    Write-Host "Finished. Read $batch\confirmation.md"
} finally { Pop-Location }
