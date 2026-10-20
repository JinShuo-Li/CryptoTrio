param(
    [ValidateSet('tournament', 'league', 'both', 'hybrid', 'hybrid-compare')][string]$Mechanism = 'both',
    [ValidateRange(128, 1024)][int]$MaxNewTokens = 512,
    [int]$Seed = 20261019,
    [string]$Python = '',
    [string]$Prompts = '',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'native-log.ps1')
$activeModel = Get-Content -LiteralPath (Join-Path $repo 'models\model-lock.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $Python) {
    $envName = if ($activeModel.python_environment) { $activeModel.python_environment } else { '.venv' }
    if ($envName -notin @('.venv', '.venv-qwen35')) { throw 'Unknown model environment' }
    $Python = Join-Path $repo "$envName\Scripts\python.exe"
}
$promptPath = if ($Prompts) { (Resolve-Path -LiteralPath $Prompts).Path } else { Join-Path $repo 'backend\examples\gm-scale-prompts.jsonl' }
$manifest = @(Get-Content -LiteralPath $promptPath -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$batch = Join-Path $repo "outputs\manual-$stamp"
$profiles = if ($Mechanism -eq 'both') { @('tournament', 'league') } elseif ($Mechanism -eq 'hybrid-compare') { @('tournament', 'hybrid') } else { @($Mechanism) }
Write-Host "Model: $($activeModel.model_id)"
Write-Host "Python: $Python"
Write-Host "Plan: $($manifest.Count * 2 * $profiles.Count) outputs; cap $MaxNewTokens tokens; output $batch"
Write-Host 'Connect AC power, close the chat model service, and prevent sleep for this run.'
if ($DryRun) { return }
if (-not (Test-Path -LiteralPath $Python)) { throw 'Python environment not found' }
New-Item -ItemType Directory -Path $batch | Out-Null
Push-Location $repo
try {
    foreach ($profile in $profiles) {
        $run = Join-Path $batch $profile
        Write-Host "Starting $profile. Each completed sample is flushed to samples.jsonl. Ctrl+C stops the run."
        Invoke-LoggedNative -Executable $Python -Arguments @('-B', '-X', 'utf8', '-u', 'scripts/gm_reproduce.py', 'generate', '--mechanism', $profile, '--prompts', $promptPath, '--limit', "$($manifest.Count)", '--max-new-tokens', "$MaxNewTokens", '--seed', "$Seed", '--output', $run) -LogPath (Join-Path $batch "$profile.log")
        Invoke-LoggedNative -Executable $Python -Arguments @('-B', '-X', 'utf8', 'scripts/evaluate_gm_scale.py', '--run', $run, '--prompts', $promptPath) -LogPath (Join-Path $batch "$profile-evaluation.log")
    }
    if ($Mechanism -eq 'hybrid-compare') {
        Invoke-LoggedNative -Executable $Python -Arguments @('-B', '-X', 'utf8', 'scripts/compare_gm_hybrid.py', '--batch', $batch, '--prompts', $promptPath) -LogPath (Join-Path $batch 'comparison.log')
    }
    Write-Host "Finished. Review each profile's evaluation.json under $batch."
} finally { Pop-Location }
