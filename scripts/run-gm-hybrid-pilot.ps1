param(
    [ValidateRange(128, 1024)][int]$MaxNewTokens = 512,
    [int]$Seed = 20261020,
    [string]$Python = '',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Write-Host 'Fixed 80:20 hybrid pilot: 12 new prompts, 6 calibration + 6 evaluation.'
Write-Host 'Tournament and hybrid each generate plain/marked pairs: 48 outputs total.'
& (Join-Path $PSScriptRoot 'run-gm-batch.ps1') -Mechanism hybrid-compare -MaxNewTokens $MaxNewTokens -Seed $Seed -Python $Python -Prompts (Join-Path $repo 'backend\examples\gm-hybrid-pilot-prompts.jsonl') -DryRun:$DryRun
