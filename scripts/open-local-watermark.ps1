param([string]$DataRoot, [switch]$DetectorOnly)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $DataRoot) {
    $DataRoot = $repo
    $sibling = Join-Path $repo '..\CryptoTrio'
    if (-not (Test-Path -LiteralPath (Join-Path $repo 'models\model-lock.json')) -and
        (Test-Path -LiteralPath (Join-Path $sibling 'models\model-lock.json'))) {
        $DataRoot = $sibling
    }
}
$DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
foreach ($required in @('models\model-lock.json', 'private\gm-identity.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $DataRoot $required))) {
        throw "Missing $required in $DataRoot. Follow docs/research/setup.md first, or pass -DataRoot to a prepared runtime."
    }
}
$lock = Get-Content -LiteralPath (Join-Path $DataRoot 'models\model-lock.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$envName = if ($lock.python_environment) { $lock.python_environment } else { '.venv' }
if ($envName -notin @('.venv', '.venv-qwen35')) { throw 'Unknown model environment' }
$python = Join-Path $DataRoot "$envName\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing Python environment: $python. Follow docs/research/setup.md."
}
$launchArgs = @('-B', '-X', 'utf8', '-u', (Join-Path $repo 'scripts\local_watermark.py'), '--data-root', $DataRoot, '--open-browser')
if ($DetectorOnly) { $launchArgs += '--detector-only' }
& $python @launchArgs
exit $LASTEXITCODE
