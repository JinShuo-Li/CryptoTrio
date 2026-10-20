$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'native-log.ps1')
$repo = Split-Path -Parent $PSScriptRoot
$directory = Join-Path $repo ("outputs\native-log-test-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $directory | Out-Null
$successLog = Join-Path $directory 'success.log'
Invoke-LoggedNative -Executable $env:ComSpec -Arguments @('/d', '/c', 'echo progress & echo warning 1>&2 & exit /b 0') -LogPath $successLog
$text = Get-Content -LiteralPath $successLog -Raw
if ($text -notmatch 'progress' -or $text -notmatch 'warning') { throw 'Both streams must be logged' }
$failedCorrectly = $false
try {
    Invoke-LoggedNative -Executable $env:ComSpec -Arguments @('/d', '/c', 'echo failed 1>&2 & exit /b 7') -LogPath (Join-Path $directory 'failure.log')
} catch {
    if ($_.Exception.Message -notmatch 'code 7') { throw }
    $failedCorrectly = $true
}
if (-not $failedCorrectly) { throw 'Nonzero native exit code was ignored' }
if ($ErrorActionPreference -ne 'Stop') { throw 'Caller error preference changed' }
Write-Host 'PASS: stderr warning continues, both streams logged, exit code 7 fails, caller settings preserved. No model loaded.'
