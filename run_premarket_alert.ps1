# Runner for the 08:30 pre-market alert task (invoked by Task Scheduler).
$ErrorActionPreference = 'Continue'
$Here = $PSScriptRoot
$LogDir = Join-Path $Here 'logs'
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$OutLog = Join-Path $LogDir 'premarket_task.out.log'
$Python = 'C:\Users\HP\AppData\Local\Programs\Python\Python314\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    $Python = (Get-Command py -ErrorAction SilentlyContinue).Source
}
Set-Location -LiteralPath $Here
if ($Python -like '*py.exe') {
    & $Python -3.14 (Join-Path $Here 'premarket_alert.py') *>> $OutLog
} else {
    & $Python (Join-Path $Here 'premarket_alert.py') *>> $OutLog
}
exit $LASTEXITCODE
