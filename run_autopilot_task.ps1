# Task Scheduler entry point for the autopilot (Mon-Fri 08:25 IST).
# Self-exits after the 15:30 IST close via --exit-at-close; all output is
# appended to logs\autopilot_task.out.log. (run_autopilot.ps1 remains the
# manual/interactive launcher and is unchanged.)
# Market alerts (Shock/NewsNow/Pre-Market) come from the Cloudflare Worker
# (stockalerts.femezone.com) which runs even with this laptop OFF, so the
# laptop autopilot only does 3-agent trade signals here (--no-shock etc.)
# to avoid duplicate Telegram messages from two systems.
$ErrorActionPreference = 'Continue'
$Here = $PSScriptRoot
$LogDir = Join-Path $Here 'logs'
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$OutLog = Join-Path $LogDir 'autopilot_task.out.log'
$Python = 'C:\Users\HP\AppData\Local\Programs\Python\Python314\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    $Python = (Get-Command py -ErrorAction SilentlyContinue).Source
}
Set-Location -LiteralPath $Here
if ($Python -like '*py.exe') {
    & $Python -3.14 -u (Join-Path $Here 'trading_autopilot.py') --poll-seconds 300 --exit-at-close --no-shock --no-newsnow --no-premarket *>> $OutLog
} else {
    & $Python -u (Join-Path $Here 'trading_autopilot.py') --poll-seconds 300 --exit-at-close --no-shock --no-newsnow --no-premarket *>> $OutLog
}
exit $LASTEXITCODE
