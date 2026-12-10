# StockApp background autopilot — runs alerts even when the browser page is closed.
# Usage:
#   .\run_autopilot.ps1                    (loop mode, every 5 min)
#   .\run_autopilot.ps1 --once --force    (single cycle test)
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AutopilotArgs
)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

# Ensure alerts config exists next to the code (gitignored, never pushed).
# The secrets file holds your Telegram/WhatsApp [alerts] section.
$secrets = Join-Path $PSScriptRoot ".streamlit\secrets.toml"
if (-not (Test-Path $secrets)) {
    Write-Host "Missing .streamlit\secrets.toml — copy it from your old stockapp folder or create [alerts] section. See secrets.stockapp.toml.example" -ForegroundColor Yellow
    exit 1
}

Write-Host "Starting StockApp autopilot (Shock + NewsNow + Pre-Market + 3-Agent)... Ctrl+C to stop." -ForegroundColor Green
& py -3.14 -u trading_autopilot.py @AutopilotArgs
exit $LASTEXITCODE
