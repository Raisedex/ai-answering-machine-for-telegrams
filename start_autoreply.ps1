param(
    [switch]$Detached
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv311\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python not found: $python"
}

$args = @(
    "-u",
    "bot.py"
)
$logsDir = Join-Path $PSScriptRoot "logs"
if (-not (Test-Path -LiteralPath $logsDir)) {
    New-Item -Path $logsDir -ItemType Directory | Out-Null
}

if ($Detached) {
    $authState = @'
import asyncio
from telethon import TelegramClient
from config import API_ID, API_HASH, SESSION_NAME

async def main():
    c = TelegramClient(SESSION_NAME, API_ID, API_HASH)
    await c.connect()
    ok = await c.is_user_authorized()
    await c.disconnect()
    print("1" if ok else "0")

asyncio.run(main())
'@ | & $python - 2>$null
    if ($LASTEXITCODE -ne 0 -or ($authState | Select-Object -Last 1).Trim() -ne "1") {
        throw "First run requires interactive login. Start once without -Detached, enter Telegram code, then run -Detached."
    }
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $outLog = Join-Path $logsDir "bot_${stamp}.out.log"
    $errLog = Join-Path $logsDir "bot_${stamp}.err.log"
    $proc = Start-Process -FilePath $python -ArgumentList $args -WorkingDirectory $PSScriptRoot -RedirectStandardOutput $outLog -RedirectStandardError $errLog -WindowStyle Hidden -PassThru
    Write-Host ("Auto-reply bot started in background. PID={0}" -f $proc.Id)
    Write-Host ("Logs: {0} | {1}" -f $outLog, $errLog)
    exit 0
}

& $python @args
