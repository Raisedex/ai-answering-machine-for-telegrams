Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $PSScriptRoot

$stopScript = Join-Path $PSScriptRoot "stop_autoreply.ps1"
if (Test-Path -LiteralPath $stopScript) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File $stopScript | Out-Null
}

$logsDir = Join-Path $PSScriptRoot "logs"
if (-not (Test-Path -LiteralPath $logsDir)) {
    New-Item -Path $logsDir -ItemType Directory | Out-Null
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logPath = Join-Path $logsDir "bot_${stamp}.full.log"
New-Item -Path $logPath -ItemType File -Force | Out-Null

$runScript = Join-Path $PSScriptRoot "run_bot_console.ps1"
$watchScript = Join-Path $PSScriptRoot "watch_bot_log.ps1"

Start-Process -FilePath powershell `
    -ArgumentList @(
        "-NoExit",
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", $runScript,
        "-LogPath", $logPath
    ) | Out-Null

Start-Process -FilePath powershell `
    -ArgumentList @(
        "-NoExit",
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", $watchScript,
        "-LogPath", $logPath
    ) | Out-Null

Write-Host "Started 2 terminals:"
Write-Host "1) bot console"
Write-Host "2) live log tail"
Write-Host ("Log file: {0}" -f $logPath)
