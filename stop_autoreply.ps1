Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$targets = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match "bot\.py" }

if (-not $targets) {
    Write-Host "No running bot.py process found."
    exit 0
}

$targets | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

Write-Host ("Stopped bot processes: " + (($targets | Select-Object -ExpandProperty ProcessId) -join ", "))
