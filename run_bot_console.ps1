param(
    [Parameter(Mandatory = $true)]
    [string]$LogPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Continue"
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

# In pwsh, do not convert native stderr lines into terminating PowerShell errors.
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $false
}

Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv311\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python not found: $python"
}

Write-Host "Bot console started."
Write-Host "Log file: $LogPath"
Write-Host "Config source: config.py + settings.env (if present)"
Write-Host ""

$pythonArgs = @(
    "-u",
    ".\bot.py"
)
& $python @pythonArgs 2>&1 |
    ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) {
            # Convert merged native stderr records into plain text log lines.
            $_.ToString()
        } else {
            [string]$_
        }
    } |
    Tee-Object -FilePath $LogPath -Append
$exitCode = $LASTEXITCODE

Write-Host ""
Write-Host ("Bot process finished with exit code: {0}" -f $exitCode)
