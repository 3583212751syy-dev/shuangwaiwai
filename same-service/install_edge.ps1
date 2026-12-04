[CmdletBinding()]
param(
    [string] $DataDir = (Join-Path $PSScriptRoot 'data'),
    [string] $PythonPath,
    [switch] $SkipStartup
)
$ErrorActionPreference = 'Stop'
$service = Join-Path $PSScriptRoot 'server\same_item_server.py'
$extension = Join-Path (Split-Path -Parent $PSScriptRoot) 'edge-extension'
if (-not (Test-Path -LiteralPath (Join-Path $extension 'manifest.json'))) {
    throw "Extension manifest missing: $extension"
}
if (-not $PythonPath) {
    $PythonPath = Join-Path $env:USERPROFILE '.workbuddy\binaries\python\envs\default\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $PythonPath)) {
        $PythonPath = (Get-Command python.exe).Source
    }
}
$PythonPath = (Resolve-Path -LiteralPath $PythonPath).Path
& $PythonPath -c 'import numpy, PIL'
if ($LASTEXITCODE -ne 0) { throw "Install numpy and Pillow in $PythonPath." }

$DataDir = [IO.Path]::GetFullPath($DataDir)
$arguments = '"{0}" --data-dir "{1}\."' -f $service, $DataDir.TrimEnd('\')
$healthUrl = 'http://127.0.0.1:8799/api/health'
$listener = Get-NetTCPConnection -State Listen -LocalPort 8799 -ErrorAction SilentlyContinue
if ($listener) {
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener[0].OwningProcess)"
    if (-not $owner.CommandLine -or -not $owner.CommandLine.Contains($arguments)) {
        throw "Port 8799 is already in use by PID $($listener[0].OwningProcess)."
    }
} else {
    $process = Start-Process -FilePath $PythonPath -ArgumentList $arguments -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
}

$health = $null
for ($attempt = 0; $attempt -lt 20; $attempt++) {
    try {
        $health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 1
        if ($health.ok -and $health.port -eq 8799) { break }
    } catch {
        if ($process -and $process.HasExited) {
            throw "The same-item service exited with code $($process.ExitCode)."
        }
    }
    Start-Sleep -Milliseconds 250
}
if (-not ($health.ok -and $health.port -eq 8799)) { throw "Service health check failed: $healthUrl" }

if (-not $SkipStartup) {
    $link = Join-Path ([Environment]::GetFolderPath('Startup')) 'ML同款识别服务.lnk'
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($link)
    if ((Test-Path -LiteralPath $link) -and ($shortcut.TargetPath -ne $PythonPath -or $shortcut.Arguments -ne $arguments)) {
        $backup = Join-Path $PSScriptRoot 'data\startup-backup'
        New-Item -ItemType Directory -Force -Path $backup | Out-Null
        $backupName = 'same-item-{0:yyyyMMdd-HHmmss-fff}.lnk' -f (Get-Date)
        Copy-Item -LiteralPath $link -Destination (Join-Path $backup $backupName)
    }
    $shortcut.TargetPath = $PythonPath
    $shortcut.Arguments = $arguments
    $shortcut.WorkingDirectory = $PSScriptRoot
    $shortcut.WindowStyle = 7
    $shortcut.Description = 'ML same-item service (127.0.0.1:8799)'
    $shortcut.Save()
}

Write-Host "Service healthy: $($health.items) items, $($health.hashes) hashes"
Write-Host "Data directory: $DataDir"
Write-Host "Load this extension in Edge: $extension"
