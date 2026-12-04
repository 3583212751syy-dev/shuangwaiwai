# v2.2.0 上线准备：确保 8799 服务常驻 + 打开 Edge 扩展页
# 用统一分支内的服务源码；插件只加载 edge-extension/ 一套，旧 ext/ 已停用。
# 用法：powershell -ExecutionPolicy Bypass -File <仓库>\same-service\install_edge.ps1
$ErrorActionPreference = 'SilentlyContinue'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = 'C:\Users\Administrator\.workbuddy\binaries\python\envs\default\Scripts\python.exe'

# 1) 服务是否已在跑
$alive = $false
try {
    $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8799/api/health' -TimeoutSec 3
    if ($r.ok) { $alive = $true; Write-Host "服务已运行：items=$($r.items) hashes=$($r.hashes)" }
} catch { }

if (-not $alive) {
    Start-Process -FilePath $py -ArgumentList "$root\server\same_item_server.py" -WindowStyle Hidden
    Start-Sleep -Seconds 2
    try {
        $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8799/api/health' -TimeoutSec 5
        Write-Host "服务已启动：port=$($r.port)"
    } catch {
        Write-Host "服务启动失败，请手动运行 start_server.bat"
    }
}

# 2) 开机自启快捷方式（当前用户 Startup，无需管理员）
$startup = [Environment]::GetFolderPath('Startup')
$lnk = Join-Path $startup 'ML同款识别服务.lnk'
if (-not (Test-Path $lnk)) {
    $ws = New-Object -ComObject WScript.Shell
    $s = $ws.CreateShortcut($lnk)
    $s.TargetPath = $py
    $s.Arguments = '"' + $root + '\server\same_item_server.py"'
    $s.WorkingDirectory = "$root\server"
    $s.WindowStyle = 7
    $s.Description = 'ML同款识别本机服务 127.0.0.1:8799'
    $s.Save()
    Write-Host "已加入开机启动：$lnk"
} else {
    Write-Host "开机启动已存在"
}

# 3) 打开 Edge 扩展页（只加载仓库 edge-extension/ 一套；旧 ext/ 已停用，勿再加载）
$plugin = Join-Path (Split-Path -Parent $root) 'edge-extension'
Write-Host "插件目录（唯一应加载）：$plugin"
Write-Host "注意：旧 ml-same-item/ext 已改名为 ext_disabled_20261203，不要再加载，避免双浮窗。"
Start-Process 'msedge.exe' 'edge://extensions/'
