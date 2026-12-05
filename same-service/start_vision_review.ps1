param(
    [string]$InstallDir = 'D:\ai-tools\ml-same-item\vision-review',
    [int]$Port = 8818,
    [ValidateRange(1, 16)][int]$Threads = 3,
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
$install = (Resolve-Path -LiteralPath $InstallDir).Path
$runtime = Join-Path $install 'llama-b13004\llama-server.exe'
$modelDir = Join-Path $install 'qwen3-vl-4b'
$files = [ordered]@{
    'model.gguf' = '66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a'
    'mmproj.gguf' = '30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d'
}
if (!(Test-Path -LiteralPath $runtime -PathType Leaf)) {
    throw "llama.cpp b13004 CPU runtime is missing: $runtime"
}
foreach ($name in $files.Keys) {
    $path = Join-Path $modelDir $name
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Qwen3-VL 4B weight is missing: $path"
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $files[$name]) {
        throw "SHA-256 mismatch: $path"
    }
}
if ($VerifyOnly) {
    Write-Output 'Qwen3-VL 4B weights verified'
    return
}
$keyFile = Join-Path $modelDir 'local-api-key.txt'
if (!(Test-Path -LiteralPath $keyFile)) {
    $key = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
    [IO.File]::WriteAllText($keyFile, $key)
}
$modelPath = Join-Path $modelDir 'model.gguf'
$projector = Join-Path $modelDir 'mmproj.gguf'
& $runtime -m $modelPath --mmproj $projector --alias qwen3-vl-4b --host 127.0.0.1 --port $Port --api-key-file $keyFile --no-ui -t $Threads -tb $Threads -c 2048 -np 1 -ngl 0 --image-max-tokens 256 --no-warmup
exit $LASTEXITCODE
