[CmdletBinding()]
param(
    [ValidateSet('.venv', '.venv312')][string]$EnvironmentName = '.venv',
    [switch]$SkipFFmpegInstall
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $ProjectRoot

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw 'Python Launcher (py.exe) is required. Install Python 3.12 or 3.13 from python.org, then rerun this script.'
}

$Python = $null
foreach ($Version in @('3.12', '3.13')) {
    & py "-$Version" -c 'import sys; print(sys.version)' *> $null
    if ($LASTEXITCODE -eq 0) { $Python = "py -$Version"; break }
}
if (-not $Python) { throw 'Python 3.12 or 3.13 is required.' }

if (-not (Test-Path (Join-Path $EnvironmentName 'Scripts\python.exe'))) {
    & py "-$Version" -m venv $EnvironmentName
    if ($LASTEXITCODE -ne 0) { throw "Failed to create $EnvironmentName with Python $Version." }
}
$VenvPython = Join-Path $ProjectRoot (Join-Path $EnvironmentName 'Scripts\python.exe')
& $VenvPython -m pip install --upgrade pip 'setuptools<82' wheel
if ($LASTEXITCODE -ne 0) { throw 'Failed to upgrade pip build tools.' }

& $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'Failed to install PyTorch from the official CUDA 12.8 wheel index.' }
& $VenvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& $VenvPython -m pip install -e . --no-deps
if ($LASTEXITCODE -ne 0) { throw 'Failed to install goalX in editable mode.' }

$FfmpegPackageRoots = @(Get-ChildItem (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages') -Directory -Filter 'Gyan.FFmpeg.Shared_*' -ErrorAction SilentlyContinue)
foreach ($PackageRoot in $FfmpegPackageRoots) {
    $FfmpegBin = Get-ChildItem -LiteralPath $PackageRoot.FullName -Directory -ErrorAction SilentlyContinue |
        ForEach-Object { Join-Path $_.FullName 'bin' } |
        Where-Object { Test-Path (Join-Path $_ 'ffmpeg.exe') } |
        Select-Object -First 1
    if ($FfmpegBin) { $env:Path = "$FfmpegBin;$env:Path"; break }
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and -not $SkipFFmpegInstall) {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Gyan.FFmpeg.Shared --exact --scope user --silent --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) { Write-Warning 'FFmpeg installation via winget did not complete; install FFmpeg and add its bin folder to PATH.' }
    } else {
        Write-Warning 'FFmpeg is not on PATH and winget is unavailable. Install FFmpeg separately for video I/O.'
    }
}
$UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
$MachinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
if ($UserPath -or $MachinePath) { $env:Path = "$UserPath;$MachinePath;$env:Path" }
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    ffmpeg -version | Select-Object -First 1
} else {
    Write-Warning 'FFmpeg is installed or required but still not resolvable from PATH; restart PowerShell or add the FFmpeg bin directory to your user PATH.'
}

& $VenvPython -c 'import torch; print("torch",torch.__version__,"CUDA",torch.version.cuda,"available",torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU fallback")'
if ($LASTEXITCODE -ne 0) { throw 'PyTorch verification failed.' }
Write-Host "Environment ready: $VenvPython"
