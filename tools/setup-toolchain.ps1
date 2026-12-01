# Portable build toolchain for this PC, no admin rights and nothing installed system-wide:
#   CUDA 13.4 (nvcc 13.4.59, the compiler of the old PC's build) -> %USERPROFILE%\cuda\v13.4 (where tools\env.bat looks)
#   CMake 4.3.3 -> %LOCALAPPDATA%\Programs\CMake ; Ninja -> %LOCALAPPDATA%\Programs\Ninja
# Only the CUDA parts the engine needs (compiler, runtime headers and static runtime, driver API import library).
# Each CUDA archive is checked against the SHA-256 of NVIDIA's manifest. Re-running skips what is already there.
#   powershell -ExecutionPolicy Bypass -File tools\setup-toolchain.ps1
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$cuda = Join-Path $env:USERPROFILE "cuda\v13.4"
$progs = Join-Path $env:LOCALAPPDATA "Programs"
$tmp = Join-Path $env:TEMP "q27-toolchain"
New-Item -ItemType Directory -Force -Path $tmp, $cuda, $progs | Out-Null

function Expand-Into($zip, $dest) {
  # The archives have one top folder; merge its contents into $dest.
  $x = Join-Path $tmp ("x-" + [IO.Path]::GetFileNameWithoutExtension($zip))
  if (Test-Path $x) { Remove-Item -Recurse -Force $x }
  Expand-Archive -Path $zip -DestinationPath $x
  $top = Get-ChildItem $x | Select-Object -First 1
  $src = if ((Get-ChildItem $x).Count -eq 1 -and $top.PSIsContainer) { $top.FullName } else { $x }
  Copy-Item -Path (Join-Path $src "*") -Destination $dest -Recurse -Force
  Remove-Item -Recurse -Force $x
}

# ---- CUDA 13.4.1 redist (nvcc 13.4.59)
if (-not (Test-Path (Join-Path $cuda "bin\nvcc.exe"))) {
  $base = "https://developer.download.nvidia.com/compute/cuda/redist/"
  $man = Invoke-RestMethod ($base + "redistrib_13.4.1.json")
  foreach ($p in "cuda_nvcc", "cuda_crt", "libnvvm", "cuda_cudart", "cccl", "cuda_nvdisasm", "cuda_cuobjdump") {
    $w = $man.$p.'windows-x86_64'
    $zip = Join-Path $tmp ([IO.Path]::GetFileName($w.relative_path))
    if (-not (Test-Path $zip)) { Invoke-WebRequest ($base + $w.relative_path) -OutFile $zip }
    $h = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
    if ($h -ne $w.sha256) { throw "checksum mismatch for $p" }
    Expand-Into $zip $cuda
    "CUDA {0,-15} {1}" -f $p, $man.$p.version
  }
}
& (Join-Path $cuda "bin\nvcc.exe") --version | Select-Object -Last 2

# ---- CMake 4.3.3 (the version of the old PC's build)
$cm = Join-Path $progs "CMake"
if (-not (Test-Path (Join-Path $cm "bin\cmake.exe"))) {
  $zip = Join-Path $tmp "cmake.zip"
  Invoke-WebRequest "https://github.com/Kitware/CMake/releases/download/v4.3.3/cmake-4.3.3-windows-x86_64.zip" -OutFile $zip
  New-Item -ItemType Directory -Force -Path $cm | Out-Null
  Expand-Into $zip $cm
}
& (Join-Path $cm "bin\cmake.exe") --version | Select-Object -First 1

# ---- Ninja (latest release)
$nj = Join-Path $progs "Ninja"
if (-not (Test-Path (Join-Path $nj "ninja.exe"))) {
  $rel = Invoke-RestMethod "https://api.github.com/repos/ninja-build/ninja/releases/latest" -Headers @{ "User-Agent" = "q27-setup" }
  $asset = $rel.assets | Where-Object { $_.name -eq "ninja-win.zip" } | Select-Object -First 1
  $zip = Join-Path $tmp "ninja-win.zip"
  Invoke-WebRequest $asset.browser_download_url -OutFile $zip
  New-Item -ItemType Directory -Force -Path $nj | Out-Null
  Expand-Archive -Path $zip -DestinationPath $nj -Force
}
"ninja " + (& (Join-Path $nj "ninja.exe") --version)
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
