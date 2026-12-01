# Lists (and only on request deletes) the large leftovers of the 8-bit work and of the vLLM comparison.
# Nothing here is used by the q27 servers: the files they load (Q8_0, Q6_K, IQ3_S GGUFs and the mmproj in
# qwen38_27\models\Qwen3.8-27B) are NOT on this list and this script never touches them.
#   powershell -ExecutionPolicy Bypass -File quant8\limpieza.ps1               -> list the groups, sizes, what is left
#   powershell -ExecutionPolicy Bypass -File quant8\limpieza.ps1 -Borrar A,C   -> delete groups A and C (asks first)
param([string[]]$Borrar = @())
$ErrorActionPreference = "Stop"
$m = "C:\Users\vall-\Desktop\projectes\qwen38_27\models"
$distro = "Ubuntu-24.04"

$grupos = [ordered]@{
  "A" = @{ desc = "Quantization intermediates (Windows): the original BF16 weights, the BF16 GGUF, the quality-test files. Only needed to make other quantizations (quant8\*.sh) or to repeat the KLD measurements."
           win = @("$m\Qwen3.8-27B-BF16-hf", "$m\work-8bit") }
  "B" = @{ desc = "vLLM benchmark model (WSL): official FP8 checkpoint and vLLM's compile cache. Only needed to run vLLM again (vllm-compare)."
           wsl = @("/home/vall/vllm-models/Qwen3.8-27B-FP8", "/home/vall/vllm-models/cache") }
  "C" = @{ desc = "Obsolete copies (WSL) from the first vLLM attempt with Qwen Code: GGUF Q4_K_XL and mmproj. Nothing uses them."
           wsl = @("/home/vall/vllm-models/Qwen3.8-27B-UD-Q4_K_XL.gguf", "/home/vall/vllm-models/mmproj-Qwen3.8-27B-BF16.gguf") }
  "D" = @{ desc = "Tools (WSL): the vLLM 0.32 Docker images (they share their layers: about 38.5 GB together) and the llama.cpp checkout. Needed by vLLM AND by quant8\*.sh (conversion, quantization)."
           img = @("q27-vllm:0.32.0", "vllm/vllm-openai:v0.32.0-cu129-ubuntu2404"); wsl = @("/home/vall/llama.cpp") }
}

function Size-Win($p) { if (Test-Path $p) { return (Get-ChildItem $p -Recurse -File -Force | Measure-Object -Sum Length).Sum } else { return $null } }
function Size-Wsl($p) {
  $o = (& wsl -d $distro -- du -sb $p 2>$null)
  if ($LASTEXITCODE -ne 0 -or -not $o) { return $null }
  return [double](($o | Select-Object -First 1) -split '\s+')[0]
}
function Size-Img($i) {
  $o = (& wsl -d $distro -- docker image inspect --format "{{.Size}}" $i 2>$null)
  if ($LASTEXITCODE -ne 0 -or -not $o) { return $null }
  return [double]($o | Select-Object -First 1)
}
function Fmt($b) { if ($null -eq $b) { "  (gone)" } else { "{0,8:N1} GB" -f ($b / 1GB) } }

$total = 0
foreach ($k in $grupos.Keys) {
  $g = $grupos[$k]
  Write-Host "`n[$k] $($g.desc)" -ForegroundColor Cyan
  foreach ($p in @($g.win)) { if ($p) { $s = Size-Win $p; if ($s) { $total += $s }; Write-Host "  $(Fmt $s)  $p" } }
  foreach ($p in @($g.wsl)) { if ($p) { $s = Size-Wsl $p; if ($s) { $total += $s }; Write-Host "  $(Fmt $s)  wsl:$p" } }
  foreach ($i in @($g.img)) { if ($i) { $s = Size-Img $i; Write-Host "  $(Fmt $s)  docker image $i (layers shared)" } }
}
Write-Host ("`nFiles and folders above: {0:N1} GB (Docker images not counted)." -f ($total / 1GB))

if ($Borrar.Count -eq 0) {
  Write-Host "Nothing deleted. To delete: -Borrar A  (or A,B,C,D)." -ForegroundColor DarkGray
  exit 0
}
$sel = @($Borrar | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToUpper() } | Where-Object { $_ })
foreach ($k in $sel) { if (-not $grupos.Contains($k)) { Write-Host "Unknown group $k (A, B, C, D)." -ForegroundColor Red; exit 1 } }
$r = Read-Host "Delete group(s) $($sel -join ', ')? This cannot be undone [y/N]"
if ($r -notmatch '^(y|yes|s|si)$') { Write-Host "Nothing deleted."; exit 0 }
$tocoWsl = $false
foreach ($k in $sel) {
  $g = $grupos[$k]
  foreach ($p in @($g.win)) { if ($p -and (Test-Path $p)) { Remove-Item -Recurse -Force $p; Write-Host "deleted $p" } }
  foreach ($i in @($g.img)) { if ($i) { & wsl -d $distro -- docker rmi $i 2>&1 | Out-Null; $tocoWsl = $true; Write-Host "removed docker image $i" } }
  foreach ($p in @($g.wsl)) { if ($p) { & wsl -d $distro -- rm -rf $p; $tocoWsl = $true; Write-Host "deleted wsl:$p" } }
}
if ($tocoWsl) {
  Write-Host "`nWSL keeps its disk file (ext4.vhdx) at its largest size: the space freed inside WSL is not given back to" -ForegroundColor Yellow
  Write-Host "Windows by itself. To give it back, with nothing running in WSL:  wsl --shutdown  then" -ForegroundColor Yellow
  Write-Host "  wsl --manage $distro --set-sparse true   (WSL then returns freed space to Windows automatically)" -ForegroundColor Yellow
}
