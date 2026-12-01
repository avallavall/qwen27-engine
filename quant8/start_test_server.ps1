# Test helper: start the branch's q27_server (layer split) in the background, wait for /health, print the plan lines.
#   powershell -File quant8\start_test_server.ps1 [-Quant Q8_0] [-Pipe 1] [-Extra "--ctx 65536"]
param([string]$Quant = "Q8_0", [string]$Pipe = "1", [string]$Extra = "", [string]$Devices = "0,1,2")
$root = Split-Path $PSScriptRoot
Set-Location $root
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:Q27_PP_PIPE = $Pipe
$line = Get-Content "$env:USERPROFILE\.qwen\.env" | Where-Object { $_ -match '^\s*QWEN_LOCAL_API_KEY\s*=' } | Select-Object -First 1
$env:Q27_API_KEY = ($line -replace '^\s*QWEN_LOCAL_API_KEY\s*=\s*', '').Trim().Trim('"').Trim("'")
$d = Join-Path $root "..\qwen38_27\models\Qwen3.8-27B"
$files = @{ "Q8_0" = "Qwen3.8-27B-Q8_0-mtp.gguf"; "Q6_K" = "Qwen3.8-27B-Q6_K-mtp.gguf"; "IQ3_S" = "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf" }
$a = @("-m", (Join-Path $d $files[$Quant]), "--host", "127.0.0.1", "--port", "8080", "--port2", "8082", "--devices", $Devices,
       "--mmproj", (Join-Path $d "mmproj-Qwen3.8-27B-BF16.gguf"), "--image-min-tokens", "1024", "--reasoning-effort", "medium",
       "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0")
if ($Extra) { $a += $Extra.Split(" ") }
$p = Start-Process -FilePath .\build\q27_server.exe -ArgumentList $a -PassThru -NoNewWindow -RedirectStandardOutput pp-server.log -RedirectStandardError pp-server.log.err
for ($i = 0; $i -lt 150; $i++) {
  try { if ((Invoke-RestMethod "http://127.0.0.1:8080/health" -TimeoutSec 2).status -eq "ok") { break } } catch {}
  if ($p.HasExited) { "EXITED"; break }
  Start-Sleep -Seconds 2
}
Get-Content pp-server.log.err | Select-String "layer split|q27_server:|error" | ForEach-Object { $_.Line }
"PID $($p.Id)  (Q27_PP_PIPE=$Pipe)"
