# Starts the q27 engine: the model at 6 bits (Q6_K) split BY LAYERS over all the cards. One server, vision on, on
# port 8080: the main session and the subagents share its request slots. The API key is the one Qwen Code sends.
# Quality (2026-12-01, 2040 positions, reference Q8_0): Q6_K has a mean KLD of 0.0028 and the same top token in 98.3%
# of positions. Speed for one request on 3 x RTX 5060 Ti: about 44 tok/s.
# It serves 3 requests at the same time, in one batched step: a main session of -MainCtx tokens (180,224, what Qwen
# Code is set to) and 2 subagent slots that share the rest: 180,224 + 2 x 137,728 (2026-12-02, q8_0 KV, vision on).
# A request that does not fit a subagent slot waits for the main one.
# Usage:  powershell -File arranca-q27-pp.ps1                 ->  http://127.0.0.1:8080
#         powershell -File arranca-q27-pp.ps1 -Port2 8082     ->  a second port of the same server
#         powershell -File arranca-q27-pp.ps1 -Parallel 1     ->  one request at a time, the whole context for it
#         powershell -File arranca-q27-pp.ps1 -Kv f16         ->  f16 KV cache (about half the context)
#         powershell -File arranca-q27-pp.ps1 -Model x.gguf   ->  another model file
# The API key is read when the script runs: -ApiKey, else $env:Q27_API_KEY, else QWEN_LOCAL_API_KEY from
# ~\.qwen\.env (the key Qwen Code sends). It is never written to a file.
param(
  [int]$Port = 8080,
  [int]$Port2 = 0,               # a second port of the same server (same request slots); 0 = none
  [string]$Bind = "0.0.0.0",     # 0.0.0.0 = reachable over LAN and VPN, as production
  [string]$ApiKey = "",
  [string]$Effort = "medium",    # default reasoning effort: low, medium, xhigh
  [int]$Ctx = 0,                 # 0 = the largest context that fits (262144 with q8_0 KV)
  [int]$Parallel = 3,            # requests served at the same time (1-4): a main session and
                                 # 2 subagents; 1 = one at a time
  [int]$MainCtx = 180224,        # context of the first slot (the main session; Qwen Code is set to 180,224); the other
                                 # slots share the rest equally. 0 = the others get -SlotCtx each, the first the rest
  [int]$SlotCtx = 65536,         # with -MainCtx 0: context of each extra request slot (the first slot gets the rest)
  [ValidateSet("q8_0", "f16")]
  [string]$Kv = "q8_0",
  [string]$Model = "",           # a GGUF by hand (else the Q6_K file in models\)
  [string]$Mmproj = "",
  [switch]$NoVision,
  [string]$Devices = "",         # cards in pipeline order, e.g. "0,1,2"; empty = the screen card first, then the rest
  [string]$Layers = ""           # layers per card, e.g. "20,24,20"; empty = planned from the free VRAM
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"   # same card order as nvidia-smi
if ($Kv -eq "f16") { $env:Q27_KV = "f16" } else { Remove-Item Env:Q27_KV -ErrorAction SilentlyContinue }

$Exe = ".\build\q27_server.exe"
$dir = Join-Path $PSScriptRoot "models"
if (-not $Model) { $Model = Join-Path $dir "Qwen3.8-27B-Q6_K-mtp.gguf" }
if (-not $Mmproj) { $Mmproj = Join-Path $dir "mmproj-Qwen3.8-27B-BF16.gguf" }
New-Item -ItemType Directory -Force ".\logs" | Out-Null
$Log = ".\logs\arranque-q27-pp.log"
$Url = "http://127.0.0.1:$Port"
foreach ($f in @($Exe, $Model)) {
  if (-not (Test-Path $f)) { Write-Host "MISSING: $f" -ForegroundColor Red; exit 1 }
}
$Model = (Resolve-Path $Model).Path

# ---- API key (never printed, never saved)
if (-not $ApiKey) { $ApiKey = $env:Q27_API_KEY }
$fuente = "-ApiKey / Q27_API_KEY"
if (-not $ApiKey) {
  $envFile = Join-Path $env:USERPROFILE ".qwen\.env"
  if (Test-Path $envFile) {
    $line = Get-Content $envFile | Where-Object { $_ -match '^\s*QWEN_LOCAL_API_KEY\s*=' } | Select-Object -First 1
    if ($line) { $ApiKey = ($line -replace '^\s*QWEN_LOCAL_API_KEY\s*=\s*', '').Trim().Trim('"').Trim("'") }
  }
  $fuente = "~\.qwen\.env (QWEN_LOCAL_API_KEY)"
}
if (-not $ApiKey) {
  Write-Host "No API key found (-ApiKey, Q27_API_KEY or ~\.qwen\.env). The server would be open; stopping." -ForegroundColor Red
  exit 1
}

# ---- other servers hold the VRAM: stop them
$otros = @(Get-Process llama-server, q27_server -ErrorAction SilentlyContinue)
if ($otros.Count -gt 0) {
  $otros | ForEach-Object { Write-Host "running: $($_.ProcessName) (PID $($_.Id))" -ForegroundColor Yellow }
  $r = Read-Host "Stop it and start q27 again? [y/N]"
  if ($r -notmatch '^(y|yes|s|si)$') { Write-Host "Nothing changed." ; exit 1 }
  $otros | ForEach-Object { Stop-Process -Id $_.Id -Force }
  Start-Sleep -Seconds 3
}

# ---- cards: the screen card first (the server keeps 600 MB free for the desktop on the first card)
$tarjetas = @(nvidia-smi --query-gpu=index,name,memory.used,display_active --format=csv,noheader)
$tarjetas | ForEach-Object { Write-Host "  $_" }
$indices  = @($tarjetas | ForEach-Object { [int](($_ -split ',')[0].Trim()) })
$pantalla = @($tarjetas | Where-Object { ($_ -split ',')[3].Trim() -eq "Enabled" } | ForEach-Object { [int](($_ -split ',')[0].Trim()) })
if (-not $Devices) {
  $primera = if ($pantalla.Count -gt 0) { $pantalla[0] } else { $indices[0] }
  $Devices = (@($primera) + @($indices | Where-Object { $_ -ne $primera })) -join ","
}
$n = @($Devices -split ',').Count
if ($n -lt 2) { Write-Host "The 6-bit model needs at least two cards (found $n)." -ForegroundColor Red; exit 1 }

$argumentos = @("-m", $Model, "--host", $Bind, "--port", "$Port", "--devices", $Devices, "--split", "layer",
                "--reasoning-effort", $Effort, "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0")
if ($Port2 -gt 0) { $argumentos += @("--port2", "$Port2") }
if ($Layers) { $argumentos += @("--pp-layers", $Layers) }
if ($Ctx -gt 0) { $argumentos += @("--ctx", "$Ctx") }
if ($Parallel -gt 1) {
  $argumentos += @("--parallel", "$Parallel")
  if ($MainCtx -gt 0) { $argumentos += @("--main-ctx", "$MainCtx") } else { $argumentos += @("--sub-ctx", "$SlotCtx") }
}
$vis = "text only"
if (-not $NoVision -and (Test-Path $Mmproj)) {
  $argumentos += @("--mmproj", (Resolve-Path $Mmproj).Path, "--image-min-tokens", "1024")
  $vis = "vision ON"
}

$env:Q27_API_KEY = $ApiKey   # the server reads the key from the environment, not from the command line
$puertos = if ($Port2 -gt 0) { "$Url and :$Port2" } else { $Url }
Write-Host "`nstarting q27 ($(Split-Path $Model -Leaf), layer split over cards $Devices, KV $Kv, effort $Effort, $vis; key from $fuente) on $puertos; log: $Log" -ForegroundColor Cyan
$srv = Start-Process -FilePath $Exe -ArgumentList $argumentos -PassThru -NoNewWindow -RedirectStandardOutput $Log -RedirectStandardError "$Log.err"
$listo = $false
for ($i = 0; $i -lt 300; $i++) {   # about 35 s when the file is in the OS cache, 1-2 min cold
  try { if ((Invoke-RestMethod "$Url/health" -TimeoutSec 2).status -eq "ok") { $listo = $true; break } } catch {}
  if ($srv.HasExited) { break }
  Start-Sleep -Seconds 2
}
if (-not $listo) {
  Write-Host "`nq27 DID NOT START. Last lines:" -ForegroundColor Red
  Get-Content "$Log.err" -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
  exit 1
}
Get-Content "$Log.err" | Select-String "layer split|q27_server:" | ForEach-Object { Write-Host $_.Line }
$cab = @{ "Authorization" = "Bearer $ApiKey" }
try {
  $p = Invoke-RestMethod "$Url/props" -Headers $cab -TimeoutSec 10
  Write-Host ("  context {0} tokens, KV {1}, vision {2}" -f $p.default_generation_settings.n_ctx, $p.kv_cache_type, $p.modalities.vision) -ForegroundColor Green
  if ($p.total_slots -gt 1) {
    Write-Host ("  {0} requests at the same time; context of each: {1} tokens" -f $p.total_slots, ($p.slot_ctx -join ' / ')) -ForegroundColor Green
  }
} catch {}
try {
  $cuerpo = @{ messages = @(@{ role = "user"; content = "Say OK." }); max_tokens = 200 } | ConvertTo-Json -Depth 5
  $r = Invoke-RestMethod "$Url/v1/chat/completions" -Method Post -Body $cuerpo -ContentType "application/json" -Headers $cab -TimeoutSec 180
  Write-Host "  OK: it generates ($([math]::Round($r.timings.predicted_per_second,1)) tok/s cold): $($r.choices[0].message.content.Trim())" -ForegroundColor Green
} catch {
  Write-Host "  FAIL: it loaded but did not generate." -ForegroundColor Red
  Get-Content "$Log.err" -Tail 6 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
}
$usadas = @(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | ForEach-Object { [int]$_ }
Write-Host "`n  VRAM: $($usadas -join ' + ') MiB" -ForegroundColor Green
Write-Host "  READY  ->  $puertos" -ForegroundColor Green
Write-Host "  stop   ->  Get-Process q27_server | Stop-Process -Force`n" -ForegroundColor DarkGray
Wait-Process -Id $srv.Id
