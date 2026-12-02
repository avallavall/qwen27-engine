# Starts the q27 engine in place of a llama-server that runs on port 8080 (drop-in replacement): same port, the API
# key that Qwen Code sends, vision on, reasoning effort medium. Qwen Code (and other clients) need no config change.
# With a third card it also starts a subagent server on port 8082 (one card, 64k context, no vision).
# Usage:  powershell -File arranca-q27.ps1            ->  main http://127.0.0.1:8080, subagents :8082
#         powershell -File arranca-q27.ps1 -NoSub     ->  main server only
#         powershell -File arranca-q27.ps1 -Parallel 1  ->  the main server serves one request at a time (largest context)
# The main server serves -Parallel requests at the same time (default 2: the first gets the largest context that fits,
# the others -SlotCtx each); all of them advance in one batched step, about 1.6x the total speed of one.
#         powershell -File arranca-q27.ps1 -Port 8081 -SubPort 8083  (test ports; a running llama-server must stop
#                                                       first: both need the VRAM)
# Cards: by default the main server takes the card that drives the screen plus the next card, and the subagent
# server takes the card that is left. -Devices "1,0" and -SubDevice 2 choose them by hand.
# The API key is read when the script runs: -ApiKey, else $env:Q27_API_KEY, else QWEN_LOCAL_API_KEY from
# ~\.qwen\.env (the key Qwen Code sends). It is never written to a file. Both servers use the same key.
param(
  [int]$Port = 8080,
  [string]$Bind = "0.0.0.0",     # 0.0.0.0 = reachable over LAN and VPN, as production
  [string]$ApiKey = "",
  [string]$Effort = "medium",    # default reasoning effort: low, medium, xhigh (high is taken as xhigh)
  [int]$Ctx = 0,                 # 0 = the largest context that fits (262144 with q8_0 KV; less with -Parallel 2+)
  [int]$Parallel = 2,            # requests the main server serves at the same time (1-4); each extra one takes memory
  [int]$SlotCtx = 65536,         # context of each extra request slot (the first slot gets the rest)
  [ValidateSet("q8_0", "f16")]
  [string]$Kv = "q8_0",          # KV cache type: q8_0 (default) or f16 (-Kv f16)
  [string]$Model = "",           # model files: see Find-ModelFile below
  [string]$Mmproj = "",
  [string]$Devices = "",         # main server cards, e.g. "1,0"; empty = the screen card first, then the next card
  [switch]$NoSub,                # do not start the subagent server
  [int]$SubPort = 8082,
  [string]$SubDevice = "",       # subagent server card; empty = the first card the main server does not use
  [int]$SubCtx = 65536           # fits one 16 GB card with q8_0 KV and 512-token prompt batches (peak 15.6 GB)
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"   # same card order as nvidia-smi
if ($Kv -eq "f16") { $env:Q27_KV = "f16" } else { Remove-Item Env:Q27_KV -ErrorAction SilentlyContinue }

$Exe    = ".\build\q27_server.exe"
# Model files: -Model / -Mmproj, else $env:Q27_MODEL / $env:Q27_MMPROJ, else models\ in this repo, else a
# qwen38_27\models\Qwen3.8-27B folder next to this repo.
function Find-ModelFile([string]$given, [string]$envName, [string]$file) {
  if ($given) { return $given }
  $e = [Environment]::GetEnvironmentVariable($envName)
  if ($e) { return $e }
  foreach ($d in @((Join-Path $PSScriptRoot "models"), (Join-Path $PSScriptRoot "..\qwen38_27\models\Qwen3.8-27B"))) {
    $p = Join-Path $d $file
    if (Test-Path $p) { return (Resolve-Path $p).Path }
  }
  return (Join-Path (Join-Path $PSScriptRoot "models") $file)
}
$Modelo = Find-ModelFile $Model "Q27_MODEL" "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
$Mmproj = Find-ModelFile $Mmproj "Q27_MMPROJ" "mmproj-Qwen3.8-27B-BF16.gguf"
New-Item -ItemType Directory -Force ".\logs" | Out-Null
$Log    = ".\logs\arranque-q27.log"
$SubLog = ".\logs\arranque-q27-sub.log"
$Url    = "http://127.0.0.1:$Port"
$SubUrl = "http://127.0.0.1:$SubPort"

foreach ($f in @($Exe, $Modelo)) {
  if (-not (Test-Path $f)) { Write-Host "MISSING: $f" -ForegroundColor Red; exit 1 }
}
if (-not $NoSub -and $SubPort -eq $Port) { Write-Host "-SubPort must differ from -Port." -ForegroundColor Red; exit 1 }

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

# ---- other servers hold the VRAM: stop them all (this script starts both q27 servers again)
$otros = @(Get-Process llama-server, q27_server -ErrorAction SilentlyContinue)
if ($otros.Count -gt 0) {
  $otros | ForEach-Object { Write-Host "running: $($_.ProcessName) (PID $($_.Id))" -ForegroundColor Yellow }
  $r = Read-Host "Stop it and start q27 instead? [y/N]"
  if ($r -notmatch '^(y|yes|s|si)$') { Write-Host "Nothing changed." ; exit 1 }
  $otros | ForEach-Object { Stop-Process -Id $_.Id -Force }
  Start-Sleep -Seconds 3
}

# ---- cards
$tarjetas = @(nvidia-smi --query-gpu=index,name,memory.used,display_active --format=csv,noheader)
$tarjetas | ForEach-Object { Write-Host "  $_" }
if ($tarjetas.Count -lt 2) {
  Write-Host "Only $($tarjetas.Count) card found. The model needs two." -ForegroundColor Red
  Write-Host "Turn on ALL docks BEFORE the PC (OcuLink is not hot-plug)." -ForegroundColor Yellow
  exit 1
}
$indices  = @($tarjetas | ForEach-Object { [int](($_ -split ',')[0].Trim()) })
$pantalla = @($tarjetas | Where-Object { ($_ -split ',')[3].Trim() -eq "Enabled" } | ForEach-Object { [int](($_ -split ',')[0].Trim()) })
if (-not $Devices) {
  # The server keeps 600 MB free for the desktop on the first card and runs the image encoder on the last card,
  # so the screen card goes first. The screen card is also the one with the least free VRAM: a one-card subagent
  # server does not fit there next to the desktop.
  $primera = if ($pantalla.Count -gt 0) { $pantalla[0] } else { $indices[0] }
  $orden = @($primera) + @($indices | Where-Object { $_ -ne $primera })
  $Devices = "$($orden[0]),$($orden[1])"
}
$principal = @($Devices -split ',' | ForEach-Object { [int]$_.Trim() })
if (-not $NoSub -and -not $SubDevice) {
  $libre = @($indices | Where-Object { $principal -notcontains $_ })
  if ($libre.Count -gt 0) { $SubDevice = "$($libre[0])" }
  else { Write-Host "No third card: the subagent server does not start." -ForegroundColor Yellow; $NoSub = $true }
}

$comunes = @("-m", $Modelo, "--host", $Bind, "--reasoning-effort", $Effort,
             "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0")
$argumentos = $comunes + @("--port", "$Port", "--devices", $Devices)
$vis = "text only"
if (Test-Path $Mmproj) {
  $argumentos += @("--mmproj", $Mmproj, "--image-min-tokens", "1024")   # encoder on the last card
  $vis = "vision ON"
}
if ($Ctx -gt 0) { $argumentos += @("--ctx", "$Ctx") }
if ($Parallel -gt 1) { $argumentos += @("--parallel", "$Parallel", "--sub-ctx", "$SlotCtx") }

# Starts one server, waits for /health and sends one real request. Returns the process, or $null if it failed.
function Start-Q27([string]$nombre, [string[]]$argus, [string]$url, [string]$log) {
  $srv = Start-Process -FilePath $Exe -ArgumentList $argus -PassThru -NoNewWindow `
          -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  # wait for /health (about 10 s when the model file is in the OS cache, 1-2 min cold)
  $listo = $false
  for ($i = 0; $i -lt 300; $i++) {
    try { if ((Invoke-RestMethod "$url/health" -TimeoutSec 2).status -eq "ok") { $listo = $true; break } } catch {}
    if ($srv.HasExited) { break }
    Start-Sleep -Seconds 2
  }
  if (-not $listo) {
    Write-Host "`n$nombre DID NOT START. Last lines:" -ForegroundColor Red
    Get-Content "$log.err" -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
    return $null
  }
  Get-Content "$log.err" -Tail 1 | ForEach-Object { Write-Host $_ }   # Write-Host: the function returns only $srv
  $cab = @{ "Authorization" = "Bearer $ApiKey" }
  try {
    $p = Invoke-RestMethod "$url/props" -Headers $cab -TimeoutSec 10
    Write-Host ("  context {0} tokens, KV {1}, vision {2}" -f $p.default_generation_settings.n_ctx, $p.kv_cache_type, $p.modalities.vision) -ForegroundColor Green
    if ($p.total_slots -gt 1) {
      Write-Host ("  {0} requests at the same time; context of each: {1} tokens" -f $p.total_slots, ($p.slot_ctx -join ' / ')) -ForegroundColor Green
    }
  } catch {}
  try {
    $cuerpo = @{ messages = @(@{ role = "user"; content = "Say OK." }); max_tokens = 200 } | ConvertTo-Json -Depth 5
    $r = Invoke-RestMethod "$url/v1/chat/completions" -Method Post -Body $cuerpo -ContentType "application/json" -Headers $cab -TimeoutSec 180
    Write-Host "  OK: it generates ($([math]::Round($r.timings.predicted_per_second,1)) tok/s cold): $($r.choices[0].message.content.Trim())" -ForegroundColor Green
  } catch {
    Write-Host "  FAIL: it loaded but did not generate." -ForegroundColor Red
    Get-Content "$log.err" -Tail 6 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
  }
  return $srv
}

# VRAM in use per card, from nvidia-smi: @{ index = MiB }
function Get-Vram {
  $m = @{}
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | ForEach-Object {
    $c = $_ -split ','
    $m[[int]$c[0].Trim()] = [int]$c[1].Trim()
  }
  return $m
}

# Compares the cards a server really took (VRAM grew by 1 GB or more since $antes) with the cards it was asked to use.
# Prints the result and adds it to logs\arranque-q27-cards.log, so every start leaves a record of the layout.
function Test-Cards([string]$nombre, [hashtable]$antes, [string]$pedidas) {
  $ahora = Get-Vram
  $reales = @($ahora.Keys | Where-Object { $ahora[$_] - $antes[$_] -ge 1024 } | Sort-Object)
  $esperadas = @($pedidas -split ',' | ForEach-Object { [int]$_.Trim() } | Sort-Object)
  $linea = "$(Get-Date -Format s)  $nombre : asked cards $pedidas, VRAM grew on cards $($reales -join ',')"
  if (($reales -join ',') -eq ($esperadas -join ',')) { Write-Host "  OK  $linea" -ForegroundColor Green }
  else { $linea = "WRONG CARDS  $linea"; Write-Host "  $linea" -ForegroundColor Red }
  Add-Content -Path ".\logs\arranque-q27-cards.log" -Value $linea
}

$env:Q27_API_KEY = $ApiKey   # the server reads the key from the environment, not from the command line
Write-Host "`nstarting q27 on $Url, cards $Devices (KV $Kv, effort $Effort, $vis; key from $fuente; log: $Log)" -ForegroundColor Cyan
$antes = Get-Vram
$srv = Start-Q27 "q27" $argumentos $Url $Log
if (-not $srv) { exit 1 }
Test-Cards "main server" $antes $Devices

$sub = $null
if (-not $NoSub) {
  # One card, no vision. 512-token prompt batches need ~550 MB less VRAM than 2048 (about 15% slower prompts),
  # which leaves room for the 64k context. Smaller RAM prompt cache: subagent sequences are short.
  $subArgs = $comunes + @("--port", "$SubPort", "--devices", $SubDevice, "--ctx", "$SubCtx", "--cache-ram", "4096")
  Write-Host "`nstarting the subagent server on $SubUrl, card $SubDevice (context $SubCtx, text only; log: $SubLog)" -ForegroundColor Cyan
  $env:Q27_PREFILL_BATCH = "512"
  $antes = Get-Vram
  $sub = Start-Q27 "subagent server" $subArgs $SubUrl $SubLog
  Remove-Item Env:Q27_PREFILL_BATCH
  if ($sub) { Test-Cards "subagent server" $antes $SubDevice }
  else { Write-Host "  The main server keeps running." -ForegroundColor Yellow }
}

$usadas = @(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | ForEach-Object { [int]$_ }
Write-Host "`n  VRAM: $($usadas -join ' + ') MiB" -ForegroundColor Green
Write-Host "  READY  ->  $Url" -ForegroundColor Green
if ($sub) { Write-Host "  subagents ->  $SubUrl" -ForegroundColor Green }
Write-Host "  stop   ->  Get-Process q27_server | Stop-Process -Force" -ForegroundColor DarkGray
Write-Host "  back to llama.cpp -> stop q27, then start llama-server again`n" -ForegroundColor DarkGray
if ($sub) { Wait-Process -Id $srv.Id, $sub.Id } else { Wait-Process -Id $srv.Id }
