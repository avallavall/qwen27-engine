# q27 engine vs vLLM on all three cards, text + vision + long context.
#
#   powershell -ExecutionPolicy Bypass -File vllm-compare\run_benchmark.ps1 [-SkipEngine] [-SkipVllm] [-OutDir <dir>]
#
# 1) Engine, as it runs every day: main server (cards 0+1, vision, 262k context) + subagent server (card 2,
#    text only, 64k). Text requests go to whichever server has fewer in flight; images and the long prompt
#    go to the main server only. q27 stays up for this part.
# 2) vLLM (Docker in WSL2, run_vllm.sh): Qwen3.8-27B FP8, pipeline parallel over cards 0,1,2, vision, 180k
#    context, KV int8, no MTP (see run_vllm.sh). q27 must stop for this part (it needs all the VRAM), so Qwen Code and the
#    qwen-main/qwen-lite helpers are offline until step 3.
# 3) vLLM is removed and q27 is started again, ALWAYS (finally), in its own window, outside this script's
#    process tree, so stopping this script never takes the servers down.
# Results: <OutDir>\results.jsonl (one line per run), *.log, vram.txt, summary.md.
#   -Only "image:8,long:1"  runs only those scenario:concurrency cells (to redo the ones that failed).
param(
  [switch]$SkipEngine,
  [switch]$SkipVllm,
  [string]$OutDir = "",
  [string]$Only = ""
)
$OnlySet = @(); if ($Only) { $OnlySet = $Only.Split(",") | ForEach-Object { $_.Trim() } }
$ErrorActionPreference = "Continue"     # native tools (wsl, python) write to stderr; that is not an error
$Root    = $PSScriptRoot
$Repo    = Split-Path $Root
if (-not $OutDir) { $OutDir = Join-Path $Root ("results\run-" + (Get-Date -Format "yyyyMMdd-HHmm")) }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Jsonl   = Join-Path $OutDir "results.jsonl"
$LogFile = Join-Path $OutDir "driver.log"
$Arranca = Join-Path $Repo "arranca-q27-pp.ps1"
$Bench   = Join-Path $Root "bench_serve.py"
$script:q27Stopped = $false
$script:vllmStarted = $false

function Log($m) {
  $l = "$(Get-Date -Format s)  $m"
  Write-Host $l
  for ($i = 0; $i -lt 10; $i++) {          # another reader may hold the file for a moment
    try { Add-Content -Path $LogFile -Value $l -ErrorAction Stop; return } catch { Start-Sleep -Milliseconds 200 }
  }
}

function Get-WslPath($p) {
  # C:\foo\bar -> /mnt/c/foo/bar
  return ("/mnt/" + $p.Substring(0, 1).ToLower() + "/" + $p.Substring(3)).Replace('\', '/')
}

function Test-Health($url) {
  try { return ((Invoke-RestMethod "$url/health" -TimeoutSec 3).status -eq "ok") } catch { return $false }
}

function Snap-Vram($what) {
  $v = (nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader) -join " | "
  Add-Content -Path (Join-Path $OutDir "vram.txt") -Value "$(Get-Date -Format s)  $what  :: $v"
  Log "VRAM $what :: $v"
}

function Restore-Q27 {
  if (-not $script:q27Stopped) { return }
  Log ">> starting q27 again (own window, outside this process tree) ..."
  Start-Process -FilePath "cmd.exe" -WorkingDirectory $Repo -WindowStyle Hidden `
    -ArgumentList "/c start `"Arrancar qwen27`" /min powershell.exe -ExecutionPolicy Bypass -File `"$Arranca`""
  for ($i = 0; $i -lt 60; $i++) {
    if ((Test-Health "http://127.0.0.1:8080") -and (Test-Health "http://127.0.0.1:8082")) { break }
    Start-Sleep -Seconds 3
  }
  $script:q27Stopped = $false
  Log (">> q27 health: main " + (Test-Health "http://127.0.0.1:8080") + ", subagent " + (Test-Health "http://127.0.0.1:8082"))
}

function Run-Suite($label, $main, $extra, $key) {
  $env:Q27_BENCH_KEY = $key
  $log = Join-Path $OutDir "$label.log"
  $common = @("--label", $label, "--json-out", $Jsonl, "--base-url", $main)
  $plan = @(
    @("--scenario", "text",  "--concurrency", "1", "--requests", "6",  "--completion", "512"),
    @("--scenario", "text",  "--concurrency", "4", "--requests", "12", "--completion", "512"),
    @("--scenario", "text",  "--concurrency", "8", "--requests", "16", "--completion", "512"),
    @("--scenario", "image", "--concurrency", "1", "--requests", "4",  "--completion", "256"),
    @("--scenario", "image", "--concurrency", "4", "--requests", "8",  "--completion", "256"),
    @("--scenario", "image", "--concurrency", "8", "--requests", "16", "--completion", "256"),
    @("--scenario", "long",  "--concurrency", "1", "--requests", "1",  "--completion", "128", "--long-tokens", "100000")
  )
  foreach ($p in $plan) {
    if ($OnlySet.Count -gt 0 -and ($OnlySet -notcontains ("{0}:{1}" -f $p[1], $p[3]))) { continue }
    $a = $common + $p
    if ($extra) { $a += @("--extra-text-url", $extra) }
    Log ("[$label] " + ($p -join " "))
    & python $Bench @a 2>&1 | Tee-Object -FilePath $log -Append | Out-Host
  }
}

try {
  Log "=== benchmark start; results in $OutDir ==="
  $key = ""
  $envFile = Join-Path $env:USERPROFILE ".qwen\.env"
  if (Test-Path $envFile) {
    $line = Get-Content $envFile | Where-Object { $_ -match '^\s*QWEN_LOCAL_API_KEY\s*=' } | Select-Object -First 1
    if ($line) { $key = ($line -replace '^\s*QWEN_LOCAL_API_KEY\s*=\s*', '').Trim().Trim('"').Trim("'") }
  }
  Log ("engine API key found: " + ($key -ne ""))

  # ---- 1) engine (q27 stays up)
  if (-not $SkipEngine) {
    if (-not ((Test-Health "http://127.0.0.1:8080") -and (Test-Health "http://127.0.0.1:8082"))) {
      Log "q27 is not up (both servers needed): start it first (arranca-q27-pp.ps1)"; throw "q27 not up"
    }
    Snap-Vram "engine loaded"
    Run-Suite "engine" "http://127.0.0.1:8080/v1" "http://127.0.0.1:8082/v1" $key
    Snap-Vram "engine after"
  }

  # ---- 2) vLLM (q27 down)
  if (-not $SkipVllm) {
    $ip = ((wsl -d Ubuntu-24.04 -- hostname -I) -join " ").Trim() -split '\s+' | Select-Object -First 1
    $vurl = "http://${ip}:8000/v1"
    # WSL powers the distro off when no wsl.exe session is attached for a while, even with a container
    # serving requests (it happened at 18:08 on 2026-12-01, mid-run). Keep one session open for the whole leg.
    $script:keeper = Start-Process -FilePath "wsl.exe" -ArgumentList @("-d", "Ubuntu-24.04", "--", "sleep", "86400") `
      -WindowStyle Hidden -PassThru
    Log ">> stopping q27 (Qwen Code and the qwen helpers are offline from here until the restore) ..."
    $script:q27Stopped = $true
    Get-Process q27_server -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 8
    Snap-Vram "q27 stopped"
    Log ">> starting vLLM (PP=3, FP8, vision, 180k, KV int8) at $vurl ..."
    $script:vllmStarted = $true
    & wsl -d Ubuntu-24.04 -- bash (Get-WslPath (Join-Path $Root "run_vllm.sh")) 2>&1 |
      Tee-Object -FilePath (Join-Path $OutDir "vllm-start.log") | Out-Host
    if ($LASTEXITCODE -eq 0) {
      Snap-Vram "vLLM loaded"
      Run-Suite "vllm" $vurl "" ""
      Snap-Vram "vLLM after"
    } else {
      Log ">> vLLM did not start; see vllm-start.log (full container log: /tmp/q27-vllm.log in WSL)"
    }
  }
}
catch {
  Log ("ERROR: " + $_.Exception.Message)
}
finally {
  if ($script:vllmStarted) {
    Log ">> saving the vLLM container log and removing the container ..."
    & wsl -d Ubuntu-24.04 -- docker logs q27-vllm 2>&1 | Out-File -Encoding utf8 (Join-Path $OutDir "vllm-container.log")
    & wsl -d Ubuntu-24.04 -- docker rm -f q27-vllm 2>&1 | Out-Null
    Start-Sleep -Seconds 5
  }
  if ($script:keeper) { Stop-Process -Id $script:keeper.Id -Force -ErrorAction SilentlyContinue }
  Restore-Q27
  if (Test-Path $Jsonl) {
    & python (Join-Path $Root "summarize.py") $Jsonl 2>&1 | Out-File -Encoding utf8 (Join-Path $OutDir "summary.md")
    Log ">> summary: $(Join-Path $OutDir 'summary.md')"
  }
  Log "=== driver exited ==="
}
