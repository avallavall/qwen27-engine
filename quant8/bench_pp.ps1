# Runs the vllm-compare benchmark plan (text, image, long context at 1/4/8 users) against a running q27 server and
# appends the results to vllm-compare\results\run-3gpu\results.jsonl under -Label, so summarize.py puts them next to
# the engine (IQ3_S) and vLLM (FP8) runs. The server must already listen on -Url.
#   powershell -ExecutionPolicy Bypass -File quant8\bench_pp.ps1 -Label q27-q8-pp
param(
  [string]$Label = "q27-q8-pp",
  [string]$Url = "http://127.0.0.1:8080/v1",
  [string]$Only = ""
)
$ErrorActionPreference = "Continue"
$Cmp = "C:\Users\vall-\Desktop\projectes\qwen27-engine\vllm-compare"
$Out = Join-Path $Cmp "results\run-3gpu"
$Jsonl = Join-Path $Out "results.jsonl"
$Log = Join-Path $Out "$Label.log"
$line = Get-Content "$env:USERPROFILE\.qwen\.env" | Where-Object { $_ -match '^\s*QWEN_LOCAL_API_KEY\s*=' } | Select-Object -First 1
$env:Q27_BENCH_KEY = ($line -replace '^\s*QWEN_LOCAL_API_KEY\s*=\s*', '').Trim().Trim('"').Trim("'")
$OnlySet = @(); if ($Only) { $OnlySet = $Only.Split(",") | ForEach-Object { $_.Trim() } }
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
  $a = @("--label", $Label, "--json-out", $Jsonl, "--base-url", $Url) + $p
  Add-Content -Path $Log -Value ("$(Get-Date -Format s)  [$Label] " + ($p -join " "))
  & python (Join-Path $Cmp "bench_serve.py") @a 2>&1 | Tee-Object -FilePath $Log -Append | Out-Host
}
& python (Join-Path $Cmp "summarize.py") $Jsonl 2>&1 | Out-File -Encoding utf8 (Join-Path $Out "summary.md")
Add-Content -Path $Log -Value "$(Get-Date -Format s)  === bench done ==="
