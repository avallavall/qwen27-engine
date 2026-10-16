# Performance

This document gives the measured speed and accuracy of qwen27-engine, how they were measured, and where the time
goes. The design behind the numbers is in [ARCHITECTURE.md](ARCHITECTURE.md). The raw measurement log of the whole
project is in [PLAN.md](../PLAN.md).

## Contents

- [Test system](#test-system)
- [Method](#method)
- [Results against llama.cpp](#results-against-llamacpp)
- [Accuracy](#accuracy)
- [Where the time goes](#where-the-time-goes)
- [Hardware limits](#hardware-limits)
- [Optimization history](#optimization-history)
- [What a faster PCIe link would give](#what-a-faster-pcie-link-would-give)
- [Reproduce](#reproduce)

## Test system

| Part | Value |
|---|---|
| GPUs | 2x NVIDIA GeForce RTX 5060 Ti 16 GB (36 SMs, 32 MB L2, GDDR7), driver 616.64 (WDDM) |
| Link | each card on PCIe 3.0 x4; no peer-to-peer access (GeForce on Windows) |
| CPU, RAM | AMD Ryzen 5 9600X, 32 GB |
| OS, toolchain | Windows 11, CUDA 13.4, MSVC 2022 |
| Card 0 | also drives the desktop (about 0.8-1.6 GB in use); with a busy desktop its GEMVs run 8-10% slower than card 1's (see below) |
| Memory clocks | until 2026-10-07 (second round) one card ran without its memory overclock; from the third round 14,651 / 14,451 MHz |
| Model | `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (12.1 GB) with `mmproj-Qwen3.8-27B-BF16.gguf` |
| llama.cpp | the production build of this PC: `-sm tensor`, MTP drafting (3 drafts, probabilistic), flash attention, f16 KV cache (`bench\run-llama.ps1`) |

## Method

- **Head-to-head** (`bench\compare.py`): both servers start with 180,224 tokens of context, vision and MTP on, and
  answer the same requests. Text runs use prompts of 1k, 30k, 100k and 150k tokens; the first run of each depth
  reads the prompt, the next three resend it (prompt cache). Each run generates 400 tokens at the model's default
  sampling settings. The image runs change one pixel per run, so no cache can reuse the image. The agent run
  replays the 11 requests of a recorded Qwen Code session in order.
- **Decode step time** is generation time divided by the number of steps (tokens minus accepted drafts). Unlike
  tok/s it does not depend on how many drafts happen to be accepted.
- **Accuracy** compares the full output distributions of both engines on the same tokens (mean KL divergence and
  same top token), with llama.cpp's `llama-perplexity` or with own reference files from `bench\llama_ref.exe`.
- **Kernel times** come from GPU time stamps inside the CUDA graphs (`Q27_PROF=1`). Nsight Systems cannot trace the
  engine's graphs with this driver.
- Card 0 also drives the desktop, which adds noise of about ±2%. Settings were compared with `bench\ab.py`, which
  runs them in turns.

## Results against llama.cpp

Four runs of the same head-to-head script. The engine columns are the first complete version (2026-10-06), the
second speed round and the third (current) round, all on 2026-10-06/07. llama.cpp was measured again together with
the third round (2026-10-07, quiet desktop, memory overclock on both cards); its earlier run gave the same numbers
within 1-2%. All engine runs use the default q8_0 KV cache; llama.cpp uses an f16 cache. The next section repeats
the second-round run with an f16 cache in the engine.

| Test | llama.cpp | Engine, first | Engine, round 2 | Engine, round 3 | Now vs llama.cpp |
|---|---|---|---|---|---|
| Decode step at 1k context, ms | 37.1 | 24.2 | 22.5 | **20.9** | 1.78x |
| Decode step at 30k, ms | 39.9 | 26.4 | 24.3 | **22.9** | 1.74x |
| Decode step at 100k, ms | 47.8 | 30.6 | 28.6 | **27.3** | 1.75x |
| Decode step at 150k, ms | 52.4 | 34.3 | 31.9 | **30.5** | 1.72x |
| Generation at 1k, tok/s | 76 | 117 | 122 | **133** | 1.74x |
| Generation at 30k, tok/s | 71 | 106 | 115 | **124** | 1.75x |
| Generation at 100k, tok/s | 56 | 90 | 99 | **104** | 1.85x |
| Generation at 150k, tok/s | 52 | 83 | 84 | **93** | 1.77x |
| Prompt reading to 1k, tok/s | 523 | 655 | 1,245 | **1,255** | 2.40x |
| Prompt reading to 30k, tok/s | 664 | 789 | 1,507 | **1,522** | 2.29x |
| Prompt reading 30k → 100k, tok/s | 535 | 645 | 1,249 | **1,214** | 2.27x |
| Prompt reading 100k → 150k, tok/s | 426 | 495 | 974 | **967** | 2.27x |
| Resent 1k prompt, time to first token, ms | 175 | 65 | 61 | **38** | 4.6x |
| Resent 150k prompt, time to first token, ms | 670 | 82 | 78 | **55** | 12.2x |
| Image 800 x 600 (1,036 tokens), total s | 3.78 | 2.77 | 2.03 | **2.41** | 1.56x |
| Image 3840 x 2160 (4,099 tokens), total s | 12.68 | 7.27 | 5.24 | **4.93** | 2.57x |
| Qwen Code session replay, total s | 90.3 | 73.9 | 48.6 | **46.6** | 1.94x |
| ... of which prompt reading, s | 55.2 | 47.3 | 25.9 | **26.5** | 2.08x |
| VRAM per card at the end, GB | 15.2 + 15.4 | 10.9 + 11.3 | 11.5 + 11.9 | 12.5 + 12.3 | |
| Load time, s | 9.0 | 10.1 | 10.3 | 13.1 | |

Notes:

- Draft acceptance was 0.57-0.62 in all runs (round 3: 0.594-0.614, llama.cpp 0.572-0.619). The decode step time
  does not depend on it; tok/s does.
- The resent prompts start 23 ms sooner than in round 2: the restore point is the last checkpoint, which now comes
  from the VRAM staging buffer.
- The small-image mean includes a one-time 1.3 s cost in its first run: that request pushed the 150k conversation
  out of the cards, and the server copied it to RAM first. The other two runs took 1.9 and 2.0 s, as in round 2.
- At 100k llama.cpp reused 29k tokens from its cache and read 70,986 tokens; the engine read 70,667. The rate is
  per token read.
- In the agent replay both engines read the same 34.6k of 212.6k prompt tokens; the rest came from the prompt
  cache.
- VRAM: card 0's number includes the desktop. Round 3 keeps a copy of the token embedding on each card (+0.4 GB).
- Load time is measured from the start script to the first good `/health`. In round 3 the background
  re-quantization of the MTP block slowed the load; a fix after the benchmark brought the engine's own count from
  10.5 s to 9.6 s (9.4 s without the re-quantization).

### Like for like: both engines with an f16 KV cache

Second round (2026-10-07), the same head-to-head with `Q27_KV=f16` in the engine (`bench\out\cmp_q27v2_f16.json`). With an f16 cache, prompt
attention also uses the f16 Q K^T path, as llama.cpp does.

| Test | llama.cpp, f16 KV | Engine, f16 KV | Engine, q8_0 KV (default) | f16 vs llama.cpp |
|---|---|---|---|---|
| Decode step at 1k / 30k / 100k / 150k, ms | 37.1 / 40.4 / 47.6 / 53.3 | 22.7 / 25.6 / 32.7 / 37.4 | 22.5 / 24.3 / 28.6 / 31.9 | 1.63 / 1.58 / 1.46 / 1.43x |
| Generation at the same depths, tok/s | 76 / 70 / 57 / 52 | 124 / 114 / 85 / 73 | 122 / 115 / 99 / 84 | 1.39-1.64x |
| Prompt reading to 1k / 30k, 30k → 100k, 100k → 150k, tok/s | 517 / 664 / 534 / 427 | 1,212 / 1,390 / 1,031 / 741 | 1,245 / 1,507 / 1,249 / 974 | 1.73-2.34x |
| Image 3840 x 2160, total s | 12.53 | 4.99 | 5.24 | 2.51x |
| Qwen Code session replay, total s | 93.4 | 49.5 | 48.6 | 1.89x |
| VRAM per card at the end, GB | 14.5 + 15.4 | 14.3 + 14.7 | 11.5 + 11.9 | |

The kernels and the speculative decoding give the engine its lead at every depth. The q8_0 cache adds speed only
where attention reads a lot of cache: 1% of the step time at 1k, 15% at 150k. It also halves the cache memory, so
the full 262,144-token context fits with vision. Its effect on accuracy is in [PRECISION.md](PRECISION.md#kv-cache).

## Accuracy

All results above use the defaults: a q8_0 KV cache, the int8 wire between the cards and int8 prompt attention.
On the same tokens, the engine's output distribution differs from llama.cpp's (f16 KV cache) by a mean KL
divergence of 0.0005-0.001, with the same top token at 98.4-99.3% of positions. llama.cpp's own batch and
one-token modes differ by 0.001 and 98.8%. [PRECISION.md](PRECISION.md) lists every approximation with its
measured cost, the long-context retrieval test, and the comparison with an f16 KV cache.

## Where the time goes

### One decode step at 1k context (third round, 22.7 ms with time stamps)

| Part | Card 0 (desktop) | Card 1 | Floor |
|---|---|---|---|
| Weight GEMVs of the 4-token verify pass (5.7 GB) | 16.1 ms | 14.9 ms | 12.7 ms at 450 GB/s |
| Cross-card sums (128 per pass) | 3.1 ms | 4.4 ms | about 17 µs of link time each |
| Other kernels of the pass (delta rule, attention, norms) | 1.2 ms | 1.1 ms | |
| MTP catch-up and 3 drafts (Q4_K drafter) | 2.2 ms | 2.2 ms | |
| Sampling and acceptance | 0.1 ms | 0.1 ms | |

The two cards meet 128 times per step, so the slower card sets the pace. With a busy desktop (video, browsers) card
0 runs the same GEMVs 8-10% slower than card 1 (`bench_gemv` alone: 337-346 against 374-376 GB/s at 4 columns),
although its raw memory bandwidth is higher: Windows shares the card between the desktop and the engine. Card 1 then
waits about 13 µs in each sum. Driving the monitor from another GPU would remove this (estimate: -1.2 ms per step).

Inside a sum (`Q27_SUMPROF=1`, 4 rows, slower card): write the own partial 9.4 µs, flag and wait 2 µs, read the
peer's partial 8 µs. The link moves about 46 KB per sum at about 2.7 GB/s and does not read and write at the same
time faster than one direction. Attention grows with the context: at 150k a step takes about 9 ms more than at 1k.

Nsight Compute on the GEMVs (`bench/ncu_gemv.sh`, 4 columns, cold caches): DRAM 76-89% busy, 155-168 registers per
thread, so only 12 warps fit per SM; 46-70% of the stall samples wait on global loads. Two cheap fixes failed (an
L2 prefetch two steps ahead in the loop, and a register cap for 16 warps per SM; see the history). A load path
through shared memory with asynchronous copies would be the next step, for all 10 weight types.

### One prompt batch at 30k context (2048 tokens, card 1, 1.36 s)

| Part | Share |
|---|---|
| Quantized GEMMs (int8 tensor cores) | about 70% |
| Attention | about 8% (grows with depth) |
| Waiting for the cross-card exchange | about 5% |
| Gated DeltaNet recurrence | about 5% |
| Norms, SwiGLU, gates, other | about 10% |

With the exchange switched off (test switch `Q27_PF_NOEX=1`, wrong results) a batch takes 1.17 s, 14% less. Part
of that cost is the wait above; the rest is copy-engine traffic that slows the GEMMs a little.

The GEMMs reach 64-72 TOPS for IQ2_XXS, IQ3_XXS, IQ3_S and IQ4_XS, and 40-45 TOPS for Q2_K, Q4_K, Q6_K, IQ2_S,
IQ2_XS and IQ1_M (`bench_gemm` at 2048 rows). The specified int8 tensor-core peak of the card is about 190 TOPS.
Nsight Compute (5120 x 17408, 2048 rows) shows where the time goes: DRAM is 5-7% busy and the tensor pipe 20-44%;
the rest is the work that unpacks the codebooks and applies the scales. IQ3_S: 56% of the issue slots busy, stalls
spread over the math pipe, the shared-memory queue and barriers. Q4_K: 235 registers per thread, 17% occupancy,
stalls on shared-memory results. The slower types hold about 8% of the weights; at IQ3_S speed prompt reading
would gain about 3%.

## Hardware limits

Measured on this rig with `bench\hw.cu` and `tools\bench_link2.cu`:

| Quantity | Card 0 | Card 1 |
|---|---|---|
| Memory read bandwidth, large stream | 452 GB/s (431 before the memory overclock) | 448 GB/s (440) |
| Kernel launch, outside / inside a CUDA graph | 7.0 / 1.6 µs | 7.0 / 1.6 µs |
| Copy engine, device to host / host to device | 3.55 / 3.58 GB/s | 3.56 / 3.60 GB/s |

Link from a kernel to mapped pinned host memory (40 KB per kernel, the size of one cross-card sum; the same on
both cards, alone or together):

| Access | Rate |
|---|---|
| Writes, 16-byte stores | 2.96 GB/s |
| Reads, 16-byte volatile loads | 3.0 GB/s |
| Reads, 2-byte volatile loads | 2.7 GB/s |
| Reads with `ld.relaxed.sys` or `ld.global.cv` | 1.6 GB/s |
| Reads and writes at the same time, total | 2.4-2.7 GB/s |

The last line decides the design of the cross-card sum. The link does not give extra bandwidth when it reads and
writes at the same time, so only fewer bytes make a sum shorter.

## Optimization history

### First version (2026-10-06)

Built in milestones from a one-card decode pass to the full server. Each milestone passed the logit tests and is
described with its numbers in [PLAN.md](../PLAN.md).

### Second round (2026-10-07)

Each change was measured alone with the time stamps and `bench\ab.py`. Effects at 1k context for decode and at 30k
for prompt reading:

| Change | Effect |
|---|---|
| Cross-card sums as int8 with error feedback (was bf16), 4 MB L2 prefetch | decode -1.0 ms per step, prompt +5% |
| L2 prefetch only in kernels that wait for the other card | decode -0.15 ms |
| Draft head rows split evenly over the cards (was 204 µs per draft on card 0, 23 µs on card 1) | decode -0.6 ms |
| Independent GEMVs on parallel graph branches | decode -0.65 ms |
| Prompt GEMM: loads issued one block ahead, weight tiles shared in L2, 16-warp tiles | IQ3_S 33-41 → 66-69 TOPS |
| Prompt alpha/beta GEMM split over K | 506 → 90 µs per call |
| Prompt delta rule with shared-memory staging | 445 → 164 µs per call |
| Prompt attention with int8 Q K^T, 16-position tiles, split-KV | 32.5 → 66 TFLOPS |
| Prompt batch 2048 tokens (was 512) | prompt +18% |
| Prompt-cache checkpoint 512 tokens before the end of a long last message | a new question about the same 32k document: 10.8 s → 0.8 s (llama.cpp 2.1 s) |

Tried and not kept:

| Idea | Result |
|---|---|
| Stream-K split of the decode GEMV (equal work per warp) | 0.2 ms slower per step |
| Programmatic dependent launch for the GEMV after each sum | same gain as a smaller L2 prefetch |
| int8 wire with one scale per 32 values | one test position reached KLD 0.43 |
| Warp-per-head gated RMSNorm in prompt reading | one sensitive test position reached KLD 1.0 |
| 16 warps per CTA for small prompt GEMMs | slower below 256 rows and for Q6_K |

### Third round (2026-10-07)

Measured with the time stamps, the new sum-phase timers (`Q27_SUMPROF`), `bench\ab.py` and `bench\accept_ab.py`
(fixed prompts and random draws, so tokens per step compare exactly):

| Change | Effect |
|---|---|
| Linux build (`build.sh`, CMake presets, `start-server.sh`) | all tests pass under WSL2 with the same logits as Windows |
| Token embedding in each card's VRAM (was mapped host memory) | embedding reads 20 → 5 µs per pass, about -0.04 ms per step |
| MTP block re-quantized to Q4_K at load (drafter only) | MTP time 2.76 → 2.16 ms per step; drafts accepted -0.3% (code), -1.1% (Spanish) |
| Block verification of the drafts (exact) | tokens per step +0.6% (code), +0.1% (Spanish) |
| L2 prefetch of a sum from separate blocks | sum write phase 13 → 2.4 µs (1 row), 15.5 → 9.4 µs (4 rows); decode about -0.7 ms per step |
| Last checkpoint restored from the VRAM staging buffer | restore 23 → 1.6 ms |

Measured and not done:

| Idea | Result |
|---|---|
| Verify fewer drafts when they are unsure (`bench\draft_len.py`) | loses at every threshold: a verify row costs only ~0.5 ms, and 52% of code steps accept all 3 drafts |
| A 4th draft | about +5% on code and -1% on Spanish (estimate); needs a 5-column GEMV, which is already at the register limit |
| Device-side loop over steps (no host between steps) | the host adds only ~0.1 ms per step (`Q27_GAPPROF`) |
| Prompt batches of 4096 tokens | +3.3% prompt t/s, under the 5% threshold for the extra VRAM |
| L2 prefetch ahead inside the GEMV loop | 2-4% slower GEMVs |
| GEMV limited to 128 registers (16 warps per SM) | +1% alone, 0.6 ms slower per step in the engine (two GEMVs share the GPU on parallel branches) |
| MTP block in IQ4_XS | faster drafts, but -3% accepted drafts on code: Q4_K is better |
| Partial sums written from inside the GEMV | not built: the write is half of the link time, and many small PCIe writes would waste most of the link |

### Prompt lookup drafts (2026-10-16): built, off by default

Prompt lookup (`src/lookup.*`, `--lookup-min N`) drafts by copying the tokens that followed an earlier place where
the end of the sequence already appeared. A lookup step skips the 3 MTP draft passes (about 1.5 ms of a 22.5 ms
step). The drafts come first in each step now, so the host chooses MTP or lookup per step; MTP-only steps did not
change (`bench\ab.py`, old and new build: 21.06 and 21.05 ms per step).

- **Offline, 5,885 recorded Qwen Code turns** (6.4 M output tokens; `bench\lookup_data.py`, `build\lookup_sim.exe`,
  `bench\lookup_policy.py`). 23% of the output is tool calls, and 58% of those tokens follow a repeat of 8+ tokens;
  in the reasoning text (73% of the output) it is 9%. After a repeat of 16-31 tokens the next 3 tokens are right
  79% of the time.
- **Engine, 24 recorded agent prompts of 4k-24k tokens** (`q27_gen ... replay`, 2 runs x up to 512 tokens per
  setting, log `bench\out\replay_lookup.log`): no measurable gain.

| Lookup minimum match | tok/s | ms per step | tokens per step | steps with lookup drafts |
|---|---|---|---|---|
| off | 131.5 | 22.49 | 2.958 | 0% |
| 8 | 130.4 | 22.34 | 2.913 | 9.8% |
| 12 | 129.0 | 22.42 | 2.891 | 5.0% |
| 16 | 130.4 | 22.51 | 2.936 | 4.9% |

The reason is in the same run: at the MTP steps where a lookup draft was available, the MTP drafts already gave
3.4-3.6 tokens per step, as many as the lookup drafts would have given (tokens per step, MTP / lookup, by match
length: 6-7: 3.50 / 3.13; 8-11: 3.65 / 3.20; 12-15: 3.47 / 3.24; 16-31: 3.52 / 3.48; 32-64: 3.41 / 3.53). The
MTP head copies text well. With 3 drafts per step the copy can win at most one token per step. A real gain needs
longer lookup drafts: verify passes of 8 rows, estimated at +4-6% on agent work (`bench\lookup_policy.py` with the
measured MTP behavior), which needs 8-column GEMVs, 8 GDN state planes and wider sums, sampling and acceptance.

## What a faster PCIe link would give

The test rig runs each card at PCIe 3.0 x4. Estimates from the time split above:

| Link per card | Decode | Prompt reading |
|---|---|---|
| PCIe 4.0 x4 (2x bandwidth) | about +4% | up to about +8% |
| PCIe 5.0 x8 or 3.0 x16 (4-8x) | about +7% | up to about +15% |

Decode gains less than the bandwidth ratio suggests, because half of each sum's time is latency. Prompt reading
already hides most of the link time behind compute.

## Reproduce

| Measurement | Command |
|---|---|
| Head-to-head | start a server with `--ctx 180224`, then `python bench\compare.py <label>`; `python bench\compare_report.py llama <label>` |
| Server benchmark at 4 depths | `python bench\mide-tps.py <label> 1000 1000 30000 30000 ... --gen 400` or `python bench\final_bench.py` |
| Decode and prompt speed without the server | `build\q27_gen.exe <model> <tokens> 0,1 1000,30000,100000,150000 400 depth 2` |
| Time per kernel group | `set Q27_PROF=1`, then `build\q27_gen.exe <model> <ref> 0,1 1000 400 sample` |
| A/B of settings | `python bench\ab.py 2 "a=Q27_WIRE=bf16" "b=Q27_WIRE=q8b16"` (`BENCH_MODE=depth:30000` for prompt speed) |
| Draft acceptance A/B (fixed prompts and draws) | `python bench\accept_ab.py 2 "a=Q27_ACCEPT=token" "b=Q27_ACCEPT=block"` |
| Nsight Compute summary of the GEMV per type | `bash bench/ncu_gemv.sh <model> 4` |
| Phases of the cross-card sums, host time per step | `set Q27_SUMPROF=1` / `set Q27_GAPPROF=1`, then `build\q27_gen.exe ... sample` |
| Kernel benchmarks | `build\bench_gemv.exe`, `build\bench_gemm.exe <model> 1 1024`, `build\bench_attn.exe 1 131072 q8 prefill`, `build\bench_link2.exe` |
| Accuracy | see [Tests and benchmarks](../README.md#tests-and-benchmarks) |
