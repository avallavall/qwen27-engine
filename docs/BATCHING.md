# Several requests at once (batched decoding)

The server can serve up to 4 requests at the same time (`--parallel N`). Each request gets a decoder **slot**: its own
KV caches, Gated DeltaNet states, MTP hidden state, speculative state and sampling parameters. All the slots that are
generating advance together in one speculative step, so the weights are read once per step for all of them. Decoding is
limited by memory bandwidth, which makes the extra requests cheap: 2 requests cost about 15-20% more per step than 1.

- [Measured](#measured)
- [Usage](#usage)
- [Memory](#memory)
- [How it works](#how-it-works)
- [Checks](#checks)
- [Limits](#limits)

## Measured

3 x RTX 5060 Ti 16 GB, 2026-12-02. Decoder steps from `q27_gen ... batch B` (production sampling, 300 tokens per
sequence, a different 400-token prompt per slot):

| Weights, split | Sequences | ms per step | total tok/s | against one at a time |
|---|---|---|---|---|
| IQ3_S, tensor split, 2 cards | 1 | 22.1 | 136 | |
| | 2 | 25.9 | 220-235 | 1.6-1.7x |
| | 3 | 41-42 | 212-215 | 1.6x |
| | 4 | 40.9 | 254 | 1.9x |
| Q8_0, layer split, 3 cards | 1 | 84.5-89.4 | 33-46 | |
| | 2 | 88.6 | 62-81 | 1.8-1.9x |
| | 3 | 121.8 | 61 | 1.9x |
| | 4 | 123.8 | 80 | 2.4x |

Server, `vllm-compare\bench_serve.py` (71-token prompts, 300-400 tokens out):

| Server | Users | total tok/s | per user | first token |
|---|---|---|---|---|
| IQ3_S, 2 cards, `--parallel 2` | 1 | 122 | 126 | 0.09 s |
| | 2 | 202 | 105 | 0.10 s |
| | 4 (2 wait) | 200 | 104 | 4.0 s |
| IQ3_S, 2 cards, `--parallel 4`, vision | 4 | 198 | 54 | 0.3 s |
| | 4, image 800x600 | 121 | 43 | 2.2 s |
| Q8_0, 3 cards, `--parallel 3`, vision | 1 | 32 | 34 | 0.3 s |
| | 3 | 48 | 17 | 0.6 s |
| | 3, image 800x600 | 43 | 17 | 3.5 s |
| before (one request at a time), Q8_0 | 4 | 36 | | 41.9 s |
| vLLM 0.32 FP8, 3 cards, pipeline parallel | 8 | 38 | 4.7 | 0.5 s |

A 29,500-token prompt that arrives while two users generate (Q8_0, 3 slots): read in 36.5 s (807 tok/s, about half the
speed of reading it alone) while the other two keep generating at 19 tok/s each.

## Usage

```
q27_server -m model.gguf --parallel 2                 # slot 0: the largest context that fits; slot 1: 65536
q27_server -m model.gguf --parallel 3 --sub-ctx 32768 # slots 1 and 2: 32768 each
q27_server -m model.gguf --slot-ctx 131072,65536      # the context of each slot by hand
```

- `--parallel N` (1-4): requests served at the same time. More requests wait in the queue.
- `--sub-ctx N`: the context of slots 1.. (default 65536). Slot 0 gets the rest of the memory.
- `--main-ctx N`: the other way round: slot 0 gets N tokens and the other slots share the rest equally. A request that
  does not fit a small slot waits for a larger one.
- `--busy-chunk N`: prompt tokens read per call while other requests are generating (default 1024). Those requests
  pause during each call, so a smaller value keeps their tokens flowing and makes the new prompt slower to read.
- `arranca-q27.ps1` passes `-Parallel` (default 2) and `-SlotCtx`. `arranca-q27-pp.ps1` starts a main slot of `-MainCtx`
  tokens (180,224, the window Qwen Code is set to) and 2 subagent slots that share the rest (1 for Q8_0 with the hybrid
  split). `-Parallel 1` gives the old behaviour: one request at a time, the whole context for it.

Slots of `arranca-q27-pp.ps1` (2026-12-02, q8_0 KV, vision on):

| Weights | `-Split layer` | `-Split hybrid` |
|---|---|---|
| Q8_0 | 180,224 + 2 x 52,992 | 180,224 + 65,024 (3 slots: 180,224 + 2 x 25,856) |
| Q6_K | 180,224 + 2 x 137,728 | 180,224 + 2 x 103,424 |

With an f16 KV cache (`-Kv f16`) one slot holds 167,936 tokens with Q8_0 and 258,048 with Q6_K (layer split).
- `/props` reports `total_slots` and `slot_ctx`.

## Memory

Each extra slot needs its own GDN states (about 300 MB per card with the tensor split on 2 cards, about 615 MB in total
with the layer split) plus the KV cache of its context. The first slot gets what is left, so it shrinks:

| Setup (vision on) | slots | contexts |
|---|---|---|
| IQ3_S, tensor split, cards 0+1 | 1 | 262,144 |
| | 2 | 218,368 + 65,536 |
| | 4 | 62,720 + 3 x 62,464 |
| Q8_0, layer split, 3 cards | 1 | 262,144 |
| | 2 | 235,776 + 65,536 |
| | 3 | 155,136 + 2 x 65,536 |
| Q8_0, hybrid split 46 + 18 ([LAYER-SPLIT.md](LAYER-SPLIT.md#hybrid-split)) | 1 | 258,304 |
| | 2 | 179,712 + 65,536 |
| | 3 | 101,120 + 2 x 65,536 |

A 65,536-token slot costs the first slot about 80,000 tokens (its KV cache plus its GDN states).

## How it works

- **Slots in the decoder** (`src/model.h`, `Decoder`). `Decoder(model, slot_ctx)` allocates the caches and states of
  each slot on every card. The single-sequence calls (`prefill`, `feed`, `start`, `spec_step`, the prompt-cache copies)
  work on the slot chosen with `select()`. `spec_step_batch(slots, B, ...)` runs one speculative step for B slots.
- **One graph per batch size.** The decode graphs read every per-sequence value through per-slot tables in device
  memory (`SeqTab` in `src/ops.h`: the batch-to-slot map, the K/V cache and GDN state pointers of each slot, its plane,
  context and RoPE delta). The host writes the batch-to-slot map before each launch; the graph copies it first. So one
  graph per (kind, B) serves any set of slots, and consecutive steps can batch different slots.
- **Rows.** Batch sequence b owns rows b * T .. b * T + T - 1 of every activation buffer (T = 4 in a verify pass, 1 in a
  draft pass). Row-wise kernels (norms, sums, GEMVs, sampling) need no change; attention and GDN kernels take the
  sequence as a grid dimension and find its caches through the tables.
- **GEMV with 8 and 16 columns** (`src/qgemv.cu`). The kernel has an 8-column form (64 accumulators per lane): 2
  sequences x 4 rows cost 13-20% more than 4 rows for IQ3_S, nothing more for Q8_0. 9-16 columns run as two column
  groups in one launch: neighbouring warps take the same weight chunk for different groups, so the second read comes
  from L2 (16 columns: IQ3_S 12-19% faster than two launches, Q8_0 30% faster).
- **Sampling** (`src/sampling.cu`). The sampling parameters live per slot in device memory, so a request with other
  settings needs no new graph. The first stage keeps kCand (20) candidates; each row keeps its own top-k prefix of that
  list (the same tokens as a top-k pass with its own k).
- **Pipeline split.** The messages between the cards carry the positions and GDN planes of every batch sequence.
- **Engine** (`src/engine.cpp`). A queued job goes to a free slot with room for its prompt, the one that reuses the most
  tokens against the tokens it would drop (score 2 x reused - live length). Prompts are read in chunks between steps.
  Each slot keeps its own live sequence and checkpoints; sequences copied to RAM can come back into any slot.

## Checks

- `q27_gen <model> <tokens> <devices> 400 0 leak`: slot 0 reads text A next to slot 1, which reads text B in one run
  and text C in another. Slot 0's logits must be bit-identical in both runs (every kernel keeps the sequences apart).
  Result: bit-identical over 100 passes, tensor split and layer split.
- `Q27_PPL_BATCH=2 q27_ppl <model> <base> - <devices> 8 4` with `Q27_KLD_BASE` = a single-sequence run of the same
  file: two chunks per batched pass. IQ3_S tensor split: mean KLD 0.00054, same top token 99.2%, PPL 2.3080 (single
  2.3075). Q8_0 layer split: KLD 0.00053, 99.4%, PPL 2.2420 (2.2401). That is the summation order of the 8-column GEMV,
  the same size as the difference between the tensor and the layer split (0.00055); the leak test rules out mixing.
- `q27_gen ... batch B`: greedy batched tokens against the same slot alone and against plain decoding; where they part,
  the top-1 / top-2 logit gap is small (0.04-0.18), as between plain and speculative decoding of one sequence.
- Server: a client that drops its stream mid-way frees the slot; conversations evicted from the slots come back from
  RAM (2,650 of 2,680 tokens reused, 12 ms); tool calls, stop strings and two streams at once work.

## Limits

- At most 4 slots (`Decoder::kMaxSeq`).
- A request's slot is fixed for that request: a prompt that grows past its slot's context stops with `length`. Prompts
  too long for the small slots wait for slot 0.
- With 3-4 sequences the IQ3_S GEMV becomes compute-bound (it decodes the 3-bit weights for each column group).
- Prompt lookup drafts (`--lookup-min`) are used only while a single slot is generating.
- While a prompt is read, the generating slots pause for each chunk (about 0.8 s per 1024 tokens with IQ3_S on 2 cards).
