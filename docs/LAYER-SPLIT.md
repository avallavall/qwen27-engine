# Layer split and 8-bit weights

This branch runs the model at 8 bits (Q8_0) or 6 bits (Q6_K) instead of the mixed 3.5-bit IQ3_S file. At 8 bits the
weights (29 GB) do not fit on two 16 GB cards with a long context, so the model is split **by layers** over all the
cards (pipeline split): each card holds a range of whole layers. The tensor split of [ARCHITECTURE.md](ARCHITECTURE.md)
(each card half of every layer, 1 or 2 cards) is unchanged and stays the default for 1-2 cards.

## Contents

- [Measured results](#measured-results)
- [Hybrid split](#hybrid-split)
- [Model files](#model-files)
- [How the layer split works](#how-the-layer-split-works)
- [Q8_0 kernels](#q8_0-kernels)
- [Usage](#usage)
- [Limits](#limits)

## Measured results

3 x RTX 5060 Ti 16 GB, 2026-12-01. Speed from `q27_gen ... sample` (production sampling, 300 tokens after a
400-token prompt, MTP drafts with the 32k draft vocabulary). Quality from `q27_ppl` over 2040 scored positions of
`llama_ub1_base.bin` (8 chunks of 512 tokens), against the Q8_0 run as the reference.

| Weights | Split | ms per step | tokens per step | tok/s, 1 user | PPL | mean KLD vs Q8_0 | same top token |
|---|---|---|---|---|---|---|---|
| Q8_0 (8.5 bits) | layers, 3 cards | 76.4 | about 3 | 37-42 | 2.2401 | reference | reference |
| Q6_K (6.6 bits) | layers, 3 cards | 57.9 | about 3 | 51-57 | 2.2363 | 0.0028 | 98.3% |
| Q6_K | tensor, 2 cards (short context only) | 30.6 | about 3 | 92-116 | | | |
| IQ3_S (3.5 bits) | layers, 3 cards | 35.3 | 2.7 | 75-79 | 2.3073 | | |
| IQ3_S | tensor, 2 cards (as before) | 19.8 | 2.8 | 137-148 | 2.3075 | 0.068 | 92.6% |

- The layer split gives the same results as the tensor split: on the IQ3_S file the two splits differ by a mean KLD
  of 0.00055 (99.2% same top token), the size of the summation-order difference to llama.cpp. The layer split has no
  int8 cross-card sums at all.
- Greedy speculative decoding gives the same tokens as plain decoding with the layer split (`q27_gen ... greedy`,
  MTP and lookup drafts, all files).
- The Q8_0 server on 3 cards fits the full 262,144-token context with vision (see [Usage](#usage)).

Server, `vllm-compare\bench_serve.py` (same requests as the vLLM comparison in `vllm-compare\results\run-3gpu`):

| Server | Text, 1 user | Image 800x600, 1 user: first token / tok/s | 98k-token prompt: first token / prompt tok/s | Needle found |
|---|---|---|---|---|
| q27 Q8_0, layer split, 3 cards, 262k, vision | 36.3 tok/s | 1.4 s / 38.3 | 56.9 s / 1725 | yes |
| q27 Q6_K, layer split, 3 cards, 262k, vision | 48.3 tok/s | 1.9 s / 51.3 | 75.0 s / 1311 | yes |
| q27 IQ3_S, tensor split, 2 cards (as before) | 130.9 tok/s | 1.0 s / 148.1 | 71.9 s / 1364 | yes |
| vLLM 0.32 FP8, pipeline parallel, 3 cards, 180k, no MTP | 14.6 tok/s | 0.5 s / 14.6 | 138.7 s / 709 | yes |

- Measured with one request at a time: with 4 or 8 users the total stayed at the one-user speed and the others
  queued. Since 2026-12-02 the server batches up to 4 requests (`--parallel`; `arranca-q27-pp.ps1` starts a main slot and 2 subagent slots, see [BATCHING.md](BATCHING.md#usage)): Q8_0 with 3
  users gives 48 tok/s in total, first token in 0.6 s ([BATCHING.md](BATCHING.md)).
- Prompt reading is pipelined over the cards (below): 1725 tok/s against 803 tok/s card after card on the same prompt,
  with the same answer at temperature 0. Q8_0 reads prompts faster than Q6_K: its GEMM uses the int8 weights as they
  are.

## Hybrid split

`--split hybrid` (`arranca-q27-pp.ps1 -Split hybrid`): the first two cards run the first 46 layers in tensor parallel
(each card half of every layer, cross-card sums between the two), the third card runs the last 18 layers, the output
layer, the MTP block and the image encoder. In a decode step the pair reads 23 layers' worth each at the same time and
the third card 18 plus the output layer, where the layer split reads 64 layers one card after the other.

Q8_0, 3 x RTX 5060 Ti, 2026-12-02 (`q27_gen ... sample`, the same conditions for both rows):

| Split | ms per step, 1 sequence | 3 sequences batched |
|---|---|---|
| layer, 3 cards | 87.2 | 121.8 (61 tok/s total) |
| hybrid 42 + 22 | 67.4 | |
| hybrid 46 + 18 | 63.7 (1.37x faster) | 95.9 (75 tok/s total) |
| hybrid 38 + 26 | 69.6 | |

Server with vision and 3 slots (`bench_serve.py`):

| Split | text, 1 user | text, 3 users (total) | image, 3 users (total) | 60k-token prompt |
|---|---|---|---|---|
| layer | 32 tok/s | 48 tok/s | 43 tok/s | |
| hybrid 46 + 18 | 48 tok/s | 88 tok/s | 71 tok/s | 34 s (1744 tok/s) |

- Quality: the pair's cross-card sums use the q8 wire of the tensor split. Against the layer split on the same Q8_0
  file: mean KLD 0.00049, same top token 99.3%, PPL 2.2397 (layer split 2.2401). Greedy speculative decoding gives the
  same tokens as plain decoding; batched slots are bit-identical whatever the other slots read.
- Context (Q8_0, vision): the pair holds the KV cache of 12 attention layers at half the heads each, and card 0 keeps
  room for the desktop, so the pair limits the context: 1 slot 258,304 tokens, 2 slots 179,712 + 65,536, 3 slots
  101,120 + 2 x 65,536 (layer split: 262,144; 235,776 + 65,536; 155,136 + 2 x 65,536). With the image encoder on
  card 1 instead of card 2 the first slot gets 79,104 (3 slots); with 44 + 20 layers card 2 becomes the limit.
- Prompt reading is pipelined as with the layer split: the pair reads batch b+1 (with its sums) while card 2 reads
  batch b.

## Model files

`quant8\` holds the scripts that made them (WSL2 + Docker, no GPU, nothing installed on Windows):

1. `download_bf16.sh`: `Qwen/Qwen3.8-27B` (BF16 safetensors with the MTP block, 52 GB).
2. `convert_bf16.sh` / `convert_bf16.py`: llama.cpp's converter to a BF16 GGUF with the MTP block (54.6 GB). Newer
   llama.cpp merges `attn_qkv` + `attn_gate` and `ssm_beta` + `ssm_alpha` into one tensor each; the script turns that
   off, so the GGUF has the layout this engine reads. `compare_gguf.sh` checks it against
   `research/_gguf-model-tensors.tsv`: same 866 tensors, names, shapes and metadata.
3. `quantize.sh`: `llama-quantize --pure` to Q6_K and Q8_0 (every weight matrix in one type, token embedding and
   output layer included), `ssm_alpha` / `ssm_beta` kept in BF16 as the engine expects.

The official repository's chat template has `{% generation %}` markers around assistant turns (a training mask). They
print nothing, so the server accepts that template too (`chat_template_known`).

## How the layer split works

Card r keeps layers [l0, l1) with all heads. The first card reads the token embedding; the last card keeps the output
layer, the MTP block, the draft head, and does the sampling and the acceptance test. Between the cards only the
residual stream moves.

**Decode.** Each step is one CUDA graph per card, as with the tensor split:

```
last card:   MTP drafts -> sends tokens, position, GDN plane to card 0 ............ waits for x -> its layers ->
             output layer, sampling, acceptance, MTP catch-up
card 0:      waits for the step inputs -> embedding, its layers -> sends x (4 x 5120 floats) to card 1
card 1:      waits for x -> its layers -> sends x to card 2
```

- Messages go through mapped pinned host memory: one slot per boundary plus one for the step inputs. A kernel writes
  the data, then a flag with the step counter; the receiving kernel spins on the flag (60 s timeout). The cards launch
  the same graphs, so their step counters agree.
- The verify pass of each card keeps 4 GDN state planes as before. Only the last card learns how many drafts were
  accepted; the other cards get the plane to read with the next step's inputs. Before any host-driven pass (prompt,
  checkpoint save) the decoder copies the last card's plane to the other cards (`pp_sync_planes`).
- The last layer on a card ends with the residual sum; the next card normalizes again.

**Prompt reading.** Pipelined: one host thread per card. Card c reads batch b+1 while card c+1 reads batch b. The
residual rows of a batch (2048 x 5120 floats) go through two pinned buffers per boundary; CUDA events order the copies
and the host threads check that an event was recorded before another card waits for it.

**Memory.** `Model::plan_pp_split` reads the tensor sizes from the GGUF and the free VRAM of each card and tries every
split (and every card for the image encoder) to leave room for the longest context. A large token embedding (Q6_K,
Q8_0) stays in pinned host memory, mapped into the cards that read it (4 rows per decode pass).

## Q8_0 kernels

- GEMV: the tile layout of `qmat.h` with two fields per chunk: 8 rows x 32 int8 weights and the 8 fp16 block scales;
  no per-256 scale. llama.cpp's `vec_dot_q8_0_q8_1`. 400-420 GB/s on the large matrices; `tools\check_gemv.py`
  against gguf-py's dequantization: max error 1.4e-6 of the output RMS.
- GEMM: the int8 weights go to shared memory as they are, with one scale per 32. 128 x 128 tiles with 16 warps,
  69 TOPS at 1024 tokens; against the GEMV: max error 2.5e-5 of the output RMS (`bench_gemm`).
- The MTP block is re-quantized from Q8_0 (or Q6_K) to Q4_K at load, as before.

## Usage

```
powershell -ExecutionPolicy Bypass -File arranca-q27-pp.ps1                  # Q8_0, all cards, vision, :8080 + :8082
powershell -ExecutionPolicy Bypass -File arranca-q27-pp.ps1 -Quant Q6_K      # Q6_K
```

The server options behind it: `--split layer`, `--pp-layers 20,24,20` (default: planned), `--vision-device N`
(default: planned), `--port2 8082` (a second port on the same queue, so the subagent clients keep working). The tools
(`q27_gen`, `q27_ppl`, ...) use the layer split with more than two devices, or with `Q27_SPLIT=layer`
(`Q27_PP_LAYERS=a,b,c` for the counts).

## Limits

- The cards work one after the other on each decode step, so a step costs the time to read all the weights once
  (about 29 GB for Q8_0). Several requests share that step ([BATCHING.md](BATCHING.md)): 2 requests cost about 5%
  more per step than one, 4 about 40% more.
- The layer split on two cards works but gains nothing over the tensor split unless the weights do not fit.
