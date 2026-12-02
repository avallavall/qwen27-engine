### Text (short prompt, 512 tokens out)

| Users | engine tok/s total | engine TTFT p50 | engine tok/s per user | vllm tok/s total | vllm TTFT p50 | vllm tok/s per user | q27-q8-pp tok/s total | q27-q8-pp TTFT p50 | q27-q8-pp tok/s per user | q27-q6-pp tok/s total | q27-q6-pp TTFT p50 | q27-q6-pp tok/s per user |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 127.7 | 0.09 s | 130.9 | 14.4 | 0.16 s | 14.6 | 35.1 | 0.29 s | 36.3 | 47.1 | 0.24 s | 48.3 |
| 4 | 179.3 | 4.04 s | 129.3 | 28.7 | 0.28 s | 7.2 | 36.2 | 41.89 s | 37.2 | - | - | - |
| 8 | 168.2 | 12.09 s | 126.7 | 37.6 | 0.47 s | 4.7 | 35.9 | 98.15 s | 36.7 | - | - | - |

Prompt tokens per request: engine 71, vllm 71, q27-q8-pp 71, q27-q6-pp 71.

### Image 800x600 + question (256 tokens out)

| Users | engine tok/s total | engine TTFT p50 | engine tok/s per user | vllm tok/s total | vllm TTFT p50 | vllm tok/s per user | q27-q8-pp tok/s total | q27-q8-pp TTFT p50 | q27-q8-pp tok/s per user | q27-q6-pp tok/s total | q27-q6-pp TTFT p50 | q27-q6-pp tok/s per user |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 91.6 | 1.03 s | 148.1 | 14.3 | 0.49 s | 14.6 | 31.5 | 1.44 s | 38.3 | 37.4 | 1.90 s | 51.3 |
| 4 | 94.6 | 8.93 s | 149.0 | 27.0 | 1.61 s | 7.1 | 31.3 | 25.76 s | 38.0 | - | - | - |
| 8 | 92.2 | 20.29 s | 145.2 | 42.5 | 2.93 s | 5.7 | 31.9 | 57.40 s | 38.3 | - | - | - |

Prompt tokens per request: engine 1083, vllm 522, q27-q8-pp 1083, q27-q6-pp 1083.

### Long context (one request)

| Server | Prompt tokens | Time to first token | Prompt reading tok/s | Gen tok/s | Code found |
|---|---|---|---|---|---|
| engine | 98162 | 71.9 s | 1364 | 150.9 | 1/1 |
| vllm | 98353 | 138.7 s | 709 | 12.9 | 1/1 |
| q27-q8-pp | 98148 | 56.9 s | 1725 | 40.3 | 1/1 |
| q27-q6-pp | 98276 | 75.0 s | 1311 | 51.4 | 1/1 |

