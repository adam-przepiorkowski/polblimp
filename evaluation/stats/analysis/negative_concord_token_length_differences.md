# Token Length Differences: _nie_ Dropped and Moved

Δ tokens = `syntactic_nr_of_tokens` − `unsyntactic_nr_of_tokens` for each pair, from the files in `evaluation/output/`.

Pairs where both sentences have the same number of tokens are excluded, so the 0 row is 0 by construction. It is kept as a reference point. Each set has 374 pairs per model before exclusion.

## _nie_ dropped

| Δ tokens | Bielik-1.5B-v3 (n=366) | Bielik-PL-Minitron-7B-v3.0-Instruct (n=366) | Qwen2.5-3B-Instruct (n=361) |
|---|---|---|---|
| −1 | 1 | 1 | 1 |
| 0 | 0 | 0 | 0 |
| +1 | 365 | 365 | 359 |
| +2 | – | – | 1 |

Excluded equal-length pairs: 8 for each Bielik model, 13 for Qwen.

## _nie_ moved

| Δ tokens | Bielik-1.5B-v3 (n=37) | Bielik-PL-Minitron-7B-v3.0-Instruct (n=37) | Qwen2.5-3B-Instruct (n=86) |
|---|---|---|---|
| −2 | 1 | 1 | 1 |
| −1 | 9 | 9 | 14 |
| 0 | 0 | 0 | 0 |
| +1 | 25 | 25 | 67 |
| +2 | 2 | 2 | 2 |
| +3 | – | – | 2 |

Excluded equal-length pairs: 337 for each Bielik model, 288 for Qwen.

The two Bielik models give identical counts, which suggests they share a tokenizer.
