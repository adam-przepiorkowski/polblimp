# Model Chart for Cloud BLiMP Runs

*Checked against Hugging Face on 2 December 2026. Companion to [BLiMP_Polish_Cloud_GPU_Models.md](BLiMP_Polish_Cloud_GPU_Models.md), covering its top 5 families.*

Dense text checkpoints only; mixture-of-experts and quantized builds (GGUF, FP8, AWQ, etc.) are left out.

Size brackets: **Small** up to 4.5B, **Mid** 7-14B, **Large** 24B and up.

Base and instruct status comes from the repo names. For Qwen, the repo with no suffix is the post-trained (instruct) model.

## Checkpoints by family

### Bielik v3 (Polish-specific, speakleash)

| Bracket | Size | Base | Instruct |
|---|---|---|---|
| Small | 1.5B | `speakleash/Bielik-1.5B-v3` | `speakleash/Bielik-1.5B-v3.0-Instruct` |
| Small | 4.5B | `speakleash/Bielik-4.5B-v3` | `speakleash/Bielik-4.5B-v3.0-Instruct` |
| Mid | 7B | none | `speakleash/Bielik-Minitron-7B-v3.0-Instruct`, `speakleash/Bielik-PL-Minitron-7B-v3.0-Instruct` |
| Mid | 11B | none | `speakleash/Bielik-11B-v3.0-Instruct` (newer: `-v3.2-Instruct`) |
| Large | none | none | none |

### PLLuM (Polish continued pretraining, CYFRAGOVPL)

| Bracket | Size | Base | Instruct |
|---|---|---|---|
| Small | 4B | `CYFRAGOVPL/PLLuM-4B-base-2512` | `CYFRAGOVPL/PLLuM-4B-instruct-2512` |
| Mid | 8B (Llama 3.1) | `CYFRAGOVPL/Llama-PLLuM-8B-base-2512` | `CYFRAGOVPL/Llama-PLLuM-8B-instruct-2512` |
| Mid | 12B (Mistral-Nemo) | `CYFRAGOVPL/PLLuM-12B-base-2512` | `CYFRAGOVPL/PLLuM-12B-instruct-2512` |
| Large | 70B (Llama 3.1) | `CYFRAGOVPL/Llama-PLLuM-70B-base-2412` | `CYFRAGOVPL/Llama-PLLuM-70B-instruct-2412` |

The 2512 release has no 70B base, so use the 2412 base and instruct together as a matched pair. Each size also has a `-chat-` version alongside the instruct one.

### Llama 3.x (multilingual, meta-llama)

| Bracket | Size | Base | Instruct |
|---|---|---|---|
| Small | 1B | `meta-llama/Llama-3.2-1B` | `meta-llama/Llama-3.2-1B-Instruct` |
| Small | 3B | `meta-llama/Llama-3.2-3B` | `meta-llama/Llama-3.2-3B-Instruct` |
| Mid | 8B | `meta-llama/Llama-3.1-8B` | `meta-llama/Llama-3.1-8B-Instruct` |
| Large | 70B | `meta-llama/Llama-3.1-70B` | `meta-llama/Llama-3.1-70B-Instruct` |

`Llama-3.3-70B-Instruct` has no base version. Llama 4 is MoE only.

### Gemma 3 and Gemma 4 (multilingual, google)

| Bracket | Size | Base | Instruct |
|---|---|---|---|
| Small | 1B (Gemma 3) | `google/gemma-3-1b-pt` | `google/gemma-3-1b-it` |
| Small | 4B (Gemma 3) | `google/gemma-3-4b-pt` | `google/gemma-3-4b-it` |
| Small | E2B (Gemma 4) | `google/gemma-4-E2B` | `google/gemma-4-E2B-it` |
| Small | E4B (Gemma 4) | `google/gemma-4-E4B` | `google/gemma-4-E4B-it` |
| Mid | 12B (Gemma 3) | `google/gemma-3-12b-pt` | `google/gemma-3-12b-it` |
| Mid | 12B (Gemma 4) | `google/gemma-4-12B` | `google/gemma-4-12B-it` |
| Large | 27B (Gemma 3) | `google/gemma-3-27b-pt` | `google/gemma-3-27b-it` |
| Large | 31B (Gemma 4) | `google/gemma-4-31B` | `google/gemma-4-31B-it` |

Gemma 4 "E" sizes are effective parameters; the Hub lists their total size as about 5B (E2B) and 8B (E4B). Gemma 3 also has a 270M model.

### Qwen (multilingual)

| Bracket | Size | Base | Instruct |
|---|---|---|---|
| Small | 0.5B (2.5) | `Qwen/Qwen2.5-0.5B` | `Qwen/Qwen2.5-0.5B-Instruct` |
| Small | 0.6B (3) | `Qwen/Qwen3-0.6B-Base` | `Qwen/Qwen3-0.6B` |
| Small | 0.8B (3.5) | `Qwen/Qwen3.5-0.8B-Base` | `Qwen/Qwen3.5-0.8B` |
| Small | 1.5B (2.5) | `Qwen/Qwen2.5-1.5B` | `Qwen/Qwen2.5-1.5B-Instruct` |
| Small | 1.7B (3) | `Qwen/Qwen3-1.7B-Base` | `Qwen/Qwen3-1.7B` |
| Small | 2B (3.5) | `Qwen/Qwen3.5-2B-Base` | `Qwen/Qwen3.5-2B` |
| Small | 3B (2.5) | `Qwen/Qwen2.5-3B` | `Qwen/Qwen2.5-3B-Instruct` |
| Small | 4B (3) | `Qwen/Qwen3-4B-Base` | `Qwen/Qwen3-4B` |
| Small | 4B (3.5) | `Qwen/Qwen3.5-4B-Base` | `Qwen/Qwen3.5-4B` |
| Mid | 7B (2.5) | `Qwen/Qwen2.5-7B` | `Qwen/Qwen2.5-7B-Instruct` |
| Mid | 8B (3) | `Qwen/Qwen3-8B-Base` | `Qwen/Qwen3-8B` |
| Mid | 9B (3.5) | `Qwen/Qwen3.5-9B-Base` | `Qwen/Qwen3.5-9B` |
| Mid | 14B (2.5) | `Qwen/Qwen2.5-14B` | `Qwen/Qwen2.5-14B-Instruct` |
| Mid | 14B (3) | `Qwen/Qwen3-14B-Base` | `Qwen/Qwen3-14B` |
| Large | 27B (3.5) | none | `Qwen/Qwen3.5-27B` |
| Large | 32B (2.5) | `Qwen/Qwen2.5-32B` | `Qwen/Qwen2.5-32B-Instruct` |
| Large | 32B (3) | none | `Qwen/Qwen3-32B` |
| Large | 72B (2.5) | `Qwen/Qwen2.5-72B` | `Qwen/Qwen2.5-72B-Instruct` |

Qwen3.6 and Qwen3.8 have one dense model each (27B); the collection listings don't say whether they are base or instruct, so check the model cards before using them.

## Which checkpoints to compare for each factor

| Factor | Checkpoints to compare | Held constant |
|---|---|---|
| Size | Qwen2.5 0.5B → 72B (base and instruct at all seven sizes); Llama 1B / 3B / 8B / 70B; Gemma 3 1B / 4B / 12B / 27B; PLLuM 4B / 8B / 12B / 70B | Family, base/instruct |
| Family, Small | `Bielik-4.5B-v3`, `PLLuM-4B-base-2512`, `Llama-3.2-3B`, `gemma-3-4b-pt`, `Qwen3-4B-Base` | Size (about 3-4.5B), base |
| Family, Mid | `Llama-PLLuM-8B-base-2512`, `Llama-3.1-8B`, `Qwen3-8B-Base`, `gemma-3-12b-pt`, `PLLuM-12B-base-2512` (no Bielik base at this size) | Size (about 8-12B), base |
| Family, Large | `Llama-PLLuM-70B-base-2412`, `Llama-3.1-70B`, `Qwen2.5-72B` (no Bielik at this size) | Size (about 70B), base |
| Polish training | `Llama-PLLuM-8B-base-2512` vs `Llama-3.1-8B`; `Llama-PLLuM-70B-base-2412` vs `Llama-3.1-70B` | Architecture and size; only the Polish continued pretraining differs |
| Base vs instruct | Any row above with both columns filled. For Bielik this is only possible at 1.5B and 4.5B | Family, size |

## Things to check before a run

- **Multimodal checkpoints:** Hugging Face lists Gemma 3 (4B and up), Gemma 4 and Qwen3.5 as image-text models. They may need a different model class than `AutoModelForCausalLM`; check each model card.
- **Gated access:** Llama and Gemma require accepting a licence on Hugging Face before download, and Bielik 11B asks for contact details. Do this before the cloud session so no paid GPU time is spent waiting.
- **Bielik has no base model above 4.5B:** any Bielik comparison at 7B or 11B mixes size with base vs instruct.
- **Matching PLLuM releases:** for 70B, compare base and instruct within the 2412 release rather than mixing it with 2512.
