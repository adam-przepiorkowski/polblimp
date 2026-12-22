# Evaluation: scoring language models on PolBLiMP minimal pairs

`Inferential_code.ipynb` measures whether a causal language model prefers the
grammatical sentence of a minimal pair over the ungrammatical one. For every pair
it computes the total log-probability of each sentence and its token count, then
writes one CSV per input file. A model "gets a pair right" when
`syntactic_log_probability > unsyntactic_log_probability`.

## Contents of this folder

| Path | What it is |
| --- | --- |
| `Inferential_code.ipynb` | The scoring notebook (this README is about it). |
| `adjective_noun_agreement/` | Input minimal pairs (`.xlsx`) for adjective–noun agreement. |
| `data/` | Input minimal pairs (`.csv`) for negative concord. |
| `output/` | Scored results, one CSV per model × input file. |
| `output_pre_fix/` | Older results made before the padding fix (see [Method notes](#method-notes)). Kept for comparison only. |
| `padding.py` | Small script that shows why right padding is required. |
| `stats/analysis/negative_concord_stats.py` | Statistics on the negative-concord results (accuracy, CIs, model comparisons). |
| `stats/results/` | Tables written by the stats script. |

## Requirements

- An NVIDIA GPU with CUDA. The main pipeline loads models onto `cuda:0`. It was
  developed on an 8 GB card, which is why the larger models are quantized.
- Python 3.10 or later (developed on 3.13).
- A Hugging Face account and access token.

## Setup

From the repository root:

```sh
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 1. PyTorch with CUDA: pick the command for your CUDA version at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Everything else the notebook uses
pip install transformers accelerate bitsandbytes huggingface_hub pandas openpyxl scipy jupyter ipykernel

# 3. Optional: only needed for the "Validation" and "TurBLIMP" sections of the notebook
pip install minicons
```

Check that PyTorch can see the GPU:

```sh
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

### Download the models first

The model loader reads from the local Hugging Face cache only
(`local_files_only=True`), so download each model before running the notebook:

```sh
hf auth login
hf download speakleash/Bielik-1.5B-v3
hf download speakleash/Bielik-PL-Minitron-7B-v3.0-Instruct
hf download Qwen/Qwen2.5-3B-Instruct
```

If a model page asks you to accept its terms, accept them on huggingface.co
before downloading. The default cache folder is `~/.cache/huggingface/hub`
(on Windows `C:/Users/<you>/.cache/huggingface/hub`), unless you have set
`HF_HOME` or `HF_HUB_CACHE`.

## Running the notebook

Open `Inferential_code.ipynb` in Jupyter or VS Code and select the virtual
environment's kernel.

**Do not use "Run All".** The notebook also holds older loaders and exploratory
sections that would load extra models and overwrite functions. Run only these
cells, in order:

1. **Login**: the `login()` cell. Paste your Hugging Face token when asked.
2. **GPU batching → Groundwork**: the cell starting `# Libraries and functions`.
   It defines `compute_log_probabilities_for_batch` and should print
   `GPU is available!`.
3. **Switchable loader**: the cell starting
   `# Switchable loader: pick a model below`. Skip the two loader cells above it
   (the hard-coded Minitron loader and the commented-out one).
4. **Main function**: the cell under `### Main function`.

### Settings to change before running

These lines are left blank on purpose (they hold a `#` comment instead of a
value) and **will raise a `SyntaxError` until you fill them in**.

In the **switchable loader** cell:

```python
MODEL = "Qwen/Qwen2.5-3B-Instruct"                 # uncomment the model you want
HF_CACHE = "C:/Users/<you>/.cache/huggingface/hub"  # your Hugging Face cache folder
```

In the **Main function** cell:

```python
INPUT_FOLDER  = "path/to/polblimp/evaluation/adjective_noun_agreement"  # folder of input pairs
OUTPUT_FOLDER = "path/to/polblimp/evaluation/output"                    # where results go
TO_SKIP = {}   # file names in INPUT_FOLDER to leave out, e.g. {"adjective_only_case_pairs.xlsx"}
```

To score another model, change `MODEL` and re-run the switchable loader. It frees
the previous model from GPU memory first. Then re-run the Main function cell.

### Adding a model that isn't listed

In the switchable loader cell:

- Add it to `PRECISION` with `"4bit"`, `"8bit"` or `"bf16"`. Use a lower precision if it
  doesn't fit in GPU memory.
- If its tokenizer adds no beginning-of-sequence (BOS) token, add it to `BOS_OVERRIDE`.
  Without a BOS token the first word of each sentence isn't scored. To check, look at
  the last line the loader prints, `Tokenizer adds BOS: ...`: it should say `True`.

In the Main function cell, `BATCH_SIZE` is 32, or 8 for Qwen. Lower it if you get
CUDA out-of-memory errors. Models with large vocabularies need smaller batches.

## Input format

Every `.csv` or `.xlsx` file in `INPUT_FOLDER` is processed. Each file needs
these columns. Extra columns are ignored.

| Column | Meaning |
| --- | --- |
| `dataset` | Source treebank file, e.g. `pl_lfg-ud-train.conllu` |
| `conllu_index` | Index of the source sentence in that treebank |
| `syntactic_sentence` | The grammatical sentence |
| `unsyntactic_sentence` | Its ungrammatical counterpart |

## Output format

The notebook writes one file per input file to `OUTPUT_FOLDER/<model-name>_<input-file-name>.csv`.
For example, `Qwen2.5-3B-Instruct_adjective_and_copula_case_pairs.csv`.
**An existing file with the same name is overwritten.**

| Column | Meaning |
| --- | --- |
| `dataset`, `conllu_index` | Copied from the input |
| `model` | Model name without the organisation, e.g. `Bielik-1.5B-v3` |
| `syntactic_log_probability` | Total log-probability of the grammatical sentence (natural log) |
| `unsyntactic_log_probability` | Same for the ungrammatical sentence |
| `syntactic_nr_of_tokens` | Number of scored tokens (BOS not counted) |
| `unsyntactic_nr_of_tokens` | Same for the ungrammatical sentence |
| `syntactic_sentence`, `unsyntactic_sentence` | Copied from the input |
| `syntax_type` | Input file name without its extension |

Quick accuracy for one results file:

```python
import pandas as pd
df = pd.read_csv("output/Qwen2.5-3B-Instruct_adjective_and_copula_case_pairs.csv")
delta = df.syntactic_log_probability - df.unsyntactic_log_probability
print(f"accuracy {(delta > 0).mean():.3f}   ties {(delta == 0).sum()}")
```

For the full negative-concord analysis (accuracy with 95% Wilson intervals,
binomial tests, model and set comparisons, token-count checks), run:

```sh
python evaluation/stats/analysis/negative_concord_stats.py
```

It reads `output/` and `data/`, prints a report and writes tables to
`stats/results/`.

## Method notes

- **Score = summed log-probability.** For each sentence the notebook sums
  log P(token | previous tokens) over all tokens. It does not average them, so
  longer sentences get lower scores. This is why token counts are saved: when the
  two sentences of a pair differ in length (for example, when *nie* is dropped),
  the length difference is a possible confound.
- **Right padding is required.** Sentences are batched with padding. With left
  padding, the shift-by-one calculation adds a spurious term and the scores
  change. The loader sets `tokenizer.padding_side = "right"`. To see the effect,
  run `python evaluation/padding.py`. Results in `output_pre_fix/` were made
  before this fix.
- **BOS token.** The first real token is scored conditioned on BOS, so the
  first word counts towards the score. Qwen has no BOS by default, so
  `<|endoftext|>` is prepended (`BOS_OVERRIDE`).
- **Precision and ties.** Quantized and bf16 models give coarsely rounded scores
  (e.g. `-68.0`). As a result, a pair can tie exactly. The stats script counts
  ties separately from wins and losses.
- **Validation.** The notebook's *Validation* section checks the scores against
  [minicons](https://github.com/kanishkamisra/minicons) `IncrementalLMScorer`,
  which the TurBLiMP benchmark uses. The token counts there differ by one
  because minicons counts BOS.

## Other sections of the notebook

You don't need these to produce results:

- **CPU heuristics**: a commented, step-by-step walk-through of the scoring
  function on three example sentences. It runs on CPU.
- **Original TurBLIMP / Better TurBLIMP**: the reference scoring code from the
  Turkish TurBLiMP benchmark, kept for comparison. It expects TurBLiMP's own CSV
  files, which are not included in this repository.
- **Validation**: the minicons comparison described above.

These sections redefine `model`, `tokenizer` and
`compute_log_probabilities_for_batch`. If you run any of them, restart the
kernel before running the main pipeline again.
