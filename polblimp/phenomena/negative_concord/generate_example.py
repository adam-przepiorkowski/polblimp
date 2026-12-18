from pathlib import Path

from phenomena.common import load_sentences
from phenomena.negative_concord.generator import run_negative_concord


# Example script for generating negative concord minimal pairs

project_dir = Path(__file__).resolve().parents[2]
data_dir = project_dir / "data"

data_paths = [
    data_dir / "pl_lfg-ud-train.conllu",
    data_dir / "pl_lfg-ud-dev.conllu",
    data_dir / "pl_lfg-ud-test.conllu",
    data_dir / "pl_pdb-ud-train.conllu",
    data_dir / "pl_pdb-ud-dev.conllu",
    data_dir / "pl_pdb-ud-test.conllu",
]

sentences = []

for data_path in data_paths:
    sentences.extend(load_sentences(data_path))

# No morphological dictionary is required for these transformations
results = run_negative_concord(
    sentences=sentences,
    morph_dict=None,
    limit=None,
)

# Rename columns
results = results.rename(columns={
    "correct": "syntactic_sentence",
    "incorrect": "unsyntactic_sentence",
})

output_dir = project_dir / "output"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "negative_concord_pairs.csv"

results.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig",
)

print(f"Generated pairs: {len(results)}")