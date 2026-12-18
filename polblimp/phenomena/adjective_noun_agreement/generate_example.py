from pathlib import Path

from phenomena.common import load_sentences
from phenomena.morph_dictionary import MorphDictionary
from phenomena.adjective_noun_agreement.adjective_co_based.generator_A_case import (
    run_co_based_A_case,
)

# Example script for generating and exporting minimal pairs.
# To run another paradigm, change the generator import,
# function call and paradigm name accordingly.

project_dir = Path(__file__).resolve().parents[2]
data_dir = Path(
    r"C:\Users\marta\Desktop\polblimp\polblimp-master\polblimp\data"
)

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
    sentences.extend(
        load_sentences(data_path, skip_duplicates=False)
    )

morph_dict = MorphDictionary.load(
    project_dir / "dictionary.v4.csv"
)

# Select the paradigm to generate
paradigm_name = "co_based_A_case"

results = run_co_based_A_case(
    sentences=sentences,
    morph_dict=morph_dict,
    limit=10,
)

output_dir = project_dir / "output2"
output_dir.mkdir(parents=True, exist_ok=True)

# Handle both single and multiple DataFrame outputs
if isinstance(results, dict):
    datasets = {
        f"{paradigm_name}_{name}": df
        for name, df in results.items()
    }
else:
    datasets = {paradigm_name: results}

for name, df in datasets.items():

    matched = df.attrs.get("matched_sentences", 0)
    generated = len(df)

    # Remove duplicate minimal pairs
    df = df.drop_duplicates(
        subset=["correct", "incorrect"]
    ).reset_index(drop=True)

    unique_pairs = len(df)

    # Rename columns
    df = df.rename(columns={
        "correct": "syntactic_sentence",
        "incorrect": "unsyntactic_sentence",
    })

    output_path = output_dir / f"{name}.csv"

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\n{'=' * 35}")
    print(name.upper())
    print(f"{'=' * 35}")
    print(f"Matched sentences:      {matched}")
    print(f"Generated pairs:        {generated}")
    print(f"Unique pairs saved:     {unique_pairs}")