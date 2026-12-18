from __future__ import annotations

from pathlib import Path
from typing import Optional

import conllu
import pandas as pd

from phenomena.common import change_morph
from phenomena.morph_dictionary import MorphDictionary
from phenomena.pmltq import Match, QueryVariant, run_query_transforms

from phenomena.adjective_noun_agreement.adjective_only.adjective_only_case.generator import (
    get_target_case_xpos,
)
from phenomena.adjective_noun_agreement.adjective_only.adjective_only_gender.generator import (
    get_target_gender_xpos,
)
from phenomena.adjective_noun_agreement.adjective_only.adjective_only_num.generator import (
    get_target_number_xpos,
)


def run_adj_co_based(
    sentences: list[conllu.TokenList],
    morph_dict: MorphDictionary,
    limit: Optional[int] = None,
) -> dict[str, pd.DataFrame]:

    queries_dir = Path(__file__).with_name("queries")

    for query_name in ("1a", "1b"):
        query_path = queries_dir / f"{query_name}.pmltq"
        query_text = query_path.read_text(encoding="utf-8").strip()

        print(f"{query_path.name}: {len(query_text)} characters")

        if not query_text:
            raise ValueError(f"Empty PML-TQ query file: {query_path}")

    # Define applicable transformations for each query
    variants = {
        "1a": ("gender", "number"),
        "1b": ("case", "gender", "number"),
    }

    results = {}

    for query_name, features in variants.items():
        for feature in features:

            def transform(
                _sentence: conllu.TokenList,
                match: Match,
                feature=feature,
            ) -> bool:

                adjective = match["adj"]
                original_form = adjective["form"]
                original_xpos = adjective["xpos"]

                if feature == "case":
                    target_xpos = get_target_case_xpos(
                        adjective, morph_dict
                    )
                elif feature == "gender":
                    target_xpos = get_target_gender_xpos(
                        adjective, morph_dict
                    )
                else:
                    target_xpos = get_target_number_xpos(adjective)

                if target_xpos is None:
                    return False

                if not change_morph(
                    adjective, morph_dict, target_xpos
                ):
                    return False

                new_form = adjective["form"]

                # Exclude candidates that change the presence of digits
                if any(c.isdigit() for c in original_form) != any(
                    c.isdigit() for c in new_form
                ):
                    adjective["form"] = original_form
                    adjective["xpos"] = original_xpos
                    return False

                return new_form != original_form

            variant = QueryVariant(
                query_name,
                ("adj",),
                transform,
                f"co_nom_acc_{query_name}_{feature}",
            )

            df = run_query_transforms(
                sentences,
                queries_dir,
                (variant,),
                limit,
            )

            results[f"{query_name}_{feature}"] = df

    return results