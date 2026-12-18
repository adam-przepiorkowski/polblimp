from __future__ import annotations

from pathlib import Path
from typing import Optional

import conllu
import pandas as pd

from phenomena.common import change_morph
from phenomena.morph_dictionary import MorphDictionary
from phenomena.pmltq import Match, QueryVariant, run_query_transforms


def run_co_based_A_case(
        sentences: list[conllu.TokenList],
        morph_dict: MorphDictionary,
        limit: Optional[int],
) -> pd.DataFrame:

    def transform(_sentence: conllu.TokenList, match: Match) -> bool:
        pronoun = match["root"]
        adjective = match["adj"]

        pronoun_case = (pronoun["feats"] or {}).get("Case")
        adj_case = (adjective["feats"] or {}).get("Case")

        if pronoun_case not in {"Nom", "Acc"}:
            return False
        if adj_case != "Gen":
            return False

        # Deterministically change the adjective's case from genitive to the case of the pronoun
        target_case = pronoun_case.lower()
        original_xpos = adjective["xpos"]
        target_xpos = original_xpos.replace(":gen:", f":{target_case}:")

        original_form = adjective["form"]
        if not change_morph(adjective, morph_dict, target_xpos):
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

    return run_query_transforms(
        sentences,
        Path(__file__).with_name("queries"),
        (
            QueryVariant(
                "1a",
                ("root","adj"),
                transform,
                "co_based_A_case",
            ),
        ),
        limit,
    )


