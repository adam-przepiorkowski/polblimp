
from __future__ import annotations

from pathlib import Path
from typing import Optional

import conllu
import pandas as pd

from phenomena.common import change_morph
from phenomena.morph_dictionary import MorphDictionary
from phenomena.pmltq import Match, QueryVariant, run_query_transforms

from phenomena.adjective_noun_agreement.adjective_only.adjective_only_gender.generator import (
    get_target_gender_xpos,
)


def run_adjective_and_copula_gender(
        sentences: list[conllu.TokenList],
        morph_dict: MorphDictionary,
        limit: Optional[int],
) -> pd.DataFrame:

    def transform(_sentence: conllu.TokenList, match: Match) -> bool:
        adjective = match["root"]
        subject = match["subj"]

        subject_gender = (subject["feats"] or {}).get("Gender")
        adj_gender = (adjective["feats"] or {}).get("Gender")
         # Verify gender agreement
        if not subject_gender or subject_gender != adj_gender:
            return False

        target_xpos = get_target_gender_xpos(adjective, morph_dict)

        if target_xpos is None:
            return False

        original_form = adjective["form"]

        if not change_morph(adjective, morph_dict, target_xpos):
            return False

        new_form = adjective["form"]

        return new_form != original_form

    return run_query_transforms(
        sentences,
        Path(__file__).with_name("queries"),
        (
            QueryVariant(
                "1a",
                ("subj",),
                transform,
                "adjective_and_copula_gender",
            ),
        ),
        limit,
    )
