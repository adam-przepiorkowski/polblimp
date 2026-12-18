from __future__ import annotations

from pathlib import Path
from typing import Optional

import conllu
import pandas as pd

from phenomena.common import change_morph
from phenomena.morph_dictionary import MorphDictionary
from phenomena.pmltq import Match, QueryVariant, run_query_transforms

from phenomena.adjective_noun_agreement.adjective_only.adjective_only_num.generator import (
    get_target_number_xpos,
)


def run_adjective_and_copula_num(
        sentences: list[conllu.TokenList],
        morph_dict: MorphDictionary,
        limit: Optional[int],
) -> pd.DataFrame:

    def transform(_sentence: conllu.TokenList, match: Match) -> bool:
        adjective = match["root"]
        subject = match["subj"]

        subject_num = (subject["feats"] or {}).get("Number")
        adj_num = (adjective["feats"] or {}).get("Number")

        # Verify number agreement
        if not subject_num or subject_num != adj_num:
            return False

        # Exclude subjects with syncretic singular and plural forms
        subject_target_xpos = get_target_number_xpos(subject)

        if subject_target_xpos is None:
            return False

        subject_target_form = morph_dict.get_form(
            subject["lemma"], subject_target_xpos
        )

        if subject_target_form is None:
            return False

        if subject_target_form.casefold() == subject["form"].casefold():
            return False

        # Change the adjective's number
        target_xpos = get_target_number_xpos(adjective)

        if target_xpos is None:
            return False

        original_form = adjective["form"]
        original_xpos = adjective["xpos"]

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
                ("subj",),
                transform,
                "adjective_and_copula_num",
            ),
        ),
        limit,
    )