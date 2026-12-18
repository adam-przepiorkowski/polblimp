
from __future__ import annotations

from pathlib import Path
from typing import Optional

import conllu
import pandas as pd
from conllu import Token

from phenomena.common import change_morph
from phenomena.morph_dictionary import MorphDictionary
from phenomena.pmltq import Match, QueryVariant, run_query_transforms


def run_adjective_only_num(
        sentences: list[conllu.TokenList],
        morph_dict: MorphDictionary,
        limit: Optional[int],
) -> pd.DataFrame:

    def transform(_sentence: conllu.TokenList, match: Match) -> bool:
        noun = match["root"]
        adjective = match["adj"]

        noun_number = (noun["feats"] or {}).get("Number")
        adj_number = (adjective["feats"] or {}).get("Number")

        if not noun_number or noun_number != adj_number:
            return False

        # Check whether the noun has the same form in both numbers to avoid creating grammatical sentences despite the adj number change
        noun_target_xpos = get_target_number_xpos(noun)

        if noun_target_xpos is None:
            return False

        noun_target_form = morph_dict.get_form(
            noun["lemma"], noun_target_xpos
        )

        if noun_target_form is None:
            return False

        if noun_target_form.casefold() == noun["form"].casefold():
            return False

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
                ("adj",),
                transform,
                "adjective_only_num",
            ),
        ),
        limit,
    )


def get_target_number_xpos(token: Token) -> str | None:
    source_xpos = token["xpos"]

    if not isinstance(source_xpos, str):
        return None

    if ":sg:" in source_xpos:
        return source_xpos.replace(":sg:", ":pl:", 1)

    if ":pl:" in source_xpos:
        return source_xpos.replace(":pl:", ":sg:", 1)

    return None
