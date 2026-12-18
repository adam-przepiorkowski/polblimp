from __future__ import annotations

from pathlib import Path
from typing import Optional

import random
import conllu
import pandas as pd
from conllu import Token

from phenomena.common import change_morph
from phenomena.morph_dictionary import MorphDictionary
from phenomena.pmltq import Match, QueryVariant, run_query_transforms


def run_adjective_only_case(
        sentences: list[conllu.TokenList],
        morph_dict: MorphDictionary,
        limit: Optional[int],
) -> pd.DataFrame:

    def transform(_sentence: conllu.TokenList, match: Match) -> bool:
        noun = match["root"]
        adjective = match["adj"]

        noun_case = (noun["feats"] or {}).get("Case")
        adj_case = (adjective["feats"] or {}).get("Case")

        if not noun_case or noun_case != adj_case:
            return False

        target_xpos = get_target_case_xpos(adjective, morph_dict)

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
                ("root","adj"),
                transform,
                "adjective_only_case",
            ),
        ),
        limit,
    )


def get_target_case_xpos(
        adjective: Token,
        morph_dict: MorphDictionary,
) -> str | None:

    """Randomly select a different case while preserving other XPOS features
        and excluding syncretic forms."""

    source_xpos = adjective["xpos"]

    if not isinstance(source_xpos, str):
        return None

    parts = source_xpos.split(":")

    if len(parts) < 5 or parts[0] != "adj":
        return None

    original_case = parts[2]
    original_form = adjective["form"]
    lemma = adjective["lemma"]

    cases = ["nom", "gen", "dat", "acc", "inst", "loc", "voc"]
    candidates = []

    for case in cases:
        if case == original_case:
            continue

        target_parts = parts.copy()
        target_parts[2] = case
        target_xpos = ":".join(target_parts)

        target_form = morph_dict.get_form(lemma, target_xpos)

        if target_form is None:
            continue

        # Exclude syncretism
        if target_form.casefold() == original_form.casefold(): 
            continue

        # Also exclude candidates that remove digits (if there are digits in the original form)
        if any(char.isdigit() for char in original_form) and not any(
            char.isdigit() for char in target_form
        ):
            continue

        candidates.append(target_xpos)

    if not candidates:
        return None

    return random.choice(candidates)