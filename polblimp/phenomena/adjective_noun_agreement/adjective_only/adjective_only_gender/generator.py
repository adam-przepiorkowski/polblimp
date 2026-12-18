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


def run_adjective_only_gender(
        sentences: list[conllu.TokenList],
        morph_dict: MorphDictionary,
        limit: Optional[int],
) -> pd.DataFrame:

    def transform(_sentence: conllu.TokenList, match: Match) -> bool:
        noun = match["root"]
        adjective = match["adj"]

        noun_gender = (noun["feats"] or {}).get("Gender")
        adj_gender = (adjective["feats"] or {}).get("Gender")

        if not noun_gender or noun_gender != adj_gender:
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
                ("root","adj",),
                transform,
                "adjective_only_gender",
            ),
        ),
        limit,
    )


def get_target_gender_xpos(
        adjective: Token,
        morph_dict: MorphDictionary,
) -> str | None:
    """Randomly select a valid gender group based on grammatical number,
        then randomly select a target XPOS within that group, excluding
        syncretic forms and duplicate candidates."""

    source_xpos = adjective["xpos"]

    if not isinstance(source_xpos, str):
        return None

    parts = source_xpos.split(":")

    if len(parts) < 5 or parts[0] != "adj":
        return None

    number = parts[1]
    original_gender = parts[3]
    original_form = adjective["form"]
    lemma = adjective["lemma"]

    # Group genders into masculine, feminine and neuter in singular
    if number == "sg":
        if original_gender in {"m1", "m2", "m3"}:
            gender_groups = [["f"], ["n"]]
        elif original_gender == "f":
            gender_groups = [["m1", "m2", "m3"], ["n"]]
        elif original_gender == "n":
            gender_groups = [["f"], ["m1", "m2", "m3"]]
        else:
            return None
    # Masculine personal and non-masculine personal in plural
    elif number == "pl":
        if original_gender == "m1":
            gender_groups = [["m2", "m3", "f", "n"]]
        elif original_gender in {"m2", "m3", "f", "n"}:
            gender_groups = [["m1"]]
        else:
            return None

    else:
        return None

    valid_groups = []

    for group in gender_groups:
        candidates = []
        seen_forms = set()

        for gender in group:
            target_parts = parts.copy()
            target_parts[3] = gender
            target_xpos = ":".join(target_parts)

            target_form = morph_dict.get_form(lemma, target_xpos)

            if target_form is None:
                continue

            # Exclude syncretism
            if target_form.casefold() == original_form.casefold():
                continue

            # Exclude candidates that change the presence of digits
            if any(c.isdigit() for c in original_form) != any(
                    c.isdigit() for c in target_form
                ):
                continue

            # Exclude duplicate candidate forms resulting from syncretism
            if target_form.casefold() in seen_forms:
                continue

            seen_forms.add(target_form.casefold())
            candidates.append(target_xpos)

        if candidates:
            valid_groups.append(candidates)

    if not valid_groups:
        return None
    # Sample a valid gender group first to avoid favoring larger groups (like masculine singular)
    selected_group = random.choice(valid_groups)
    return random.choice(selected_group)
