from __future__ import annotations

import re
from typing import Optional

import conllu
import pandas as pd
from conllu import Token

from phenomena.common import run_filter_transform, sentence_text
from phenomena.morph_dictionary import MorphDictionary


def run_negative_concord(
        sentences: list[conllu.TokenList],
        morph_dict: MorphDictionary | None,
        limit: Optional[int],
) -> pd.DataFrame:

    return run_filter_transform(
        sentences,
        lambda s: bool(match_negative_concord(s)),
        transform_move,
        limit=limit,
        progress_desc="negative_concord",
    )


def match_negative_concord(
        sentence: conllu.TokenList,
) -> list[dict[str, Token]]:
    """Identify candidate negative concord constructions."""

    root = sentence.to_tree()
    root_token = root.token

    if root_token["upos"] not in {"VERB", "ADJ"}:
        return []

    if root_token["deprel"] != "root":
        return []

    negs = [
        child.token
        for child in root.children
        if child.token["deprel"] in {"advmod:neg", "advmod"}
    ]

    negcs = [
        child.token
        for child in root.children
        if child.token["lemma"] in {"nikt", "nic", "żaden", "nigdy", "nigdzie"}
    ]

    return [
        {
            "root": root_token,
            "neg": neg_token,
            "negc": negc_token,
        }
        for neg_token in negs
        for negc_token in negcs
        if neg_token["id"] != negc_token["id"]
    ]


def transform_replace(sentence: conllu.TokenList) -> bool:
    """Replace the negative particle 'nie' with 'tak'."""

    matches = match_negative_concord(sentence)

    neg_tokens = [
        m["neg"] for m in matches
        if m["neg"]["lemma"] == "nie"
    ]

    if not neg_tokens:
        return False

    for neg_token in neg_tokens:
        original = neg_token["form"]
        neg_token["form"] = "Tak" if original[0].isupper() else "tak"

    return True


def transform_drop(sentence: conllu.TokenList) -> bool:
    """Remove the negative particle 'nie'."""

    matches = match_negative_concord(sentence)

    if not matches:
        return False

    neg_tokens = [
        m["neg"] for m in matches
        if m["neg"]["lemma"] == "nie"
    ]

    if not neg_tokens:
        return False

    for neg_token in neg_tokens:
        if neg_token in sentence:
            sentence.remove(neg_token)

    # Restore sentence-initial capitalization
    sentence[0]["form"] = (
        sentence[0]["form"][0].capitalize()
        + sentence[0]["form"][1:]
    )

    return True


def transform_move(sentence: conllu.TokenList) -> bool:
    """Move the negative particle 'nie' to a different position in the sentence."""

    matches = match_negative_concord(sentence)

    negs = [
        m["neg"] for m in matches
        if m["neg"]["lemma"] == "nie"
    ]

    if not negs:
        return False

    neg = negs[0]
    root = sentence.to_tree().token
    text = sentence.metadata.get("text") or sentence_text(sentence)
    words = text.split()

    # 1. Map CoNLL-U token IDs to word positions in the original text
    positions = {}
    cursor = 0
    spans = list(re.finditer(r"\S+", text))

    for token in sentence:
        tid = token["id"]

        if isinstance(tid, tuple):
            if tid[1] != "-":
                continue
            start_id, _, end_id = tid

        elif isinstance(tid, int):
            if tid in positions:
                continue
            start_id = end_id = tid

        else:
            continue

        start = text.find(token["form"], cursor)

        if start == -1:
            continue

        pos = next(
            (
                i for i, s in enumerate(spans)
                if s.start() <= start < s.end()
            ),
            None,
        )

        if pos is not None:
            for i in range(start_id, end_id + 1):
                positions[i] = pos

        cursor = start + len(token["form"])

    # Find the original position of 'nie'
    old = positions.get(neg["id"])

    if old is None:
        old = next(
            (
                i for i, w in enumerate(words)
                if re.search(r"(?<!\w)nie(?!\w)", w, re.I)
            ),
            None,
        )

    if old is None:
        return False

    # 2. Find another dependent of the root (following RuBLiMP rules)
    allowed = {"NOUN", "ADJ", "ADP", "PRON"}
    nci = {"nikt", "nic", "żaden", "nigdy", "nigdzie"}
    target = None

    for token in sentence:
        if token["head"] != root["id"]:
            continue

        if token["upos"] not in allowed:
            continue

        if token["lemma"] in nci | {"nie"}:
            continue

        if token["deprel"] in {"conj", "csubj", "ccomp"}:
            continue

        # If there is an attached preposition, move 'nie' before it
        adp = next(
            (
                t for t in sentence
                if t["upos"] == "ADP"
                and t["head"] == token["id"]
            ),
            None,
        )

        destination = adp if adp is not None else token
        pos = positions.get(destination["id"])

        # Exclude unavailable positions and positions that leave 'nie' unchanged
        if pos is None or pos == old + 1:
            continue

        target = pos
        break

    # 3. Fallback when no suitable dependent is found
    first = next(
        (
            i for i, w in enumerate(words)
            if re.search(r"\w", w)
        ),
        None,
    )

    if first is None:
        return False

    if target is None:
        target = first + 2 if old == first else first

    # 4. Move 'nie' to the selected position
    words.pop(old)

    if old < target:
        target -= 1

    words.insert(target, "nie")

    # 5. Restore capitalization
    if old != first and target == first:
        original_first = next(
            (
                t for t in sentence
                if isinstance(t["id"], int)
                and positions.get(t["id"]) == first
            ),
            None,
        )

        if original_first and original_first["upos"] != "PROPN":
            i = first + 1
            words[i] = words[i][:1].lower() + words[i][1:]

    for i, word in enumerate(words):
        if re.search(r"\w", word):
            words[i] = word[:1].upper() + word[1:]
            break

    # 6. Reconstruct the sentence and restore punctuation spacing
    new_text = " ".join(words)
    new_text = re.sub(r"\s+([.,!?;:])", r"\1", new_text)

    if new_text == text:
        return False

    sentence[:] = [
        conllu.Token({
            "id": 1,
            "form": new_text,
            "misc": None,
        })
    ]

    return True