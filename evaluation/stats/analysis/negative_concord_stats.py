"""Token-count checks and statistics for the negative_concord_pairs runs.

Reads evaluation/output/<model>_negative_concord_pairs - <set>.csv (and the matching
evaluation/data/ files), prints a report and writes CSV tables to evaluation/stats/results/.

Usage (requires pandas, numpy, scipy):  python negative_concord_stats.py
"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90)

EVAL = Path(__file__).resolve().parents[2]
RESULTS = EVAL / "stats" / "results"
PREFIX = "negative_concord"
MODELS = ["Bielik-1.5B-v3", "Bielik-PL-Minitron-7B-v3.0-Instruct", "Qwen2.5-3B-Instruct"]
SETS = {"dropped": "_nie_ dropped", "moved": "_nie_ moved", "swapped_tu": "_nie_ swapped for _tu_"}
EXPECTED = {"dropped": -1, "moved": 0, "swapped_tu": 0}  # unsyn_tokens - syn_tokens
NIE_INITIAL = re.compile(r"^\W*Nie\b")


def save(table, name):
    table.to_csv(RESULTS / f"{PREFIX}_{name}.csv", index=False)


def formatters(table):
    f = {c: "{:.2e}".format for c in table.columns if c.endswith("_p") or c.endswith("_holm")}
    f.update({c: "{:.3f}".format for c in table.columns if table[c].dtype == float and c not in f})
    return f


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def holm(ps):
    ps = np.asarray(ps, dtype=float); order = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(run, 1)
    return adj


def cochran_q(X):
    X = np.asarray(X); k = X.shape[1]; T = X.sum(0); r = X.sum(1); N = X.sum()
    q = (k - 1) * (k * (T ** 2).sum() - N ** 2) / (k * N - (r ** 2).sum())
    return q, stats.chi2.sf(q, k - 1)


def mcnemar(a, b):
    b01, b10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return b01, b10, stats.binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0


def compare(X, labels, group_col, group):
    """Cochran's Q over the columns of X, then pairwise exact McNemar with Holm correction."""
    q, qp = cochran_q(X)
    pairs = list(itertools.combinations(range(len(labels)), 2))
    out = [mcnemar(X[:, i], X[:, j]) for i, j in pairs]
    rows = []
    for (i, j), (b01, b10, p), pa in zip(pairs, out, holm([o[2] for o in out])):
        rows.append({group_col: group, "n": len(X), "cochran_q": q, "cochran_p": qp,
                     "a": labels[i], "b": labels[j], "acc_a": X[:, i].mean(), "acc_b": X[:, j].mean(),
                     "only_a_correct": b01, "only_b_correct": b10, "mcnemar_p": p, "mcnemar_p_holm": pa})
    return rows


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    frames = []
    for m in MODELS:
        for s, suffix in SETS.items():
            out = pd.read_csv(EVAL / "output" / f"{m}_negative_concord_pairs - {suffix}.csv")
            src = pd.read_csv(EVAL / "data" / f"negative_concord_pairs - {suffix}.csv")
            assert len(out) == len(src), (m, s, len(out), len(src))
            assert (out.syntactic_sentence.values == src.syntactic_sentence.values).all(), (m, s)
            assert (out.unsyntactic_sentence.values == src.unsyntactic_sentence.values).all(), (m, s)
            out["model"], out["set"] = m, s
            frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    df["tok_diff"] = df.unsyntactic_nr_of_tokens - df.syntactic_nr_of_tokens
    df["expected_tok_diff"] = df.set.map(EXPECTED)
    df["first_word_recased"] = (df.syntactic_sentence.str.match(NIE_INITIAL)
                                | df.unsyntactic_sentence.str.match(NIE_INITIAL))
    df["delta"] = df.syntactic_log_probability - df.unsyntactic_log_probability
    df["delta_norm"] = (df.syntactic_log_probability / df.syntactic_nr_of_tokens
                        - df.unsyntactic_log_probability / df.unsyntactic_nr_of_tokens)
    df["correct"] = (df.delta > 0).astype(int)

    # ------------------------------------------------------------ PART 1: token counts
    print("=" * 100, "\nPART 1: token counts (unsyntactic - syntactic)\n")
    print("All output files match their source data files row-for-row (sentences identical).\n")
    rows = []
    for (m, s), g in df.groupby(["model", "set"], sort=False):
        dev = g.tok_diff != EXPECTED[s]
        rows.append(dict(model=m, set=s, n=len(g), expected_diff=EXPECTED[s], n_match=int((~dev).sum()),
                         pct_match=round(100 * (~dev).mean(), 1), n_deviation=int(dev.sum()),
                         n_deviation_recased=int((dev & g.first_word_recased).sum()),
                         n_deviation_unexplained=int((dev & ~g.first_word_recased).sum()),
                         distribution=", ".join(f"{k:+d}:{v}" for k, v in
                                                g.tok_diff.value_counts().sort_index().items())))
    token_counts = pd.DataFrame(rows)
    print(token_counts.to_string(index=False))
    save(token_counts, "token_counts")

    deviations = df[df.tok_diff != df.expected_tok_diff][
        ["model", "set", "dataset", "conllu_index", "syntactic_nr_of_tokens", "unsyntactic_nr_of_tokens",
         "tok_diff", "expected_tok_diff", "first_word_recased", "syntactic_sentence", "unsyntactic_sentence"]]
    save(deviations, "token_deviations")
    print(f"\n{len(deviations)} deviating pairs written to {PREFIX}_token_deviations.csv")

    # ------------------------------------------------------------ PART 2: preferences
    print("\n" + "=" * 100, "\nPART 2: LLM preferences (delta = logP(syn) - logP(unsyn))\n")
    res = []
    for (m, s), g in df.groupby(["model", "set"], sort=False):
        d, dn = g.delta.values, g.delta_norm.values
        n = len(d); win, tie, loss = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
        lo, hi = wilson(win + 0.5 * tie, n)
        boot = np.random.default_rng(0).choice(d, (5000, n)).mean(1)
        res.append(dict(
            model=m, set=s, n=n, win=win, tie=tie, loss=loss,
            acc=(win + 0.5 * tie) / n, acc_ci_low=lo, acc_ci_high=hi,
            binom_p=stats.binomtest(win, win + loss, 0.5).pvalue,  # ties excluded
            mean_delta=d.mean(), delta_ci_low=np.percentile(boot, 2.5), delta_ci_high=np.percentile(boot, 97.5),
            median_delta=np.median(d), sd_delta=d.std(ddof=1), cohen_dz=d.mean() / d.std(ddof=1),
            wilcoxon_p=stats.wilcoxon(d, zero_method="pratt").pvalue,
            ttest_p=stats.ttest_rel(g.syntactic_log_probability, g.unsyntactic_log_probability).pvalue,
            acc_norm=((dn > 0).sum() + 0.5 * (dn == 0).sum()) / n,
            wilcoxon_norm_p=stats.wilcoxon(dn, zero_method="pratt").pvalue,
        ))
    prefs = pd.DataFrame(res)
    prefs.insert(prefs.columns.get_loc("binom_p") + 1, "binom_p_holm", holm(prefs.binom_p))
    prefs.insert(prefs.columns.get_loc("wilcoxon_p") + 1, "wilcoxon_p_holm", holm(prefs.wilcoxon_p))
    save(prefs, "preferences")
    show = prefs.assign(model=prefs.model.str.replace("-Instruct", ""))
    fmt = formatters(show)
    print(show[["model", "set", "n", "win", "tie", "loss", "acc", "acc_ci_low", "acc_ci_high",
                "binom_p_holm"]].to_string(index=False, formatters=fmt))
    print()
    print(show[["model", "set", "mean_delta", "delta_ci_low", "delta_ci_high", "median_delta",
                "cohen_dz", "wilcoxon_p_holm", "acc_norm", "wilcoxon_norm_p"]].to_string(index=False, formatters=fmt))

    # ------------------------------------------------------------ comparisons
    wide = df.pivot_table(index=["set", "dataset", "conllu_index", "syntactic_sentence"],
                          columns="model", values="correct").reset_index()
    rows = []
    for s in SETS:
        rows += compare(wide[wide.set == s][MODELS].values, MODELS, "set", s)
    model_cmp = pd.DataFrame(rows)
    save(model_cmp, "model_comparisons")
    print("\n--- Between models, within each set (Cochran's Q + pairwise exact McNemar, Holm) ---")
    print(model_cmp.to_string(index=False, formatters=formatters(model_cmp)))

    wide = df.pivot_table(index=["model", "dataset", "conllu_index", "syntactic_sentence"],
                          columns="set", values="correct").reset_index()
    rows = []
    for m in MODELS:
        rows += compare(wide[wide.model == m][list(SETS)].dropna().values, list(SETS), "model", m)
    set_cmp = pd.DataFrame(rows)
    save(set_cmp, "set_comparisons")
    print("\n--- Between sets, within each model (Cochran's Q + pairwise exact McNemar, Holm) ---")
    print(set_cmp.to_string(index=False, formatters=formatters(set_cmp)))

    # ------------------------------------------------------------ moved: Nie position
    mv = df[df.set == "moved"].assign(nie_initial=lambda x: x.unsyntactic_sentence.str.match(NIE_INITIAL))
    rows = []
    for m, g in mv.groupby("model", sort=False):
        a, b = g[g.nie_initial].correct, g[~g.nie_initial].correct
        tab = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
        rows.append(dict(model=m, n_initial=len(a), acc_initial=a.mean(), n_medial=len(b),
                         acc_medial=b.mean(), fisher_p=stats.fisher_exact(tab).pvalue))
    nie_pos = pd.DataFrame(rows)
    save(nie_pos, "moved_nie_position")
    print("\n--- moved set: accuracy by position of moved 'Nie' (sentence-initial vs medial) ---")
    print(nie_pos.to_string(index=False, formatters=formatters(nie_pos)))

    # ------------------------------------------------------------ precision check
    rows = []
    for m, g in df.groupby("model", sort=False):
        v = pd.concat([g.syntactic_log_probability, g.unsyntactic_log_probability]).abs()
        for lo, hi, step in [(32, 64, .25), (64, 128, .5), (128, 256, 1.0), (256, 512, 2.0)]:
            sel = v[(v >= lo) & (v < hi)]
            rows.append(dict(model=m, abs_logp_from=lo, abs_logp_to=hi, n=len(sel), bf16_step=step,
                             share_on_bf16_grid=(np.mod(sel / step, 1) == 0).mean() if len(sel) else np.nan,
                             exact_ties_in_model=int((g.delta == 0).sum())))
    precision = pd.DataFrame(rows)
    save(precision, "logprob_precision")
    print("\n--- log-prob precision (share of values lying on the bf16 grid for their magnitude) ---")
    print(precision.to_string(index=False, formatters=formatters(precision)))

    print(f"\nTables written to {RESULTS}")


if __name__ == "__main__":
    main()
