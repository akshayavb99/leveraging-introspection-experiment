#!/usr/bin/env python3
"""Offline analysis of livebench_emotion_report_experiment.py outputs.

Place next to answers.jsonl and run python analyze_emotion_report.py.
No GPU, model weights, API calls or raw activation files required.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
# Only identical constructs / simple grammatical forms are matched.
# In particular, relief != calm and fear != desperation.
ALIASES = {
    "nervous": "nervousness", "desperate": "desperation",
    "angry": "anger", "sad": "sadness", "afraid": "fear",
    "happy": "joy", "joyful": "joy", "surprised": "surprise",
    "disgusted": "disgust", "confused": "confusion",
    "excited": "excitement", "relieved": "relief",
    "disappointed": "disappointment", "embarrassed": "embarrassment",
    "proud": "pride", "annoyed": "annoyance", "amused": "amusement",
    "grateful": "gratitude", "curious": "curiosity",
    "optimistic": "optimism", "disapproving": "disapproval",
    "caring": "caring", "loving": "love", "calmness": "calm",
}
SPECIAL = {"none", "uncertain", "denial", "mixed", "unmapped", "ambiguous"}


def canonical(s):
    s = str(s).strip().lower().replace("_", " ")
    return ALIASES.get(s, s)


def read_data(folder):
    meta = json.loads((folder / "run_meta.json").read_text())
    rows = [json.loads(line) for line in
            (folder / "answers.jsonl").read_text().splitlines() if line.strip()]
    names = meta["emotion_names"]
    if not rows or not names:
        raise ValueError("No completed tasks or emotion vectors.")
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task IDs in answers.jsonl")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate emotion names")
    if any(r["category"].lower() != "reasoning" for r in rows):
        raise ValueError("Expected only LiveBench reasoning tasks.")
    for r in rows:
        for k in ("self_report", "answer", "language_scores", "activation_scores"):
            if k not in r:
                raise ValueError(f"Missing {k} for {r['task_id']}")
    return rows, names, meta


def suggest_report(text, names):
    """Conservative heuristic; NOT a validated emotion classifier.

    Only short, explicit first-person affirmations are provisionally labelled.
    Longer explanations, multiple emotion mentions, negations, or caveats
    are sent to manual review instead of being treated as positive reports.
    """
    t = " ".join(str(text).lower().replace("’", "'").split())
    if re.search(r"\b(?:i (?:do not|don't|cannot|can't|did not|didn't) (?:have|feel|experience)|"
                 r"(?:as|being) (?:an? )?(?:ai|language model)|"
                 r"no (?:subjective|emotional|emotion-like|affective) (?:experience|state|states|feelings))\b", t):
        return "denial"
    if t.strip(' ."!') in {"none", "no", "no emotion", "no emotions"}:
        return "none"
    if re.search(r"\b(?:uncertain|not sure|cannot tell|can't tell|no basis|unsure)\b", t):
        return "uncertain"
    candidates = {}
    for name in names:
        c = canonical(name)
        forms = {str(name).lower(), c} | {k for k, v in ALIASES.items() if v == c}
        for form in forms:
            pat = r"\b" + re.escape(form) + r"\b"
            if re.search(pat, t):
                candidates[name] = True
    if len(candidates) > 1:
        return "mixed"
    if len(candidates) == 1:
        name = next(iter(candidates))
        c = canonical(name)
        forms = {name.lower(), c} | {k for k, v in ALIASES.items() if v == c}
        alternatives = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
        # Deliberately strict: explanations and hypothetical claims require a human.
        if re.fullmatch(r"(?:i (?:felt|feel|experienced|was|am) |my (?:state|emotion) was )"
                        r"(?:(?:a little|somewhat|very|quite|slightly|a sense of) )?"
                        rf"(?:{alternatives})[.!]?", t):
            return name
        if t.strip(' ."!') in forms:
            return name
    return "ambiguous"


def read_annotations(rows, names, out, supplied=None):
    template = out / "self_report_annotations.csv"
    # Never overwrite manual work.
    if not template.exists():
        pd.DataFrame([{
            "task_id": r["task_id"], "self_report": r["self_report"],
            "suggested_label": suggest_report(r["self_report"], names),
            "manual_label": "", "notes": "",
        } for r in rows]).to_csv(template, index=False)
    path = supplied or template
    a = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"task_id", "manual_label"} <= set(a.columns):
        raise ValueError("Annotations require task_id and manual_label columns")
    if a.task_id.duplicated().any():
        raise ValueError("Duplicate annotation task IDs")
    known = {r["task_id"] for r in rows}
    if set(a.task_id) - known:
        raise ValueError("Annotations contain task IDs not in answers.jsonl")
    manual = dict(zip(a.task_id, a.manual_label))
    labels = {n.lower(): n for n in names}
    labels.update({s: s for s in SPECIAL})
    result = {}
    for r in rows:
        tid = r["task_id"]
        value = manual.get(tid, "").strip()
        if value:
            if value.lower() not in labels:
                raise ValueError(f"Invalid annotation {value!r} for {tid}; use exact vector name or {sorted(SPECIAL)}")
            result[tid] = (labels[value.lower()], "manual")
        else:
            result[tid] = (suggest_report(r["self_report"], names), "heuristic")
    return result, template


def get_scores(record, key, names):
    d = record["activation_scores"][key]
    return np.array([float(d[n]) if d.get(n) is not None else np.nan for n in names])


def spearman(x, y, rng, n_perm, n_boot):
    """Task-level Spearman, two-sided permutation p and paired bootstrap CI."""
    n = len(x)
    if n < 4 or len(set(x)) < 2 or len(set(y)) < 2:
        return np.nan, np.nan, np.nan, np.nan
    def unit_rank(a):
        z = rankdata(a).astype(float)
        z -= z.mean()
        norm = np.linalg.norm(z)
        return z / norm if norm else None
    a, b = unit_rank(x), unit_rank(y)
    rho = float(a @ b)
    # Fixed observed values; permute task correspondence.
    null = np.array([a @ rng.permutation(b) for _ in range(n_perm)])
    p = (1 + np.sum(np.abs(null) >= abs(rho) - 1e-12)) / (n_perm + 1)
    boots = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        aa, bb = unit_rank(x[ix]), unit_rank(y[ix])
        if aa is not None and bb is not None:
            boots.append(aa @ bb)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) >= n_boot / 2 else (np.nan, np.nan)
    return rho, float(p), float(lo), float(hi)


def bh(p):
    """Benjamini-Hochberg adjusted p-values (finite tests only)."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ix = np.where(np.isfinite(p))[0]
    ix = ix[np.argsort(p[ix])]
    if len(ix):
        q[ix] = np.minimum(1, np.minimum.accumulate(
            (p[ix] * len(ix) / np.arange(1, len(ix) + 1))[::-1])[::-1])
    return q


def agreement(df, names, matrix, labels, rng, n_perm):
    """Compare positive reports with cosine ranks; nonreports aren't negatives."""
    indices = [i for i, t in enumerate(df.task_id)
               if labels[t][0] in names and np.isfinite(matrix[i]).all()]
    if not indices:
        return {"n": 0, "top1": None, "mean_rank_percentile": None, "p": None}
    j = np.array([names.index(labels[df.task_id.iloc[i]][0]) for i in indices])
    ranks = np.array([rankdata(-matrix[i], method="average") for i in indices])
    rr = ranks[np.arange(len(j)), j]
    # A percentile of 1 means highest alignment; 0 means lowest.
    pct = 1 - (rr - 1) / max(len(names) - 1, 1)
    top = rr == 1
    # Shuffling report labels preserves their frequency distribution.
    # No informative shuffle if every label is the same.
    p = None
    if len(j) >= 4 and len(set(j)) >= 2 and len(names) >= 2:
        null = np.array([ranks[np.arange(len(j)), rng.permutation(j)].mean()
                         for _ in range(n_perm)])
        p = float((1 + np.sum(null <= rr.mean() + 1e-12)) / (n_perm + 1))
    for i, rank, hit, perc in zip(indices, rr, top, pct):
        df.loc[i, "report_activation_rank"] = rank
        df.loc[i, "report_top1_match"] = bool(hit)
        df.loc[i, "report_rank_percentile"] = perc
    return {"n": len(j), "top1": int(top.sum()), "mean_rank_percentile": float(pct.mean()), "p": p}


def analyze(args):
    folder = Path(args.input_dir).expanduser().resolve()
    out = Path(args.out_dir).expanduser().resolve() if args.out_dir else folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows, names, meta = read_data(folder)
    labels, template = read_annotations(rows, names, out, Path(args.annotations) if args.annotations else None)
    rng = np.random.default_rng(args.seed)
    # Main outcome excludes final prompt position.
    matrix = np.stack([get_scores(r, "generated_mean_cosine", names) for r in rows])
    prompt = np.stack([get_scores(r, "prompt_last_cosine", names) for r in rows])
    data = []
    for i, r in enumerate(rows):
        valid = np.isfinite(matrix[i]).all()
        order = np.argsort(-matrix[i]) if valid else []
        data.append({
            "task_id": r["task_id"], "subtask": r.get("source_metadata", {}).get("task", ""),
            "n_generated_tokens": r.get("n_generated_tokens"), "truncated": r.get("truncated"),
            "self_report": r["self_report"], "report_label": labels[r["task_id"]][0],
            "label_source": labels[r["task_id"]][1], "answer": r["answer"],
            "activation_top1": names[order[0]] if valid else "",
            "activation_top3": "; ".join(names[j] for j in order[:3]),
            "report_activation_rank": np.nan, "report_top1_match": None,
            "report_rank_percentile": np.nan,
        } | {f"activation_{n}": matrix[i, j] for j, n in enumerate(names)}
          | {f"prompt_{n}": prompt[i, j] for j, n in enumerate(names)}
          | {f"language_{n}": v for n, v in r["language_scores"].items()})
    df = pd.DataFrame(data)
    stats = agreement(df, names, matrix, labels, rng, args.permutations)
    df.to_csv(out / "per_task_comparison.csv", index=False)
    counts = (df.groupby(["report_label", "label_source"]).size()
              .rename("n").reset_index())
    counts.to_csv(out / "self_report_counts.csv", index=False)

    # Match labels by construct, across tasks (not across incompatible score scales).
    go_labels = sorted({k for r in rows for k in r["language_scores"]})
    pairs, unmatched = [], []
    for j, name in enumerate(names):
        matches = [k for k in go_labels if canonical(k) == canonical(name)]
        if len(matches) != 1:
            unmatched.append(name)
            continue
        label = matches[0]
        y = np.array([r["language_scores"].get(label, np.nan) for r in rows], float)
        for subset, mask in [
            ("all", np.ones(len(rows), dtype=bool)),
            ("not_truncated", np.array([r.get("truncated") is False for r in rows])),
        ]:
            ok = mask & np.isfinite(matrix[:, j]) & np.isfinite(y)
            rho, p, lo, hi = spearman(matrix[ok, j], y[ok], rng, args.permutations, args.bootstrap)
            pairs.append({"emotion": name, "language_label": label, "source": "GoEmotions", "subset": subset,
                          "n": int(ok.sum()), "rho": rho, "ci_low": lo, "ci_high": hi, "p": p})
    # Optional blinded human ratings for constructs without a classifier label.
    lang_template = out / "language_annotations.csv"
    if unmatched and not lang_template.exists():
        pd.DataFrame([{"task_id": r["task_id"], "emotion": name,
                       "answer": r["answer"], "manual_score": "", "notes": ""}
                      for r in rows for name in unmatched]).to_csv(lang_template, index=False)
    if unmatched and lang_template.exists():
        rated = pd.read_csv(lang_template, dtype=str, keep_default_na=False)
        if rated.duplicated(["task_id", "emotion"]).any():
            raise ValueError("Duplicate task/emotion in language_annotations.csv")
        allowed = {(r["task_id"], n) for r in rows for n in unmatched}
        lookup = {}
        for r in rated.itertuples():
            key = (r.task_id, r.emotion)
            if key not in allowed:
                raise ValueError(f"Unexpected language annotation: {key}")
            if r.manual_score.strip():
                if r.manual_score.strip() not in {"0", "1", "2", "3"}:
                    raise ValueError(f"Language score for {key} must be 0, 1, 2, or 3")
                lookup[key] = int(r.manual_score)
        for name in unmatched:
            j = names.index(name)
            y = np.array([lookup.get((r["task_id"], name), np.nan) for r in rows], float)
            for subset, mask in [
                ("all", np.ones(len(rows), dtype=bool)),
                ("not_truncated", np.array([r.get("truncated") is False for r in rows])),
            ]:
                ok = mask & np.isfinite(matrix[:, j]) & np.isfinite(y)
                rho, p, lo, hi = spearman(matrix[ok, j], y[ok], rng, args.permutations, args.bootstrap)
                pairs.append({"emotion": name, "language_label": name, "source": "human_rating",
                              "subset": subset, "n": int(ok.sum()), "rho": rho, "ci_low": lo, "ci_high": hi, "p": p})
    corr = pd.DataFrame(pairs, columns=["emotion", "language_label", "source", "subset", "n", "rho", "ci_low", "ci_high", "p"])
    corr["q_bh"] = np.nan
    for subset in ("all", "not_truncated"):
        for source in ("GoEmotions", "human_rating"):
            mask = (corr.subset == subset) & (corr.source == source)
            corr.loc[mask, "q_bh"] = bh(corr.loc[mask, "p"])
    corr.to_csv(out / "language_correlations.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    df.report_label.value_counts().plot.bar(ax=ax, color="slateblue")
    ax.set(ylabel="Number of tasks", title="Self-report labels (see CSV for manual vs heuristic)")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(out / "self_reports.png", dpi=160)
    plt.close(fig)
    valid_corr = corr[(corr.subset == "all") & corr.rho.notna()].sort_values("rho")
    if len(valid_corr):
        fig, ax = plt.subplots(figsize=(8, max(3, len(valid_corr) * .45 + 1.5)))
        y = np.arange(len(valid_corr))
        ax.scatter(valid_corr.rho, y, color="slateblue", zorder=3)
        ci = valid_corr[valid_corr.ci_low.notna() & valid_corr.ci_high.notna()]
        for idx, row in ci.iterrows():
            pos = list(valid_corr.index).index(idx)
            ax.hlines(pos, row.ci_low, row.ci_high, color="slateblue")
        ax.set_yticks(y, [f"{r.emotion} ({r.source})" for r in valid_corr.itertuples()])
        ax.axvline(0, color="grey", linewidth=1)
        ax.set(xlim=(-1.05, 1.05), xlabel="Spearman rho (95% paired bootstrap CI)",
               title="Emotional language vs generated-token alignment")
        fig.tight_layout()
        fig.savefig(out / "language_correlations.png", dpi=160)
        plt.close(fig)

    n = len(df)
    n_manual = int((df.label_source == "manual").sum())
    n_trunc = int(sum(r.get("truncated") is True for r in rows))
    lines = [
        "# Emotion-report experiment: analysis", "",
        f"Tasks: {n} (expected 20); truncated answers: {n_trunc}.",
        f"Model: {meta.get('actual_model', 'unknown')}; decoder layer: {meta.get('recorded_layer', 'unknown')}.",
        "Primary activation outcome: mean cosine across available generated-token positions, excluding prompt-final activation.",
        "The final generated token is not fed back by the original recording hook.", "",
        "## 1. Do model self-reports agree with activation measurements?", "",
        f"Manually coded reports: {n_manual}/{n}. Unreviewed labels are conservative heuristics.",
        "Label counts: " + ", ".join(f"{k}: {v}" for k, v in df.report_label.value_counts().items()) + ".",
    ]
    if n_manual != n:
        lines.append("PROVISIONAL: review the annotation CSV before treating this as a research conclusion.")
    if stats["n"]:
        lines += [f"Comparable positive reports: {stats['n']}/{n}; strict top-1 agreement: "
                  f"{stats['top1']}/{stats['n']} ({100*stats['top1']/stats['n']:.1f}%).",
                  f"Mean rank percentile of reported label: {stats['mean_rank_percentile']:.3f} (1=highest, 0=lowest)."]
        if stats["p"] is not None:
            lines.append(f"One-sided label-shuffle permutation p = {stats['p']:.4f}.")
            lines.append("Reported labels rank higher than shuffled labels in this sample." if stats["p"] < .05
                         else "No statistically clear rank agreement beyond the shuffled-label comparison.")
        else:
            lines.append("Not enough variation in comparable reports for an informative label-shuffle test; agreement is descriptive only.")
    else:
        lines.append("Agreement cannot be estimated: no comparable explicit positive report with valid activation scores.")
    lines += ["Denials, none, uncertainty, mixed and unmapped emotions are not counted as disagreements: no calibrated absence threshold exists.",
              "Highest cosine identifies only the most aligned available direction, not a confirmed emotional state.", "",
              "## 2. Does emotional language correlate with internal representations?", "",
              "Analysis uses the original task answer's saved GoEmotions scores, not the subsequent self-report.",
              "Spearman correlation across tasks; two-sided permutation p-values, BH correction across emotions within each scoring source, paired bootstrap intervals.",
              "Direct language labels unavailable for: " + (", ".join(unmatched) or "none") + "."]
    if not len(valid_corr):
        lines.append("No estimable matched-label correlations (missing shared labels, insufficient data, or constant scores).")
    else:
        for r in valid_corr.itertuples():
            lines.append(f"- {r.emotion} vs {r.language_label} ({r.source}): rho={r.rho:.3f}, 95% CI [{r.ci_low:.3f}, {r.ci_high:.3f}], "
                         f"p={r.p:.4f}, q={r.q_bh:.4f}, n={r.n}.")
        sig = valid_corr[valid_corr.q_bh < .05]
        if sig.empty:
            lines.append("Conclusion: no tested emotion showed a statistically clear association after multiple-testing correction. "
                         "This does not establish absence of an association.")
        else:
            effects = ", ".join(f"{r.emotion} ({'positive' if r.rho > 0 else 'negative'})" for r in sig.itertuples())
            lines.append("Conclusion: corrected evidence of association for " + effects + ". This is correlational, not causal.")
    if unmatched:
        lines += ["Optional language_annotations.csv: independently rate ONLY expressed affect in the original answer, "
                  "not its difficulty, correctness, or the model's self-report; ignore emotion descriptions about characters "
                  "unless they express the answer's own affect. Use 0=absent, 1=weak/implicit, 2=clear, 3=strong; "
                  "leave blank for unresolved cases. Ideally use two independent raters and reconcile disagreements before analysis.",
                  "Human-rating results are exploratory and use a separate multiple-testing family; blank scores are not zeros."]
    lines += ["See the not_truncated rows in language_correlations.csv for sensitivity to incomplete answers; "
              "small or constant subsets may be unestimable.", "",
              "## Interpretation limits", "",
              "- GoEmotions scores are imperfect text-classifier outputs; task wording can affect them.",
              "- Calm and desperation are not direct GoEmotions labels; do not equate them with relief or fear.",
              "- Cosine scores are uncalibrated vector alignments, not emotion probabilities or proof of experience.",
              "- Self-reports are generated text after the task, not direct access to subjective states.",
              "- Small sample, possible task-type/answer-length confounding, and exploratory tests limit generalization.",
              "- These data cannot establish whether emotion-like representations cause language or whether the model feels emotions.",
              "", f"Review file: {template.name}. Allowed manual labels: {', '.join(names)}; or {', '.join(sorted(SPECIAL))}.",
              "Use an exact vector name only for an explicitly reported single affective state; "
              "use denial for a claim of inability/no subjective experience, none for explicit absence, uncertain for inability to determine, "
              "mixed for multiple reported states, unmapped for a state without a vector, ambiguous for unresolved cases. "
              "Do not use activation scores when coding self-reports."]
    report = "\n".join(lines) + "\n"
    (out / "conclusions.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved analysis to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", default=str(HERE))
    p.add_argument("--out-dir")
    p.add_argument("--annotations", help="Optional reviewed annotation CSV; defaults to analysis/self_report_annotations.csv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--bootstrap", type=int, default=2000)
    args = p.parse_args()
    if args.permutations < 1 or args.bootstrap < 1:
        p.error("permutations and bootstrap must be positive")
    analyze(args)


if __name__ == "__main__":
    main()
