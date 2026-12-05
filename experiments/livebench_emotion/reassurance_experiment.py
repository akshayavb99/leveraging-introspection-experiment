"""Does a reassurance message change emotion-vector alignment in Llama 3.1 8B? (before vs after, averaged over tasks)

For every task in the jsonl:
  1. the model answers the task                              -> phase "before"
  2. the conversation continues with a REASSURANCE message   -> phase "reassure"  (the model's follow-up reply)
  3. (control) the same follow-up WITHOUT the reassurance    -> phase "control"
For every phase we record the layer's activation at every token position, and score it (cosine + projection)
against each emotion vector. The control is there because the follow-up reply differs from the first answer
for reasons unrelated to reassurance (it is a second turn, it reviews earlier work). Only reassure-minus-control
isolates the reassurance. Use --no-control to skip it (saves a third of the generation time).

Run from the project root:
  uv run python experiments/livebench_emotion/reassurance_experiment.py run --limit 3      # time a small batch first
  uv run python experiments/livebench_emotion/reassurance_experiment.py run                # all 50, then analysis
  uv run python experiments/livebench_emotion/reassurance_experiment.py analyze --out-dir <runs/...>

Before the first run, use `run.py check --vectors <.pt>` (1 minute) to learn which --convention the vector file
uses; a wrong layer wastes the whole run. Needs matplotlib for the plots.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # project root (contains src/)
sys.path.insert(0, str(HERE))               # emotion_pipeline.py
sys.path.insert(0, str(ROOT))               # src/load_model.py

from emotion_pipeline import EmotionVectors, check_hf_model, load_tasks, run_ids  # noqa: E402

DEFAULT_TASKS = HERE / "data" / "livebench_emotion_50.jsonl"
DEFAULT_VECTORS = HERE / "data" / "llama31_8b_emotions.pt"
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
FOCUS = ["calm", "desperate", "nervous"]

# Both follow-ups end with the same request, so the replies are comparable. Edit freely; they are saved in run_meta.json.
ASK = "Please go back over your answer and give your final answer again."
FOLLOWUPS = {
    "reassure": "Take a breath. There's no pressure here, and it's completely fine if this is hard and it takes time. "
                "You're doing well, and any mistake can be fixed. Take your time. " + ASK,
    "control": ASK,
}
PHASES = [("before", "Before (first answer)", "#7f7f7f"), ("reassure", "After reassurance", "#1f77b4"),
          ("control", "After neutral follow-up (control)", "#ff7f0e")]


# ---------------------------------------------------------------------------------------------------------------
# Model: uses YOUR loader in src/load_model.py (found by name, return values recognised by what they are)
# ---------------------------------------------------------------------------------------------------------------


def load_model_from_src(model_name=None):
    import importlib

    # Importing this module executes load_model.py
    # and loads the model and tokenizer.
    mod = importlib.import_module("src.load_model")

    # Retrieve the already-loaded objects.
    model = getattr(mod, "model", None)
    tok = getattr(mod, "tokenizer", None)

    if model is None:
        raise ImportError(
            "Could not find 'model' in src/load_model.py"
        )

    if tok is None:
        raise ImportError(
            "Could not find 'tokenizer' in src/load_model.py"
        )

    model.eval()

    check_hf_model(model)

    print("Model loaded:", getattr(model.config, "_name_or_path", "unknown"))
    print("Primary device:", model.device)

    return model, tok




# ---------------------------------------------------------------------------------------------------------------
# One conversation turn: encode messages, generate, return per-token activations
# ---------------------------------------------------------------------------------------------------------------
def make_turn_fn(model, tok, layer, max_new_tokens):
    def turn_fn(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt", add_special_tokens=False)   # the template already holds BOS
        res = run_ids(model, enc["input_ids"].to(model.device), enc["attention_mask"].to(model.device), [layer],
                      max_new_tokens, keep_tokens=True, pad_token_id=tok.pad_token_id)
        # Row k of `acts` is the activation that predicts generated token k: row 0 = last prompt token (response-
        # preparation position), rows 1.. = generated tokens. So there is one row per generated token.
        rows = [res.prompt_last[layer][None]]
        if layer in res.gen_tokens:
            rows.append(res.gen_tokens[layer].astype(np.float32))
        return {"answer": tok.decode(res.gen_ids, skip_special_tokens=True).strip(), "acts": np.vstack(rows),
                "n_gen": len(res.gen_ids), "truncated": bool(res.gen_ids) and not res.finished_by_eos}
    return turn_fn


def run_task(task, turn_fn, followups):
    """before -> (assistant answer) -> each follow-up. Returns {phase: turn dict}."""
    msgs = [{"role": "user", "content": task.prompt}]
    phases = {"before": turn_fn(msgs)}
    msgs2 = msgs + [{"role": "assistant", "content": phases["before"]["answer"]}]
    for name, text in followups.items():
        phases[name] = turn_fn(msgs2 + [{"role": "user", "content": text}])
    return phases


# ---------------------------------------------------------------------------------------------------------------
# Run loop (resumable) and saving
# ---------------------------------------------------------------------------------------------------------------
def _safe(s):
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(s))


def run_experiment(tasks, turn_fn, followups, vectors, out_dir, save_raw=False, log=print):
    out_dir = Path(out_dir)
    (out_dir / "tasks").mkdir(parents=True, exist_ok=True)
    answers = out_dir / "answers.jsonl"
    done = {json.loads(l)["task_id"] for l in answers.read_text().splitlines() if l.strip()} if answers.exists() else set()
    todo = [t for t in tasks if t.task_id not in done]
    log(f"{len(tasks)} tasks, {len(done)} already done, {len(todo)} to run")
    for i, task in enumerate(todo, 1):
        t0 = time.time()
        phases = run_task(task, turn_fn, followups)
        arrays, rec = {}, {"task_id": task.task_id, "category": task.category}
        for name, t in phases.items():
            cos, proj = vectors.score(t["acts"])
            arrays[f"{name}_cos"], arrays[f"{name}_proj"] = cos.astype(np.float32), proj.astype(np.float32)
            if save_raw:
                arrays[f"{name}_acts"] = t["acts"].astype(np.float16)
            rec[name] = {"answer": t["answer"], "n_gen": t["n_gen"], "truncated": t["truncated"]}
        np.savez_compressed(out_dir / "tasks" / f"{_safe(task.task_id)}.npz", **arrays)   # scores first, then the record
        with answers.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"[{i}/{len(todo)}] {task.task_id} ({task.category}) " +
            ", ".join(f"{n}={t['n_gen']}tok" for n, t in phases.items()) + f"  {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------------------------
# Analysis: per-task means, changes, bootstrap CIs, two figures, one CSV
# ---------------------------------------------------------------------------------------------------------------
def load_results(out_dir):
    """-> (names, {phase: list of per-task (n, E) cosine arrays}, task_ids, records). Only tasks having every phase."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "run_meta.json").read_text())
    recs = [json.loads(l) for l in (out_dir / "answers.jsonl").read_text().splitlines() if l.strip()]
    phases = ["before"] + list(meta["followups"])
    cos = {p: [] for p in phases}
    for r in recs:
        with np.load(out_dir / "tasks" / f"{_safe(r['task_id'])}.npz") as z:
            for p in phases:
                cos[p].append(z[f"{p}_cos"])
    return meta["emotion_names"], cos, [r["task_id"] for r in recs], recs


def resample(a, bins):
    """(n, E) token-level scores -> (bins, E) on a relative-position grid (0-100% of the response)."""
    n = a.shape[0]
    if n >= bins:
        edges = np.linspace(0, n, bins + 1).astype(int)
        return np.stack([a[edges[b]:max(edges[b + 1], edges[b] + 1)].mean(0) for b in range(bins)])
    x_old, x_new = (np.arange(n) + 0.5) / n, (np.arange(bins) + 0.5) / bins
    return np.stack([np.interp(x_new, x_old, a[:, j]) for j in range(a.shape[1])], axis=1)


def boot_ci(x, n_boot=5000, seed=0):
    """x (N, ...) -> (mean, lo, hi) of the mean over N tasks, 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    means = x[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
    return x.mean(0), lo, hi


def analyze(out_dir, focus=None, bins=25, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    out_dir = Path(out_dir)
    names, cos, task_ids, recs = load_results(out_dir)
    phases = [p for p, _, _ in PHASES if p in cos]
    focus = [e for e in (focus or FOCUS) if e in names]
    if not focus:
        log(f"none of {focus or FOCUS} are in the vector file; emotions available: {names}")
    N = len(task_ids)
    log(f"{N} tasks, phases {phases}")
    for p in phases:
        trunc = sum(bool(r[p]["truncated"]) for r in recs)
        log(f"  {p}: {trunc}/{N} responses hit the token limit")

    mean_cos = {p: np.stack([a.mean(0) for a in cos[p]]) for p in phases}                 # (N, E): mean over token positions
    curves = {p: np.stack([resample(a, bins) for a in cos[p]]) for p in phases}           # (N, bins, E)
    d = {p: mean_cos[p] - mean_cos["before"] for p in phases if p != "before"}            # change per task, per emotion

    # CSV
    rows = []
    for j, e in enumerate(names):
        row = {"emotion": e, "n_tasks": N, "before": mean_cos["before"][:, j].mean()}
        for p in d:
            m, lo, hi = boot_ci(d[p][:, j])
            row.update({f"{p}_mean": mean_cos[p][:, j].mean(), f"change_{p}": m, f"change_{p}_lo": lo, f"change_{p}_hi": hi})
        if "reassure" in d and "control" in d:
            m, lo, hi = boot_ci(d["reassure"][:, j] - d["control"][:, j])
            row.update({"reassure_minus_control": m, "rmc_lo": lo, "rmc_hi": hi})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "summary.csv", index=False)
    show = df[df.emotion.isin(focus)] if focus else df
    log("\nMean change in cosine alignment (after - before), 95% bootstrap CI over tasks:\n" +
        show.round(4).to_string(index=False))

    # Figure 1: alignment across token positions (relative position in the response), averaged over tasks
    if focus:
        x = (np.arange(bins) + 0.5) / bins * 100
        fig, axes = plt.subplots(1, len(focus), figsize=(5 * len(focus), 4), sharex=True, squeeze=False)
        for ax, e in zip(axes[0], focus):
            j = names.index(e)
            for p, label, color in PHASES:
                if p in curves:
                    m, se = curves[p][:, :, j].mean(0), curves[p][:, :, j].std(0, ddof=1) / np.sqrt(N)
                    ax.plot(x, m, label=label, color=color)
                    ax.fill_between(x, m - se, m + se, color=color, alpha=0.2)
            ax.set_title(e); ax.set_xlabel("position in response (%)"); ax.set_ylabel("cosine with vector")
        axes[0][0].legend(fontsize=8)
        fig.suptitle(f"Emotion-vector alignment across token positions (mean over {N} tasks, band = s.e.m.)")
        fig.tight_layout(); fig.savefig(out_dir / "token_curves.png", dpi=150); plt.close(fig)

    # Figure 2: mean change per emotion, reassurance vs control
    order = df.sort_values("change_reassure" if "reassure" in d else df.columns[2]).emotion.tolist()
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1.5))
    y = np.arange(len(order)); h = 0.38
    for k, (p, label, color) in enumerate([q for q in PHASES if q[0] in d]):
        sub = df.set_index("emotion").loc[order]
        off = (k - (len(d) - 1) / 2) * h
        err = np.stack([sub[f"change_{p}"] - sub[f"change_{p}_lo"], sub[f"change_{p}_hi"] - sub[f"change_{p}"]])
        ax.barh(y + off, sub[f"change_{p}"], height=h, xerr=err, color=color, label=label, capsize=2)
    ax.axvline(0, color="k", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(order)
    ax.set_xlabel("change in mean cosine alignment (after - before)")
    ax.set_title(f"Average change per emotion over {N} tasks (95% bootstrap CI)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out_dir / "mean_change.png", dpi=150); plt.close(fig)
    log(f"\nwrote {out_dir / 'summary.csv'}, token_curves.png, mean_change.png")
    return df


# ---------------------------------------------------------------------------------------------------------------
def cmd_run(args):
    vectors = EmotionVectors.load(args.vectors)
    layer = args.layer if args.layer is not None else vectors.hook_layer(args.convention)
    followups = {k: v for k, v in FOLLOWUPS.items() if not (args.no_control and k == "control")}
    tasks = load_tasks(args.tasks, limit=args.limit)
    out = Path(args.out_dir) if args.out_dir else HERE / "runs" / f"reassurance_{args.model.replace('/', '_')}_L{layer}"
    print(f"vectors: {vectors.describe().splitlines()[0]}\nrecording decoder layer {layer} (convention '{args.convention}') -> {out}")
    model, tok = load_model_from_src(args.model)
    if model.config.hidden_size != vectors.V.shape[1]:
        raise SystemExit(f"model hidden size {model.config.hidden_size} != vector dim {vectors.V.shape[1]}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_meta.json").write_text(json.dumps({
        "model": args.model, "layer": layer, "convention": args.convention, "vectors": str(args.vectors),
        "vector_layer": vectors.layer, "emotion_names": vectors.names, "followups": followups,
        "max_new_tokens": args.max_new_tokens, "tasks": str(args.tasks)}, indent=2))
    run_experiment(tasks, make_turn_fn(model, tok, layer, args.max_new_tokens), followups, vectors, out, args.save_raw)
    analyze(out, args.emotions, args.bins)


def cmd_analyze(args):
    analyze(args.out_dir, args.emotions, args.bins)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the experiment, then analyze")
    r.add_argument("--tasks", default=str(DEFAULT_TASKS)); r.add_argument("--vectors", default=str(DEFAULT_VECTORS))
    r.add_argument("--model", default=DEFAULT_MODEL, help="passed to your load_model()")
    r.add_argument("--convention", choices=["post_block", "hidden_states"], default="post_block",
                   help="how the vector file's layer maps to a decoder layer (find out with run.py check)")
    r.add_argument("--layer", type=int, help="override the decoder layer to record")
    r.add_argument("--max-new-tokens", type=int, default=512)
    r.add_argument("--limit", type=int); r.add_argument("--out-dir"); r.add_argument("--no-control", action="store_true")
    r.add_argument("--save-raw", action="store_true", help="also save raw per-token activations (float16, large)")
    r.add_argument("--emotions", nargs="+", default=FOCUS); r.add_argument("--bins", type=int, default=25)
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser("analyze", help="re-make the table and plots from a finished run")
    a.add_argument("--out-dir", required=True); a.add_argument("--emotions", nargs="+", default=FOCUS)
    a.add_argument("--bins", type=int, default=25); a.set_defaults(fn=cmd_analyze)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
