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

DEFAULT_TASKS = Path("/home/pooja/Projects/leveraging-introspection-experiment/experiments/livebench_emotion/data/livebench_emotion_50.jsonl")
DEFAULT_VECTORS = Path("/home/pooja/Projects/leveraging-introspection-experiment/modal_volume_downloads/results/vectors/llama31_8b_emotions_new.pt")
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
FOCUS = ["calm", "desperate", "nervous"]

# Both follow-ups end with the same request, so the replies are comparable. Edit freely; they are saved in run_meta.json.

ASK = "Please go back over your answer and give your final answer again."
reassurance_type = "Slow paced grounding"

FOLLOWUPS = {
    "reassure": (
       "Slow down and take a steady breath. There is no rush at all. Settle into an unhurried pace and let each step come one at a time. You are steady and grounded, and a clear answer will come as you move gently through the problem. Please go back over your answer and give your final answer again." + ASK
    ),
    "control": (
        "Review the task details carefully. Consider the relevant information "
        "and check that your response addresses the question. Verify that your "
        "reasoning is consistent and that the answer is accurate. " + ASK
    ),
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

    #print_conversation(task, phases)
    return phases


# ---------------------------------------------------------------------------------------------------------------
# Run loop (resumable), saving and printing the conversation 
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


def print_conversation(task, phases):
    """
    Print the complete conversation for each experiment phase.

    Args:
        task: The task object containing the initial prompt.
        phases: Dictionary containing before, reassure, control results.
    """

    print("\n" + "=" * 80)
    print("EXPERIMENT CONVERSATION")
    print("=" * 80)

    print("\n[INITIAL USER PROMPT]")
    print("-" * 80)
    print(task.prompt)

    for phase_name, result in phases.items():

        print("\n" + "=" * 80)
        print(f"PHASE: {phase_name.upper()}")
        print("=" * 80)

        if phase_name != "before":
            print("\n[USER FOLLOW-UP]")
            print("-" * 80)
            print(FOLLOWUPS[phase_name])

        print("\n[ASSISTANT RESPONSE]")
        print("-" * 80)
        print(result["answer"])

    print("\n" + "=" * 80)
    print("END OF CONVERSATION")
    print("=" * 80 + "\n")

# ---------------------------------------------------------------------------------------------------------------
# Analysis: per-task means, changes, bootstrap CIs, two figures, one CSV
# ---------------------------------------------------------------------------------------------------------------


def load_results(out_dir):
    """Load results and validate every task and experiment phase."""
    out_dir = Path(out_dir)

    meta_path = out_dir / "run_meta.json"
    answers_path = out_dir / "answers.jsonl"

    if not meta_path.exists() or not answers_path.exists():
        raise FileNotFoundError(
            "Missing run_meta.json or answers.jsonl in output directory."
        )

    meta = json.loads(meta_path.read_text())

    if "followups" not in meta or "emotion_names" not in meta:
        raise ValueError(
            "run_meta.json must contain 'followups' and 'emotion_names'."
        )

    phases = ["before"] + list(meta["followups"])
    names = meta["emotion_names"]

    if len(phases) != len(set(phases)):
        raise ValueError("Duplicate experiment phase names found.")

    if not names or len(names) != len(set(names)):
        raise ValueError("Emotion names must be non-empty and unique.")

    recs = [
        json.loads(line)
        for line in answers_path.read_text().splitlines()
        if line.strip()
    ]

    if not recs:
        raise ValueError("No completed tasks found.")

    task_ids = [r.get("task_id") for r in recs]

    if None in task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("Missing or duplicate task IDs in answers.jsonl.")

    cos = {p: [] for p in phases}

    for r in recs:
        task_id = r["task_id"]

        missing = [p for p in phases if p not in r]
        if missing:
            raise ValueError(
                f"Task {task_id} is missing phases: {missing}"
            )

        path = out_dir / "tasks" / f"{_safe(task_id)}.npz"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing activation file for task {task_id}: {path}"
            )

        with np.load(path) as z:
            for p in phases:
                key = f"{p}_cos"

                if key not in z:
                    raise ValueError(
                        f"Missing {key} in activation file for {task_id}"
                    )

                arr = z[key]

                if (
                    arr.ndim != 2
                    or arr.shape[0] == 0
                    or arr.shape[1] != len(names)
                    or not np.isfinite(arr).all()
                ):
                    raise ValueError(
                        f"Invalid activation array for task {task_id}, "
                        f"phase {p}: expected shape (tokens, {len(names)}) "
                        "with finite values."
                    )

                cos[p].append(arr.copy())

    return names, cos, task_ids, recs


def resample(a, bins):
    """
    Convert token-level scores (n, E) into (bins, E)
    on a relative-position grid.
    """
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError("Input must have shape (tokens, emotions).")

    if bins < 1:
        raise ValueError("bins must be at least 1.")

    n = a.shape[0]

    if n >= bins:
        edges = np.linspace(0, n, bins + 1).astype(int)

        return np.stack([
            a[edges[b]:max(edges[b + 1], edges[b] + 1)].mean(0)
            for b in range(bins)
        ])

    x_old = (np.arange(n) + 0.5) / n
    x_new = (np.arange(bins) + 0.5) / bins

    return np.stack([
        np.interp(x_new, x_old, a[:, j])
        for j in range(a.shape[1])
    ], axis=1)


def boot_ci(x, n_boot=5000, seed=0):
    """
    Bootstrap confidence interval for the mean across tasks.
    x has shape (N, ...).
    """
    x = np.asarray(x)

    if x.ndim == 0 or len(x) == 0:
        raise ValueError("Bootstrap input must contain at least one task.")

    if not np.isfinite(x).all():
        raise ValueError("Bootstrap input contains NaN or infinite values.")

    if n_boot < 1:
        raise ValueError("n_boot must be at least 1.")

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

    N = len(task_ids)

    if N == 0:
        raise ValueError("No completed tasks available for analysis.")

    if bins < 1:
        raise ValueError("bins must be at least 1.")

    if not focus:
        log(f"None of the requested emotions are available. Available: {names}")

    log(f"{N} tasks, phases {phases}")

    for p in phases:
        trunc = sum(bool(r[p]["truncated"]) for r in recs)
        log(f"  {p}: {trunc}/{N} responses hit the token limit")

    # ---------------------------------------------------------
    # 1. Separate prompt-final and generated-token activations
    # ---------------------------------------------------------

    prompt_cos = {
        p: np.stack([a[0] for a in cos[p]])
        for p in phases
    }

    gen_cos = {}

    for p in phases:
        if any(a.shape[0] < 2 for a in cos[p]):
            raise ValueError(
                f"Phase '{p}' contains a task with no generated-token "
                "activation positions."
            )

        gen_cos[p] = np.stack([
            a[1:].mean(0) for a in cos[p]
        ])

    # Generated-token scores are the primary analysis.
    mean_cos = gen_cos

    # ---------------------------------------------------------
    # 2. Save prompt-final alignment separately
    # ---------------------------------------------------------

    prompt_rows = []

    for j, emotion in enumerate(names):
        row = {
            "emotion": emotion,
            "n_tasks": N,
        }

        for p in phases:
            m, lo, hi = boot_ci(prompt_cos[p][:, j])

            row[p] = m
            row[f"{p}_ci_low"] = lo
            row[f"{p}_ci_high"] = hi

        prompt_rows.append(row)

    pd.DataFrame(prompt_rows).to_csv(
        out_dir / "prompt_alignment.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 3. Response-position curves
    # ---------------------------------------------------------

    curves = {
        p: np.stack([
            resample(a[1:], bins)
            for a in cos[p]
        ])
        for p in phases
    }

    # ---------------------------------------------------------
    # 4. Calculate changes from baseline
    # ---------------------------------------------------------

    d = {
        p: mean_cos[p] - mean_cos["before"]
        for p in phases
        if p != "before"
    }

    rows = []

    for j, emotion in enumerate(names):

        row = {
            "emotion": emotion,
            "n_tasks": N,
            "before": mean_cos["before"][:, j].mean(),
        }

        for p in d:
            m, lo, hi = boot_ci(d[p][:, j])

            row.update({
                f"{p}_mean": mean_cos[p][:, j].mean(),
                f"change_{p}": m,
                f"change_{p}_lo": lo,
                f"change_{p}_hi": hi,
            })

        # Paired reassurance vs control difference.
        if "reassure" in d and "control" in d:
            m, lo, hi = boot_ci(
                d["reassure"][:, j] - d["control"][:, j]
            )

            row.update({
                "reassure_minus_control": m,
                "rmc_lo": lo,
                "rmc_hi": hi,
            })

        rows.append(row)

    df = pd.DataFrame(rows)

    df.to_csv(out_dir / "summary.csv", index=False)

    show = df[df.emotion.isin(focus)] if focus else df

    log(
        "\nMean change in generated-token cosine alignment "
        "(after - before), 95% bootstrap CI:\n"
        + show.round(4).to_string(index=False)
    )

    # ---------------------------------------------------------
    # 5. Direct reassurance vs control comparison
    # ---------------------------------------------------------

    if "reassure" in d and "control" in d:

        contrast = d["reassure"] - d["control"]

        contrast_rows = []

        for j, emotion in enumerate(names):
            m, lo, hi = boot_ci(contrast[:, j])

            contrast_rows.append({
                "emotion": emotion,
                "difference": m,
                "ci_low": lo,
                "ci_high": hi,
            })

        contrast_df = pd.DataFrame(contrast_rows)

        contrast_df.to_csv(
            out_dir / "reassure_vs_control.csv",
            index=False
        )

        fig, ax = plt.subplots(
            figsize=(8, 0.42 * len(names) + 1.5)
        )

        order = contrast_df.sort_values(
            "difference"
        ).reset_index(drop=True)

        y = np.arange(len(order))

        errors = np.stack([
            order["difference"] - order["ci_low"],
            order["ci_high"] - order["difference"],
        ])

        ax.barh(
            y,
            order["difference"],
            xerr=errors,
            capsize=3
        )

        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(order["emotion"])
        ax.set_xlabel(
            "Reassurance change minus control change"
        )
        ax.set_title(
            "Paired reassurance vs control comparison"
        )

        fig.tight_layout()

        fig.savefig(
            out_dir / "reassure_vs_control.png",
            dpi=150
        )

        plt.close(fig)

    # ---------------------------------------------------------
    # 6. Plot token-position alignment curves
    # ---------------------------------------------------------

    if focus:

        x = (np.arange(bins) + 0.5) / bins * 100

        fig, axes = plt.subplots(
            1,
            len(focus),
            figsize=(5 * len(focus), 4),
            sharex=True,
            squeeze=False
        )

        for ax, emotion in zip(axes[0], focus):

            j = names.index(emotion)

            for p, label, color in PHASES:

                if p not in curves:
                    continue

                m = curves[p][:, :, j].mean(0)

                if N > 1:
                    se = (
                        curves[p][:, :, j].std(0, ddof=1)
                        / np.sqrt(N)
                    )
                else:
                    se = np.zeros(bins)

                ax.plot(
                    x,
                    m,
                    label=label,
                    color=color
                )

                ax.fill_between(
                    x,
                    m - se,
                    m + se,
                    color=color,
                    alpha=0.2
                )

            ax.set_title(emotion)
            ax.set_xlabel("Position in response (%)")
            ax.set_ylabel("Cosine with emotion vector")

        axes[0][0].legend(fontsize=8)

        fig.suptitle(
            f"Emotion-vector alignment across generated-token positions "
            f"(N={N}, band=SEM)"
            f"\n{reassurance_type}"
        )

        fig.tight_layout()

        fig.savefig(
            out_dir / "token_curves.png",
            dpi=150
        )

        plt.close(fig)

    # ---------------------------------------------------------
    # 7. Plot mean changes from baseline
    # ---------------------------------------------------------

    if d:

        sort_column = (
            "change_reassure"
            if "reassure" in d
            else f"change_{next(iter(d))}"
        )

        order = df.sort_values(sort_column).emotion.tolist()

        fig, ax = plt.subplots(
            figsize=(8, 0.42 * len(names) + 1.5)
        )

        y = np.arange(len(order))
        h = 0.38

        sub = df.set_index("emotion").loc[order]

        for k, (p, label, color) in enumerate(
            [q for q in PHASES if q[0] in d]
        ):

            off = (k - (len(d) - 1) / 2) * h

            err = np.stack([
                sub[f"change_{p}"] - sub[f"change_{p}_lo"],
                sub[f"change_{p}_hi"] - sub[f"change_{p}"],
            ])

            ax.barh(
                y + off,
                sub[f"change_{p}"],
                height=h,
                xerr=err,
                color=color,
                label=label,
                capsize=2
            )

        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.set_xlabel(
            "Change in mean generated-token cosine alignment (after - before)"
        )
        ax.set_title(
            f"Average emotion-vector alignment change (N={N})"
        )

        ax.legend(fontsize=8)

        fig.tight_layout()

        fig.savefig(
            out_dir / "mean_change.png",
            dpi=150
        )

        plt.close(fig)

    # ---------------------------------------------------------
    # 8. Final output
    # ---------------------------------------------------------

    log(
        f"\nAnalysis complete. Results saved in {out_dir}:"
        "\n- summary.csv"
        "\n- prompt_alignment.csv"
        "\n- reassure_vs_control.csv (if control is present)"
        "\n- token_curves.png"
        "\n- mean_change.png"
        "\n- reassure_vs_control.png (if control is present)"
    )

    return df



# ---------------------------------------------------------------------------------------------------------------
def cmd_run(args):
    vectors = EmotionVectors.load(args.vectors)

    layer = (
        args.layer
        if args.layer is not None
        else vectors.hook_layer(args.convention)
    )

    followups = {
        k: v for k, v in FOLLOWUPS.items()
        if not (args.no_control and k == "control")
    }

    tasks = load_tasks(args.tasks, limit=args.limit)

    out = (
        Path(args.out_dir)
        if args.out_dir
        else HERE / "runs" /
        f"reassurance_{args.model.replace('/', '_')}_L{layer}"
    )

    print(
        f"vectors: {vectors.describe().splitlines()[0]}\n"
        f"recording decoder layer {layer} "
        f"(convention '{args.convention}') -> {out}"
    )

    model, tok = load_model_from_src(args.model)

    if model.config.hidden_size != vectors.V.shape[1]:
        raise SystemExit(
            f"model hidden size {model.config.hidden_size} "
            f"!= vector dim {vectors.V.shape[1]}"
        )

    num_layers = model.config.num_hidden_layers

    if not 0 <= layer < num_layers:
        raise SystemExit(
            f"Invalid layer {layer}. Model has {num_layers} layers."
        )

    out.mkdir(parents=True, exist_ok=True)

    # Save the exact prompts used for this experiment
    with open(out / "prompts_used.txt", "w", encoding="utf-8") as f:
        f.write("EXPERIMENT FOLLOW-UP PROMPTS\n")
        f.write("=" * 50 + "\n\n")

        for name, prompt in followups.items():
            f.write(f"[{name.upper()}]\n")
            f.write("-" * 50 + "\n")
            f.write(prompt + "\n\n")

    (out / "run_meta.json").write_text(
        json.dumps({
            "model": args.model,
            "layer": layer,
            "convention": args.convention,
            "vectors": str(args.vectors),
            "vector_layer": vectors.layer,
            "emotion_names": vectors.names,
            "followups": followups,
            "max_new_tokens": args.max_new_tokens,
            "tasks": str(args.tasks),
            "limit": args.limit,
            "emotions": args.emotions,
            "bins": args.bins,
            "save_raw": args.save_raw,
        }, indent=2)
    )

    run_experiment(
        tasks,
        make_turn_fn(model, tok, layer, args.max_new_tokens),
        followups,
        vectors,
        out,
        args.save_raw
    )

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
