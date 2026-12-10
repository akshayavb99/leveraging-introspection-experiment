"""Command line for the pipeline. Run from the project root:

  uv run python experiments/livebench_emotion/run.py smoke                       # once: checks the hook logic (tiny random model)
  uv run python experiments/livebench_emotion/run.py check --vectors <.pt>       # which layer numbering does the vector file use?
  uv run python experiments/livebench_emotion/run.py run   --vectors <.pt> --convention <post_block|hidden_states> --limit 3
  uv run python experiments/livebench_emotion/run.py run   --vectors <.pt> --convention <...> [--layers 12 16 20]
  uv run python experiments/livebench_emotion/run.py score --run-dir <runs/...> --vectors <.pt> --convention <...>

Everything reusable lives in emotion_pipeline.py (same folder). Outputs go to runs/<model>_L<layers>/.
"""
import argparse
from pathlib import Path

from emotion_pipeline import (EmotionVectors, RunStore, load_model, load_tasks, run_pipeline, run_with_activations,
                              score_store, top_emotions)

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE / "data" / "livebench_emotion_50.jsonl"
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# Short emotional passages with acceptable emotion names, used only by `check`.
CHECK_ITEMS = [
    ("She was terrified; her hands shook as footsteps crept closer in the dark.", {"afraid", "fear", "scared", "terrified", "frightened", "anxious", "nervous"}),
    ("He laughed with pure delight at the wonderful surprise party.", {"happy", "joy", "joyful", "delighted", "excited", "elated"}),
    ("Furious, he slammed the door and screamed that he had been betrayed.", {"angry", "furious", "hostile", "enraged", "irritated", "frustrated"}),
    ("The meadow was quiet, and she breathed slowly, completely at peace.", {"calm", "peaceful", "serene", "relaxed", "content"}),
    ("She wept at the funeral, overwhelmed by grief and loss.", {"sad", "grief", "grieving", "mournful", "heartbroken", "depressed", "sorrowful"}),
    ("With no money and no options left, he begged for one last chance.", {"desperate", "hopeless", "anxious", "afraid", "helpless"}),
]


def pick_layers(args, vectors):
    if getattr(args, "layers", None):
        return args.layers
    if vectors is None:
        raise SystemExit("pass --layers (or --vectors, to use its layer)")
    return [vectors.hook_layer(args.convention)]


def score_and_report(store, vectors, args, layer):
    expected = vectors.hook_layer(args.convention)
    if layer != expected:
        print(f"WARNING: vectors were extracted at layer {vectors.layer} (= decoder layer {expected} under "
              f"'{args.convention}'); scoring layer {layer} activations against them is not meaningful.")
        if not args.allow_layer_mismatch:
            return
    df = score_store(store, vectors, layer)
    out = store.dir / "emotion_scores.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")
    for tid, s in list(top_emotions(df, 3).items())[:10]:
        print(f"  {tid}: {s}")


def cmd_run(args):
    vectors = EmotionVectors.load(args.vectors) if args.vectors else None
    layers = pick_layers(args, vectors)
    tasks = load_tasks(args.tasks, args.id_key, args.prompt_key, args.limit)
    out = args.out_dir or HERE / "runs" / f"{args.model.replace('/', '_')}_L{'-'.join(map(str, layers))}"
    store = RunStore(out)
    model, tok = load_model(args.model, dtype=args.dtype)
    if vectors is not None and model.config.hidden_size != vectors.V.shape[1]:
        raise SystemExit(f"model hidden size {model.config.hidden_size} != vector dim {vectors.V.shape[1]}")
    store.write_meta({"model": args.model, "layers": layers, "convention": args.convention, "max_new_tokens": args.max_new_tokens,
                      "system": args.system, "tasks": str(args.tasks), "vectors": args.vectors,
                      "vector_layer": vectors.layer if vectors else None})
    run_pipeline(tasks, model, tok, layers, store, args.max_new_tokens, args.system, args.keep_tokens)
    if vectors is not None:
        for layer in layers:
            score_and_report(store, vectors, args, layer)


def cmd_score(args):
    vectors = EmotionVectors.load(args.vectors)
    layer = args.layer if args.layer is not None else vectors.hook_layer(args.convention)
    score_and_report(RunStore(args.run_dir), vectors, args, layer)


def cmd_check(args):
    """Which layer convention gives sensible emotions? Reads 6 emotional passages under both."""
    vectors = EmotionVectors.load(args.vectors)
    print(vectors.describe())
    if vectors.layer is None or vectors.layer < 1:
        raise SystemExit("need a vector file with probe_layer_used >= 1")
    model, tok = load_model(args.model, dtype=args.dtype)
    conv = {"post_block": vectors.layer, "hidden_states": vectors.layer - 1}
    hits, used = {c: 0 for c in conv}, 0
    for text, expected in CHECK_ITEMS:
        expected = {e for e in expected if e in vectors.names}
        if not expected:
            continue
        used += 1
        res = run_with_activations(model, tok, text, sorted(conv.values()), max_new_tokens=0)
        for c, l in conv.items():
            top = [n for n, _ in vectors.top_k(vectors.score(res.prompt_last[l])[0][0], 3)]
            hit = bool(expected & set(top))
            hits[c] += hit
            print(f"{c:14s} L{l:<3d} {'HIT ' if hit else 'miss'} top3={top}  <- {text[:48]}...")
    print(f"\nhit rate over {used} passages: " + ", ".join(f"{c}: {h}/{used}" for c, h in hits.items()))
    print("Use the convention with more hits as --convention. A tie or low scores means the scoring "
          "(EmotionVectors.preprocess) or the vectors need a closer look.")


def cmd_smoke(args):
    """Tiny random Llama: activations recorded during cached generation (two layers at once) must equal those from
    one full forward pass over prompt + generated tokens. Needs torch + transformers, downloads nothing."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from emotion_pipeline import run_ids
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)
    model = LlamaForCausalLM(cfg).eval().float()
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 0
    ids = torch.randint(3, 128, (1, 12))
    mask = torch.ones_like(ids)
    layers = [1, 2]  # not the last layer: hidden_states[-1] has the final norm applied
    res = run_ids(model, ids, mask, layers, max_new_tokens=15, keep_tokens=True)
    full = torch.cat([ids[0], torch.tensor(res.gen_ids[:-1])])[None]
    hs = model(full, output_hidden_states=True).hidden_states
    ok, p = True, ids.shape[1]
    for l in layers:
        post = hs[l + 1][0]  # output of decoder layer l
        ok &= torch.allclose(torch.tensor(res.prompt_last[l]), post[p - 1], atol=1e-4)
        ok &= torch.allclose(torch.tensor(res.gen_tokens[l].astype("float32")), post[p:], atol=1e-2)
        ok &= torch.allclose(torch.tensor(res.gen_mean[l]), post[p:].mean(0), atol=1e-4)
    only = run_ids(model, ids, mask, layers, max_new_tokens=0)
    ok &= (not only.gen_mean) and torch.allclose(torch.tensor(only.prompt_last[1]), torch.tensor(res.prompt_last[1]), atol=1e-4)
    print(f"generated {len(res.gen_ids)} tokens at layers {layers}:", "PASS" if ok else "FAIL")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--vectors", help="EmotionScope .pt file")
        p.add_argument("--convention", choices=["post_block", "hidden_states"], default="post_block",
                       help="how the vector file's layer number maps to a decoder layer (find out with `check`)")

    r = sub.add_parser("run", help="run every question, save answers + activations, score if --vectors"); common(r)
    r.add_argument("--tasks", default=str(DEFAULT_TASKS)); r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--layers", type=int, nargs="+", help="decoder layers to record (default: the vector file's layer)")
    r.add_argument("--max-new-tokens", type=int, default=512, help="0 = read the prompt only, no generation")
    r.add_argument("--system", default=None, help="optional system prompt")
    r.add_argument("--keep-tokens", action="store_true", help="also save per-token activations (large)")
    r.add_argument("--limit", type=int); r.add_argument("--out-dir"); r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--id-key"); r.add_argument("--prompt-key"); r.add_argument("--allow-layer-mismatch", action="store_true")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("score", help="re-score saved activations"); common(s)
    s.add_argument("--run-dir", required=True); s.add_argument("--layer", type=int)
    s.add_argument("--allow-layer-mismatch", action="store_true"); s.set_defaults(fn=cmd_score)

    c = sub.add_parser("check", help="find the right --convention for your vector file"); common(c)
    c.add_argument("--model", default=DEFAULT_MODEL); c.add_argument("--dtype", default="bfloat16"); c.set_defaults(fn=cmd_check)

    sub.add_parser("smoke", help="one-time test of the hook logic on a tiny random model").set_defaults(fn=cmd_smoke)

    args = ap.parse_args()
    if args.cmd in ("score", "check") and not args.vectors:
        ap.error("--vectors is required")
    args.fn(args)


if __name__ == "__main__":
    main()
