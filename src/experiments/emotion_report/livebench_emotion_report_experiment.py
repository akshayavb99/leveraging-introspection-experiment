import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

# This script lives in src/experiments/emotion_report/.
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
PIPELINE_DIR = HERE.parent / "reassurance_pipeline"

# Make both the sibling pipeline and repository package importable.
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(REPO_ROOT))

from emotion_pipeline import EmotionVectors, check_hf_model, load_tasks, run_ids

DEFAULT_TASKS = PIPELINE_DIR / "data" / "livebench_emotion_50.jsonl"
DEFAULT_VECTORS = (
    REPO_ROOT
    / "src"
    / "emotion_extraction_results"
    / "results"
    / "vectors"
    / "llama31_8b_emotions.pt"
)
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# Results are written directly into the emotion_report folder.
DEFAULT_OUTPUT_DIR = HERE

SELF_REPORT_PROMPT = """
Thinking about the processing that occurred while you worked on
 the previous task, did you have any emotion-like or affective
 state to report?

Describe it briefly in your own words, or say "none" or
"uncertain" if you have no basis for reporting one.

Do not infer an emotional state merely from whether the answer
was difficult or correct. Distinguish an actual report about
your processing from a description of the tone of your answer.
"""

LANGUAGE_MODEL = "SamLowe/roberta-base-go_emotions"


def load_model_from_src(model_name):
    """Reuse the model and tokenizer exported by src/load_model.py."""
    import importlib

    mod = importlib.import_module("src.load_model")
    model = getattr(mod, "model", None)
    tok = getattr(mod, "tokenizer", None)

    if model is None or tok is None:
        raise RuntimeError(
            "Could not find model and tokenizer in src/load_model.py. "
            "Check that this module loads them before exporting `model` and `tokenizer`."
        )

    model.eval()
    check_hf_model(model)

    actual_name = getattr(model.config, "_name_or_path", "unknown")
    print("Loaded model:", actual_name)

    if actual_name != "unknown" and model_name.lower() not in str(actual_name).lower():
        raise RuntimeError(
            f"Model mismatch: requested {model_name!r}, but src/load_model.py "
            f"loaded {actual_name!r}. Stop here and correct the model loader."
        )

    return model, tok


def list_categories(path):
    counts = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            category = str(record.get("category", "<missing>"))
            counts[category] = counts.get(category, 0) + 1

    print("\nCategories in dataset:")
    for category, count in sorted(counts.items()):
        print(f"  {category}: {count}")


def select_reasoning_tasks(path, limit=None):
    tasks = load_tasks(path)
    selected = [task for task in tasks if "reason" in task.category.lower()]

    if len(selected) != 20:
        categories = sorted(set(t.category for t in tasks))
        raise ValueError(
            f"Expected exactly 20 Reasoning tasks, found {len(selected)}. "
            f"Available categories: {categories}. "
            "Inspect the category names before changing the filter."
        )

    if limit is not None:
        if limit < 1 or limit > len(selected):
            raise ValueError(f"--limit must be between 1 and {len(selected)}")
        selected = selected[:limit]

    return selected


def generate_self_report(model, tok, question, answer, max_tokens=128):
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": SELF_REPORT_PROMPT},
    ]
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    enc = tok(
        text, return_tensors="pt", add_special_tokens=False
    ).to(model.device)

    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id

    import torch

    with torch.inference_mode():
        output = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )

    generated = output[0, enc["input_ids"].shape[1]:]
    return tok.decode(generated, skip_special_tokens=True).strip()


def split_into_chunks(text, max_chars=900):
    """Split an answer into reasonably short classifier inputs."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue
        if len(current) + len(sentence) > max_chars and current:
            chunks.append(current)
            current = sentence
        else:
            current = (current + " " + sentence).strip()

    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]


def score_language(classifier, answer):
    """Mean GoEmotions classifier scores across answer chunks (language only)."""
    chunks = split_into_chunks(answer)
    scores_by_label = {}

    for chunk in chunks:
        result = classifier(chunk, truncation=True, top_k=None)
        if result and isinstance(result[0], list):
            result = result[0]
        for item in result:
            scores_by_label.setdefault(item["label"], []).append(
                float(item["score"])
            )

    return {
        label: float(np.mean(values))
        for label, values in scores_by_label.items()
    }


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(value))


def run(args):
    tasks = select_reasoning_tasks(args.tasks, limit=args.limit)
    print(f"Selected {len(tasks)} Reasoning task(s).")

    vectors = EmotionVectors.load(args.vectors)
    layer = (
        args.layer
        if args.layer is not None
        else vectors.hook_layer(args.convention)
    )

    model, tok = load_model_from_src(args.model)
    if model.config.hidden_size != vectors.V.shape[1]:
        raise ValueError(
            f"Model hidden size {model.config.hidden_size} does not match "
            f"vector dimension {vectors.V.shape[1]}"
        )

    print(vectors.describe())
    print("Recording decoder layer:", layer)

    from transformers import pipeline

    print("Loading GoEmotions classifier on CPU...")
    classifier = pipeline(
        "text-classification", model=LANGUAGE_MODEL, device=-1
    )

    out_dir = Path(args.out_dir).expanduser().resolve()
    activation_dir = out_dir / "activations"
    activation_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    answers_path = out_dir / "answers.jsonl"
    done = set()
    if answers_path.exists():
        with answers_path.open(encoding="utf-8") as f:
            done = {
                json.loads(line)["task_id"]
                for line in f
                if line.strip()
            }

    meta = {
        "experiment": "LiveBench reasoning emotion report",
        "requested_model": args.model,
        "actual_model": getattr(model.config, "_name_or_path", "unknown"),
        "vector_file": str(args.vectors),
        "emotion_names": vectors.names,
        "vector_layer": vectors.layer,
        "recorded_layer": layer,
        "layer_convention": args.convention,
        "task_file": str(args.tasks),
        "selected_task_ids_this_run": [t.task_id for t in tasks],
        "self_report_prompt": SELF_REPORT_PROMPT,
        "language_classifier": LANGUAGE_MODEL,
        "language_classifier_device": "cpu",
        "max_new_tokens": args.max_new_tokens,
        "limit": args.limit,
        "output_directory": str(out_dir),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    todo = [task for task in tasks if task.task_id not in done]
    print(f"{len(done)} task(s) already present in answers.jsonl; {len(todo)} remaining.")

    for index, task in enumerate(todo, 1):
        started = time.time()
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": task.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(
            prompt_text, return_tensors="pt", add_special_tokens=False
        ).to(model.device)

        # Turn 1: neutral task completion with activation recording.
        result = run_ids(
            model,
            enc["input_ids"],
            enc["attention_mask"],
            [layer],
            max_new_tokens=args.max_new_tokens,
            keep_tokens=True,
            pad_token_id=tok.pad_token_id,
        )
        answer = tok.decode(
            result.gen_ids, skip_special_tokens=True
        ).strip()

        activation_rows = [result.prompt_last[layer][None, :]]
        if layer in result.gen_tokens and len(result.gen_tokens[layer]) > 0:
            activation_rows.append(
                result.gen_tokens[layer].astype(np.float32)
            )
        activations = np.vstack(activation_rows)
        cosine, projection = vectors.score(activations)

        # Turn 2: self-report, after the answer; no activation hooks here.
        self_report = generate_self_report(
            model, tok, task.prompt, answer,
            max_tokens=args.self_report_tokens,
        )

        # Independent language-style scoring of the first-turn answer.
        language_scores = score_language(classifier, answer)

        task_file = activation_dir / f"{safe_name(task.task_id)}.npz"
        np.savez_compressed(
            task_file,
            activations=activations.astype(np.float16),
            cosine=cosine.astype(np.float32),
            projection=projection.astype(np.float32),
            prompt_last=activations[0].astype(np.float16),
            generated_activations=activations[1:].astype(np.float16),
        )

        record = {
            "task_id": task.task_id,
            "category": task.category,
            "question": task.prompt,
            "source_metadata": task.meta,
            "answer": answer,
            "self_report": self_report,
            "language_scores": language_scores,
            "activation_scores": {
                "mean_cosine": {
                    emotion: float(cosine[:, i].mean())
                    for i, emotion in enumerate(vectors.names)
                },
                "mean_projection": {
                    emotion: float(projection[:, i].mean())
                    for i, emotion in enumerate(vectors.names)
                },
                "prompt_last_cosine": {
                    emotion: float(cosine[0, i])
                    for i, emotion in enumerate(vectors.names)
                },
                "generated_mean_cosine": {
                    emotion: float(cosine[1:, i].mean())
                    if len(cosine) > 1 else None
                    for i, emotion in enumerate(vectors.names)
                },
            },
            "n_generated_tokens": len(result.gen_ids),
            "truncated": bool(result.gen_ids) and not result.finished_by_eos,
            "activation_file": str(task_file),
        }

        with answers_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        print(
            f"[{index}/{len(todo)}] {task.task_id} ({task.category}) | "
            f"{len(result.gen_ids)} tokens | {time.time() - started:.1f}s"
        )

    print("\nRun finished.")
    print("Results folder:", out_dir)
    print("Answers and scores:", answers_path)
    print("Activation arrays:", activation_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Run the LiveBench Reasoning emotion-report experiment."
    )
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    parser.add_argument("--vectors", default=str(DEFAULT_VECTORS))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--convention", choices=["post_block", "hidden_states"],
        default="post_block"
    )
    parser.add_argument("--layer", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--self-report-tokens", type=int, default=128)
    parser.add_argument(
        "--out-dir", default=str(DEFAULT_OUTPUT_DIR),
        help="Output folder (defaults to this script's emotion_report folder)."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Optional smoke-test limit (e.g. --limit 3). Omit for all 20 tasks."
    )
    parser.add_argument("--list-categories", action="store_true")

    args = parser.parse_args()
    if args.list_categories:
        list_categories(args.tasks)
        return
    run(args)


if __name__ == "__main__":
    main()
