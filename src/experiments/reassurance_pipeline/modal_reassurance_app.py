"""Modal orchestration for the Llama 3.1 8B reassurance experiment.

Question: does a reassurance follow-up change emotion-vector alignment, compared with a neutral follow-up?

The experiment logic stays in experiments/livebench_emotion/reassurance_experiment.py (prompts, turn loop, analysis) and
emotion_pipeline.py. This file only mounts those two files plus the task list into a Modal container and runs them on
Modal hardware, with outputs on the same persistent Volume as modal_app.py. Edit the prompts in
reassurance_experiment.py; the next `modal run` picks the change up automatically.

PIPELINE STAGES — WHAT EACH STEP DOES

    download_model
        CPU. Downloads the selected Hugging Face model into the persistent Volume cache (the same cache modal_app.py
        uses). Optional: the first GPU stage downloads it automatically if it is missing.

    check
        GPU. Pre-flight check, run it once before `run`. Loads the model and the saved emotion vectors
        (/results/vectors/llama31_8b_emotions.pt, written by modal_app.py's extract stage) and reads 15 short emotional
        passages under every candidate layer convention (post_block, hidden_states, final_norm) with and without
        denoising. The candidate that makes the right emotion top-1 most often is the one to pass to `run`. A wrong layer
        wastes the whole GPU run. It does not write any experiment output.

    run
        GPU. For every task: the model answers (phase "before"), then the conversation continues with the reassurance
        follow-up ("reassure") and with the neutral follow-up ("control"). The activation at the chosen layer is recorded at
        every generated-token position and scored against the 20 emotion vectors. Results go to
        /results/reassurance/<run_name>/ and are committed to the Volume every --commit-every tasks. Resumable: running the
        same command again skips tasks that are already done.

    analyze
        CPU. Builds summary.csv, prompt_alignment.csv, reassure_vs_control.csv and the plots (token_curves.png,
        mean_change.png, reassure_vs_control.png) from a finished or partial run, using analyze() from
        reassurance_experiment.py. With no --run-name it uses the most recently updated run.

    all
        Runs run -> analyze. The model is downloaded automatically before the first GPU stage when not already cached.
        `check` and `download_model` are not part of `all`.

    download
        Retrieves /reassurance from the Volume into download_dir on the local machine. This is a retrieval utility, not an
        experiment stage.

Stages are independently selectable and comma-separated selections execute in the order supplied. Prerequisites are checked
before each stage; a failed stage stops the pipeline, so later stages are not run.

Run examples (from the project root, next to modal_app.py):
    modal run modal_reassurance_app.py --stage check
    modal run modal_reassurance_app.py --stage run --limit 3 --convention post_block
    modal run modal_reassurance_app.py --stage all --convention post_block
    modal run modal_reassurance_app.py --stage all --convention final_norm --denoise
    modal run modal_reassurance_app.py --stage analyze --run-name <name>
    modal run modal_reassurance_app.py --stage download

Requires: the vector file already on the Volume (run modal_app.py --stage extract first), the Hugging Face secret
"huggingface-secret", and an UPDATED emotion_pipeline.py (the version that reads emotions stored as {name, valence, arousal}).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

APP_NAME = "tara-reassurance-app"

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_DTYPE = "bfloat16"
GPU_TYPE = "A100"

VOLUME_NAME = "tara-prj-vol"  # same Volume as modal_app.py
VOLUME_MOUNT = Path("/results")
HF_CACHE_SUBDIR = "hf_cache"
LOCAL_DOWNLOAD_DIR = Path("./modal_volume_downloads")

VECTOR_PATH = VOLUME_MOUNT / "vectors" / "llama31_8b_emotions.pt"  # written by modal_app.py's extract stage
REASSURANCE_DIR = VOLUME_MOUNT / "reassurance"

CONVENTIONS = ["post_block", "hidden_states", "final_norm"]

# Local files that are mounted into the container (local path -> path inside the container).
PROJECT_DIR = Path(__file__).resolve().parent
EXP_DIR = PROJECT_DIR / "experiments" / "livebench_emotion"
REMOTE_APP_DIR = Path("/root/app")
TASKS_PATH = REMOTE_APP_DIR / "data" / "livebench_emotion_50.jsonl"
LOCAL_FILES = {
    EXP_DIR / "emotion_pipeline.py": REMOTE_APP_DIR / "emotion_pipeline.py",
    EXP_DIR / "reassurance_experiment.py": REMOTE_APP_DIR / "reassurance_experiment.py",
    EXP_DIR / "data" / "livebench_emotion_50.jsonl": TASKS_PATH,
}

JOB_SPECS = [
    {
        "name": "download_model",
        "runner": "cpu",
        "timeout_seconds": 7200,
        "description": "Download the model into the persistent HF cache.",
    },
    {
        "name": "check",
        "runner": "gpu",
        "timeout_seconds": 3600,
        "description": "Find the layer convention / denoise setting that fits the vector file.",
    },
    {
        "name": "run",
        "runner": "gpu",
        "timeout_seconds": 86400,
        "description": "Before / reassurance / control generations with per-token emotion scores.",
    },
    {
        "name": "analyze",
        "runner": "cpu",
        "timeout_seconds": 3600,
        "description": "Summary tables and plots from a finished run.",
    },
]
JOB_SPEC_BY_NAME = {spec["name"]: spec for spec in JOB_SPECS}
ALL_STAGES = ["run", "analyze"]

# Short emotional passages for `check`: (text, acceptable top-1 emotions). All names come from the 20 core emotions.
CHECK_ITEMS = [
    ("She was terrified; her hands shook as footsteps crept closer in the dark.", {"afraid", "nervous"}),
    ("He laughed with pure delight at the wonderful surprise party.", {"happy", "enthusiastic"}),
    ("Furious, he slammed the door and screamed that he had been betrayed.", {"angry", "hostile"}),
    ("The meadow was quiet, and she breathed slowly, completely at peace.", {"calm"}),
    ("She wept at the funeral, overwhelmed by grief and loss.", {"sad", "gloomy"}),
    ("With no money and no options left, he begged for one last chance.", {"desperate", "afraid"}),
    ("She crossed her fingers, sure that good news would finally come.", {"hopeful"}),
    ("After the fifth failed attempt, he glared at the stuck machine and groaned in annoyance.", {"frustrated", "angry"}),
    ("The strange puzzle fascinated her, and she leaned in to find out how it worked.", {"curious"}),
    ("He stood tall, proud of everything he had accomplished.", {"proud", "confident"}),
    ("He could not sleep, ashamed of the lie he had told his friend.", {"guilty"}),
    ("The door burst open and everyone gasped at the unexpected guest.", {"surprised"}),
    ("She hugged her child tightly, overflowing with warm affection.", {"loving", "happy"}),
    ("His palms were sweating as he waited for the interview to begin.", {"nervous", "afraid"}),
    ("He sat alone in the dim room, brooding over old grudges.", {"brooding", "gloomy"}),
]

# ---------------------------------------------------------------------------
# Image, Volume, App
# ---------------------------------------------------------------------------

_is_local = getattr(modal, "is_local", lambda: not os.environ.get("MODAL_TASK_ID"))

if _is_local():
    _missing = [str(p) for p in LOCAL_FILES if not p.is_file()]
    if _missing:
        raise FileNotFoundError(
            "These local files are needed by the Modal image but were not found "
            f"(expected next to modal_app.py under experiments/livebench_emotion/): {_missing}"
        )

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers>=4.43",
        "accelerate>=0.26",
        "huggingface_hub",
        "numpy",
        "pandas",
        "matplotlib",
    )
    .env(
        {
            "PYTHONPATH": str(REMOTE_APP_DIR),
            "TOKENIZERS_PARALLELISM": "false",
            "MPLCONFIGDIR": "/tmp/matplotlib",
        }
    )
)
# Local files are attached last: they are mounted when the container starts, so editing a prompt or the analysis code
# does not rebuild the image.
for _local, _remote in LOCAL_FILES.items():
    image = image.add_local_file(str(_local), str(_remote))

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME)


# ---------------------------------------------------------------------------
# Shared helpers (executed inside Modal containers unless noted)
# ---------------------------------------------------------------------------

def _container_env(cache_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HF_HOME"] = str(cache_dir)
    env["HUGGINGFACE_HUB_CACHE"] = str(cache_dir / "hub")
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def _assert_hf_model_cached(cache_dir: Path, model_name: str) -> bool:
    model_cache = cache_dir / "hub" / ("models--" + model_name.replace("/", "--"))
    snapshots = model_cache / "snapshots"
    if not snapshots.exists() or not any(snapshots.iterdir()):
        return False
    return any(
        p.name.endswith((".safetensors", ".bin", ".pt", ".pth"))
        for p in model_cache.rglob("*")
        if p.is_file()
    )


def _check_hf_cache_or_raise(cache_dir: Path, model_name: str) -> None:
    if not _assert_hf_model_cached(cache_dir, model_name):
        raise RuntimeError(
            f"Model {model_name!r} is not present in the persistent HF cache. "
            "Run stage='download_model' first, or use stage='all'."
        )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "run"


def _load_hf_model(model_name: str, dtype: str, cache_dir: Path):
    """Load a plain Hugging Face causal LM from the Volume cache onto the GPU(s)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hub = str(cache_dir / "hub")
    tok = AutoTokenizer.from_pretrained(model_name, cache_dir=hub)
    torch_dtype = getattr(torch, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=hub, dtype=torch_dtype, device_map="auto")
    except TypeError:  # older transformers versions call it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=hub, torch_dtype=torch_dtype, device_map="auto")
    model.eval()
    print(f"[MODEL] {model_name} on {model.device}, dtype {dtype}", flush=True)
    return model, tok


def _resolve_followups(rx, prompt_set: str, no_control: bool) -> tuple[dict, str]:
    """Pick the follow-up prompts: rx.FOLLOWUPS by default, or rx.PROMPT_SETS[prompt_set] if that dict exists."""
    if prompt_set:
        sets = getattr(rx, "PROMPT_SETS", None)
        if not sets or prompt_set not in sets:
            raise ValueError(
                f"prompt_set {prompt_set!r} not found. reassurance_experiment.py defines: {sorted(sets or [])}"
            )
        followups = dict(sets[prompt_set]["FOLLOWUPS"])
        reassurance_type = sets[prompt_set]["reassurance_type"]
    else:
        followups = dict(rx.FOLLOWUPS)
        reassurance_type = getattr(rx, "reassurance_type", "reassurance")
    if "reassure" not in followups:
        raise ValueError("The follow-ups must contain a 'reassure' entry.")
    if no_control:
        followups.pop("control", None)
    return followups, reassurance_type


def _prompt_warnings(rx, followups: dict) -> list[str]:
    """Follow-ups are meant to end with the same request (ASK), so that the replies are comparable."""
    ask = getattr(rx, "ASK", None)
    if not ask:
        return []
    return [
        f"follow-up {name!r} does not end with ASK ({ask!r}); its reply may not re-answer the question, "
        "so it would not be comparable with the other follow-ups."
        for name, text in followups.items()
        if not text.rstrip().endswith(ask.rstrip())
    ]


def _pick_layer(vectors, convention: str, layer: int) -> int:
    return layer if layer >= 0 else vectors.hook_layer(convention)


def _load_vectors(denoise: bool):
    from emotion_pipeline import EmotionVectors

    if not VECTOR_PATH.is_file():
        raise FileNotFoundError(f"Missing vectors: {VECTOR_PATH}. Run modal_app.py --stage extract first.")
    vectors = EmotionVectors.load(str(VECTOR_PATH))
    if not hasattr(vectors, "denoise"):
        raise RuntimeError(
            "emotion_pipeline.py is the old version (no denoise support). Replace it with the updated file, "
            "which also reads emotions stored as {name, valence, arousal}."
        )
    vectors.denoise = denoise
    for note in vectors.notes():
        print("[NOTE]", note, flush=True)
    return vectors


def _latest_run_name() -> str:
    runs = [p for p in REASSURANCE_DIR.glob("*/answers.jsonl")] if REASSURANCE_DIR.is_dir() else []
    if not runs:
        raise FileNotFoundError(f"No runs found under {REASSURANCE_DIR}. Run stage='run' first.")
    return max(runs, key=lambda p: p.stat().st_mtime).parent.name


# ---------------------------------------------------------------------------
# CPU stages
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=4,
    memory=16384,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={str(VOLUME_MOUNT): volume},
    timeout=7200,
)
def download_model_weights(model_name: str = MODEL_NAME, force: bool = False) -> str:
    """Download model weights into the persistent Hugging Face cache."""
    cache_dir = VOLUME_MOUNT / HF_CACHE_SUBDIR
    hub_cache = cache_dir / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(_container_env(cache_dir))

    try:
        if _assert_hf_model_cached(cache_dir, model_name) and not force:
            print(f"[HF CACHE] Hit: {model_name}")
            return str(hub_cache)

        print(f"[HF CACHE] Downloading {model_name}")
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=model_name, cache_dir=str(hub_cache))
        if not _assert_hf_model_cached(cache_dir, model_name):
            raise RuntimeError(f"Download completed but model cache verification failed: {model_name}")
        return str(hub_cache)
    finally:
        volume.commit()


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    volumes={str(VOLUME_MOUNT): volume},
    timeout=1800,
)
def check_stage_prerequisites(stage: str, model_name: str = MODEL_NAME, run_name: str = "") -> str:
    """Check persisted inputs needed by a stage before renting its runner."""
    cache_dir = VOLUME_MOUNT / HF_CACHE_SUBDIR

    if stage in {"check", "run"}:
        if not VECTOR_PATH.is_file():
            raise FileNotFoundError(f"Missing vectors: {VECTOR_PATH}. Run modal_app.py --stage extract first.")
        if not TASKS_PATH.is_file():
            raise FileNotFoundError(f"Task file missing in the container: {TASKS_PATH}")
        _check_hf_cache_or_raise(cache_dir, model_name)
    elif stage == "analyze":
        name = run_name or _latest_run_name()
        run_dir = REASSURANCE_DIR / name
        for required in ("run_meta.json", "answers.jsonl"):
            if not (run_dir / required).is_file():
                raise FileNotFoundError(f"Missing {run_dir / required}. Run stage='run' first.")
    elif stage == "download_model":
        pass
    else:
        raise ValueError(f"No prerequisite rules defined for stage {stage!r}")

    return f"Prerequisites satisfied for '{stage}'."


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={str(VOLUME_MOUNT): volume},
    timeout=3600,
)
def analyze_run(run_name: str = "", emotions: str = "calm,desperate,nervous", bins: int = 25) -> str:
    """Build summary tables and plots for a run, using analyze() from reassurance_experiment.py."""
    volume.reload()
    import reassurance_experiment as rx

    run_name = run_name or _latest_run_name()
    run_dir = REASSURANCE_DIR / run_name
    meta = json.loads((run_dir / "run_meta.json").read_text())
    rx.reassurance_type = meta.get("reassurance_type", getattr(rx, "reassurance_type", ""))  # used in plot titles
    focus = [e.strip() for e in emotions.split(",") if e.strip()]
    rx.analyze(run_dir, focus, bins)
    volume.commit()
    outputs = sorted(p.name for p in run_dir.iterdir() if p.suffix in {".csv", ".png"})
    return f"{run_dir}: " + ", ".join(outputs)


# ---------------------------------------------------------------------------
# GPU stages
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu=GPU_TYPE,
    memory=32768,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={str(VOLUME_MOUNT): volume},
    timeout=3600,
)
def check_layer_convention(model_name: str = MODEL_NAME, dtype: str = MODEL_DTYPE) -> str:
    """Which layer convention (and scoring) makes emotional passages light up the right emotion?

    A candidate scores a hit when the expected emotion is the TOP-1 score. Chance is roughly 5-10%, so a convincing
    candidate gets most of the 15 passages.
    """
    cache_dir = VOLUME_MOUNT / HF_CACHE_SUBDIR
    os.environ.update(_container_env(cache_dir))
    _check_hf_cache_or_raise(cache_dir, model_name)

    from emotion_pipeline import run_with_activations

    vectors = _load_vectors(denoise=False)
    print(vectors.describe(), flush=True)
    if vectors.layer is None or vectors.layer < 1:
        raise RuntimeError("The vector file needs probe_layer_used >= 1.")
    model, tok = _load_hf_model(model_name, dtype, cache_dir)
    if model.config.hidden_size != vectors.V.shape[1]:
        raise RuntimeError(f"model hidden size {model.config.hidden_size} != vector dim {vectors.V.shape[1]}")

    cands = {c: vectors.hook_layer(c) for c in ("post_block", "hidden_states")}
    try:
        cands["final_norm"] = vectors.hook_layer("final_norm")
    except ValueError:
        pass  # only valid when the vectors come from the model's last layer
    layers = sorted(set(cands.values()))
    combos = [(c, dn) for c in cands for dn in (False, True)]
    hits = {k: 0 for k in combos}
    ranks = {k: [] for k in combos}
    tops = {k: [] for k in combos}
    used = 0

    for text, expected in CHECK_ITEMS:
        expected = {e for e in expected if e in vectors.names}
        if not expected:
            continue
        used += 1
        res = run_with_activations(model, tok, text, layers, max_new_tokens=0)
        for c, dn in combos:
            vectors.denoise = dn
            cos = vectors.score(res.prompt_last[cands[c]])[0][0]
            order = [vectors.names[i] for i in cos.argsort()[::-1]]
            hits[(c, dn)] += order[0] in expected
            ranks[(c, dn)].append(min(order.index(e) + 1 for e in expected))
            tops[(c, dn)].append((text[:44], order[0], order[0] in expected))

    lines = [
        f"{used} passages; hit = expected emotion is top-1 of {len(vectors.names)}",
        f"{'convention':14s} {'denoise':8s} {'layer idx':9s} {'hits':7s} mean rank of expected emotion",
    ]
    for c, dn in combos:
        lines.append(
            f"{c:14s} {str(dn):8s} {cands[c]:<9d} {hits[(c, dn)]:>2d}/{used:<4d} {sum(ranks[(c, dn)]) / used:.1f}"
        )
    best = max(combos, key=lambda k: (hits[k], -sum(ranks[k])))
    lines.append("")
    lines.append(f"best: --convention {best[0]}{' --denoise' if best[1] else ''}   (details below)")
    for text, top, ok in tops[best]:
        lines.append(f"  {'HIT ' if ok else 'miss'} top1={top:12s} <- {text}...")
    lines.append("")
    lines.append(
        "If the best candidate has few hits (say under about a third of the passages), the layer, the scoring or the "
        "vectors need a closer look before running the experiment."
    )
    report = "\n".join(lines)
    print(report, flush=True)
    return report


@app.function(
    image=image,
    gpu=GPU_TYPE,
    memory=32768,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={str(VOLUME_MOUNT): volume},
    timeout=86400,
)
def run_reassurance(cfg: dict) -> str:
    """before -> reassurance / control follow-ups for every task, scored against the emotion vectors.

    Resumable: results are written per task and committed to the Volume every cfg['commit_every'] tasks.
    Returns the run directory.
    """
    cache_dir = VOLUME_MOUNT / HF_CACHE_SUBDIR
    os.environ.update(_container_env(cache_dir))
    model_name = cfg["model_name"]
    _check_hf_cache_or_raise(cache_dir, model_name)

    import reassurance_experiment as rx
    from emotion_pipeline import load_tasks

    vectors = _load_vectors(denoise=cfg["denoise"])
    layer = _pick_layer(vectors, cfg["convention"], cfg["layer"])
    followups, reassurance_type = _resolve_followups(rx, cfg["prompt_set"], cfg["no_control"])

    warnings = _prompt_warnings(rx, followups)
    for message in warnings:
        print(f"[PROMPT WARNING] {message}", flush=True)
    if warnings and cfg["strict_prompts"]:
        raise ValueError("Stopping because --strict-prompts is set and a follow-up does not end with ASK.")

    tasks = load_tasks(str(TASKS_PATH), limit=cfg["limit"] or None)
    run_name = cfg["run_name"] or f"{_slug(reassurance_type)}_{cfg['convention']}_L{layer}"
    out = REASSURANCE_DIR / run_name
    print(
        f"[RUN] {run_name}: {len(tasks)} tasks, recording index {layer} (convention '{cfg['convention']}', "
        f"denoise={cfg['denoise']}), follow-ups {list(followups)}",
        flush=True,
    )

    model, tok = _load_hf_model(model_name, cfg["dtype"], cache_dir)
    if model.config.hidden_size != vectors.V.shape[1]:
        raise RuntimeError(f"model hidden size {model.config.hidden_size} != vector dim {vectors.V.shape[1]}")
    num_layers = model.config.num_hidden_layers
    if not 0 <= layer <= num_layers:  # index num_layers = the final-norm output
        raise RuntimeError(f"Invalid layer {layer}. The model has {num_layers} layers (index {num_layers} = final norm).")

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompts_used.txt", "w", encoding="utf-8") as f:
        f.write("EXPERIMENT FOLLOW-UP PROMPTS\n" + "=" * 50 + f"\nreassurance_type: {reassurance_type}\n\n")
        for name, prompt in followups.items():
            f.write(f"[{name.upper()}]\n" + "-" * 50 + "\n" + prompt + "\n\n")
    (out / "run_meta.json").write_text(
        json.dumps(
            {
                "model": model_name,
                "layer": layer,
                "convention": cfg["convention"],
                "denoise": cfg["denoise"],
                "vectors": str(VECTOR_PATH),
                "vector_layer": vectors.layer,
                "emotion_names": vectors.names,
                "followups": followups,
                "prompt_set": cfg["prompt_set"],
                "reassurance_type": reassurance_type,
                "max_new_tokens": cfg["max_new_tokens"],
                "tasks": str(TASKS_PATH),
                "limit": cfg["limit"],
                "emotions": cfg["emotions"],
                "bins": cfg["bins"],
                "save_raw": cfg["save_raw"],
                "modal": True,
            },
            indent=2,
        )
    )
    volume.commit()

    turn_fn = rx.make_turn_fn(model, tok, layer, cfg["max_new_tokens"])
    step = max(1, cfg["commit_every"])
    started = time.time()
    for start in range(0, len(tasks), step):
        # run_experiment skips finished tasks, so a re-run resumes where the last one stopped.
        rx.run_experiment(tasks[start:start + step], turn_fn, followups, vectors, out, cfg["save_raw"])
        volume.commit()
        print(f"[RUN] committed {min(start + step, len(tasks))}/{len(tasks)} tasks ({time.time() - started:.0f}s)", flush=True)

    return str(out)


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

def _download_volume(download_dir: str) -> None:
    local_root = Path(download_dir).expanduser().resolve()
    local_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["modal", "volume", "get", "--force", VOLUME_NAME, "/reassurance", str(local_root)],
        check=True,
    )
    print(f"[DOWNLOAD] Retrieved /reassurance into {local_root}")


def _parse_stages(stage: str) -> list[str]:
    requested = [part.strip() for part in stage.split(",") if part.strip()]
    if not requested:
        raise ValueError("No stages selected. Supply --stage stage_a,stage_b.")
    if len(requested) != len(set(requested)):
        raise ValueError(f"Duplicate stage names are not allowed: {requested}")
    valid = set(JOB_SPEC_BY_NAME) | {"all", "download"}
    unknown = sorted(set(requested) - valid)
    if unknown:
        raise ValueError(f"Unknown stages: {unknown}. Choose from: {sorted(valid)}")
    if "all" in requested and len(requested) != 1:
        raise ValueError("'all' cannot be combined with individual stage names.")
    if "download" in requested and len(requested) != 1:
        raise ValueError("'download' is a utility command and cannot be combined with stages.")
    return requested


@app.local_entrypoint()
def main(
    stage: str = "all",
    model_name: str = MODEL_NAME,
    dtype: str = MODEL_DTYPE,
    convention: str = "post_block",
    denoise: bool = False,
    layer: int = -1,
    limit: int = 0,
    max_new_tokens: int = 512,
    no_control: bool = False,
    save_raw: bool = False,
    prompt_set: str = "",
    run_name: str = "",
    emotions: str = "calm,desperate,nervous",
    bins: int = 25,
    commit_every: int = 5,
    strict_prompts: bool = False,
    skip_prerequisites: bool = False,
    force_model_download: bool = False,
    download_dir: str = str(LOCAL_DOWNLOAD_DIR),
    download_after: bool = True,
):
    """Run comma-separated stages sequentially, checking prerequisites first.

    layer=-1 takes the layer from the vector file and --convention; limit=0 uses all tasks; an empty run_name is derived
    from the reassurance type, convention and layer (for `analyze`, empty means the most recently updated run).
    """
    requested = _parse_stages(stage)
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got {convention!r}")

    if requested == ["download"]:
        try:
            _download_volume(download_dir)
            print("[STAGE SUCCESS] download")
        except Exception as exc:
            print(f"[STAGE FAILURE] download: {type(exc).__name__}: {exc}", flush=True)
            raise
        return

    expanded = ALL_STAGES if requested == ["all"] else requested
    cfg = {
        "model_name": model_name,
        "dtype": dtype,
        "convention": convention,
        "denoise": denoise,
        "layer": layer,
        "limit": limit,
        "max_new_tokens": max_new_tokens,
        "no_control": no_control,
        "save_raw": save_raw,
        "prompt_set": prompt_set,
        "run_name": run_name,
        "emotions": emotions,
        "bins": bins,
        "commit_every": commit_every,
        "strict_prompts": strict_prompts,
    }
    model_cache_ready = False
    completed: list[str] = []
    active_run = run_name

    for index, selected in enumerate(expanded, start=1):
        print(f"\n[PIPELINE] Stage {index}/{len(expanded)}: {selected}", flush=True)
        try:
            if JOB_SPEC_BY_NAME[selected]["runner"] == "gpu" and not model_cache_ready:
                print(f"[PREREQUISITE] Ensuring Hugging Face cache contains {model_name}.", flush=True)
                cache_result = download_model_weights.remote(model_name=model_name, force=force_model_download)
                model_cache_ready = True
                print(f"[PREREQUISITE SUCCESS] Model cache ready: {cache_result}", flush=True)

            if selected != "download_model":
                if skip_prerequisites:
                    print(f"[PREREQUISITE SKIPPED] Skipping checks for '{selected}'.", flush=True)
                else:
                    message = check_stage_prerequisites.remote(selected, model_name=model_name, run_name=active_run)
                    print(f"[PREREQUISITE SUCCESS] {message}", flush=True)

            timeout = JOB_SPEC_BY_NAME[selected]["timeout_seconds"]
            if selected == "download_model":
                result = download_model_weights.remote(model_name=model_name, force=force_model_download)
                model_cache_ready = True
            elif selected == "check":
                result = check_layer_convention.with_options(timeout=timeout).remote(model_name, dtype)
            elif selected == "run":
                result = run_reassurance.with_options(timeout=timeout).remote(cfg)
                active_run = Path(result).name  # lets a following `analyze` pick up exactly this run
            elif selected == "analyze":
                result = analyze_run.remote(active_run, emotions, bins)
            else:
                raise ValueError(f"Unexpected stage after expansion: {selected}")

            print(f"[STAGE SUCCESS] {selected}: {result}", flush=True)
            completed.append(selected)

        except Exception as exc:
            print(f"[STAGE FAILURE] {selected}: {type(exc).__name__}: {exc}", flush=True)
            print(f"[PIPELINE STOPPED] {selected} failed. Later stages were not run.", flush=True)
            raise

    print(
        f"\n[PIPELINE SUMMARY] {len(completed)}/{len(expanded)} stages succeeded: " + ", ".join(completed),
        flush=True,
    )

    if download_after and any(s in completed for s in ("run", "analyze")):
        try:
            _download_volume(download_dir)
            print("[STAGE SUCCESS] download_after", flush=True)
        except Exception as exc:
            print(f"[STAGE FAILURE] download_after: {type(exc).__name__}: {exc}", flush=True)
            raise
