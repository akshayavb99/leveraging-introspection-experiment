"""Modal orchestration for the EmotionScope Llama 3.1 8B experiment.

PIPELINE STAGES — WHAT EACH STEP DOES

Dataset setup and generation:
    snapshot_clean
        Optional one-time/manual setup. Copies the current /results/data directory
        (including all its contents) to /results/data_default, replacing any older
        snapshot. It then removes JSONL files under data/story_contributions and
        deletes data/templates/emotion_stories.jsonl from the working data copy.
        The snapshot is preserved in data_default. This stage does not run in `all`.

    prepare
        Creates data_default from the repository's original data directory on the
        first run if no snapshot exists. Then restores /results/data from
        data_default, clears previous generated stories and vector/metric/figure
        outputs, and—when --clear-contributions is passed—empties
        story_contributions. Neutral prompts are retained. This is the first stage
        of `all` and resets the working experiment data.

    download_model
        Downloads the selected Hugging Face model into the persistent Modal Volume
        cache. Optional when running stages individually: the first GPU stage also
        checks/downloads the model automatically. `all` does not list this as a
        separate stage because model caching is handled lazily.

    generate
        Uses EmotionScope's scripts/generate_stories.py with Llama 3.1 8B Instruct
        to create stories for each of the 20 core emotions. It makes bounded refill
        attempts and fails if any emotion still has fewer than target stories.
        Writes the combined generated dataset under /results/generated.

    ingest
        Replaces the working story_contributions contents with the newly generated
        dataset (when available, or uses existing story_contributions JSONL files
        if the combined generated file is absent), then runs EmotionScope's
        scripts/ingest_stories.py --no-existing to build
        data/templates/emotion_stories.jsonl. Existing emotion stories are not
        included; neutral prompts remain available.

    verify
        Checks that the generated file (or fallback story_contributions JSONL
        files) and ingested emotion corpus exist and are non-empty, and checks
        that the neutral prompt corpus exists and is non-empty. It does not
        generate or modify data.

Vector extraction and validation:
    extract
        Runs EmotionScope's scripts/extract_all.py using the selected model and
        Hugging Face backend. Extracts activation-based emotion vectors for all
        20 core emotions and saves the vector artefact under /results/results/vectors.
        Neutral prompts are used by EmotionScope as the neutral reference data.

    validate
        Runs EmotionScope's scripts/validate_all.py against the saved vector file
        and model. This is the upstream vector-validation step; it does not change
        the generated stories or re-extract vectors.

    all
        Runs prepare -> generate -> ingest -> verify -> extract -> validate. The model is
        downloaded automatically before the first GPU stage when not already cached.

    download
        Downloads the selected persisted Modal Volume directories to download_dir
        on the local machine. This is a retrieval utility, not an experiment stage.

Stages are independently selectable and comma-separated selections execute in the
order supplied. Prerequisites are checked before each stage; a failed stage stops
the pipeline, so later stages are not run.

Run examples:
    modal run modal_app.py --stage snapshot_clean
    modal run modal_app.py --stage prepare
    modal run modal_app.py --stage prepare --clear-contributions
    modal run modal_app.py --stage generate,ingest,verify
    modal run modal_app.py --stage extract,validate --skip-prerequisites
    modal run modal_app.py --stage all
    modal run modal_app.py --stage download
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable

import modal

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REPO_URL = "https://github.com/AidanZach/EmotionScope.git"
REPO_DIR = Path("/root/repo")
VENV_DIR = Path("/opt/venv")

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_DTYPE = "bfloat16"

VOLUME_NAME = "tara-prj-vol"
VOLUME_MOUNT = Path("/results")
HF_CACHE_SUBDIR = "hf_cache"
LOCAL_DOWNLOAD_DIR = Path("./modal_volume_downloads")

# The EmotionScope upstream config.py defines these 20 core emotions.
CORE_EMOTIONS = [
    "happy",
    "sad",
    "afraid",
    "angry",
    "calm",
    "desperate",
    "hopeful",
    "frustrated",
    "curious",
    "proud",
    "guilty",
    "surprised",
    "loving",
    "hostile",
    "nervous",
    "confident",
    "brooding",
    "enthusiastic",
    "reflective",
    "gloomy",
]

STORIES_PER_EMOTION = 100
GENERATION_MAX_ROUNDS = 2

DATA_DIR = VOLUME_MOUNT / "data"
BASELINE_DATA_DIR = VOLUME_MOUNT / "data_default"
GENERATED_DIR = VOLUME_MOUNT / "generated"
RESULTS_DIR = VOLUME_MOUNT
CONTRIBUTIONS_DIR = DATA_DIR / "story_contributions"
EMOTION_CORPUS = DATA_DIR / "templates" / "emotion_stories.jsonl"
NEUTRAL_CORPUS = DATA_DIR / "neutral" / "neutral_prompts.jsonl"
GENERATED_STORIES = GENERATED_DIR / "llama31_8b_100_per_emotion.jsonl"
VECTOR_PATH = RESULTS_DIR / "vectors" / "llama31_8b_emotions.pt"

# Stages with custom Python orchestration use handler names instead of a shell command.
JOB_SPECS = [
    {
        "name": "snapshot_clean",
        "runner": "cpu",
        "handler": "snapshot_clean",
        "cmd": [],
        "timeout_seconds": 1800,
        "description": "Snapshot data to data_default, then clear emotion contributions and corpus.",
    },
    {
        "name": "prepare",
        "runner": "cpu",
        "handler": "prepare",
        "cmd": [],
        "timeout_seconds": 1800,
        "destructive": True,
        "description": "Reset working data from data_default; optionally clear story_contributions.",
    },
    {
        "name": "download_model",
        "runner": "cpu",
        "handler": "download_model",
        "cmd": [],
        "timeout_seconds": 7200,
    },
    {
        "name": "generate",
        "runner": "gpu",
        "handler": "generate",
        "cmd": [
            "scripts/generate_stories.py",
            "--model", "{model_name}",
            "--dtype", "{dtype}",
            "--stories-per-emotion", "{stories_per_emotion}",
            "--output", "{output_path}",
        ],
        "timeout_seconds": 86400,
        "gpu": "A100",
    },
    {
        "name": "ingest",
        "runner": "cpu",
        "cmd": ["scripts/ingest_stories.py", "--no-existing"],
        "timeout_seconds": 1800,
    },
    {
        "name": "verify",
        "runner": "cpu",
        "handler": "verify",
        "cmd": [],
        "timeout_seconds": 1800,
    },
    {
        "name": "extract",
        "runner": "gpu",
        "cmd": [
            "scripts/extract_all.py",
            "--model", "{model_name}",
            "--backend", "huggingface",
            "--dtype", "{dtype}",
            "--stories-per-emotion", "{stories_per_emotion}",
            "--out", "{vector_path}",
            "--sweep-layers"
        ],
        "timeout_seconds": 86400,
        "gpu": "A100",
    },
    {
        "name": "validate",
        "runner": "gpu",
        "cmd": [
            "scripts/validate_all.py",
            "--vectors", "{vector_path}",
            "--model", "{model_name}",
            "--device", "auto",
            "--dtype", "{dtype}",
        ],
        "timeout_seconds": 86400,
        "gpu": "A100",
    },
]
JOB_SPEC_BY_NAME = {spec["name"]: spec for spec in JOB_SPECS}


def _job_command(stage: str, **values: object) -> list[str]:
    """Render a stage command, optionally appending a selected emotion list."""
    emotions = values.pop("emotions", None)
    spec = JOB_SPEC_BY_NAME[stage]
    command = [str(part).format(**values) for part in spec["cmd"]]

    if emotions is not None:
        command.extend(["--emotions", *[str(emotion) for emotion in emotions]])

    return command

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ca-certificates")
    .uv_pip_install("uv")
    .env(
        {
            "VIRTUAL_ENV": str(VENV_DIR),
            "UV_PROJECT_ENVIRONMENT": str(VENV_DIR),
            "PATH": f"{VENV_DIR}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        }
    )
    .run_commands(
        f"git clone --depth 1 {REPO_URL} {REPO_DIR}",
        f"uv venv --seed {VENV_DIR}",
        f"uv sync --project {REPO_DIR} --no-dev",
        f"{VENV_DIR}/bin/python -c 'import torch; print(\"torch:\", torch.__version__, \"cuda:\", torch.cuda.is_available())'",
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App("tara-prj-app")


# ---------------------------------------------------------------------------
# Shared helpers (executed inside Modal containers unless noted)
# ---------------------------------------------------------------------------

def _container_env(cache_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(VENV_DIR)
    env["UV_PROJECT_ENVIRONMENT"] = str(VENV_DIR)
    env["PATH"] = f"{VENV_DIR}/bin:{env.get('PATH', '')}"
    env["HF_HOME"] = str(cache_dir)
    env["HUGGINGFACE_HUB_CACHE"] = str(cache_dir / "hub")
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def _run_repo_command(args: list[str], env: dict[str, str]) -> None:
    """Run a repository script with the project virtualenv's Python."""
    cmd = [str(VENV_DIR / "bin" / "python"), *args]
    print("[COMMAND]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_DIR, env=env, check=True)


def _link_volume_dirs_into_repo() -> None:
    """Make repository-relative data/ and results/ paths persistent on Volume."""
    for name, volume_dir in (("data", DATA_DIR), ("results", RESULTS_DIR)):
        volume_dir.mkdir(parents=True, exist_ok=True)
        repo_path = REPO_DIR / name
        if repo_path.is_symlink():
            repo_path.unlink()
        elif repo_path.exists():
            shutil.rmtree(repo_path)
        repo_path.symlink_to(volume_dir, target_is_directory=True)


def _assert_baseline_ready() -> None:
    if not BASELINE_DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Missing {BASELINE_DATA_DIR}. Run stage='prepare' once to initialise the baseline."
        )
    if not any(BASELINE_DATA_DIR.iterdir()):
        raise RuntimeError(f"Baseline directory is empty: {BASELINE_DATA_DIR}")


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


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def _read_contribution_rows(contributions_dir: Path = CONTRIBUTIONS_DIR) -> tuple[list[dict], list[Path]]:
    """Read rows from all JSONL files under story_contributions."""
    if not contributions_dir.is_dir():
        return [], []
    jsonl_files = sorted(
        p for p in contributions_dir.rglob("*.jsonl") if p.is_file() or p.is_symlink()
    )
    rows: list[dict] = []
    for jsonl_file in jsonl_files:
        rows.extend(_read_jsonl(jsonl_file))
    return rows, jsonl_files


def _load_generated_or_contribution_rows(path: Path) -> tuple[list[dict], bool]:
    """Return story rows from `path`, falling back to story_contributions JSONL files if absent."""
    if path.exists():
        return _read_jsonl(path), False

    contrib_rows, contrib_files = _read_contribution_rows(CONTRIBUTIONS_DIR)
    if not contrib_files:
        raise FileNotFoundError(
            f"Generated story file not found: {path}, and no JSONL files found in {CONTRIBUTIONS_DIR}"
        )
    print(
        f"[STORIES] {path} not found; loaded {len(contrib_rows)} rows from "
        f"{len(contrib_files)} JSONL file(s) in {CONTRIBUTIONS_DIR}",
        flush=True,
    )
    return contrib_rows, True


def _normalise_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _count_by_emotion(rows: Iterable[dict]) -> Counter:
    return Counter(str(row.get("emotion", "")).strip().lower() for row in rows)


def _verify_generated_file(path: Path) -> Counter:
    rows, _ = _load_generated_or_contribution_rows(path)
    if not rows:
        raise RuntimeError("Story dataset contains no rows.")
    counts = _count_by_emotion(rows)
    unexpected = sorted(set(counts) - set(CORE_EMOTIONS))
    if unexpected:
        raise ValueError(f"Unexpected emotion labels in story rows: {unexpected}")
    return counts


def _verify_ingested_corpus() -> dict[str, int]:
    if not EMOTION_CORPUS.exists():
        raise FileNotFoundError(f"Emotion story corpus missing: {EMOTION_CORPUS}")
    if not NEUTRAL_CORPUS.exists():
        raise FileNotFoundError(
            f"Neutral corpus missing: {NEUTRAL_CORPUS}. It should have been retained from data_default."
        )

    rows = _read_jsonl(EMOTION_CORPUS)
    if not rows:
        raise RuntimeError(f"Emotion corpus is empty: {EMOTION_CORPUS}")
    counts = _count_by_emotion(rows)
    counts_report = {emotion: counts.get(emotion, 0) for emotion in CORE_EMOTIONS}

    neutral_rows = _read_jsonl(NEUTRAL_CORPUS)
    if not neutral_rows:
        raise RuntimeError(f"Neutral corpus is empty: {NEUTRAL_CORPUS}")

    print("[VERIFY] Emotion corpus counts:")
    for emotion in CORE_EMOTIONS:
        print(f"  {emotion:14s} {counts_report[emotion]}")
    print(f"[VERIFY] Neutral prompts retained: {len(neutral_rows)}")
    return counts_report


def _check_hf_cache_or_raise(cache_dir: Path, model_name: str) -> None:
    if not _assert_hf_model_cached(cache_dir, model_name):
        raise RuntimeError(
            f"Model {model_name!r} is not present in the persistent HF cache. "
            "Run stage='download_model' first, or use stage='all'."
        )


# ---------------------------------------------------------------------------
# CPU stages
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=2,
    memory=8192,
    volumes={str(VOLUME_MOUNT): volume},
    timeout=1800,
)
def snapshot_and_clean_data() -> str:
    """Copy data/ to data_default/, then clean selected working JSONL files."""
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Working data directory does not exist: {DATA_DIR}. "
            "Run stage='prepare' first to initialise it."
        )

    if BASELINE_DATA_DIR.exists():
        shutil.rmtree(BASELINE_DATA_DIR)
    shutil.copytree(DATA_DIR, BASELINE_DATA_DIR)

    contributions = DATA_DIR / "story_contributions"
    contributions.mkdir(parents=True, exist_ok=True)
    removed_contributions = 0
    for path in contributions.rglob("*.jsonl"):
        if path.is_file() or path.is_symlink():
            path.unlink()
            removed_contributions += 1

    emotion_corpus = DATA_DIR / "templates" / "emotion_stories.jsonl"
    removed_corpus = emotion_corpus.exists()
    if removed_corpus:
        emotion_corpus.unlink()

    volume.commit()
    print(f"[SNAPSHOT_CLEAN] Copied {DATA_DIR} to {BASELINE_DATA_DIR}")
    print(f"[SNAPSHOT_CLEAN] Removed {removed_contributions} contribution JSONL files")
    print(f"[SNAPSHOT_CLEAN] Removed emotion corpus: {removed_corpus}")
    return str(BASELINE_DATA_DIR)


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    volumes={str(VOLUME_MOUNT): volume},
    timeout=1800,
)
def prepare_workspace(clear_contributions: bool = False) -> str:
    """Initialise immutable baseline and reset the working data copy."""
    BASELINE_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not BASELINE_DATA_DIR.exists():
        source_data = REPO_DIR / "data"
        if not source_data.is_dir():
            raise FileNotFoundError(f"Repository baseline data directory missing: {source_data}")
        shutil.copytree(source_data, BASELINE_DATA_DIR)

    _assert_baseline_ready()

    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    shutil.copytree(BASELINE_DATA_DIR, DATA_DIR)

    if GENERATED_DIR.exists():
        shutil.rmtree(GENERATED_DIR)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    for subdir in (RESULTS_DIR / "vectors", RESULTS_DIR / "metrics", RESULTS_DIR / "figures"):
        if subdir.exists():
            shutil.rmtree(subdir)
        subdir.mkdir(parents=True, exist_ok=True)

    contributions = DATA_DIR / "story_contributions"
    contributions.mkdir(parents=True, exist_ok=True)
    if clear_contributions:
        for path in contributions.iterdir():
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)

    if not (DATA_DIR / "neutral" / "neutral_prompts.jsonl").exists():
        raise FileNotFoundError(
            "The baseline data does not contain data/neutral/neutral_prompts.jsonl. "
            "EmotionScope extraction expects this file for neutral PCA."
        )

    volume.commit()
    print(f"[PREPARE] Baseline: {BASELINE_DATA_DIR}")
    print(
        f"[PREPARE] Working data reset: {DATA_DIR} "
        f"(clear_contributions={clear_contributions})"
    )
    return str(DATA_DIR)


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
    cache_dir.mkdir(parents=True, exist_ok=True)
    hub_cache.mkdir(parents=True, exist_ok=True)
    env = _container_env(cache_dir)
    os.environ.update(env)

    try:
        if _assert_hf_model_cached(cache_dir, model_name) and not force:
            print(f"[HF CACHE] Hit: {model_name}")
            return str(hub_cache)

        print(f"[HF CACHE] Downloading {model_name}")
        code = (
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id={model_name!r}, cache_dir={str(hub_cache)!r})"
        )
        subprocess.run(
            [str(VENV_DIR / "bin" / "python"), "-c", code],
            cwd=REPO_DIR,
            env=env,
            check=True,
        )
        if not _assert_hf_model_cached(cache_dir, model_name):
            raise RuntimeError(f"Download completed but model cache verification failed: {model_name}")
        return str(hub_cache)
    finally:
        volume.commit()


# ---------------------------------------------------------------------------
# Stage prerequisite checks
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=2,
    memory=8192,
    volumes={str(VOLUME_MOUNT): volume},
    timeout=1800,
)
def check_stage_prerequisites(stage: str, model_name: str = MODEL_NAME) -> str:
    """Check persisted outputs needed by a stage before renting its runner."""
    cache_dir = VOLUME_MOUNT / HF_CACHE_SUBDIR

    if stage == "snapshot_clean":
        if not DATA_DIR.is_dir():
            raise FileNotFoundError(
                f"Cannot snapshot: {DATA_DIR} does not exist. Run 'prepare' first."
            )
    elif stage == "generate":
        _assert_baseline_ready()
        if not DATA_DIR.is_dir():
            raise FileNotFoundError(
                f"Working data directory missing: {DATA_DIR}. Run 'prepare' first."
            )
        if not (DATA_DIR / "neutral" / "neutral_prompts.jsonl").exists():
            raise FileNotFoundError(
                "Neutral prompts are missing. Run 'prepare' to restore the baseline dataset."
            )
        _check_hf_cache_or_raise(cache_dir, model_name)
    elif stage == "ingest":
        _verify_generated_file(GENERATED_STORIES)
        if not DATA_DIR.is_dir():
            raise FileNotFoundError(f"Working data directory missing: {DATA_DIR}; run 'prepare'.")
    elif stage == "verify":
        _verify_generated_file(GENERATED_STORIES)
        _verify_ingested_corpus()
    elif stage == "extract":
        if not NEUTRAL_CORPUS.exists():
            raise FileNotFoundError(f"Neutral corpus missing: {NEUTRAL_CORPUS}.")
        _check_hf_cache_or_raise(cache_dir, model_name)
    elif stage == "validate":
        if not VECTOR_PATH.is_file():
            raise FileNotFoundError(
                f"Missing vectors: {VECTOR_PATH}. Run 'extract' successfully first."
            )
        _check_hf_cache_or_raise(cache_dir, model_name)
    elif stage in {"prepare", "download_model"}:
        pass
    else:
        raise ValueError(f"No prerequisite rules defined for stage {stage!r}")

    return f"Prerequisites satisfied for '{stage}'."


# ---------------------------------------------------------------------------
# GPU stages
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A100",
    memory=49152,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={str(VOLUME_MOUNT): volume},
    timeout=86400,
)
def run_stage(stage: str, model_name: str = MODEL_NAME, dtype: str = MODEL_DTYPE) -> str:
    """Execute one independently selectable dataset/extraction stage."""
    cache_dir = VOLUME_MOUNT / HF_CACHE_SUBDIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = _container_env(cache_dir)
    _link_volume_dirs_into_repo()

    if stage not in JOB_SPEC_BY_NAME or JOB_SPEC_BY_NAME[stage]["runner"] != "gpu":
        raise ValueError(f"Unsupported GPU stage: {stage}")

    if stage in {"generate", "extract", "validate"}:
        _check_hf_cache_or_raise(cache_dir, model_name)

    if stage == "generate":
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        accepted: dict[str, dict[str, str]] = {
            emotion: {} for emotion in CORE_EMOTIONS
        }
        all_hashes: set[str] = set()

        for round_index in range(1, GENERATION_MAX_ROUNDS + 1):
            remaining = {
                emotion: STORIES_PER_EMOTION - len(accepted[emotion])
                for emotion in CORE_EMOTIONS
            }

            if all(value == 0 for value in remaining.values()):
                break

            groups: dict[int, list[str]] = {}
            for emotion, count in remaining.items():
                if count > 0:
                    groups.setdefault(count, []).append(emotion)

            for batch_index, (batch_size, batch_emotions) in enumerate(
                sorted(groups.items(), reverse=True),
                start=1,
            ):
                round_path = GENERATED_DIR / (
                    f"generation_round_{round_index}_batch_{batch_index}.jsonl"
                )
                round_path.unlink(missing_ok=True)

                cmd = _job_command(
                    "generate",
                    model_name=model_name,
                    dtype=dtype,
                    stories_per_emotion=batch_size,
                    output_path=round_path,
                    emotions=batch_emotions,
                )
                _run_repo_command(cmd, env)

                if not round_path.exists():
                    raise FileNotFoundError(
                        f"Generator did not create {round_path}"
                    )

                batch_emotion_set = set(batch_emotions)

                for row in _read_jsonl(round_path):
                    emotion = str(row.get("emotion", "")).strip().lower()
                    text = str(row.get("text", "")).strip()

                    if emotion not in batch_emotion_set or len(text) < 40:
                        continue

                    normalised = _normalise_text(text)

                    if not normalised or normalised in all_hashes:
                        continue

                    if len(accepted[emotion]) >= STORIES_PER_EMOTION:
                        continue

                    all_hashes.add(normalised)
                    accepted[emotion][normalised] = {
                        "emotion": emotion,
                        "text": text,
                    }

            print(
                f"[GENERATE] Round {round_index}: "
                + ", ".join(
                    f"{emotion}={len(accepted[emotion])}"
                    for emotion in CORE_EMOTIONS
                ),
                flush=True,
            )

        short = {
            emotion: len(stories)
            for emotion, stories in accepted.items()
            if len(stories) != STORIES_PER_EMOTION
        }

        if short:
            raise RuntimeError(
                f"Could not generate exactly {STORIES_PER_EMOTION} unique stories "
                f"per emotion after {GENERATION_MAX_ROUNDS} rounds: {short}. "
                "Increase GENERATION_MAX_ROUNDS or inspect generator rejection rates."
            )

        tmp_path = GENERATED_STORIES.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            for emotion in CORE_EMOTIONS:
                for row in accepted[emotion].values():
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        tmp_path.replace(GENERATED_STORIES)

        counts = _verify_generated_file(GENERATED_STORIES)
        volume.commit()

        print(
            f"[GENERATE] Wrote {sum(counts.values())} unique stories "
            f"to {GENERATED_STORIES}"
        )
        return str(GENERATED_STORIES)

    if stage == "extract":
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        VECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
        _run_repo_command(
            _job_command(
                "extract",
                model_name=model_name,
                dtype=dtype,
                stories_per_emotion=STORIES_PER_EMOTION,
                vector_path=VECTOR_PATH,
            ),
            env,
        )
        if not VECTOR_PATH.exists():
            raise FileNotFoundError(f"Extraction did not create vector file: {VECTOR_PATH}")

        import torch

        saved = torch.load(VECTOR_PATH, map_location="cpu", weights_only=False)
        vector_names = set(saved.get("vectors", {}).keys())
        missing = sorted(set(CORE_EMOTIONS) - vector_names)
        if missing:
            raise RuntimeError(f"Extraction artefact is missing emotion vectors: {missing}")
        print(f"[EXTRACT] Saved {len(vector_names)} emotion vectors to {VECTOR_PATH}")
        volume.commit()
        return str(VECTOR_PATH)

    if stage == "validate":
        if not VECTOR_PATH.exists():
            raise FileNotFoundError(
                f"Missing vector artefact {VECTOR_PATH}. Run stage='extract' first."
            )
        validation_cmd = [
            str(VENV_DIR / "bin" / "python"),
            *_job_command(
                "validate",
                vector_path=VECTOR_PATH,
                model_name=model_name,
                dtype=dtype,
            ),
        ]
        validation = subprocess.run(
            validation_cmd,
            cwd=REPO_DIR,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        if validation.stdout:
            print(validation.stdout, flush=True)
        if validation.stderr:
            print(validation.stderr, flush=True)
        if "One or more validation gates failed" in validation.stdout:
            raise RuntimeError(
                "EmotionScope validation completed but one or more validation gates failed. "
                "Review the validation output in the Modal logs."
            )
        if "All validation gates passed" not in validation.stdout:
            raise RuntimeError(
                "Could not confirm the validation result from validate_all.py output. "
                "Inspect the Modal logs rather than assuming a pass."
            )
        volume.commit()
        return "All EmotionScope validation gates passed."

    raise AssertionError("Unreachable stage")


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={str(VOLUME_MOUNT): volume},
    timeout=7200,
)
def run_cpu_stage(stage: str) -> str:
    """Run data-only stages without renting a GPU."""
    if stage not in JOB_SPEC_BY_NAME or JOB_SPEC_BY_NAME[stage]["runner"] != "cpu" or JOB_SPEC_BY_NAME[stage].get("handler") in {"snapshot_clean", "prepare", "download_model"}:
        raise ValueError(f"Unsupported CPU stage: {stage}")

    cache_dir = VOLUME_MOUNT / HF_CACHE_SUBDIR
    env = _container_env(cache_dir)
    _link_volume_dirs_into_repo()

    if stage == "ingest":
        if not DATA_DIR.exists():
            raise FileNotFoundError(
                f"Working data directory missing: {DATA_DIR}. Run stage='prepare' first."
            )
        _, used_fallback = _load_generated_or_contribution_rows(GENERATED_STORIES)

        if not used_fallback:
            _verify_generated_file(GENERATED_STORIES)
            CONTRIBUTIONS_DIR.mkdir(parents=True, exist_ok=True)
            for path in CONTRIBUTIONS_DIR.iterdir():
                if path.is_file() or path.is_symlink():
                    path.unlink()
                elif path.is_dir():
                    shutil.rmtree(path)
            shutil.copy2(GENERATED_STORIES, CONTRIBUTIONS_DIR / GENERATED_STORIES.name)

        _run_repo_command(_job_command("ingest"), env)
        if not used_fallback:
            _verify_ingested_corpus()
        volume.commit()
        return str(EMOTION_CORPUS)

    counts = _verify_generated_file(GENERATED_STORIES)
    corpus_counts = _verify_ingested_corpus()
    volume.commit()
    return json.dumps({"generated": dict(counts), "ingested": corpus_counts})


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

ALL_STAGES = [
    spec["name"] for spec in JOB_SPECS
    if spec["name"] not in {"snapshot_clean", "prepare", "download_model"}
]


def _download_volume(download_dir: str) -> None:
    local_root = Path(download_dir).expanduser().resolve()
    local_root.mkdir(parents=True, exist_ok=True)
    results_dir = local_root / "results"
    results_dir.mkdir(exist_ok=True)
    for remote_dir, destination in (
        ("/data", local_root),
        ("/vectors", results_dir),
        ("/figures", results_dir),
        ("/metrics", results_dir),
    ):
        subprocess.run(
            ["modal", "volume", "get", "--force", VOLUME_NAME, remote_dir, str(destination)],
            check=True,
        )
    print(f"[DOWNLOAD] Retrieved data, vectors, figures, and metrics into {local_root}")



@app.local_entrypoint()
def main(
    stage: str = "all",
    download_dir: str = str(LOCAL_DOWNLOAD_DIR),
    download_after: bool = True,
    model_name: str = MODEL_NAME,
    dtype: str = MODEL_DTYPE,
    force_model_download: bool = False,
    clear_contributions: bool = False,
    skip_prerequisites: bool = False,
):
    """Run comma-separated stages sequentially, checking prerequisites first.

    """
    requested = [part.strip() for part in stage.split(",") if part.strip()]
    if not requested:
        raise ValueError("No stages selected. Supply --stage stage_a,stage_b,stage_c.")
    if len(requested) != len(set(requested)):
        raise ValueError(f"Duplicate stage names are not allowed: {requested}")

    valid_stages = set(JOB_SPEC_BY_NAME) | {"all", "download"}
    unknown = sorted(set(requested) - valid_stages)
    if unknown:
        raise ValueError(f"Unknown stages: {unknown}. Choose from: {sorted(valid_stages)}")
    if "all" in requested and len(requested) != 1:
        raise ValueError("'all' cannot be combined with individual stage names.")
    if "download" in requested and len(requested) != 1:
        raise ValueError("'download' is a utility command and cannot be combined with stages.")

    if requested == ["download"]:
        try:
            _download_volume(download_dir)
            print("[STAGE SUCCESS] download")
        except Exception as exc:
            print(f"[STAGE FAILURE] download: {type(exc).__name__}: {exc}", flush=True)
            raise
        return

    expanded = ["prepare", *ALL_STAGES] if requested == ["all"] else requested
    model_cache_ready = False
    completed: list[str] = []

    for index, selected_stage in enumerate(expanded, start=1):
        total = len(expanded)
        print(f"\n[PIPELINE] Stage {index}/{total}: {selected_stage}", flush=True)
        try:
            if (
                JOB_SPEC_BY_NAME[selected_stage]["runner"] == "gpu"
                and not model_cache_ready
            ):
                print(
                    f"[PREREQUISITE] Ensuring Hugging Face cache contains {model_name}.",
                    flush=True,
                )
                cache_result = download_model_weights.remote(
                    model_name=model_name, force=force_model_download
                )
                model_cache_ready = True
                print(
                    f"[PREREQUISITE SUCCESS] Model cache ready: {cache_result}",
                    flush=True,
                )

            if selected_stage not in {"prepare", "download_model"}:
                if skip_prerequisites:
                    print(
                        f"[PREREQUISITE SKIPPED] Skipping checks for '{selected_stage}'.",
                        flush=True,
                    )
                else:
                    prerequisite_result = check_stage_prerequisites.remote(
                        selected_stage, model_name=model_name
                    )
                    print(f"[PREREQUISITE SUCCESS] {prerequisite_result}", flush=True)

            if selected_stage == "prepare":
                result = prepare_workspace.remote(
                    clear_contributions=clear_contributions
                )
            elif selected_stage == "snapshot_clean":
                result = snapshot_and_clean_data.remote()
            elif selected_stage == "download_model":
                result = download_model_weights.remote(
                    model_name=model_name, force=force_model_download
                )
                model_cache_ready = True
            elif JOB_SPEC_BY_NAME[selected_stage]["runner"] == "cpu":
                result = run_cpu_stage.remote(selected_stage)
            elif JOB_SPEC_BY_NAME[selected_stage]["runner"] == "gpu":
                timeout = JOB_SPEC_BY_NAME[selected_stage]["timeout_seconds"]
                result = run_stage.with_options(timeout=timeout).remote(
                    selected_stage, model_name=model_name, dtype=dtype
                )
            else:
                raise ValueError(
                    f"Unexpected pipeline-only stage after expansion: {selected_stage}"
                )

            print(f"[STAGE SUCCESS] {selected_stage}: {result}", flush=True)
            completed.append(selected_stage)

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"[STAGE FAILURE] {selected_stage}: {message}", flush=True)
            print(
                f"[PIPELINE STOPPED] {selected_stage} failed. Later stages were not run.",
                flush=True,
            )
            raise

    print(
        f"\n[PIPELINE SUMMARY] {len(completed)}/{len(expanded)} stages succeeded: "
        + ", ".join(completed),
        flush=True,
    )

    if download_after:
        try:
            _download_volume(download_dir)
            print("[STAGE SUCCESS] download_after", flush=True)
        except Exception as exc:
            print(f"[STAGE FAILURE] download_after: {type(exc).__name__}: {exc}", flush=True)
            raise