
import modal
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]

REMOTE_ROOT = Path("/root/project")

REMOTE_SCRIPT = (
    REMOTE_ROOT
    / "experiments/livebench_emotion/reassurance_experiment.py"
)

REMOTE_TASKS = (
    REMOTE_ROOT
    / "experiments/livebench_emotion/data/livebench_emotion_50.jsonl"
)

LOCAL_VECTORS = (
    PROJECT_ROOT
    / "modal_volume_downloads/results/vectors/llama31_8b_emotions.pt"
)

REMOTE_VECTORS = (
    REMOTE_ROOT
    / "modal_volume_downloads/results/vectors/llama31_8b_emotions.pt"
)

if not LOCAL_VECTORS.exists():
    raise FileNotFoundError(
        f"Emotion vector file not found: {LOCAL_VECTORS}"
    )

# --------------------------------------------------
# 2. Modal app and persistent volumes
# --------------------------------------------------

app = modal.App("reassurance-experiment")

output_volume = modal.Volume.from_name(
    "reassurance-experiment-outputs",
    create_if_missing=True
)

hf_cache_volume = modal.Volume.from_name(
    "reassurance-hf-cache",
    create_if_missing=True
)

# --------------------------------------------------
# 3. Container environment
# --------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "numpy",
        "pandas",
        "matplotlib",
        "sentencepiece",
        "safetensors",
        "huggingface_hub",
        "python-dotenv",
    )
    .add_local_dir(
        str(PROJECT_ROOT),
        remote_path=str(REMOTE_ROOT),
        ignore=[
            ".git",
            ".venv",
            "**/.venv/**",
            "**/__pycache__/**",
            "**/runs/**",
            "modal_volume_downloads/**",
            ".env",
            "**/.env",
        ],
    )
    .add_local_file(
        str(LOCAL_VECTORS),
        remote_path=str(REMOTE_VECTORS),
    )
)

# --------------------------------------------------
# 4. Remote GPU execution
# --------------------------------------------------

@app.function(
    image=image,
    gpu="A100",
    timeout=6 * 60 * 60,
    secrets=[
        modal.Secret.from_name(
            "huggingface",
            required_keys=["HF_TOKEN"]
        )
    ],
    volumes={
        "/mnt/reassurance_outputs": output_volume,
        "/root/.cache/huggingface": hf_cache_volume,
    },
)
def run_remote(
    limit: int,
    max_new_tokens: int,
    out_name: str,
    convention: str,
):
    import torch

    print("Checking GPU...")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this container.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    if not REMOTE_SCRIPT.exists():
        raise FileNotFoundError(REMOTE_SCRIPT)

    if not REMOTE_TASKS.exists():
        raise FileNotFoundError(REMOTE_TASKS)

    if not REMOTE_VECTORS.exists():
        raise FileNotFoundError(REMOTE_VECTORS)

    output_dir = Path("/mnt/reassurance_outputs") / out_name

    command = [
        sys.executable,
        str(REMOTE_SCRIPT),
        "run",
        "--tasks", str(REMOTE_TASKS),
        "--vectors", str(REMOTE_VECTORS),
        "--model", "meta-llama/Llama-3.1-8B-Instruct",
        "--convention", convention,
        "--limit", str(limit),
        "--max-new-tokens", str(max_new_tokens),
        "--save-raw",
        "--out-dir", str(output_dir),
    ]

    print("Starting reassurance experiment...")
    print("Output directory:", output_dir)

    try:
        subprocess.run(
            command,
            cwd=str(REMOTE_ROOT),
            check=True,
        )
    finally:
        # Persist outputs and downloaded model cache.
        output_volume.commit()
        hf_cache_volume.commit()

    print("Experiment completed successfully!")


# --------------------------------------------------
# 5. Local entrypoint
# --------------------------------------------------

@app.local_entrypoint()
def main(
    limit: int = 3,
    max_new_tokens: int = 128,
    out_name: str = "smoke_test_modal_001",
    convention: str = "post_block",
):
    print("Submitting experiment to Modal...")

    run_remote.remote(
        limit=limit,
        max_new_tokens=max_new_tokens,
        out_name=out_name,
        convention=convention,
    )
