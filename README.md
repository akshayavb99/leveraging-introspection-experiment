# EmotionScope experiment on Modal

`src/emotion_vector_extraction_steering_modal_app.py` generates 100 stories for each of 20 core emotions, builds the emotion corpus, and extracts and validates steering vectors. Run the commands below from the repository root.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run `uv sync`.
2. Authenticate your Modal account with `uv run modal setup`.
3. Request access to [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) on Hugging Face. In your Modal workspace, create a secret named `huggingface-secret` with an `HF_TOKEN` key containing a token with read access to that model.

## Run the experiment

```bash
uv run modal run src/emotion_vector_extraction_steering_modal_app.py --stage all
```

`all` runs `prepare → generate → ingest → verify → extract → validate → livebench_download → livebench_evaluate → livebench_review → livebench_analyze`. It starts by restoring the working dataset from its snapshot and clearing previous generated stories, vectors, figures, and metrics in the `tara-prj-vol` Modal Volume. Download any results you want to keep before rerunning it. The first GPU stage checks the model cache and downloads the weights if needed.

Run individual stages or supply a comma-separated list to run them in order. Each stage checks its prerequisites, and a failure stops the sequence. For example, after a successful `prepare`:

```bash
uv run modal run src/emotion_vector_extraction_steering_modal_app.py --stage generate,ingest,verify --no-download-after
uv run modal run src/emotion_vector_extraction_steering_modal_app.py --stage extract,validate
```

| Stage | What it does |
| --- | --- |
| `prepare` | Creates the baseline snapshot if missing, restores working data, and clears prior outputs. Add `--clear-contributions` to empty the restored story contributions. |
| `generate` | Generates the emotion stories and saves the combined dataset in the volume. |
| `ingest` | Builds the emotion corpus from generated stories or existing contribution files. |
| `verify` | Checks the story data, ingested emotion corpus, and neutral prompts. |
| `extract` | Extracts emotion vectors using the neutral prompts as a reference. |
| `validate` | Runs EmotionScope's validation gates on the saved vectors. |
| `download_model` | Preloads model weights into the volume cache. Add `--force-model-download` to refresh the cache. |
| `snapshot_clean` | Replaces the baseline snapshot with the current working data, then removes contribution JSONL files and the working emotion corpus. Run this manually only when you intend to replace the baseline. |

The model and dtype default to `meta-llama/Llama-3.1-8B-Instruct` and `bfloat16`. See `uv run modal run src/emotion_vector_extraction_steering_modal_app.py --help` for all options.

## Download results

Successful stage runs download the available working data, vectors, figures, metrics, and LiveBench directories to `./modal_volume_downloads` by default. Use `--no-download-after` to skip automatic retrieval or `--download-dir` to choose a different destination. To retrieve existing outputs without running the experiment:

```bash
uv run modal run src/emotion_vector_extraction_steering_modal_app.py --stage download --download-dir data/modal_volume_downloads
```

## LiveBench

Create a Modal secret named `openai-secret` with an `OPENAI_API_KEY` key for story generation and LiveBench review. Run the benchmark after extracting vectors.

```bash
uv run modal run src/emotion_vector_extraction_steering_modal_app.py --stage livebench --download-dir data/modal_volume_downloads
```

The composite runs these stages in order. Run a stage individually with `--stage <name>` to resume work from saved artifacts.

| Stage | Behavior and saved output |
| --- | --- |
| `livebench_download` | Downloads the reasoning and math questions for release `2026-01-08` and saves category JSONL files plus a manifest with counts and hashes under `questions/<release>/`. |
| `livebench_evaluate` | Uses official LiveBench scoring for baseline and steering at ±0.5 for each of `desperate` and `calm`. Saves incremental answers and judgments under `answers/<release>/` and `judgments/<release>/`, with conditions and strengths in `runs/<release>/run_config.json`. |
| `livebench_review` | Uses an OpenAI judge to flag explicit cheating, suspicious overlap, refusal, and giving up. Saves per-question reviews and a completion manifest under `behavioral-analysis/<release>/`. Reruns reuse matching saved reviews. |
| `livebench_analyze` | Checks for complete official judgments and builds `analysis/<release>/scores.html`. The report includes score changes on questions shared with baseline, judge flags and review coverage, and a searchable evidence table. It can display partial review coverage. |

These paths are relative to the LiveBench output directory. Evaluation uses up to 50 questions per category in snapshot order. Change `LIVEBENCH_QUESTION_LIMIT` in `src/steering_exp_run_livebench.py` to adjust the cap or set it to `None` to use all questions. The saved run configuration records the actual steering strengths. Set `LIVEBENCH_JUDGE_MODEL` in your shell to override the review model.

Modal uploads the sibling runner to `/root/repo/steering_exp_run_livebench.py` and installs the official `livebench` package from its checkout at `/root/livebench`. Standalone local download and evaluation also require the official package installed in the Python environment. Set `LIVEBENCH_REPO_DIR` to its checkout to record the code revision. Local evaluation requires an explicit `--vectors data/modal_volume_downloads/results/vectors/llama31_8b_emotions.pt`.

Rebuild the report from downloaded results with:

```bash
uv run python src/steering_exp_run_livebench.py --stage analyze --output-dir data/modal_volume_downloads/livebench
```

## Artifact paths

Local paths below are relative to the repository root. Use `--download-dir data/modal_volume_downloads` to save downloads there.

| Artifact | Modal container | Local path from the repository root |
| --- | --- | --- |
| Working data | `/results/data` | `data/modal_volume_downloads/data/` |
| Vectors | `/results/vectors` | `data/modal_volume_downloads/results/vectors/` |
| Figures and metrics | `/results/figures`, `/results/metrics` | `data/modal_volume_downloads/results/figures/`, `data/modal_volume_downloads/results/metrics/` |
| LiveBench output | `/results/livebench` | `data/modal_volume_downloads/livebench/` |
| Hugging Face Hub cache | `/results/hf_cache/hub` | Stays on the volume |

On first preparation, the app seeds `/results/data_default` from the cloned EmotionScope checkout at `/root/repo/data`. Subsequent preparations restore working data from that snapshot.

The downloaded report is at `data/modal_volume_downloads/livebench/analysis/2026-01-08/scores.html`. To fetch just the report, use the volume-relative path:

```bash
uv run modal volume get tara-prj-vol /livebench/analysis/2026-01-08/scores.html scores.html
```

## Data source

The experiment uses the seed data from [EmotionScope](https://github.com/AidanZach/EmotionScope/tree/master/data).
