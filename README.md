# EmotionScope experiment on Modal

`modal_app.py` generates 100 stories for each of 20 core emotions, builds the emotion corpus, and extracts and validates steering vectors. Run the commands below from the repository root.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run `uv sync`.
2. Authenticate your Modal account with `uv run modal setup`.
3. Request access to [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) on Hugging Face. In your Modal workspace, create a secret named `huggingface-secret` with an `HF_TOKEN` key containing a token with read access to that model.

## Run the experiment

```bash
uv run modal run modal_app.py --stage all
```

`all` runs `prepare → generate → ingest → verify → extract → validate`. It starts by restoring the working dataset from its snapshot and clearing previous generated stories, vectors, figures, and metrics in the `tara-prj-vol` Modal Volume. Download any results you want to keep before rerunning it. The first GPU stage checks the model cache and downloads the weights if needed.

Run individual stages or supply a comma-separated list to run them in order. Each stage checks its prerequisites, and a failure stops the sequence. For example, after a successful `prepare`:

```bash
uv run modal run modal_app.py --stage generate,ingest,verify --no-download-after
uv run modal run modal_app.py --stage extract,validate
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

The model and dtype default to `meta-llama/Llama-3.1-8B-Instruct` and `bfloat16`. See `uv run modal run modal_app.py --help` for all options.

## Download results

Successful stage runs download the working data and the vectors, figures, and metrics directories to `./modal_volume_downloads` by default. Use `--no-download-after` to skip automatic retrieval or `--download-dir` to choose a different destination. To retrieve existing outputs without running the experiment:

```bash
uv run modal run modal_app.py --stage download --download-dir ./modal_volume_downloads
```

## Data source

The experiment uses the seed data from [EmotionScope](https://github.com/AidanZach/EmotionScope/tree/master/data).
