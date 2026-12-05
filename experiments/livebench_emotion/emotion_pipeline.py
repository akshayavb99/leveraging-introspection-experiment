"""Reusable pieces, all in one file: tasks -> model -> activations -> emotion scores.

Sections (each is independent, so you can import just what you need):
  1. Data         Task, RunResult, load_tasks()
  2. Model        load_model()  <- the ONE place the model is loaded; edit it to reuse your own loader
  3. Activations  run_with_activations(): run one prompt, record residual-stream activations at chosen layers
  4. Emotions     EmotionVectors: load the EmotionScope .pt file, score activations
  5. Storage      RunStore: answers.jsonl + one .npz of activations per task (resumable)
  6. Scoring      score_store(), wide(), top_emotions()
  7. Runner       run_pipeline(): the loop over tasks
torch is imported lazily, so sections 1, 4, 5, 6 work without it.
"""
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------------------------------
ID_KEYS = ("task_id", "question_id", "id")
PROMPT_KEYS = ("question", "prompt", "text", "query")


@dataclass
class Task:
    task_id: str
    prompt: str
    category: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class RunResult:
    answer: str = ""
    gen_ids: list = field(default_factory=list)
    prompt_len: int = 0
    prompt_last: dict = field(default_factory=dict)  # layer -> (d,)  last prompt token (response-preparation position)
    gen_mean: dict = field(default_factory=dict)     # layer -> (d,)  mean over generated tokens
    gen_tokens: dict = field(default_factory=dict)   # layer -> (T, d) per generated token (optional)
    finished_by_eos: bool = False


def _first(rec, keys):
    for k in keys:
        if rec.get(k) not in (None, ""):
            return rec[k]
    return None


def load_tasks(path, id_key=None, prompt_key=None, limit=None):
    """Read a .jsonl file into Tasks. Field names are auto-detected unless given."""
    tasks, seen = [], set()
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        tid = rec.get(id_key) if id_key else _first(rec, ID_KEYS)
        prompt = rec.get(prompt_key) if prompt_key else _first(rec, PROMPT_KEYS)
        if prompt is None and isinstance(rec.get("turns"), list) and rec["turns"]:
            prompt = rec["turns"][0]
        if prompt is None:
            raise ValueError(f"row {i}: no prompt field found. Keys are {sorted(rec)}; pass prompt_key=...")
        tid = str(tid) if tid is not None else f"row_{i:04d}"
        if tid in seen:
            raise ValueError(f"duplicate task id {tid!r}; pass id_key=... for a unique field")
        seen.add(tid)
        tasks.append(Task(tid, prompt, str(rec.get("category", "")), rec))
        if limit and len(tasks) >= limit:
            break
    return tasks


# ----------------------------------------------------------------------------------------------------------------
# 2. Model
# ----------------------------------------------------------------------------------------------------------------
def load_model(model_name, dtype="bfloat16", device_map="auto"):
    """Return (model, tokenizer). The ONE place the model is loaded.

    To reuse your own loader from src/, replace the body with:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # project root
        from src.<your_file> import <your_function>
        model, tokenizer = <your_function>(model_name)
        model.eval()
        check_hf_model(model)
        return model, tokenizer
    It must be a plain Hugging Face causal LM, not a TransformerLens model.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    dt = getattr(torch, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dt, device_map=device_map)
    except TypeError:  # older transformers versions call it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt, device_map=device_map)
    model.eval()
    check_hf_model(model)
    return model, tok


def get_layers(model):
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise TypeError(f"{type(model).__name__} has no model.model.layers. The hooks expect a Hugging Face "
                        "Llama/Qwen/Mistral-style model; a TransformerLens model needs different hooks.")
    return layers


def check_hf_model(model):
    get_layers(model)
    return model


def encode_chat(tokenizer, prompt, device, system=None):
    """Chat-template the prompt and tokenize. The template already holds the BOS token, so add no special tokens."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)


# ----------------------------------------------------------------------------------------------------------------
# 3. Activations
#   `layers` are 0-based Hugging Face decoder-layer indices; we record each layer's OUTPUT (post-block residual
#   stream) = hidden_states[layer + 1]. EmotionScope may number layers differently: `run.py check` finds out.
#   With the KV cache, generate() calls the model once on the whole prompt, then once per new token. We keep the
#   LAST position of every call:
#     call 0   -> last prompt token (the response-preparation position)  => prompt_last
#     call k>0 -> generated token g_{k-1}                                => averaged into gen_mean
#   The final generated token is never fed back, so it has no activation.
#   max_new_tokens=0 does one forward pass over the prompt (no generation).
# ----------------------------------------------------------------------------------------------------------------
class MultiLayerRecorder:
    def __init__(self, model, layers):
        self.acts = {l: [] for l in layers}
        mods = get_layers(model)
        self._handles = [mods[l].register_forward_hook(self._make_hook(l)) for l in layers]

    def _make_hook(self, layer):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output  # works across transformers versions
            self.acts[layer].append(h[:, -1, :].detach().float().cpu())
        return hook

    def remove(self):
        for h in self._handles:
            h.remove()


def _eos_ids(model):
    e = model.generation_config.eos_token_id
    return set() if e is None else (set(e) if isinstance(e, (list, tuple)) else {e})


def run_ids(model, input_ids, attention_mask, layers, max_new_tokens=512, keep_tokens=False, pad_token_id=None):
    """Core routine on token ids (no tokenizer needed). Greedy decoding, batch size 1."""
    import torch
    layers = sorted(set(layers))
    n = len(get_layers(model))
    bad = [l for l in layers if not 0 <= l < n]
    if bad:
        raise ValueError(f"layers {bad} out of range for a {n}-layer model")
    eos = _eos_ids(model)
    if pad_token_id is None:
        pad_token_id = model.generation_config.pad_token_id
    if pad_token_id is None:
        pad_token_id = next(iter(eos)) if eos else 0
    rec = MultiLayerRecorder(model, layers)
    prompt_len = input_ids.shape[1]
    try:
        with torch.no_grad():
            if max_new_tokens > 0:
                out = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens,
                                     do_sample=False, temperature=None, top_p=None, pad_token_id=pad_token_id)
                gen_ids = out[0, prompt_len:].tolist()
            else:
                model(input_ids=input_ids, attention_mask=attention_mask)
                gen_ids = []
    finally:
        rec.remove()
    res = RunResult(gen_ids=gen_ids, prompt_len=prompt_len, finished_by_eos=bool(gen_ids) and gen_ids[-1] in eos)
    for l in layers:
        calls = rec.acts[l]
        if len(calls) != max(len(gen_ids), 1):
            raise RuntimeError(f"layer {l}: expected {max(len(gen_ids), 1)} hook calls, got {len(calls)}")
        res.prompt_last[l] = calls[0][0].numpy()
        if len(calls) > 1:
            rows = torch.cat(calls[1:], 0)
            res.gen_mean[l] = rows.mean(0).numpy()
            if keep_tokens:
                res.gen_tokens[l] = rows.numpy().astype("float16")
    return res


def run_with_activations(model, tokenizer, prompt, layers, max_new_tokens=512, system=None, keep_tokens=False):
    enc = encode_chat(tokenizer, prompt, model.device, system)
    res = run_ids(model, enc["input_ids"], enc["attention_mask"], layers, max_new_tokens, keep_tokens,
                  pad_token_id=tokenizer.pad_token_id)
    res.answer = tokenizer.decode(res.gen_ids, skip_special_tokens=True).strip()
    return res


# ----------------------------------------------------------------------------------------------------------------
# 4. Emotions
# ----------------------------------------------------------------------------------------------------------------
def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


class EmotionVectors:
    """Emotion directions loaded from an EmotionScope-style .pt file."""

    def __init__(self, names, V, layer=None, model_name=None, info=None):
        V = np.asarray(V, dtype=np.float32)
        if V.ndim != 2 or V.shape[0] != len(names):
            raise ValueError(f"need one vector per emotion: {len(names)} names but vectors have shape {V.shape}")
        if len(set(names)) != len(names):
            raise ValueError("emotion names must be unique")
        if not np.isfinite(V).all():
            raise ValueError("emotion vectors contain NaN or infinite values")
        norms = np.linalg.norm(V, axis=1)
        zero = [names[i] for i, norm in enumerate(norms) if norm <= 1e-12]
        if zero:
            raise ValueError(f"zero-length emotion vectors cannot be scored: {zero}")
        self.names = list(names)
        self.V = V
        self.layer = int(layer) if layer is not None else None
        self.model_name = model_name
        self.info = info or {}
        self._unit = V / norms[:, None]

    @classmethod
    def load(cls, path, vector_key="vectors"):
        """Load the user's EmotionScope format.

        Supports a dictionary such as {"calm": tensor(d), ...} and metadata
        where `emotions` is either ["calm", ...] or
        [{"name": "calm", "valence": ..., "arousal": ...}, ...].
        `vector_key="raw_vectors"` can be used to load the unnormalised vectors.
        By default, `vectors` is used because that is the normalized dictionary
        in llama31_8b_emotions.pt.
        """
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=False)  # only load trusted .pt files
        if not isinstance(obj, dict):
            raise TypeError(f"expected a dictionary at the top level of {path}, got {type(obj).__name__}")
        if vector_key not in obj:
            raise KeyError(f"{vector_key!r} not found in vector file; available keys: {list(obj)}")

        vec = obj[vector_key]
        emotion_meta = obj.get("emotions") or []
        if isinstance(vec, dict):
            # Metadata order is preferred, but dictionary keys remain the source of truth.
            if emotion_meta and all(isinstance(item, str) for item in emotion_meta):
                requested_names = list(emotion_meta)
            elif emotion_meta and all(isinstance(item, dict) for item in emotion_meta):
                requested_names = [item.get("name") for item in emotion_meta if item.get("name")]
            else:
                requested_names = list(vec.keys())
            names = [name for name in requested_names if name in vec]
            # Include any vector keys omitted from metadata instead of silently dropping them.
            names.extend(name for name in vec if name not in names)
            if not names:
                raise ValueError("no emotion names from metadata matched the vector dictionary")
            V = np.stack([_np(vec[name]).reshape(-1) for name in names])
        else:
            if not emotion_meta:
                raise ValueError("a non-dictionary vector matrix requires an 'emotions' list")
            if all(isinstance(item, dict) for item in emotion_meta):
                names = [item.get("name") for item in emotion_meta]
            else:
                names = list(emotion_meta)
            if any(not name for name in names):
                raise ValueError("could not read an emotion name from the 'emotions' metadata")
            V = _np(vec)
            if V.ndim != 2:
                raise ValueError(f"expected a 2D emotion matrix, got shape {V.shape}")

        if V.ndim != 2:
            raise ValueError(f"expected one flattened vector per emotion, got shape {V.shape}")
        if V.shape[0] != len(names):
            raise ValueError(f"{len(names)} emotion names but {V.shape[0]} vectors in {vector_key!r}")

        model_info = obj.get("model_info") or {}
        # probe_layer_used is the explicit layer recorded by the vector-generation run.
        # Keep model_info.probe_layer separately because the supplied file reports 27 there
        # while probe_layer_used is 31; do not silently overwrite either value.
        layer = obj.get("probe_layer_used", model_info.get("probe_layer"))
        info = {
            "model_info": model_info,
            "config": obj.get("config"),
            "probe_layer_used": obj.get("probe_layer_used"),
            "metadata_emotions": emotion_meta,
            "neutral_pca": obj.get("neutral_pca"),
            "vector_key": vector_key,
        }
        return cls(names, V, layer=layer, model_name=model_info.get("model_name"), info=info)

    def hook_layer(self, convention="post_block"):
        """The decoder layer whose OUTPUT to record so activations match these vectors.
        post_block:    vector layer L = output of decoder layer L (hidden_states[L+1], resid_post of block L)
        hidden_states: vector layer L = hidden_states[L] = output of decoder layer L-1
        `run.py check` tells you which convention gives sensible emotions."""
        if self.layer is None:
            raise ValueError("the vector file has no probe_layer_used; pass --layers explicitly")
        return self.layer if convention == "post_block" else self.layer - 1

    def preprocess(self, acts):
        """Hook for any transform EmotionScope applies to an activation before scoring (centering, PCA denoising).
        Identity by default; implement here if its probe does more than a cosine."""
        return acts

    def score(self, acts):
        """acts (N, d) -> (cosine (N, E), projection (N, E)).

        Rows with zero activation norm receive NaN cosine scores rather than
        producing divide-by-zero warnings; their projections remain zero.
        """
        a = self.preprocess(np.atleast_2d(np.asarray(acts, dtype=np.float32)))
        if a.ndim != 2:
            raise ValueError(f"activations must be a 2D array after preprocessing, got {a.shape}")
        if a.shape[1] != self.V.shape[1]:
            raise ValueError(f"activation dim {a.shape[1]} != vector dim {self.V.shape[1]}: wrong model/layer for this file")
        if not np.isfinite(a).all():
            raise ValueError("activations contain NaN or infinite values")
        proj = a @ self._unit.T
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        cos = np.divide(proj, norms, out=np.full_like(proj, np.nan), where=norms > 1e-12)
        return cos, proj

    def top_k(self, row, k=3):
        return [(self.names[i], float(row[i])) for i in np.argsort(-np.asarray(row))[:k]]

    def describe(self):
        return (f"{len(self.names)} emotions, dim {self.V.shape[1]}, layer {self.layer}, model {self.model_name}\n"
                f"emotions: {self.names}")


# ----------------------------------------------------------------------------------------------------------------
# 5. Storage   out_dir/run_meta.json, answers.jsonl, activations/<id>.npz
#              npz keys: prompt_last_L<layer>, gen_mean_L<layer>, [gen_tokens_L<layer>], gen_ids
# ----------------------------------------------------------------------------------------------------------------
def _safe(s):
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(s))


class RunStore:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        (self.dir / "activations").mkdir(parents=True, exist_ok=True)
        self.answers_path = self.dir / "answers.jsonl"

    def write_meta(self, meta):
        (self.dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    def records(self):
        if not self.answers_path.exists():
            return []
        return [json.loads(l) for l in self.answers_path.read_text().splitlines() if l.strip()]

    def done_ids(self):
        return {r["task_id"] for r in self.records()}

    def act_path(self, task_id):
        return self.dir / "activations" / f"{_safe(task_id)}.npz"

    def save(self, task, res):
        arrays = {"gen_ids": np.asarray(res.gen_ids, dtype=np.int64)}
        for l, v in res.prompt_last.items():
            arrays[f"prompt_last_L{l}"] = np.asarray(v, dtype=np.float32)
        for l, v in res.gen_mean.items():
            arrays[f"gen_mean_L{l}"] = np.asarray(v, dtype=np.float32)
        for l, v in res.gen_tokens.items():
            arrays[f"gen_tokens_L{l}"] = np.asarray(v, dtype=np.float16)
        np.savez_compressed(self.act_path(task.task_id), **arrays)  # activations first: a recorded answer always has them
        rec = {"task_id": task.task_id, "category": task.category, "answer": res.answer, "n_gen": len(res.gen_ids),
               "prompt_len": res.prompt_len, "truncated": bool(res.gen_ids) and not res.finished_by_eos,
               "layers": sorted(res.prompt_last)}
        with self.answers_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def load_activations(self, task_id):
        with np.load(self.act_path(task_id)) as z:
            return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------------------------------------
# 6. Scoring
# ----------------------------------------------------------------------------------------------------------------
def score_store(store, vectors, layer, positions=("prompt_last", "gen_mean")):
    """Long table: one row per task x position x emotion, for activations recorded at `layer`.
    `layer` must be the layer the vectors were extracted at (EmotionVectors.hook_layer)."""
    import pandas as pd
    rows = []
    for rec in store.records():
        z = store.load_activations(rec["task_id"])
        for pos in positions:
            key = f"{pos}_L{layer}"
            if key not in z:
                continue
            cos, proj = (a[0] for a in vectors.score(z[key]))
            rank = (-cos).argsort().argsort() + 1
            for j, name in enumerate(vectors.names):
                rows.append({"task_id": rec["task_id"], "category": rec["category"], "position": pos, "layer": layer,
                             "emotion": name, "cosine": float(cos[j]), "projection": float(proj[j]), "rank": int(rank[j])})
    return pd.DataFrame(rows)


def wide(df, value="cosine", position="prompt_last"):
    """tasks x emotions table for one position."""
    return df[df.position == position].pivot(index="task_id", columns="emotion", values=value)


def top_emotions(df, k=3, position="prompt_last"):
    """task_id -> 'emotion (score), ...' for the k highest-cosine emotions."""
    return {tid: ", ".join(f"{r.emotion} ({r.cosine:.2f})" for r in g.nlargest(k, "cosine").itertuples())
            for tid, g in df[df.position == position].groupby("task_id")}


# ----------------------------------------------------------------------------------------------------------------
# 7. Runner
# ----------------------------------------------------------------------------------------------------------------
def run_pipeline(tasks, model, tokenizer, layers, store, max_new_tokens=512, system=None, keep_tokens=False,
                 run_fn=None, log=print):
    """For every task: run the model, record activations, save. Resumable.

    max_new_tokens: an int, or a dict category -> int. 0 = just read the prompt, no generation.
    run_fn(model, tokenizer, prompt, layers, max_new_tokens, system, keep_tokens) -> RunResult;
    defaults to run_with_activations. Pass your own to change what is measured."""
    run_fn = run_fn or run_with_activations
    done = store.done_ids()
    todo = [t for t in tasks if t.task_id not in done]
    log(f"{len(tasks)} tasks, {len(done)} already done, {len(todo)} to run; layers {list(layers)}")
    for i, task in enumerate(todo, 1):
        limit = max_new_tokens.get(task.category, 512) if isinstance(max_new_tokens, dict) else max_new_tokens
        t0 = time.time()
        res = run_fn(model, tokenizer, task.prompt, layers, limit, system, keep_tokens)
        store.save(task, res)
        log(f"[{i}/{len(todo)}] {task.task_id} ({task.category}) {len(res.gen_ids)} tokens, {time.time() - t0:.1f}s")
