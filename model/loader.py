import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from config import Qwen3Config
from qwen3 import Qwen3

MODEL_ID = "Qwen/Qwen3-0.6B"
CACHE = Path(__file__).resolve().parents[1] / ".cache" / "huggingface" / "hub"


def download(model_id=MODEL_ID):
    # returns the checkpoint folder; files already in the cache are reused
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.safetensors", "*.txt"]
    return Path(snapshot_download(model_id, cache_dir=CACHE, allow_patterns=patterns))


def load_eos_ids(path):
    # generation_config.json lists every stop token; config.json only the chat one
    eos = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
    return frozenset(eos if isinstance(eos, list) else [eos])


def read_weights(path):
    # returns {checkpoint name: array}, from one file or from several shards
    index = path / "model.safetensors.index.json"
    if not index.exists():
        return mx.load(str(path / "model.safetensors"))

    weights = {}
    weight_map = json.loads(index.read_text())["weight_map"]
    for shard in sorted(set(weight_map.values())):
        weights.update(mx.load(str(path / shard)))
    return weights


def load_qwen3(path, dtype=None) -> Qwen3:
    # dtype: None uses the config's dtype (bf16, same as the stored weights);
    # pass mx.float32 to compare against a reference
    path = Path(path)
    cfg = Qwen3Config.from_path(path)
    dtype = dtype or cfg.dtype

    model = Qwen3.from_config(cfg)
    params = dict(tree_flatten(model.parameters()))
    loaded = {}

    for name, w in read_weights(path).items():
        param_name = name.removeprefix("model.")

        if param_name == "lm_head.weight" and cfg.tie_word_embeddings:
            continue  # tied: same values as embed_tokens

        if param_name not in params:
            raise KeyError(f"{name} is not part of our model")

        if w.shape != params[param_name].shape:
            raise ValueError(
                f"{name}: model {params[param_name].shape} vs checkpoint {w.shape}"
            )
        loaded[param_name] = w.astype(dtype)

    missing = set(params) - set(loaded)
    if missing:
        raise KeyError(f"not in checkpoint: {sorted(missing)}")

    model.load_weights(list(loaded.items()), strict=True)
    mx.eval(model.parameters())  # MLX is lazy: read the weights now, not on first use
    return model
