import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

import json
import tempfile

import mlx.core as mx
from mlx.utils import tree_flatten
from config import Qwen3Config
from loader import download, load_qwen3, read_weights
from qwen3 import Qwen3

# real checkpoint: load_qwen3 raises on unknown, missing or misshapen weights
path = download()
model = load_qwen3(path)
params = dict(tree_flatten(model.parameters()))
stored = read_weights(path)
stored.pop("lm_head.weight", None)  # tied, so skipped by the loader
assert len(params) == len(stored)
for name, w in stored.items():
    p = params[name.removeprefix("model.")]
    assert p.dtype == mx.bfloat16, f"{name} is not bf16"
    assert mx.array_equal(p, w).item(), f"{name} has different values"
print("real checkpoint:", len(params), "weights match")

# the failure cases use a tiny made-up checkpoint
TINY = {
    "vocab_size": 10,
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000,
    "max_position_embeddings": 32,
    "tie_word_embeddings": True,
    "eos_token_id": 9,
    "torch_dtype": "bfloat16",
}
tiny = Qwen3.from_config(Qwen3Config.from_json(json.dumps(TINY)))
good = {f"model.{k}": v for k, v in tree_flatten(tiny.parameters())}


def save_and_load(shards):
    # shards: a list of {name: array}; more than one also writes an index file
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "config.json").write_text(json.dumps(TINY))
        if len(shards) == 1:
            mx.save_safetensors(str(folder / "model.safetensors"), shards[0])
        else:
            weight_map = {}
            for i, shard in enumerate(shards):
                file = f"model-{i}.safetensors"
                mx.save_safetensors(str(folder / file), shard)
                weight_map.update({name: file for name in shard})
            index = folder / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": weight_map}))
        return load_qwen3(folder)


def expect(error, text, weights):
    try:
        save_and_load([weights])
    except error as e:
        assert text in str(e), f"wrong message: {e}"
    else:
        raise AssertionError(f"loader accepted a bad checkpoint: {text}")


norm = "model.norm.weight"
save_and_load([good])
save_and_load([{norm: good[norm]}, {k: v for k, v in good.items() if k != norm}])
expect(KeyError, "not part of our model", good | {"model.extra": mx.ones((2,))})
expect(KeyError, "not in checkpoint", {k: v for k, v in good.items() if k != norm})
expect(ValueError, norm, good | {norm: mx.ones((9,))})

print("PASS loader")
