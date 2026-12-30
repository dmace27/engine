import json
from dataclasses import dataclass, fields
from pathlib import Path

import mlx.core as mx


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    eos_token_id: int
    # read from config.json's "torch_dtype" key; stored as the MLX dtype
    dtype: mx.Dtype

    @classmethod
    def from_json(cls, text):
        # text: the contents of config.json. A missing key raises KeyError.
        obj = json.loads(text)
        kwargs = {f.name: obj[f.name] for f in fields(cls) if f.name != "dtype"}
        kwargs["dtype"] = getattr(mx, obj["torch_dtype"])
        return cls(**kwargs)

    @classmethod
    def from_path(cls, path):
        # path: the checkpoint folder
        return cls.from_json((Path(path) / "config.json").read_text())
