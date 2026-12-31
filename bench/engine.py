# engine registry: the one place to touch when adding an engine to the benchmarks
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from bench.types import Engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))  # model files import each other by bare name

DTYPES = {"bf16": "bfloat16", "fp32": "float32"}


@dataclass(frozen=True)
class EngineSpec:
    make: Callable[..., Engine]  # make(dtype, **engine_args)
    description: str


def make_static(dtype, **engine_args):
    from engines.static_batch import StaticBatching
    from loader import download, load_eos_ids, load_qwen3

    path = download()
    model = load_qwen3(path, dtype=dtype)
    return StaticBatching(model, load_eos_ids(path), **engine_args)


def make_mlx_lm(dtype, **engine_args):
    from engines.mlx_lm_reference import MLXLMReference
    from loader import download, load_eos_ids
    from mlx_lm.utils import load_model

    path = download()
    model, _ = load_model(path)
    model.set_dtype(dtype)
    return MLXLMReference(model, load_eos_ids(path), **engine_args)


ENGINES = {
    "static": EngineSpec(
        make_static, "our Qwen3-0.6B, static batches of 8, right-padded, no KV cache"
    ),
    "mlx_lm": EngineSpec(
        make_mlx_lm,
        "REFERENCE: mlx_lm's own Qwen3 + BatchGenerator (KV cache, continuous batching "
        "up to 32, fused attention kernels, overlapped steps)",
    ),
}


def parse_engine_arg(text):
    # "n_batch=16" -> ("n_batch", 16)
    key, eq, value = text.partition("=")
    if not eq:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def make(name, dtype="bf16", engine_args=None) -> Engine:
    import mlx.core as mx

    return ENGINES[name].make(getattr(mx, DTYPES[dtype]), **(engine_args or {}))
