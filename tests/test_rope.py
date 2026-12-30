import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

import mlx.core as mx
import mlx.nn as nn
from rope import rope, rope_tables

HEAD_DIM = 128
BASE = 1_000_000

mx.set_default_device(mx.cpu)
mx.random.seed(0)

x = mx.random.normal((2, 4, 7, HEAD_DIM))  # (batch, heads, seq, head_dim)
reference = nn.RoPE(HEAD_DIM, traditional=False, base=BASE)

for offset in [0, 5, 100]:
    sin, cos = rope_tables(HEAD_DIM, base=BASE, context_len=offset + 7)
    max_err = mx.abs(rope(x, sin, cos, offset) - reference(x, offset=offset)).max()
    print("offset", offset, "max abs error:", max_err.item())
    assert max_err.item() < 1e-4, "does not match reference"

# bf16 input should come back as bf16
assert rope(x.astype(mx.bfloat16), sin, cos).dtype == mx.bfloat16, "dtype changed"

print("PASS rope")
