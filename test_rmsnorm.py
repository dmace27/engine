import mlx.core as mx
from rmsnorm import RMSNorm

HIDDEN = 1024
EPS = 1e-6

norm = RMSNorm(HIDDEN, eps=EPS)
norm.weight = mx.random.normal((HIDDEN,))  # non-trivial scale

for shape in [(1, 1, HIDDEN), (2, 7, HIDDEN)]:
    x = mx.random.normal(shape)

    mine = norm(x)
    reference = mx.fast.rms_norm(x, norm.weight, EPS)

    assert mine.shape == x.shape, "shape changed"
    max_err = mx.max(mx.abs(mine - reference)).item()
    print(shape, "max abs error:", max_err)
    assert max_err < 1e-5, "does not match reference"

# bf16 input should come back as bf16
x16 = mx.random.normal((1, 1, HIDDEN)).astype(mx.bfloat16)
assert norm(x16).dtype == mx.bfloat16, "dtype changed"

print("RMSNorm matches reference")
