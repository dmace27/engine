import mlx.core as mx


def rope(x: mx.array, rope_theta: float, offset: int = 0) -> mx.array:

    batch, heads, seq_len, head_dim = x.shape
    half = x.shape[-1] // 2


def rope_tables(head_dim, base=1_000_000, context_len=4096):
    theta = 0
