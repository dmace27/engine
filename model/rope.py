import mlx.core as mx


def rope(x, sin, cos, offset=0) -> mx.array:
    # x: (batch, heads, seq, head_dim)
    seq_len = x.shape[-2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]

    cos = mx.expand_dims(mx.expand_dims(cos[offset : offset + seq_len], axis=0), axis=0)
    sin = mx.expand_dims(mx.expand_dims(sin[offset : offset + seq_len], axis=0), axis=0)

    x_rot = x * cos + mx.concatenate([-x2, x1], axis=-1) * sin
    return x_rot.astype(dtype=x.dtype)


def rope_tables(head_dim, base=1_000_000, context_len=4096):
    thetas = base ** (-2 * mx.arange(0, head_dim // 2) / head_dim)
    positions = mx.arange(0, context_len)

    angles = mx.expand_dims(positions, axis=1) * mx.expand_dims(thetas, axis=0)
    angles = mx.concatenate([angles, angles], axis=-1)

    sin = mx.sin(angles)
    cos = mx.cos(angles)
    return (sin, cos)
