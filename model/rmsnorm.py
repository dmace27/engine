import mlx.core as mx
import mlx.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        # compute in float32 for stability, then return to the input type
        x_32 = x.astype(mx.float32)
        rms = mx.rsqrt(mx.mean(x_32 * x_32, axis=-1, keepdims=True) + self.eps)
        return (self.weight * (x_32 * rms).astype(x.dtype)).astype(x.dtype)
