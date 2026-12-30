import mlx.core as mx
import mlx.nn as nn
from rmsnorm import RMSNorm
from attention import GroupQueryAttention
from forward import FeedForward


class Block(nn.Module):
    def __init__(
        self, hidden_size, head_dim, num_q_heads, num_kv_heads, intermediate_size
    ):
        super().__init__()

        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = GroupQueryAttention(
            hidden_size, head_dim, num_q_heads, num_kv_heads
        )
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.mlp = FeedForward(hidden_size, intermediate_size)

    def __call__(self, x, mask, sin, cos, offset=0):
        # x: (batch, seq, hidden_size) in and out
        # mask: (seq, seq) boolean, True = hidden
        # sin, cos: the full RoPE tables; attention slices them by offset

        attn_out = self.self_attn(self.input_layernorm(x), mask, sin, cos, offset)
        x = x + attn_out

        mlp_out = self.mlp(self.post_attention_layernorm(x))
        x = x + mlp_out

        return x
