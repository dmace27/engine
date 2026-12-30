import mlx.nn as nn
from rmsnorm import RMSNorm
from attention import GroupQueryAttention
from mlp import MLP


class Block(nn.Module):
    def __init__(
        self,
        hidden_size,
        head_dim,
        num_q_heads,
        num_kv_heads,
        intermediate_size,
        eps=1e-6,
    ):
        super().__init__()

        self.input_layernorm = RMSNorm(hidden_size, eps=eps)
        self.self_attn = GroupQueryAttention(
            hidden_size, head_dim, num_q_heads, num_kv_heads, eps
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=eps)
        self.mlp = MLP(hidden_size, intermediate_size)

    def __call__(self, x, mask, sin, cos, offset=0):
        # x: (batch, seq, hidden_size) in and out
        # mask: (seq, seq) boolean, True = hidden
        # sin, cos: the full RoPE tables; attention slices them by offset

        attn_out = self.self_attn(self.input_layernorm(x), mask, sin, cos, offset)
        x = x + attn_out

        mlp_out = self.mlp(self.post_attention_layernorm(x))
        x = x + mlp_out

        return x
