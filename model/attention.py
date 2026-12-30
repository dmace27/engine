import mlx.core as mx
import mlx.nn as nn
from rmsnorm import RMSNorm
from rope import rope


class GroupQueryAttention(nn.Module):
    def __init__(self, hidden_size, head_dim, num_q_heads, num_kv_heads, eps=1e-6):
        super().__init__()

        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.groups = num_q_heads // num_kv_heads
        self.out_dim = num_q_heads * head_dim

        self.q_proj = nn.Linear(hidden_size, self.out_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.out_dim, hidden_size, bias=False)

        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)

    def __call__(self, x, mask, sin, cos, offset=0):

        batch, tokens, _ = x.shape  # x: (batch, seq, hidden_size)

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q_head = q.reshape(batch, tokens, self.num_q_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        k_head = k.reshape(batch, tokens, self.num_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        v_head = v.reshape(batch, tokens, self.num_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )

        q_norm = self.q_norm(q_head)
        k_norm = self.k_norm(k_head)

        q_rope = rope(q_norm, sin, cos, offset)
        k_rope = rope(k_norm, sin, cos, offset)

        k_expanded = mx.repeat(k_rope, self.groups, axis=1)
        v_expanded = mx.repeat(v_head, self.groups, axis=1)

        # compute scores in float32 for precision, then return to the input type
        q_32 = q_rope.astype(mx.float32)
        k_32 = k_expanded.astype(mx.float32)
        att = q_32 @ k_32.transpose(0, 1, 3, 2)
        att_masked = mx.where(mask, -mx.inf, att)
        scores = att_masked / self.head_dim**0.5
        att_weights = mx.softmax(scores, axis=-1).astype(x.dtype)

        final = (
            (att_weights @ v_expanded)
            .transpose(0, 2, 1, 3)
            .reshape(batch, tokens, self.out_dim)
        )

        return self.o_proj(final)
