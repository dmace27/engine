import mlx.core as mx
import mlx.nn as nn
from block import Block
from rmsnorm import RMSNorm
from rope import rope_tables


class Qwen3(nn.Module):
    def __init__(
        self,
        vocab_size,
        hidden_size,
        head_dim,
        num_q_heads,
        num_kv_heads,
        intermediate_size,
        num_layers,
        rope_theta,
        rms_norm_eps,
    ):
        super().__init__()
        # embed_tokens: nn.Embedding(vocab_size, hidden_size)
        # layers: a list of num_layers Blocks
        # norm: RMSNorm(hidden_size)
        # No lm_head layer. The checkpoint has no lm_head weight because it's tied.
        # sin, cos are built in __call__: arrays stored on the module would count as weights

        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)

        self.layers = [
            Block(
                hidden_size,
                head_dim,
                num_q_heads,
                num_kv_heads,
                intermediate_size,
            )
            for i in range(num_layers)
        ]

        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.head_dim = head_dim
        self.rope_theta = rope_theta

    def __call__(self, x, offset=0):
        # tokens: (batch, seq) integer token IDs
        # returns logits: (batch, seq, vocab_size)

        batch, tokens = x.shape

        x = self.embed_tokens(x)
        mask = mx.triu(mx.ones((tokens, tokens)), k=1).astype(mx.bool_)

        sin, cos = rope_tables(
            self.head_dim, base=self.rope_theta, context_len=offset + tokens
        )

        for block in self.layers:
            x = block(x, mask, sin, cos, offset)

        x = self.norm(x)

        logits = self.embed_tokens.as_linear(x)
        return logits
