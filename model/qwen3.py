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
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = [
            Block(
                hidden_size,
                head_dim,
                num_q_heads,
                num_kv_heads,
                intermediate_size,
                eps=rms_norm_eps,
            )
            for _ in range(num_layers)
        ]

        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.head_dim = head_dim
        self.rope_theta = rope_theta

    def __call__(self, x, offset=0):
        tokens = x.shape[1]  # x: (batch, seq) token ids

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

    @classmethod
    def from_config(cls, cfg):
        if not cfg.tie_word_embeddings:
            raise ValueError("this model only supports a tied output head")

        model = cls(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            head_dim=cfg.head_dim,
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            intermediate_size=cfg.intermediate_size,
            num_layers=cfg.num_hidden_layers,
            rope_theta=cfg.rope_theta,
            rms_norm_eps=cfg.rms_norm_eps,
        )
        # generate() reads the EOS id from model.config
        model.config = cfg
        return model
