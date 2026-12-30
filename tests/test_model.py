import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

# attention layer and full model vs mlx_lm, on the same random weights
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3 import Attention, Model, ModelArgs
from attention import GroupQueryAttention
from qwen3 import Qwen3
from rope import rope_tables

mx.set_default_device(mx.cpu)
mx.random.seed(0)

# eps is much larger than the real 1e-6 so that a norm ignoring it would fail here
args = ModelArgs(
    model_type="qwen3",
    hidden_size=1024,
    num_hidden_layers=2,
    intermediate_size=3072,
    num_attention_heads=16,
    num_key_value_heads=8,
    rms_norm_eps=1e-2,
    vocab_size=1000,
    head_dim=128,
    rope_theta=1_000_000,
    max_position_embeddings=40960,
    tie_word_embeddings=True,
)


def random_weights(module):
    # small random weights; norm scales sit around 1
    return [
        (k, mx.random.normal(v.shape) * 0.05 + (1.0 if "norm" in k else 0.0))
        for k, v in tree_flatten(module.parameters())
    ]


# one attention layer: x is (batch, seq, hidden_size)
ref = Attention(args)
mine = GroupQueryAttention(1024, 128, 16, 8, eps=args.rms_norm_eps)
weights = random_weights(ref)
ref.load_weights(weights)
mine.load_weights(weights)

x = mx.random.normal((2, 6, 1024))
mask = mx.triu(mx.ones((6, 6)), k=1).astype(mx.bool_)  # True = hidden
sin, cos = rope_tables(128, base=args.rope_theta, context_len=6)
max_err = mx.abs(mine(x, mask, sin, cos) - ref(x, "causal")).max().item()
print("attention max abs error:", max_err)
assert max_err < 1e-4, "attention does not match mlx_lm"

# full model
ref = Model(args)
mine = Qwen3(
    vocab_size=1000,
    hidden_size=1024,
    head_dim=128,
    num_q_heads=16,
    num_kv_heads=8,
    intermediate_size=3072,
    num_layers=2,
    rope_theta=args.rope_theta,
    rms_norm_eps=args.rms_norm_eps,
)
weights = random_weights(ref)
ref.load_weights(weights)
mine.load_weights([(k.removeprefix("model."), v) for k, v in weights])

tokens = mx.array([[3, 14, 15, 92, 65, 35]])
logits = mine(tokens)
max_err = mx.abs(logits - ref(tokens)).max().item()
print("model max abs error:", max_err)
assert max_err < 1e-3, "model does not match mlx_lm"

# changing the last token must not change earlier logits
changed = mine(mx.array([[3, 14, 15, 92, 65, 999]]))
leak = mx.abs(logits[:, :5] - changed[:, :5]).max().item()
assert leak < 1e-4, "a later token changed earlier logits"

print("PASS model")
