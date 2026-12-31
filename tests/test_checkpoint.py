import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

# real checkpoint vs mlx_lm in float32 on the CPU: logits, then greedy token ids
import mlx.core as mx
from mlx_lm.utils import load_model
from transformers import AutoTokenizer
from generate import generate
from loader import download, load_eos_ids, load_qwen3

MAX_NEW_TOKENS = 16

mx.set_default_device(mx.cpu)

# short, long, code, punctuation, Chinese and JSON prompts
SYSTEM = "You are a helpful assistant that answers concisely and accurately. " * 4
prompts = [
    "Hi",
    "The capital of France is",
    "!!! ??? ... ,,, ;;; :::",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Compute 37 * 412 step by step. First, 37 * 400 =",
    "请用一句话解释什么是注意力机制。",
    '{"model": "qwen3", "layers": 28, "heads": {"q": 16, "kv": 8}, "rope":',
    SYSTEM + "What is a KV cache?",
]
long_prompt = (
    "Once upon a time, in a land far away, there lived a curious engineer who " * 60
)

path = download()
tokenizer = AutoTokenizer.from_pretrained(path)
eos_ids = load_eos_ids(path)
mine = load_qwen3(path, dtype=mx.float32)
ref, _ = load_model(path)
ref.set_dtype(mx.float32)


def logits_error(prompt):
    tokens = mx.array([tokenizer.encode(prompt)])
    max_err = mx.abs(mine(tokens) - ref(tokens)).max().item()
    print(tokens.size, "tokens, logits max abs error:", max_err)
    return max_err


for prompt in prompts:
    assert logits_error(prompt) < 1e-3, "logits do not match mlx_lm"

# float32 rounding is larger on a ~1000 token prompt: measured against a float64
# run, our logits and mlx_lm's are each off by 2e-3 to 3e-3, so allow more here
assert logits_error(long_prompt) < 1e-2, "long prompt logits do not match mlx_lm"


def ref_generate(prompt):
    # same greedy loop as generate(), run on mlx_lm's model
    ids = tokenizer.encode(prompt)
    new_ids = []
    while len(new_ids) < MAX_NEW_TOKENS:
        token = mx.argmax(ref(mx.array([ids + new_ids]))[0, -1]).item()
        if token in eos_ids:
            break
        new_ids.append(token)
    return new_ids


matches = 0
for prompt in prompts:
    text, ids = generate(mine, tokenizer, prompt, eos_ids, MAX_NEW_TOKENS)
    ref_ids = ref_generate(prompt)
    if ids == ref_ids:
        matches += 1
        print("match:", repr(text))
    else:
        # first differing step, or the shorter length if one stopped early
        pairs = enumerate(zip(ids, ref_ids))
        step = next((i for i, (a, b) in pairs if a != b), min(len(ids), len(ref_ids)))
        print("MISMATCH at step", step, repr(prompt[:40]), ids, ref_ids)
print(f"greedy token ids match: {matches} of {len(prompts)}")
assert matches == len(prompts), "greedy output does not match mlx_lm"

print("PASS checkpoint")
