import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

import mlx.core as mx
from transformers import AutoTokenizer
from generate import generate
from loader import download, load_eos_ids, load_qwen3

PROMPT = "The capital of France is"

path = download()
model = load_qwen3(path)  # bf16 on the default device, as in normal use
tokenizer = AutoTokenizer.from_pretrained(path)
eos_ids = load_eos_ids(path)

text, ids = generate(model, tokenizer, PROMPT, eos_ids, max_new_tokens=16)
print(PROMPT + text)
assert len(ids) == 16
assert "Paris" in text, "unexpected output"
assert generate(model, tokenizer, PROMPT, eos_ids, max_new_tokens=16) == (text, ids)

# pretend the 4th token is a stop token: output must end just before its first use
stop = ids[3]
_, stopped = generate(model, tokenizer, PROMPT, eos_ids | {stop}, max_new_tokens=16)
assert stopped == ids[: ids.index(stop)], "did not stop at the stop token"

# the checkpoint lists two stop tokens; each must end generation on its own
expected = {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
assert eos_ids == expected, eos_ids
for stop in eos_ids:
    script = iter(ids[:2] + [stop] + ids[2:4])

    def scripted(tokens):
        # stands in for the model: always predicts the next token of the script
        one_hot = mx.arange(model.config.vocab_size) == next(script)
        return one_hot.astype(mx.float32)[None, None]  # (1, 1, vocab_size)

    _, stopped = generate(scripted, tokenizer, PROMPT, eos_ids, max_new_tokens=5)
    assert stopped == ids[:2], f"did not stop at {stop}"

print("PASS generate")
