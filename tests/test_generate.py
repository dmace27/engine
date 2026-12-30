import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from transformers import AutoTokenizer
from generate import generate
from loader import download, load_qwen3

PROMPT = "The capital of France is"

path = download()
model = load_qwen3(path)  # bf16 on the default device, as in normal use
tokenizer = AutoTokenizer.from_pretrained(path)

text, ids = generate(model, tokenizer, PROMPT, max_new_tokens=16)
print(PROMPT + text)
assert len(ids) == 16
assert "Paris" in text, "unexpected output"
assert generate(model, tokenizer, PROMPT, max_new_tokens=16) == (text, ids)

# pretend the 4th token is the stop token: output must end just before its first use
stop = ids[3]
model.config = dataclasses.replace(model.config, eos_token_id=stop)
_, stopped = generate(model, tokenizer, PROMPT, max_new_tokens=16)
assert stopped == ids[: ids.index(stop)], "did not stop at the stop token"

print("PASS generate")
