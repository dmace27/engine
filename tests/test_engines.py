import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# both benchmark engines on the real model: same greedy tokens as generate()
import mlx.core as mx
from transformers import AutoTokenizer
from bench import engine as engines  # also puts model/ on the import path
from bench.driver import drive, settle
from bench.types import Request
from generate import generate
from loader import download, load_eos_ids, load_qwen3

# more than one batch of 8, mixed lengths: rows get padded and finish at different times
PROMPTS = [
    ("The capital of France is", 12),
    ("Hi", 1),
    ("def fibonacci(n):\n    if n < 2:\n        return n\n    return", 24),
    ("Once upon a time, in a land far, far away, there lived a", 20),
    ("1, 2, 3, 4,", 8),
    ("Explain the KV cache in one sentence.", 16),
    ("Compute 37 * 412 step by step. First, 37 * 400 =", 16),
    ("The quick brown fox", 2),
    ("A long prompt about engineers. " * 20, 10),
    ("Write a haiku about GPUs:\n", 12),
]

# fp32, so that padding can't flip two nearly equal logits
path = download()
tokenizer = AutoTokenizer.from_pretrained(path)
eos_ids = load_eos_ids(path)
model = load_qwen3(path, dtype=mx.float32)
want = [generate(model, tokenizer, text, eos_ids, n)[1] for text, n in PROMPTS]
requests = [
    Request(i, tokenizer.encode(text), len(want[i]))
    for i, (text, _) in enumerate(PROMPTS)
]


def collect(engine):
    # drive() only keeps timestamps, so step by hand to see the token ids
    got = [[] for _ in requests]
    for r in requests:
        engine.add_request(r)
    while engine.has_unfinished():
        for e in engine.step():
            got[e.req_id].append(e.token_id)
    return got


for name in engines.ENGINES:
    engine = engines.make(name, "fp32")
    for (text, _), ids, expected in zip(PROMPTS, collect(engine), want):
        assert ids == expected, (name, text, ids, expected)

    # EOS: ignored by default, ends the request early with stop_at_eos (EOS is counted)
    eos = want[0][3]
    engine.eos_ids = frozenset([eos])
    for stop_at_eos, length in ((False, 12), (True, want[0].index(eos) + 1)):
        request = Request(0, requests[0].prompt_ids, 12, stop_at_eos=stop_at_eos)
        [record] = drive(engine, [request]).records
        assert record.output_len == length, (name, stop_at_eos, record.output_len)
    settle(engine)
    print(name, "matches generate()")

print("PASS engines")
