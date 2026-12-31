import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# benchmark math on hand-computed numbers
import numpy as np
from bench.datasets import random_dataset, shared_prefix_dataset, with_new_tokens
from bench.driver import Run
from bench.metrics import median_and_range, percentile, split_batch, summarize
from bench.types import RequestRecord


def close(a, b):
    assert abs(a - b) < 1e-9, (a, b)


# percentile matches numpy
values = [5.0, 1.0, 4.0, 2.0, 9.0]
for p in (0, 50, 90, 99, 100):
    close(percentile(values, p), np.percentile(values, p))
close(percentile([3.0], 99), 3.0)

# arrives at 1.0 s; tokens at 1.5, 1.6, 1.9
a = RequestRecord(0, 10, 1.0, [1.5, 1.6, 1.9])
close(a.ttft, 0.5)
close(a.e2e, 0.9)
close(a.tpot, 0.2)  # (0.9 - 0.5) / 2
close(a.itls[0], 0.1)
close(a.itls[1], 0.3)
# one token: no TPOT and no ITL
b = RequestRecord(1, 20, 0.0, [2.0])
assert b.tpot is None and b.itls == []

s = summarize(Run([a, b], duration=2.0, busy=1.0, steps=4))
close(s["ttft_ms"]["p50"], 1250)  # between 500 and 2000
close(s["tpot_ms"]["p99"], 200)  # only from request a
close(s["itl_ms"]["p50"], 200)
close(s["out_tok_s"], 2.0)
close(s["total_tok_s"], 17.0)
close(s["engine_busy"], 0.5)
assert summarize(Run([b], 2.0, 1.0, 1))["tpot_ms"] is None
json.dumps(s)  # results must be saveable

# latency split: two requests in one batch get their tokens at the same times
batch = [RequestRecord(i, 8, 0.0, [0.3, 0.4, 0.6]) for i in range(2)]
prefill, steps, total = split_batch(Run(batch, 0.6, 0.6, 3))
close(prefill, 0.3)
assert len(steps) == 2
close(steps[1], 0.2)
close(total, 0.6)

middle, spread = median_and_range([{"x": {"p50": v}, "y": None} for v in (3, 1, 2)])
assert middle == {"x": {"p50": 2}, "y": None} and spread["x"]["p50"] == [1, 3]
# a metric that only some runs have is dropped
assert median_and_range([{"y": {"p50": 1}}, {"y": None}]) == ({"y": None}, {"y": None})

# datasets: reproducible, right lengths; repeats change the tokens but nothing else
reqs = random_dataset(50, 64, 16, 0.8, seed=0)
assert reqs == random_dataset(50, 64, 16, 0.8, seed=0)
assert all(12 <= len(r.prompt_ids) <= 115 and 3 <= r.max_tokens <= 28 for r in reqs)
fresh = with_new_tokens(reqs, 1)
assert [len(r.prompt_ids) for r in fresh] == [len(r.prompt_ids) for r in reqs]
assert [r.max_tokens for r in fresh] == [r.max_tokens for r in reqs]
assert all(x.prompt_ids != y.prompt_ids for x, y in zip(fresh, reqs))
reqs = shared_prefix_dataset(5, 48, 16, 16, 0.8, seed=0)
fresh = with_new_tokens(reqs, 1, prefix_len=48)
for run in (reqs, fresh):
    assert len({tuple(r.prompt_ids[:48]) for r in run}) == 1, "prefix not shared"
    assert len({tuple(r.prompt_ids[48:]) for r in run}) == 5
assert fresh[0].prompt_ids[:48] != reqs[0].prompt_ids[:48]

print("PASS bench metrics")
