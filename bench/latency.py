"""closed loop, one fixed batch at a time: times prefill, decode steps and whole batches"""

from dataclasses import replace

from bench import report
from bench.datasets import random_dataset, with_new_tokens
from bench.metrics import distribution_ms, median_and_range, split_batch
from bench.presets import LATENCY
from bench.session import Session, add_workload_args, positive

# (untimed warmup batches, timed batches); the article's code uses 3 and 10
ITERS = {"article": (3, 10), "small": (1, 5)}


def add_args(parser):
    add_workload_args(parser, LATENCY, {"batch_size": positive})
    parser.add_argument("--iters", type=positive, help="timed batches")


def summarize(batches):
    # batches: one (prefill, [decode steps], batch) per iteration, in seconds
    return {
        "decode_step_ms": distribution_ms(
            [s for _, steps, _ in batches for s in steps]
        ),
        "prefill_ms": distribution_ms([prefill for prefill, _, _ in batches]),
        "batch_ms": distribution_ms([total for _, _, total in batches]),
    }


def run(args):
    session = Session("latency", args, LATENCY)
    w = session.workload
    warmups, iters = ITERS[args.preset]
    iters = args.iters or iters
    batch = random_dataset(
        w["batch_size"], w["input_len"], w["output_len"], 0.0, w["seed"]
    )
    batch = [replace(r, stop_at_eos=w["stop_at_eos"]) for r in batch]

    for _ in range(warmups):
        session.warm_up(batch)
    batches = []
    for i in range(iters):
        # new token ids each time, or a prefix cache would skip the prefill we time
        batches.append(split_batch(session.timed_run(with_new_tokens(batch, i))))

    # percentiles pool every iteration, like the article; the range compares iterations
    results = summarize(batches)
    runs = [summarize([b]) for b in batches]
    _, ranges = median_and_range(runs)
    session.save({"warmup_batches": warmups, "iters": iters}, results, ranges, runs)
    report.print_latency(session.label, results, ranges, iters)
