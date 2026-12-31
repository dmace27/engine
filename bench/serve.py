"""online: requests arrive over time (Poisson); measures latency under load"""

import random
from dataclasses import replace

from bench import report
from bench.driver import arrival_times
from bench.presets import SERVE
from bench.session import Session, add_workload_args, make_requests, positive

REPEATS = {"article": 1, "article-shared": 1, "small": 3, "small-shared": 3}


def add_args(parser):
    extra = {
        "num_prompts": positive,
        "range_ratio": float,
        "prefix_len": positive,
        "request_rate": float,
        "burstiness": float,
    }
    add_workload_args(parser, SERVE, extra)
    parser.add_argument("--repeats", type=positive, help="runs to take the median of")


def run(args):
    session = Session("serve", args, SERVE)
    w = session.workload
    requests = make_requests(w)
    times = arrival_times(
        len(requests), w["request_rate"], w["burstiness"], random.Random(w["seed"])
    )
    requests = [replace(r, arrival_time=t) for r, t in zip(requests, times)]
    repeats = args.repeats or REPEATS[args.preset]
    results, ranges = session.measure(requests, repeats)
    report.print_serve(session.label, session.preset, results, ranges, repeats)
