"""offline: every request is submitted at t=0; output tok/s at full load is max TPS"""

from bench import report
from bench.presets import THROUGHPUT
from bench.session import Session, add_workload_args, make_requests, positive

REPEATS = {"article": 1, "small": 3}


def add_args(parser):
    extra = {"num_prompts": positive, "range_ratio": float}
    add_workload_args(parser, THROUGHPUT, extra)
    parser.add_argument("--repeats", type=positive, help="runs to take the median of")


def run(args):
    session = Session("throughput", args, THROUGHPUT)
    repeats = args.repeats or REPEATS[args.preset]
    results, ranges = session.measure(make_requests(session.workload), repeats)
    report.print_throughput(session.label, results, ranges, repeats)
