# benchmarks for the inference engine
# .venv/bin/python bench.py {latency,throughput,serve,all} --help
import argparse
import sys

from bench import latency, serve, throughput
from bench.session import add_common_args

BENCHMARKS = {"latency": latency, "throughput": throughput, "serve": serve}


def main():
    parser = argparse.ArgumentParser(description="benchmark the inference engine")
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, module in BENCHMARKS.items():
        sub = modes.add_parser(name, help=module.__doc__, description=module.__doc__)
        add_common_args(sub)
        module.add_args(sub)
    run_all = modes.add_parser("all", help="all three with the same preset")
    add_common_args(run_all)
    run_all.add_argument("--preset", choices=["small", "article"], default="small")

    args = parser.parse_args()
    if args.mode != "all":
        BENCHMARKS[args.mode].run(args)
        return
    # every option of `all` is also an option of each mode, so parse them again per mode
    for name, module in BENCHMARKS.items():
        module.run(parser.parse_args([name, *sys.argv[2:]]))


if __name__ == "__main__":
    main()
