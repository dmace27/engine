# what every benchmark shares: arguments, loading the engine, measuring, saving
import argparse
import datetime
import gc
import importlib.metadata
import json
import subprocess
import sys
from dataclasses import replace

import mlx.core as mx

from bench import datasets, engine
from bench.driver import drive, settle
from bench.metrics import median_and_range, summarize

RESULTS = engine.ROOT / "results"
WARMUP_REQUESTS = 8


def add_common_args(parser):
    parser.add_argument("--engine", choices=engine.ENGINES, default="static")
    parser.add_argument("--dtype", choices=engine.DTYPES, default="bf16")
    parser.add_argument(
        "--engine-arg",
        type=engine.parse_engine_arg,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="passed to the engine's constructor, e.g. n_batch=16; repeatable",
    )
    parser.add_argument(
        "--label",
        help="name of this step, e.g. 01-kv-cache; saves to results/<label>/ "
        "(default: the engine's name)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace saved results"
    )
    parser.add_argument("--no-save", action="store_true", help="print only")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def add_workload_args(parser, presets, extra):
    # extra: {name: type} of the flags only this benchmark has.
    # a workload flag left out (None) keeps the preset's value
    parser.add_argument("--preset", choices=presets, default="small")
    group = parser.add_argument_group(
        "workload overrides", "changing any of these saves the result as 'custom'"
    )
    numbers = {"input_len": positive, "output_len": positive, **extra}
    for name, kind in numbers.items():
        group.add_argument(f"--{name.replace('_', '-')}", type=kind)
    group.add_argument(
        "--seed", type=int, help="lengths, prompts, arrivals (default 0)"
    )
    group.add_argument(
        "--stop-at-eos",
        action="store_true",
        default=None,
        help="let requests end early at EOS, as the article does",
    )


def resolve_workload(args, presets):
    # -> (preset name, workload); the name is "custom" if an override changed something
    preset = {"seed": 0, "stop_at_eos": False, **presets[args.preset]}
    if getattr(args, "prefix_len", None) and "prefix_len" not in preset:
        raise SystemExit("--prefix-len needs a shared-prefix preset")
    given = {key: getattr(args, key, None) for key in preset}
    workload = {k: v if given[k] is None else given[k] for k, v in preset.items()}
    return (args.preset if workload == preset else "custom"), workload


def make_requests(w):
    lengths = (w["input_len"], w["output_len"], w["range_ratio"], w["seed"])
    if w["dataset"] == "shared-prefix":
        reqs = datasets.shared_prefix_dataset(
            w["num_prompts"], w["prefix_len"], *lengths
        )
    else:
        reqs = datasets.random_dataset(w["num_prompts"], *lengths)
    return [replace(r, stop_at_eos=w["stop_at_eos"]) for r in reqs]


def environment():
    # what a saved result needs to be traced back to its code and machine
    def output(*cmd):
        return subprocess.run(
            cmd, cwd=engine.ROOT, capture_output=True, text=True
        ).stdout.strip()

    # the setting is called lowpowermode or powermode, depending on the Mac; 1 means low
    power = [line.split()[:2] for line in output("pmset", "-g").splitlines()]
    return {
        "git_commit": output("git", "rev-parse", "HEAD"),
        "git_dirty": bool(
            output("git", "--no-optional-locks", "status", "--porcelain")
        ),
        "mlx": importlib.metadata.version("mlx"),
        "mlx_lm": importlib.metadata.version("mlx-lm"),
        "chip": mx.device_info().get("device_name"),
        "macos": output("sw_vers", "-productVersion"),
        "on_ac_power": "AC Power" in output("pmset", "-g", "batt"),
        "low_power_mode": ["lowpowermode", "1"] in power or ["powermode", "1"] in power,
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def rounded(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return x


class Session:
    # one benchmark invocation: an engine plus where its results go

    def __init__(self, mode, args, presets):
        self.mode = mode
        self.preset, self.workload = resolve_workload(args, presets)
        self.label = args.label or args.engine
        self.path = RESULTS / self.label / f"{self.preset}-{mode}.json"
        self.no_save = args.no_save
        # find out now, not after a long run
        if self.path.exists() and not (args.overwrite or args.no_save):
            raise SystemExit(f"{self.path} exists: change --label or pass --overwrite")

        self.env = environment()  # before the run: the code can be edited during it
        if self.env["low_power_mode"] or not self.env["on_ac_power"]:
            print("WARNING: on battery or in Low Power Mode, timings will be slower")

        description = engine.ENGINES[args.engine].description
        self.engine_info = {
            "name": args.engine,
            "args": dict(args.engine_arg),
            "dtype": args.dtype,
            "description": description,
        }
        print(f"\n[{mode}] preset {self.preset}, engine {args.engine}: {description}")
        print(f"workload: {self.workload}", flush=True)
        self.engine = engine.make(args.engine, args.dtype, dict(args.engine_arg))

    def warm_up(self, requests, prefix_len=0):
        # untimed: compiles Metal kernels, fills MLX's buffer cache
        drive(self.engine, datasets.with_new_tokens(requests, "warmup", prefix_len))
        settle(self.engine)
        mx.reset_peak_memory()

    def timed_run(self, requests):
        gc.collect()  # not in the middle of the run
        run = drive(self.engine, requests)
        settle(self.engine)
        return run

    def measure(self, requests, repeats):
        # serve and throughput: warm up, run `repeats` times, take medians and save
        prefix_len = self.workload.get("prefix_len", 0)
        # the longest requests, so the biggest shapes of the timed run are already warm
        longest = sorted(requests, key=lambda r: -len(r.prompt_ids) - r.max_tokens)
        warmup = [replace(r, arrival_time=0.0) for r in longest[:WARMUP_REQUESTS]]
        self.warm_up(warmup, prefix_len)

        runs = []
        for i in range(repeats):
            # run 0 is the dataset as it is; later runs keep the lengths and arrivals
            reqs = requests
            if i > 0:
                reqs = datasets.with_new_tokens(requests, i, prefix_len)
            runs.append(summarize(self.timed_run(reqs)))
            r = runs[-1]
            print(
                f"  run {i + 1}/{repeats}: {r['duration_s']:.1f} s, "
                f"{r['out_tok_s']:.1f} out tok/s, engine busy {r['engine_busy']:.0%}",
                flush=True,
            )
        results, ranges = median_and_range(runs)
        self.save(
            {"warmup_requests": len(warmup), "repeats": repeats}, results, ranges, runs
        )
        return results, ranges

    def save(self, measurement, results, ranges, runs):
        # measurement: how often we measured (the workload says what)
        results["peak_memory_gb"] = mx.get_peak_memory() / 1e9  # the tables show it too
        if self.no_save:
            return
        data = {
            "label": self.label,
            "mode": self.mode,
            "preset": self.preset,
            "workload": self.workload,
            "measurement": measurement,
            "engine": self.engine_info,
            "results": results,  # what the tables show
            "ranges": ranges,  # [min, max] over the runs
            "runs": runs,
            "env": self.env,
            "argv": sys.argv[1:],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rounded(data), indent=1) + "\n")
        print(f"saved {self.path.relative_to(engine.ROOT)}", flush=True)
