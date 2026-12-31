# turns timestamps into the numbers we report. Input is in seconds, output in ms
import statistics

PERCENTILES = (50, 90, 99)


def percentile(values, p):
    # linear interpolation between closest ranks (numpy's default method)
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def distribution_ms(values):
    if not values:
        return None  # e.g. TPOT when every output is one token long
    ms = [v * 1000 for v in values]
    return {"mean": statistics.fmean(ms)} | {
        f"p{p}": percentile(ms, p) for p in PERCENTILES
    }


def summarize(run):
    # metrics of one driver run (serve and throughput)
    records = run.records
    input_tokens = sum(r.prompt_len for r in records)
    output_tokens = sum(r.output_len for r in records)
    return {
        "ttft_ms": distribution_ms([r.ttft for r in records]),
        "tpot_ms": distribution_ms([r.tpot for r in records if r.tpot is not None]),
        "itl_ms": distribution_ms([gap for r in records for gap in r.itls]),
        "e2e_ms": distribution_ms([r.e2e for r in records]),
        "out_tok_s": output_tokens / run.duration,
        "total_tok_s": (input_tokens + output_tokens) / run.duration,
        "req_s": len(records) / run.duration,
        "completed": len(records),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "duration_s": run.duration,
        "engine_busy": run.busy / run.duration,
        "steps": run.steps,
    }


def split_batch(run):
    # one closed-loop batch -> (prefill, [decode steps], whole batch) in seconds.
    # prefill ends when the first token comes out; every later gap between token
    # timestamps is one decode step. Assumes the engine runs the whole batch at once
    times = sorted({t for r in run.records for t in r.token_times})
    return times[0], [b - a for a, b in zip(times, times[1:])], run.duration


def combine(summaries, how):
    # combine equally shaped summaries of repeated runs, number by number
    if any(s is None for s in summaries):
        return None  # a run without this metric, e.g. no TPOT when all stop at once
    if isinstance(summaries[0], dict):
        return {k: combine([s[k] for s in summaries], how) for k in summaries[0]}
    return how(summaries)


def median_and_range(summaries):
    # -> (median of the runs, [min, max] of the runs)
    return (
        combine(summaries, statistics.median),
        combine(summaries, lambda xs: [min(xs), max(xs)]),
    )
