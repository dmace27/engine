# article-style tables, printed as markdown so they can be pasted into a write-up
PERCENTILES = ("p50", "p90", "p99")
UNITS = "ms, p50 / p90 / p99"
SERVE_METRICS = {"TTFT": "ttft_ms", "TPOT": "tpot_ms", "ITL": "itl_ms", "E2E": "e2e_ms"}
LATENCY_METRICS = {
    "decode step": "decode_step_ms",
    "prefill": "prefill_ms",
    "batch": "batch_ms",
}


def num(x):
    # 7.4, 57.2, 184, 2241: three digits or more need no decimals
    return f"{x:.1f}" if abs(x) < 99.95 else f"{x:.0f}"


def triple(dist):
    if dist is None:  # e.g. TPOT when every output is one token long
        return "-"
    return " / ".join(num(dist[p]) for p in PERCENTILES)


def print_table(title, label, columns):
    # one row: the step's name, then one cell per column
    header, row = ["", *columns], [label, *columns.values()]
    widths = [max(len(h), len(c)) for h, c in zip(header, row)]
    lines = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
        for cells in (header, row)
    ]
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    print("\n".join([f"\n**{title}**\n", lines[0], rule, lines[1], ""]))


def print_footer(results, repeats, spreads):
    # spreads: how much a number moved between identical runs. Less than that is noise
    if repeats > 1:
        print(f"range over {repeats} runs: " + ", ".join(spreads))
    print(f"peak memory {results['peak_memory_gb']:.2f} GB\n", flush=True)


def p50_spreads(metrics, ranges):
    return [
        f"{name} p50 {num(ranges[key]['p50'][0])}-{num(ranges[key]['p50'][1])} ms"
        for name, key in metrics.items()
        if ranges[key]
    ]


def print_latency(label, results, ranges, iters):
    columns = {name: triple(results[key]) for name, key in LATENCY_METRICS.items()}
    print_table(f"Latency, closed loop ({UNITS})", label, columns)
    print_footer(results, iters, p50_spreads(LATENCY_METRICS, ranges))


def print_throughput(label, results, ranges, repeats):
    columns = {
        "max TPS (out tok/s)": num(results["out_tok_s"]),
        "total tok/s": num(results["total_tok_s"]),
        "req/s": num(results["req_s"]),
        "duration (s)": num(results["duration_s"]),
    }
    print_table("Throughput, every request at t=0", label, columns)
    low, high = ranges["out_tok_s"]
    print_footer(results, repeats, [f"max TPS {num(low)}-{num(high)} tok/s"])


def print_serve(label, preset, results, ranges, repeats):
    columns = {name: triple(results[key]) for name, key in SERVE_METRICS.items()}
    columns["out tok/s"] = num(results["out_tok_s"])
    print_table(f"Serve, {preset} ({UNITS})", label, columns)
    print_footer(results, repeats, p50_spreads(SERVE_METRICS, ranges))
