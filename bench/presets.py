# fixed, named workloads. DON'T EDIT THE NUMBERS: results are only comparable when they
# ran the same workload. To try something else use command line overrides (they are
# saved as "custom"), or add a new preset under a new name
#
# article: the workloads of https://easonhuang.dev/blog/llm_inference_engine. It doesn't
#          give the throughput lengths, so throughput uses the same ones as serve
# small:   the same shapes with the serve and throughput lengths divided by 8, so that
#          the naive engine keeps up

# closed loop: one batch at a time. small only runs fewer iterations of the same batch
LATENCY = {
    "small": {"batch_size": 8, "input_len": 128, "output_len": 64},
    "article": {"batch_size": 8, "input_len": 128, "output_len": 64},
}

# every request at t=0
RANDOM = {"dataset": "random", "num_prompts": 100, "range_ratio": 0.8}
THROUGHPUT = {
    "small": {**RANDOM, "input_len": 64, "output_len": 16},
    "article": {**RANDOM, "input_len": 512, "output_len": 128},
}

# Poisson arrivals. In the shared presets input_len is what follows the shared prefix
POISSON = {"request_rate": 1.8, "burstiness": 1.0}
SERVE = {
    "small": {**THROUGHPUT["small"], **POISSON},
    "article": {**THROUGHPUT["article"], **POISSON},
    "small-shared": {
        "dataset": "shared-prefix",
        "num_prompts": 100,
        "prefix_len": 48,
        "input_len": 16,
        "output_len": 16,
        "range_ratio": 0.8,
        "request_rate": 1.8,
        "burstiness": 1.0,
    },
    "article-shared": {
        "dataset": "shared-prefix",
        "num_prompts": 200,
        "prefix_len": 384,
        "input_len": 128,
        "output_len": 128,
        "range_ratio": 0.8,
        "request_rate": 8.0,
        "burstiness": 1.0,
    },
}
