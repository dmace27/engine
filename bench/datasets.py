# synthetic prompts. random_dataset and shared_prefix_dataset draw exactly the same
# requests as https://github.com/GuyOnWifi/vllm-ladder for the same arguments and seed
import random
from dataclasses import replace

from bench.types import Request

# Qwen3 ids >= 151643 are special tokens (<|endoftext|>, <|im_start|>, ...)
NUM_REGULAR_TOKENS = 151643


def random_dataset(num_requests, input_len, output_len, range_ratio, seed):
    # random token ids, lengths drawn uniformly from len * [1 - r, 1 + r]
    rng = random.Random(seed)

    def sample_len(n):
        return rng.randint(
            max(1, int(n * (1 - range_ratio))), int(n * (1 + range_ratio))
        )

    def sample_ids(n):
        return [rng.randrange(NUM_REGULAR_TOKENS) for _ in range(n)]

    return [
        Request(
            req_id=i,
            prompt_ids=sample_ids(sample_len(input_len)),
            max_tokens=sample_len(output_len),
        )
        for i in range(num_requests)
    ]


def shared_prefix_dataset(
    num_requests, prefix_len, input_len, output_len, range_ratio, seed
):
    # every prompt is the same prefix (think: one system prompt) + its own random suffix
    rng = random.Random(seed)
    prefix = [rng.randrange(NUM_REGULAR_TOKENS) for _ in range(prefix_len)]
    suffixed = random_dataset(
        num_requests, input_len, output_len, range_ratio, seed + 1
    )
    return [replace(r, prompt_ids=prefix + r.prompt_ids) for r in suffixed]


def with_new_tokens(requests, seed, prefix_len=0):
    # same lengths and arrival times, different token ids. Repeats and warmups use this
    # so that an engine with a prefix cache can't reuse the KV of an earlier run
    rng = random.Random(f"new tokens {seed}")

    def sample_ids(n):
        return [rng.randrange(NUM_REGULAR_TOKENS) for _ in range(n)]

    prefix = sample_ids(prefix_len)  # still shared by every prompt of this run
    return [
        replace(r, prompt_ids=prefix + sample_ids(len(r.prompt_ids) - prefix_len))
        for r in requests
    ]
