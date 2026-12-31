# feeds requests to an engine at their arrival times and timestamps every token
import random
import time
from collections import deque
from dataclasses import dataclass
from itertools import accumulate

from bench.types import Engine, Request, RequestRecord

MAX_EMPTY_STEPS = 100_000  # an engine that never produces a token is stuck
SPIN = 0.002  # time.sleep() can wake up late, so busy-wait the last 2 ms


@dataclass
class Run:
    records: list[RequestRecord]
    duration: float  # seconds, start to last token
    busy: float  # seconds of that spent inside engine.step()
    steps: int


def arrival_times(n, rate, burstiness, rng: random.Random):
    # arrival time of each of n requests, averaging `rate` req/s. Gaps are gamma
    # distributed: burstiness 1 is a Poisson process, <1 burstier, >1 more even
    if rate == float("inf"):
        return [0.0] * n
    scale = 1 / (burstiness * rate)  # shape * scale is the mean gap, 1 / rate
    return list(accumulate(rng.gammavariate(burstiness, scale) for _ in range(n)))


def drive(
    engine: Engine,
    requests: list[Request],
    clock=time.perf_counter,
    sleep=time.sleep,
) -> Run:
    # all timestamps are relative to `start`. A request that arrives while a step is
    # running is only handed over after that step, but its latency still counts from
    # its scheduled arrival, so the time it spent waiting is included in TTFT and E2E
    pending = deque(sorted(requests, key=lambda r: r.arrival_time))
    records = {
        r.req_id: RequestRecord(r.req_id, len(r.prompt_ids), r.arrival_time)
        for r in requests
    }
    if len(records) != len(requests):
        raise ValueError("request ids must be unique")
    finished = set()
    busy, steps, empty_steps = 0.0, 0, 0

    start = clock()
    now = 0.0
    while True:
        while pending and pending[0].arrival_time <= now:
            engine.add_request(pending.popleft())

        if engine.has_unfinished():
            before = clock() - start
            events = engine.step()
            now = clock() - start  # after step(), so after the GPU work is done
            busy += now - before
            steps += 1
            for e in events:
                if e.req_id in finished:
                    raise RuntimeError(f"request {e.req_id}: token after finished=True")
                records[e.req_id].token_times.append(now)
                if e.finished:
                    finished.add(e.req_id)
            empty_steps = 0 if events else empty_steps + 1
            if empty_steps > MAX_EMPTY_STEPS:
                raise RuntimeError(
                    f"no token in {MAX_EMPTY_STEPS} steps: engine is stuck"
                )
        elif pending:
            wait = pending[0].arrival_time - (clock() - start)
            if wait > SPIN:
                sleep(wait - SPIN)
            now = clock() - start
        else:
            break
    duration = now

    # an engine that drops tokens would look fast, so refuse to report it
    for r in requests:
        got = records[r.req_id].output_len
        if r.req_id not in finished:
            raise RuntimeError(f"request {r.req_id} never finished")
        if got > r.max_tokens or (got < r.max_tokens and not r.stop_at_eos):
            raise RuntimeError(f"request {r.req_id}: {got} tokens, want {r.max_tokens}")
    return Run(list(records.values()), duration, busy, steps)


def settle(engine):
    # let leftover GPU work finish so that it isn't charged to the next run
    if hasattr(engine, "settle"):
        engine.settle()
