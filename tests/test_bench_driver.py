import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# the driver on a fake engine and a fake clock, so every timestamp is known in advance
from bench.driver import arrival_times, drive
from bench.types import Request, TokenEvent


class FakeClock:
    def __init__(self):
        self.now = 100.0  # not 0: timestamps must be relative to the start

    def __call__(self):
        self.now += 1e-9  # so that busy-waiting ends
        return self.now

    def sleep(self, seconds):
        assert seconds > 0
        self.now += seconds


class FakeEngine:
    # one token per running request per step; each step takes 1 second
    def __init__(self, clock, finish=True, extra=0):
        self.clock, self.finish, self.extra = clock, finish, extra
        self.left, self.added = {}, []

    def add_request(self, r):
        self.added.append((r.req_id, self.clock.now - 100))
        self.left[r.req_id] = r.max_tokens + self.extra

    def has_unfinished(self):
        return bool(self.left)

    def step(self):
        self.clock.now += 1.0
        events = []
        for i in list(self.left):
            self.left[i] -= 1
            done = self.left[i] == 0
            events.append(TokenEvent(i, 7, done and self.finish))
            if done:
                del self.left[i]
        return events


def run(requests, **engine_args):
    clock = FakeClock()
    engine = FakeEngine(clock, **engine_args)
    return drive(engine, requests, clock, clock.sleep), engine


def near(a, b):
    return abs(a - b) < 0.01


# given out of order on purpose. Request 1 arrives in the middle of a step (0 to 1 s);
# request 2 arrives long after the others are done, so the driver has to wait for it
requests = [
    Request(2, [1] * 5, 1, arrival_time=10.0),
    Request(0, [1] * 3, 3, arrival_time=0.0),
    Request(1, [1] * 4, 2, arrival_time=0.25),
]
result, engine = run(requests)
times = {r.req_id: r for r in result.records}
assert [i for i, _ in engine.added] == [0, 1, 2]
assert all(near(t, want) for (_, t), want in zip(engine.added, (0, 1, 10)))
assert all(near(t, want) for t, want in zip(times[0].token_times, (1, 2, 3)))
# added at 1 s, first token at 2 s, but it had been waiting since 0.25 s
assert near(times[1].ttft, 1.75), times[1].ttft
assert near(times[1].e2e, 2.75)
assert near(times[2].ttft, 1.0)
assert near(result.duration, 11) and near(result.busy, 4) and result.steps == 4
assert times[2].prompt_len == 5

# broken engines must raise instead of producing good-looking numbers
for bad in ({"finish": False}, {"extra": 1}, {"extra": -1}):
    try:
        run([Request(0, [1], 3)], **bad)
    except RuntimeError as e:
        print("caught:", e)
    else:
        raise AssertionError(f"driver accepted a broken engine: {bad}")

# arrivals: Poisson at 2 req/s averages 0.5 s gaps; same seed, same times
times = arrival_times(20_000, 2.0, 1.0, random.Random(0))
assert times == sorted(times) and abs(times[-1] / 20_000 - 0.5) < 0.02
assert times == arrival_times(20_000, 2.0, 1.0, random.Random(0))
assert arrival_times(3, float("inf"), 1.0, random.Random(0)) == [0.0] * 3

print("PASS bench driver")
