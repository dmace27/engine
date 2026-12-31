# the few types shared by the benchmark driver and every engine
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Request:
    req_id: int
    prompt_ids: list[int]
    max_tokens: int
    arrival_time: float = 0.0  # seconds after the benchmark starts
    # False: always generate exactly max_tokens, so every engine does equal work
    stop_at_eos: bool = False


@dataclass(frozen=True)
class TokenEvent:
    req_id: int
    token_id: int
    finished: bool  # True on the request's last token only


class Engine(Protocol):
    # everything the benchmarks know about an engine
    def add_request(self, request: Request) -> None: ...

    def step(self) -> list[TokenEvent]:
        # run one scheduler iteration, return one event per token produced.
        # token ids must be real Python ints: MLX is lazy, so the forward pass has to
        # be evaluated before step() returns, or the benchmark would time nothing
        ...

    def has_unfinished(self) -> bool: ...

    # optional: def settle(self). Waits for GPU work still in flight after the last
    # token. Called between runs, outside the timed region.


@dataclass
class RequestRecord:
    # timestamps for one request, in seconds since the benchmark started
    req_id: int
    prompt_len: int
    arrival_time: float
    token_times: list[float] = field(default_factory=list)

    @property
    def output_len(self) -> int:
        return len(self.token_times)

    @property
    def ttft(self) -> float:
        return self.token_times[0] - self.arrival_time

    @property
    def e2e(self) -> float:
        return self.token_times[-1] - self.arrival_time

    @property
    def tpot(self) -> float | None:
        # mean time per token after the first; undefined for 1-token outputs
        if self.output_len < 2:
            return None
        return (self.e2e - self.ttft) / (self.output_len - 1)

    @property
    def itls(self) -> list[float]:
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]
