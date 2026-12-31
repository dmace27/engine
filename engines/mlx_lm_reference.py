# mlx_lm behind our engine interface: the performance target, not our code.
# It plays the role vLLM plays in the article. Unlike our baseline it has a KV cache,
# continuous batching, fused attention kernels and overlapped steps. Runs with
# BatchGenerator's defaults, on the same checkpoint and dtype as our engine
import mlx.core as mx
from mlx_lm.generate import BatchGenerator

from bench.types import Request, TokenEvent


class MLXLMReference:
    def __init__(self, model, eos_ids, **generator_args):
        self.eos_ids = eos_ids
        # no stop tokens here: whether to stop at EOS is decided per request below
        self.gen = BatchGenerator(model, **generator_args)
        self.running: dict[int, Request] = {}  # mlx_lm's uid -> our request

    def add_request(self, request: Request):
        [uid] = self.gen.insert([request.prompt_ids], [request.max_tokens])
        self.running[uid] = request

    def has_unfinished(self):
        return bool(self.running)

    def step(self) -> list[TokenEvent]:
        # one BatchGenerator iteration: a decode step for running requests plus a prefill
        # chunk for new ones. A prefill-only iteration returns no tokens
        _, responses = self.gen.next()
        events, stopped = [], []
        for r in responses:
            req = self.running[r.uid]
            finished = r.finish_reason is not None
            if req.stop_at_eos and r.token in self.eos_ids and not finished:
                finished = True
                stopped.append(r.uid)
            if finished:
                del self.running[r.uid]
            events.append(TokenEvent(req.req_id, r.token, finished))
        if stopped:
            self.gen.remove(stopped)
        return events

    def settle(self):
        # mlx_lm launches step N+1 before returning step N, so one may still be running
        mx.synchronize(self.gen.stream)
