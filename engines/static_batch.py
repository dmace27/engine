# static batching, the naive baseline: take up to n_batch requests, run them until ALL
# of them are done, then take the next batch. No KV cache: every step reruns every
# sequence from its first token
from dataclasses import dataclass

import mlx.core as mx

from bench.types import Request, TokenEvent


@dataclass
class RunningReq:
    req: Request
    toks: list[int]  # prompt + generated so far
    generated: int = 0
    done: bool = False


class StaticBatching:
    def __init__(self, model, eos_ids, n_batch=8):
        self.model = model
        self.eos_ids = eos_ids
        self.n_batch = n_batch
        self.waiting: list[Request] = []
        self.running: list[RunningReq] = []

    def add_request(self, request: Request):
        self.waiting.append(request)

    def has_unfinished(self):
        return self.batch_in_progress() or bool(self.waiting)

    def batch_in_progress(self):
        return any(not r.done for r in self.running)

    def step(self) -> list[TokenEvent]:
        # a new batch is only admitted once the whole previous batch is done
        if not self.batch_in_progress():
            batch = self.waiting[: self.n_batch]
            self.waiting = self.waiting[self.n_batch :]
            self.running = [RunningReq(r, list(r.prompt_ids)) for r in batch]
        if not self.running:
            return []

        # right-pad to (batch, longest). Attention is causal, so a real token never sees
        # the padding after it and the pad value doesn't matter
        lengths = [len(r.toks) for r in self.running]
        longest = max(lengths)
        padded = mx.array(
            [r.toks + [0] * (longest - len(r.toks)) for r in self.running]
        )

        logits = self.model(padded)  # (batch, longest, vocab_size)
        rows = mx.arange(len(lengths))
        last = logits[rows, mx.array(lengths) - 1]  # (batch, vocab_size)
        next_toks = mx.argmax(last, axis=-1)
        mx.eval(next_toks)  # step boundary: the forward pass actually runs here

        events = []
        for r, tok in zip(self.running, next_toks.tolist()):
            if r.done:
                continue  # finished rows still ride along in the batch, but stay silent
            r.toks.append(tok)
            r.generated += 1
            hit_eos = r.req.stop_at_eos and tok in self.eos_ids
            r.done = hit_eos or r.generated >= r.req.max_tokens
            events.append(TokenEvent(r.req.req_id, tok, r.done))
        return events
