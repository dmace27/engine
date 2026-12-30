import mlx.nn as nn


class FeedForward(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x):
        # gate = silu(x @ gate_proj)
        # up = x @ up_proj
        # hidden = gate * up
        # return hidden @ down_proj

        x1 = nn.silu(self.gate_proj(x))
        x2 = self.up_proj(x)
        x3 = x1 * x2
        return self.down_proj(x3)
