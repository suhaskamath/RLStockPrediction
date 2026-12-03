"""Fitted neural Q-learning from all feasible simulator transitions on training dates."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_2_walkforward.src.agent import QNet
from market import FEATURES, log_fees

PLAIN = "DQN"
DOUBLE = "Double DQN"
AWARE = "Fee-aware Double DQN"
METHODS = (PLAIN, DOUBLE, AWARE)
SCALE = 100.0
WIDTH = 32
BATCH = 128
TARGET_EVERY = 100
TAU = 0.01  # Smooth Polyak target-network update rate


@dataclass(frozen=True)
class Setting:
    lr: float
    gamma: float
    steps: int
    downside_penalty: float = 0.0


class Trader(nn.Module):
    def __init__(self, method, cost):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.register_buffer("fees", torch.tensor(SCALE * log_fees(cost), dtype=torch.float32))
        self.register_buffer("position", torch.tensor([0.0, 1.0]).reshape(1, 2, 1))
        if method == AWARE:
            self.net = QNet(len(FEATURES), n_out=3, hidden=WIDTH)
        else:
            self.net = QNet(len(FEATURES) + 1, n_out=2, hidden=WIDTH)

    def forward(self, x):
        """Return Q[date, current position, target position], in scaled log-return units."""
        if self.method == AWARE:
            estimate = self.net(x)
            target_value = estimate[:, None, :2]
            old_holding_value = self.position * estimate[:, 2, None, None]
            return target_value + old_holding_value + self.fees
        features = x.unsqueeze(1).expand(-1, 2, -1)
        pos = self.position.expand(len(x), -1, -1)
        return self.net(torch.cat((features, pos), dim=-1))


def rewards(market, cost, downside_penalty=0.0):
    holding = np.arange(2)
    raw = (
        market.gap[:, None, None] * holding[None, :, None]
        + market.intraday[:, None, None] * holding[None, None, :]
        + log_fees(cost)[None, :, :]
    )
    scaled = SCALE * raw
    if downside_penalty > 0.0:
        # Penalize negative daily returns quadratically to discourage big drawdowns
        return scaled - downside_penalty * np.minimum(scaled, 0.0) ** 2
    return scaled


def fit(method, cost, market, lr, gamma, checkpoints, seed, downside_penalty=0.0):
    """Yield a model at each specified optimizer step. The last train date is terminal."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(317 + seed)
    net = Trader(method, cost)
    target = deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    max_steps = max(checkpoints)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr * 0.1)

    x = torch.from_numpy(market.x)
    next_x = torch.from_numpy(market.next_x)
    reward = torch.tensor(rewards(market, cost, downside_penalty=downside_penalty), dtype=torch.float32)

    for step in range(1, max_steps + 1):
        idx = torch.randint(len(x), (BATCH,), generator=rng)
        with torch.no_grad():
            q_next = target(next_x[idx])
            if method == PLAIN:
                value = q_next.max(dim=-1).values
            else:
                best = net(next_x[idx]).argmax(dim=-1, keepdim=True)
                value = q_next.gather(-1, best).squeeze(-1)
            future = value * (idx != len(x) - 1).float()[:, None]
            y = reward[idx] + gamma * future[:, None, :]

        loss = nn.functional.smooth_l1_loss(net(x[idx]), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

        # Soft target update every step
        with torch.no_grad():
            for p_tgt, p_src in zip(target.parameters(), net.parameters()):
                p_tgt.lerp_(p_src, TAU)

        if step in checkpoints:
            yield step, net


@torch.inference_mode()
def q_values(net, market):
    return net(torch.from_numpy(market.x)).numpy().copy()


def policy(q):
    # Exact ties keep the current holding.
    return np.column_stack([q[:, 0, 1] > q[:, 0, 0], q[:, 1, 1] >= q[:, 1, 0]]).astype(np.int8)


def checkpoint_name(method, cost, seed):
    return f"{method.lower().replace(' ', '_')}_{round(cost * 10000)}bps_s{seed:02d}.pt"