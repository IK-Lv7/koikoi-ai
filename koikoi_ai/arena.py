"""Head-to-head evaluation between agents."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np

from .agents import agent_names, make_agent
from .game import KoiKoiGame
from .rules import RuleConfig


@dataclass
class MatchStats:
    games: int
    wins: int
    losses: int
    draws: int
    mean_point_diff: float
    stderr_point_diff: float

    @property
    def win_rate(self) -> float:
        return (self.wins + 0.5 * self.draws) / max(self.games, 1)


def play_match(agent0, agent1, rules: RuleConfig, seed: int | None = None) -> KoiKoiGame:
    g = KoiKoiGame(rules, seed=seed)
    agents = (agent0, agent1)
    while not g.done:
        p = g.current_player
        g.step(agents[p].act(g, p))
    return g


def evaluate(agent_a, agent_b, n_games: int = 1000, rules: RuleConfig = RuleConfig(), seed: int = 0) -> MatchStats:
    """Play ``n_games`` matches; seats alternate so neither side keeps the first-dealer edge."""
    diffs = []
    w = l = d = 0
    for i in range(n_games):
        swap = i % 2 == 1
        a0, a1 = (agent_b, agent_a) if swap else (agent_a, agent_b)
        g = play_match(a0, a1, rules, seed=seed + i)
        me = 1 if swap else 0
        diff = g.scores[me] - g.scores[1 - me]
        diffs.append(diff)
        w += diff > 0
        l += diff < 0
        d += diff == 0
    arr = np.asarray(diffs, dtype=float)
    return MatchStats(n_games, w, l, d, float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(len(arr))))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate two agents against each other.")
    names = ", ".join(agent_names())
    ap.add_argument("a", help=f"agent: {names}, or a .npz model path")
    ap.add_argument("b", help="second agent (same choices)")
    ap.add_argument("-n", "--games", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rules = RuleConfig(n_rounds=args.rounds)
    s = evaluate(make_agent(args.a, seed=1), make_agent(args.b, seed=2), args.games, rules, args.seed)
    print(json.dumps({**s.__dict__, "win_rate": s.win_rate}, indent=2))


if __name__ == "__main__":
    main()
