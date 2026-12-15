"""Multi-agent RL environment with a PettingZoo AEC-style API.

No PettingZoo dependency is required; the method names and semantics follow the
AEC convention (``reset``, ``observe``, ``step``, ``last``, ``agent_selection``,
``rewards``, ``terminations``...), so standard AEC loops work as-is::

    env = KoiKoiEnv()
    env.reset(seed=0)
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        action = None if term or trunc else policy(obs)
        env.step(action)
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from . import yaku as Y
from .cards import NUM_CARDS
from .game import NUM_ACTIONS, KoiKoiGame, Phase
from .rules import DEFAULT_RULES, RuleConfig

AGENTS = ("player_0", "player_1")

# observation layout
OBS_VERSION = 1
"""Bumped whenever the observation encoding changes; trained models record the
version they were trained with and must not be fed a different one."""
_SETS = ("hand", "field", "own_captured", "opp_captured", "unseen", "pending")
_N_PHASE = 4
_N_SCALAR = 11
OBS_DIM = NUM_CARDS * len(_SETS) + _N_PHASE + 12 + _N_SCALAR


def encode_observation(game: KoiKoiGame, player: int) -> np.ndarray:
    """Encode the information set of ``player`` as a float32 vector (len OBS_DIM)."""
    opp = 1 - player
    v = np.zeros(OBS_DIM, dtype=np.float32)
    sets = (
        game.hands[player],
        game.field,
        game.captured[player],
        game.captured[opp],
        game.unseen_cards(player),
        {game.pending} if game.pending is not None else set(),
    )
    for i, s in enumerate(sets):
        if s:
            v[i * NUM_CARDS + np.fromiter(s, dtype=np.int64)] = 1.0
    o = NUM_CARDS * len(_SETS)
    if game.phase != Phase.MATCH_OVER:
        v[o + int(game.phase)] = 1.0
    o += _N_PHASE
    v[o + game.round_month] = 1.0
    o += 12
    r = game.rules
    v[o : o + _N_SCALAR] = (
        float(game.oya == player),
        game.koikoi_counts[player] / 3.0,
        game.koikoi_counts[opp] / 3.0,
        Y.total(game.yaku_of(player)) / 10.0,
        Y.total(game.yaku_of(opp)) / 10.0,
        game.scores[player] / 50.0,
        game.scores[opp] / 50.0,
        game.round_index / max(r.n_rounds, 1),
        len(game.hands[player]) / r.hand_size,
        len(game.hands[opp]) / r.hand_size,
        len(game.deck) / 24.0,
    )
    return v


class KoiKoiEnv:
    metadata = {"name": "koikoi_v0", "is_parallelizable": False}

    def __init__(self, rules: RuleConfig = DEFAULT_RULES):
        self.rules = rules
        self.possible_agents = list(AGENTS)
        self.observation_dim = OBS_DIM
        self.num_actions = NUM_ACTIONS
        self.game: KoiKoiGame | None = None

    # ------------------------------------------------------------- AEC API
    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        self.game = KoiKoiGame(self.rules, seed=seed)
        self.agents = list(self.possible_agents)
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        # Rounds can end at the deal (teyaku), so the match may even be over already.
        self._credit(self.game.history)
        self._cumulative_rewards = dict(self.rewards)
        self.agent_selection = AGENTS[self.game.current_player]

    def observe(self, agent: str) -> dict[str, np.ndarray]:
        p = AGENTS.index(agent)
        g = self.game
        mask = g.action_mask() if (g.current_player == p and not g.done) else np.zeros(NUM_ACTIONS, np.int8)
        return {"observation": encode_observation(g, p), "action_mask": mask}

    def last(self, observe: bool = True):
        a = self.agent_selection
        obs = self.observe(a) if observe else None
        return obs, self._cumulative_rewards[a], self.terminations[a], self.truncations[a], self.infos[a]

    def agent_iter(self, max_iter: int = 2**63) -> Iterator[str]:
        for _ in range(max_iter):
            if not self.agents:
                return
            yield self.agent_selection

    def step(self, action: int | None) -> None:
        a = self.agent_selection
        if self.terminations[a] or self.truncations[a]:
            # dead step (AEC convention)
            self.agents.remove(a)
            if self.agents:
                self.agent_selection = self.agents[0]
            return
        g = self.game
        self._cumulative_rewards[a] = 0.0
        self.rewards = {x: 0.0 for x in self.agents}
        n_hist = len(g.history)
        g.step(int(action))
        self._credit(g.history[n_hist:])
        for x in self.agents:
            self._cumulative_rewards[x] += self.rewards[x]
        self.agent_selection = AGENTS[g.current_player] if not g.done else a

    def _credit(self, results) -> None:
        """Set ``rewards``/``infos``/``terminations`` for rounds that just ended."""
        g = self.game
        if results:
            for x in self.agents:
                # round_result is the last round that ended; round_results lists all of them
                self.infos[x] = {"round_result": results[-1], "round_results": list(results)}
        if self.rules.reward_mode == "points":
            for res in results:
                if res.winner is not None:
                    self.rewards[AGENTS[res.winner]] += res.points
                    self.rewards[AGENTS[1 - res.winner]] -= res.points
        if g.done:
            if self.rules.reward_mode == "win":
                wn = g.winner()
                if wn is not None:
                    self.rewards[AGENTS[wn]] += 1.0
                    self.rewards[AGENTS[1 - wn]] -= 1.0
            for x in self.agents:
                self.terminations[x] = True
                self.infos[x] = {**self.infos[x], "scores": tuple(g.scores), "winner": g.winner()}

    # -------------------------------------------------------------- extras
    def legal_actions(self) -> list[int]:
        return self.game.legal_actions()

    def render(self) -> str:
        from .render import render_text

        s = render_text(self.game, AGENTS.index(self.agent_selection))
        print(s)
        return s
