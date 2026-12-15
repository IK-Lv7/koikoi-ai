"""Vectorised self-play environments for training.

Unlike :class:`~koikoi_ai.env.KoiKoiEnv` (one match, AEC API), these run many
matches at once and return batched arrays. Both seats are driven by the caller, who
reads ``player`` to know whose decision each row is (e.g. to route rows to
different policies or to build per-seat trajectories).

``step`` returns ``rewards`` of shape ``(n_envs, 2)``: the reward each seat received
since the previous call (round points in ``"points"`` mode, ±1 at match end in
``"win"`` mode). A finished match is reset automatically; ``dones[i]`` marks that
row ``i`` now shows the first decision of a new match, and ``round_dones[i]`` that at
least one round ended since the previous call (always set together with ``dones``).
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np

from .env import OBS_DIM, encode_observation
from .game import NUM_ACTIONS, KoiKoiGame
from .rules import DEFAULT_RULES, RuleConfig


class VecKoiKoi:
    def __init__(self, n_envs: int, rules: RuleConfig = DEFAULT_RULES, seed: int | None = None,
                 skip_forced: bool = True):
        """``skip_forced`` plays decisions with a single legal action automatically."""
        self.n_envs = n_envs
        self.rules = rules
        self.skip_forced = skip_forced
        self._seeds = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        self.games: list[KoiKoiGame] = []
        self.obs = np.zeros((n_envs, OBS_DIM), dtype=np.float32)
        self.mask = np.zeros((n_envs, NUM_ACTIONS), dtype=np.int8)
        self.player = np.zeros(n_envs, dtype=np.int64)
        self.rewards = np.zeros((n_envs, 2), dtype=np.float32)
        self.dones = np.zeros(n_envs, dtype=bool)
        self.round_dones = np.zeros(n_envs, dtype=bool)
        self.finished: list[tuple[int, int]] = []
        """Final scores of matches completed since the last ``pop_finished()``."""

    def _new_game(self) -> KoiKoiGame:
        seed = int(self._seeds.spawn(1)[0].generate_state(1)[0])
        return KoiKoiGame(self.rules, seed=seed)

    def reset(self):
        self.games = []
        self.rewards[:] = 0
        self.dones[:] = False
        for i in range(self.n_envs):
            self.games.append(self._new_game())
            self._credit(i, 0)
            self._advance(i)
        self.rewards[:] = 0  # rewards from rounds decided at the deal belong to no action
        return self.obs, self.mask, self.player

    def step(self, actions):
        self.rewards[:] = 0
        self.dones[:] = False
        self.round_dones[:] = False
        for i, a in enumerate(actions):
            g = self.games[i]
            n = len(g.history)
            g.step(int(a))
            self._credit(i, n)
            self._advance(i)
        return self.obs, self.mask, self.player, self.rewards, self.dones, self.round_dones

    def pop_finished(self) -> list[tuple[int, int]]:
        out, self.finished = self.finished, []
        return out

    # ---------------------------------------------------------------- internals
    def _credit(self, i: int, n_hist: int) -> None:
        g = self.games[i]
        if len(g.history) > n_hist:
            self.round_dones[i] = True
        if self.rules.reward_mode == "points":
            for res in g.history[n_hist:]:
                if res.winner is not None:
                    self.rewards[i, res.winner] += res.points
                    self.rewards[i, 1 - res.winner] -= res.points
        if g.done and self.rules.reward_mode == "win":
            w = g.winner()
            if w is not None:
                self.rewards[i, w] += 1.0
                self.rewards[i, 1 - w] -= 1.0

    def _advance(self, i: int) -> None:
        """Play forced moves, restart finished matches, then write row ``i``."""
        g = self.games[i]
        while True:
            if g.done:
                self.finished.append(tuple(g.scores))
                self.dones[i] = True
                self.round_dones[i] = True
                g = self.games[i] = self._new_game()
                # a new match can end rounds at the deal; those points are not
                # caused by any decision, so they are not rewarded
                continue
            legal = g.legal_actions()
            if self.skip_forced and len(legal) == 1:
                n = len(g.history)
                g.step(legal[0])
                self._credit(i, n)
                continue
            break
        p = g.current_player
        self.player[i] = p
        self.obs[i] = encode_observation(g, p)
        self.mask[i] = 0
        self.mask[i, legal] = 1


# --------------------------------------------------------------- multiprocess
def _worker(conn, n_envs, rules, seed, skip_forced):
    env = VecKoiKoi(n_envs, rules, seed, skip_forced)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(env.reset())
            elif cmd == "step":
                out = env.step(data)
                conn.send((*out, env.pop_finished()))
            elif cmd == "close":
                break
    finally:
        conn.close()


class SubprocVecKoiKoi:
    """:class:`VecKoiKoi` split over ``n_workers`` processes (same interface)."""

    def __init__(self, n_workers: int, envs_per_worker: int, rules: RuleConfig = DEFAULT_RULES,
                 seed: int | None = None, skip_forced: bool = True):
        self.n_envs = n_workers * envs_per_worker
        self.rules = rules
        self._k = envs_per_worker
        seeds = np.random.SeedSequence(seed).spawn(n_workers)
        ctx = mp.get_context("spawn")
        self._conns, self._procs = [], []
        for s in seeds:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, envs_per_worker, rules, s, skip_forced),
                               daemon=True)
            proc.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)
        self.finished: list[tuple[int, int]] = []

    def reset(self):
        for c in self._conns:
            c.send(("reset", None))
        outs = [c.recv() for c in self._conns]
        return tuple(np.concatenate(x) for x in zip(*outs))

    def step(self, actions):
        actions = np.asarray(actions)
        for j, c in enumerate(self._conns):
            c.send(("step", actions[j * self._k : (j + 1) * self._k]))
        outs = [c.recv() for c in self._conns]
        for o in outs:
            self.finished.extend(o[-1])
        return tuple(np.concatenate(x) for x in zip(*(o[:-1] for o in outs)))

    def pop_finished(self) -> list[tuple[int, int]]:
        out, self.finished = self.finished, []
        return out

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self._procs:
            p.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
