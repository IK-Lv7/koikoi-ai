"""Baseline agents.

Interface: ``agent.act(game, player) -> action``. Agents must only use information
available to ``player`` (own hand, field, captured piles, scores). Use
:func:`koikoi_ai.env.encode_observation` if you want the vector observation.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from . import yaku as Y
from .cards import CARDS, RED_POEMS, BLUE_RIBBONS, INOSHIKACHO, SAKE_CUP, Kind, month_of
from .game import ACTION_KOIKOI, ACTION_STOP, KoiKoiGame, Phase


class Agent(Protocol):
    name: str

    def act(self, game: KoiKoiGame, player: int) -> int: ...


class RandomAgent:
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, game: KoiKoiGame, player: int) -> int:
        legal = game.legal_actions()
        return int(legal[self.rng.integers(len(legal))])


def card_value(cid: int) -> float:
    c = CARDS[cid]
    if c.kind == Kind.LIGHT:
        return 20.0
    if c.kind == Kind.ANIMAL:
        if cid == SAKE_CUP:
            return 15.0
        return 12.0 if cid in INOSHIKACHO else 8.0
    if c.kind == Kind.RIBBON:
        return 9.0 if (cid in RED_POEMS or cid in BLUE_RIBBONS) else 5.0
    return 1.0


class GreedyAgent:
    """Rule-based baseline: greedy card value + yaku gain, conservative koi-koi.

    Parameters
    ----------
    koikoi_threshold:
        Call koi-koi only while the current yaku total is below this.
    min_hand_for_koikoi:
        Call koi-koi only if at least this many cards remain in hand.
    """

    name = "greedy"

    def __init__(self, koikoi_threshold: int = 4, min_hand_for_koikoi: int = 4, yaku_weight: float = 15.0):
        self.koikoi_threshold = koikoi_threshold
        self.min_hand_for_koikoi = min_hand_for_koikoi
        self.yaku_weight = yaku_weight

    def _gain(self, game: KoiKoiGame, player: int, cards: tuple[int, ...]) -> float:
        base = Y.total(game.yaku_of(player))
        after = Y.total(Y.evaluate(game.captured[player] | set(cards), game.rules, game.round_month))
        return sum(card_value(c) for c in cards) + self.yaku_weight * (after - base)

    def act(self, game: KoiKoiGame, player: int) -> int:
        legal = game.legal_actions()
        if game.phase == Phase.KOIKOI:
            if ACTION_KOIKOI not in legal:
                return ACTION_STOP
            mine = Y.total(game.yaku_of(player))
            theirs = Y.total(game.yaku_of(1 - player))
            if (
                mine < self.koikoi_threshold
                and len(game.hands[player]) >= self.min_hand_for_koikoi
                and theirs == 0
                and game.koikoi_counts[1 - player] == 0
            ):
                return ACTION_KOIKOI
            return ACTION_STOP

        if game.phase in (Phase.CAPTURE_PLAYED, Phase.CAPTURE_DRAWN):
            return max(legal, key=lambda t: self._gain(game, player, (game.pending, t)))

        # PLAY
        best, best_score = legal[0], -1e9
        for c in legal:
            matches = [f for f in game.field if month_of(f) == month_of(c)]
            if len(matches) == 0:
                score = -0.3 * card_value(c)  # giving a card to the field
            elif len(matches) == 2:
                score = max(self._gain(game, player, (c, m)) for m in matches)
            else:
                score = self._gain(game, player, (c, *matches))
            if score > best_score:
                best, best_score = c, score
        return int(best)


BASELINES = {"random": RandomAgent, "greedy": GreedyAgent}


def make_agent(spec: str, seed: int | None = None):
    """Build an agent from a name: a baseline (``"greedy"``), a bundled model
    (``"ppo-v1"``) or the path of an ``.npz`` model file."""
    if spec in BASELINES:
        return BASELINES[spec](seed) if spec == "random" else BASELINES[spec]()
    from .nn import load_agent

    return load_agent(spec, seed=seed)


def agent_names() -> list[str]:
    from .nn import MODELS_DIR

    return sorted(BASELINES) + sorted(f.stem for f in MODELS_DIR.glob("*.npz"))
