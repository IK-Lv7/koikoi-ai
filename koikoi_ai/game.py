"""Core Koi-Koi game engine (no RL dependencies).

Actions are integers shared with the RL env:

* ``0..47``  – a card id. In the PLAY phase it is the hand card to play; in the
  CAPTURE_* phases it is the field card to capture.
* ``48``     – STOP (あがり)
* ``49``     – KOIKOI (こいこい)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from . import yaku as Y
from .cards import NUM_CARDS, month_of
from .rules import DEFAULT_RULES, RuleConfig

ACTION_STOP = 48
ACTION_KOIKOI = 49
NUM_ACTIONS = 50


class Phase(IntEnum):
    PLAY = 0  # choose a card from hand
    CAPTURE_PLAYED = 1  # played card matches two field cards: choose one
    CAPTURE_DRAWN = 2  # drawn card matches two field cards: choose one
    KOIKOI = 3  # new/raised yaku: stop or koi-koi
    MATCH_OVER = 4


@dataclass
class RoundResult:
    round_index: int
    oya: int
    winner: int | None  # None = draw
    points: int
    base_points: int
    yaku: dict[str, int]
    koikoi_counts: tuple[int, int]
    exhausted: bool


@dataclass
class Event:
    """Log entry; enough to replay or build datasets."""

    round_index: int
    player: int
    kind: str  # play / draw / capture / koikoi / stop / exhaust / deal
    card: int | None = None
    captured: tuple[int, ...] = ()
    extra: dict = field(default_factory=dict)


class IllegalActionError(ValueError):
    pass


class KoiKoiGame:
    """Two-player Koi-Koi match.

    Players are 0 and 1. ``current_player`` is the player who must act.
    """

    def __init__(self, rules: RuleConfig = DEFAULT_RULES, seed: int | None = None):
        self.rules = rules
        self.rng = np.random.default_rng(seed)
        self.scores = [0, 0]
        self.round_index = 0
        self.oya = int(self.rng.integers(2))
        self.history: list[RoundResult] = []
        self.log: list[Event] = []
        self._start_round()

    # ------------------------------------------------------------------ setup
    def _start_round(self) -> None:
        r = self.rules
        while True:
            deck = list(self.rng.permutation(NUM_CARDS))
            hands = [set(deck[: r.hand_size]), set(deck[r.hand_size : 2 * r.hand_size])]
            fld = deck[2 * r.hand_size : 2 * r.hand_size + r.field_size]
            rest = deck[2 * r.hand_size + r.field_size :]
            if r.redeal_on_four_of_month_in_field:
                counts = np.bincount([month_of(c) for c in fld], minlength=12)
                if counts.max() >= 4:
                    continue
            break
        self.hands: list[set[int]] = [set(int(c) for c in h) for h in hands]
        self.field: set[int] = set(int(c) for c in fld)
        self.deck: list[int] = [int(c) for c in rest]  # draw from the end
        self.captured: list[set[int]] = [set(), set()]
        self.koikoi_counts = [0, 0]
        self.prev_total = [0, 0]
        self.current_player = self.oya
        self.phase = Phase.PLAY
        self.pending: int | None = None
        self.pending_options: tuple[int, ...] = ()
        self.captured_this_turn = False
        self.last_result: RoundResult | None = None
        self.log.append(
            Event(self.round_index, self.oya, "deal",
                  extra={"hands": [sorted(h) for h in self.hands], "field": sorted(self.field)})
        )
        if r.teyaku:
            for p in (self.oya, 1 - self.oya):
                name = Y.teyaku(self.hands[p])
                if name is not None:
                    self.log.append(Event(self.round_index, p, "teyaku", extra={"yaku": name}))
                    self._finish_round(p, teyaku=name)
                    return

    @property
    def round_month(self) -> int:
        return self.round_index % 12

    @property
    def done(self) -> bool:
        return self.phase == Phase.MATCH_OVER

    # ---------------------------------------------------------------- queries
    def legal_actions(self) -> list[int]:
        p = self.current_player
        if self.phase == Phase.PLAY:
            return sorted(self.hands[p])
        if self.phase in (Phase.CAPTURE_PLAYED, Phase.CAPTURE_DRAWN):
            return list(self.pending_options)
        if self.phase == Phase.KOIKOI:
            if self._koikoi_allowed(p):
                return [ACTION_STOP, ACTION_KOIKOI]
            return [ACTION_STOP]
        return []

    def action_mask(self) -> np.ndarray:
        m = np.zeros(NUM_ACTIONS, dtype=np.int8)
        m[self.legal_actions()] = 1
        return m

    def yaku_of(self, player: int) -> dict[str, int]:
        return Y.evaluate(self.captured[player], self.rules, self.round_month)

    def _koikoi_allowed(self, p: int) -> bool:
        if not self.rules.allow_multiple_koikoi and self.koikoi_counts[p] > 0:
            return False
        # Koi-koi is pointless (and disallowed) when no turns remain.
        return bool(self.hands[0] or self.hands[1])

    # ------------------------------------------------------------------- step
    def step(self, action: int) -> RoundResult | None:
        """Apply ``action`` for ``current_player``. Returns a RoundResult when a round ends."""
        action = int(action)
        if action not in self.legal_actions():
            raise IllegalActionError(f"action {action} illegal in phase {self.phase.name}")
        p = self.current_player
        if self.phase == Phase.PLAY:
            self.hands[p].remove(action)
            self.captured_this_turn = False
            self.log.append(Event(self.round_index, p, "play", action))
            if self._resolve(p, action, Phase.CAPTURE_PLAYED):
                return self._draw(p)
            return None
        if self.phase == Phase.CAPTURE_PLAYED:
            self._capture(p, self.pending, (action,))
            return self._draw(p)
        if self.phase == Phase.CAPTURE_DRAWN:
            self._capture(p, self.pending, (action,))
            return self._end_turn(p)
        if self.phase == Phase.KOIKOI:
            if action == ACTION_STOP:
                self.log.append(Event(self.round_index, p, "stop"))
                return self._finish_round(p)
            self.koikoi_counts[p] += 1
            self.prev_total[p] = Y.total(self.yaku_of(p))
            self.log.append(Event(self.round_index, p, "koikoi"))
            return self._next_turn()
        raise IllegalActionError("match is over")

    # --------------------------------------------------------------- internals
    def _resolve(self, p: int, card: int, choose_phase: Phase) -> bool:
        """Match ``card`` against the field. Returns False if a choice is needed."""
        matches = tuple(sorted(c for c in self.field if month_of(c) == month_of(card)))
        if len(matches) == 0:
            self.field.add(card)
            return True
        if len(matches) == 2:
            self.pending = card
            self.pending_options = matches
            self.phase = choose_phase
            return False
        # 1 match, or 3 matches (capture all four)
        self._capture(p, card, matches)
        return True

    def _capture(self, p: int, card: int, targets: tuple[int, ...]) -> None:
        for t in targets:
            self.field.remove(t)
        self.captured[p].update((card, *targets))
        self.captured_this_turn = True
        self.pending = None
        self.pending_options = ()
        self.log.append(Event(self.round_index, p, "capture", card, tuple(targets)))

    def _draw(self, p: int) -> RoundResult | None:
        card = self.deck.pop()
        self.log.append(Event(self.round_index, p, "draw", card))
        if self._resolve(p, card, Phase.CAPTURE_DRAWN):
            return self._end_turn(p)
        return None

    def _end_turn(self, p: int) -> RoundResult | None:
        tot = Y.total(self.yaku_of(p))
        if self.rules.decide_on_score_increase_only:
            offer = tot > self.prev_total[p]
        else:
            offer = tot > 0 and self.captured_this_turn
        if offer:
            if not self._koikoi_allowed(p):
                # Must stop (no koi-koi possible).
                self.log.append(Event(self.round_index, p, "stop", extra={"forced": True}))
                return self._finish_round(p)
            self.phase = Phase.KOIKOI
            return None
        return self._next_turn()

    def _next_turn(self) -> RoundResult | None:
        if not self.hands[0] and not self.hands[1]:
            return self._finish_round(None)
        self.current_player = 1 - self.current_player
        self.phase = Phase.PLAY
        return None

    def _finish_round(self, winner: int | None, teyaku: str | None = None) -> RoundResult:
        """End the round. A round won by teyaku (at the deal) may itself start further
        rounds that end immediately, so callers should read new entries of ``history``
        rather than rely on the single returned result."""
        r = self.rules
        yk: dict[str, int] = {}
        base = points = 0
        exhausted = winner is None
        if teyaku is not None:
            yk = {teyaku: r.teyaku_points}
            base = points = r.teyaku_points
        elif winner is not None:
            yk = self.yaku_of(winner)
            base = Y.total(yk)
            points = base
            if r.double_if_7_or_more and base >= 7:
                points *= 2
            if r.double_if_opponent_called_koikoi and self.koikoi_counts[1 - winner] > 0:
                points *= 2
        elif r.oya_wins_on_exhaust:
            winner = self.oya
            base = points = r.exhaust_points
            self.log.append(Event(self.round_index, self.oya, "exhaust"))
        if winner is not None:
            self.scores[winner] += points
        res = RoundResult(
            self.round_index, self.oya, winner, points, base, yk,
            tuple(self.koikoi_counts), exhausted,
        )
        self.history.append(res)
        self.last_result = res
        if winner is not None:
            self.oya = winner
        self.round_index += 1
        if self.round_index >= r.n_rounds:
            self.phase = Phase.MATCH_OVER
        else:
            self._start_round()
        return res

    # ---------------------------------------------------------------- helpers
    def winner(self) -> int | None:
        """Match winner (None for a tie). Only meaningful when ``done``."""
        if self.scores[0] == self.scores[1]:
            return None
        return int(self.scores[1] > self.scores[0])

    def unseen_cards(self, player: int) -> set[int]:
        """Cards ``player`` cannot see: opponent hand + deck."""
        return self.hands[1 - player] | set(self.deck)
