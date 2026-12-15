"""Configurable rule set.

Koi-Koi has many house rules. Every variation this package supports is a field here,
so experiments can state exactly which rules they used (``RuleConfig.to_dict()``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RuleConfig:
    # --- match structure -------------------------------------------------
    n_rounds: int = 12
    """Rounds (月) in a match. 12 is standard; 6 or 1 are common for quick play."""

    # --- dealing ---------------------------------------------------------
    hand_size: int = 8
    field_size: int = 8
    redeal_on_four_of_month_in_field: bool = True
    """If the initial field holds all four cards of a month, reshuffle and redeal."""

    # --- yaku ------------------------------------------------------------
    hanami_zake: bool = True
    """花見で一杯 (Curtain + Sake Cup)."""
    tsukimi_zake: bool = True
    """月見で一杯 (Moon + Sake Cup)."""
    sake_viewing_points: int = 5
    sake_cup_counts_as_chaff: bool = True
    """菊に盃 also counts toward カス (common Nintendo-style rule)."""
    extra_card_bonus: bool = True
    """+1 point per extra card for タネ/タン/カス/猪鹿蝶/赤短/青短 beyond the minimum."""
    akatan_aotan_combo_points: int = 10
    """Points for holding both 赤短 and 青短 (重複役). 0 disables the combined yaku and
    scores 赤短 and 青短 separately (5 + 5)."""
    tsukifuda: bool = False
    """月札: capturing all four cards of the round's month scores 4. Off by default."""
    teyaku: bool = False
    """手役: a dealt hand holding all four cards of a month (手四) or consisting only of
    same-month pairs (くっつき, four pairs with the default hand size) wins the round
    immediately for ``teyaku_points``, before any card is played. The dealer (親) is
    checked first, so the dealer wins if both players hold teyaku. Off by default."""
    teyaku_points: int = 6

    # --- koi-koi decisions ------------------------------------------------
    allow_multiple_koikoi: bool = True
    """If False, a player who has called koi-koi must stop at their next new yaku."""
    double_if_7_or_more: bool = True
    """Score is doubled when the base yaku total is 7 or more."""
    double_if_opponent_called_koikoi: bool = True
    """Score is doubled when the opponent had called koi-koi (返し)."""
    decide_on_score_increase_only: bool = True
    """The stop/koi-koi decision is offered only when the yaku total increases
    (a new yaku or an upgrade). If False it is offered whenever any yaku is held
    after a turn in which a card was captured."""

    # --- exhausted hands -------------------------------------------------
    oya_wins_on_exhaust: bool = False
    """If no one stops before the hands run out: if True the dealer (親) scores
    ``exhaust_points``; otherwise the round is a draw (0 points)."""
    exhaust_points: int = 6

    # --- reward shaping for the RL env ----------------------------------
    reward_mode: str = "points"
    """'points': zero-sum point difference at each round end.
    'win': +1/-1/0 at match end only."""

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_RULES = RuleConfig()
