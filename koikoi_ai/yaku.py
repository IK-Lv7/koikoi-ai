"""Yaku (scoring combination) evaluation."""

from __future__ import annotations

from collections.abc import Iterable

from .cards import (
    ANIMALS,
    BLUE_RIBBONS,
    CHAFF,
    CURTAIN,
    INOSHIKACHO,
    LIGHTS,
    MOON,
    RAIN_MAN,
    RED_POEMS,
    RIBBONS,
    SAKE_CUP,
)
from .rules import DEFAULT_RULES, RuleConfig

# Yaku names (Japanese, as used in score breakdowns)
GOKO = "五光"
SHIKO = "四光"
AME_SHIKO = "雨四光"
SANKO = "三光"
HANAMI = "花見で一杯"
TSUKIMI = "月見で一杯"
INOSHIKACHO_Y = "猪鹿蝶"
TANE = "タネ"
AKA_AO = "赤短・青短の重複"
AKATAN = "赤短"
AOTAN = "青短"
TAN = "タン"
KASU = "カス"
TSUKIFUDA = "月札"
TESHI = "手四"
KUTTSUKI = "くっつき"

ALL_YAKU = (
    GOKO, SHIKO, AME_SHIKO, SANKO, HANAMI, TSUKIMI, INOSHIKACHO_Y, TANE,
    AKA_AO, AKATAN, AOTAN, TAN, KASU, TSUKIFUDA, TESHI, KUTTSUKI,
)


def evaluate(
    captured: Iterable[int],
    rules: RuleConfig = DEFAULT_RULES,
    round_month: int | None = None,
) -> dict[str, int]:
    """Return ``{yaku_name: points}`` for a set of captured card ids.

    ``round_month`` (0..11) is only used for 月札.
    """
    cap = set(captured)
    bonus = rules.extra_card_bonus
    out: dict[str, int] = {}

    # Lights
    lights = cap & LIGHTS
    n_l = len(lights)
    has_rain = RAIN_MAN in lights
    if n_l == 5:
        out[GOKO] = 10
    elif n_l == 4:
        out[AME_SHIKO if has_rain else SHIKO] = 7 if has_rain else 8
    elif n_l == 3 and not has_rain:
        out[SANKO] = 5

    # Sake viewing
    if SAKE_CUP in cap:
        if rules.hanami_zake and CURTAIN in cap:
            out[HANAMI] = rules.sake_viewing_points
        if rules.tsukimi_zake and MOON in cap:
            out[TSUKIMI] = rules.sake_viewing_points

    # Animals
    animals = cap & ANIMALS
    if INOSHIKACHO <= cap:
        extra = len(animals) - 3 if bonus else 0
        out[INOSHIKACHO_Y] = 5 + extra
    if len(animals) >= 5:
        out[TANE] = 1 + ((len(animals) - 5) if bonus else 0)

    # Ribbons
    ribbons = cap & RIBBONS
    has_aka = RED_POEMS <= cap
    has_ao = BLUE_RIBBONS <= cap
    if has_aka and has_ao and rules.akatan_aotan_combo_points > 0:
        extra = len(ribbons) - 6 if bonus else 0
        out[AKA_AO] = rules.akatan_aotan_combo_points + extra
    else:
        if has_aka:
            out[AKATAN] = 5 + ((len(ribbons) - 3) if bonus else 0)
        if has_ao:
            out[AOTAN] = 5 + ((len(ribbons) - 3) if bonus else 0)
    if len(ribbons) >= 5:
        out[TAN] = 1 + ((len(ribbons) - 5) if bonus else 0)

    # Chaff
    n_chaff = len(cap & CHAFF)
    if rules.sake_cup_counts_as_chaff and SAKE_CUP in cap:
        n_chaff += 1
    if n_chaff >= 10:
        out[KASU] = 1 + ((n_chaff - 10) if bonus else 0)

    # Month cards
    if rules.tsukifuda and round_month is not None:
        if all((round_month * 4 + k) in cap for k in range(4)):
            out[TSUKIFUDA] = 4

    return out


def teyaku(hand: Iterable[int]) -> str | None:
    """Return the teyaku (手役) formed by a dealt hand, or None.

    手四 takes precedence over くっつき (a hand of two 手四 is reported as 手四).
    """
    counts = [0] * 12
    n = 0
    for c in hand:
        counts[c // 4] += 1
        n += 1
    if n == 0:
        return None
    if 4 in counts:
        return TESHI
    if all(k % 2 == 0 for k in counts):
        return KUTTSUKI
    return None


def total(yaku: dict[str, int]) -> int:
    return sum(yaku.values())
