"""Hanafuda card definitions.

Card ids are integers 0..47. ``id // 4`` is the month index (0 = January ... 11 = December),
and within a month the cards are ordered from most to least valuable.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

NUM_CARDS = 48
NUM_MONTHS = 12


class Kind(IntEnum):
    """Card category."""

    LIGHT = 0  # 光 (hikari)
    ANIMAL = 1  # タネ (tane)
    RIBBON = 2  # 短冊 (tanzaku)
    CHAFF = 3  # カス (kasu)


class Ribbon(IntEnum):
    NONE = 0
    RED_POEM = 1  # 赤短 (あかよろし / みよしの)
    BLUE = 2  # 青短
    PLAIN = 3  # 無地の短冊


@dataclass(frozen=True)
class Card:
    id: int
    month: int  # 1..12
    kind: Kind
    name_ja: str
    name_en: str
    ribbon: Ribbon = Ribbon.NONE

    @property
    def month_index(self) -> int:
        return self.month - 1

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.month}月:{self.name_ja}"


_L, _A, _R, _C = Kind.LIGHT, Kind.ANIMAL, Kind.RIBBON, Kind.CHAFF

# (month, kind, name_ja, name_en, ribbon) in id order
_SPEC = [
    # 1 松 Pine
    (1, _L, "松に鶴", "Crane and Sun", Ribbon.NONE),
    (1, _R, "松に赤短", "Pine Poetry Ribbon", Ribbon.RED_POEM),
    (1, _C, "松のカス1", "Pine Chaff 1", Ribbon.NONE),
    (1, _C, "松のカス2", "Pine Chaff 2", Ribbon.NONE),
    # 2 梅 Plum
    (2, _A, "梅に鶯", "Bush Warbler", Ribbon.NONE),
    (2, _R, "梅に赤短", "Plum Poetry Ribbon", Ribbon.RED_POEM),
    (2, _C, "梅のカス1", "Plum Chaff 1", Ribbon.NONE),
    (2, _C, "梅のカス2", "Plum Chaff 2", Ribbon.NONE),
    # 3 桜 Cherry
    (3, _L, "桜に幕", "Curtain", Ribbon.NONE),
    (3, _R, "桜に赤短", "Cherry Poetry Ribbon", Ribbon.RED_POEM),
    (3, _C, "桜のカス1", "Cherry Chaff 1", Ribbon.NONE),
    (3, _C, "桜のカス2", "Cherry Chaff 2", Ribbon.NONE),
    # 4 藤 Wisteria
    (4, _A, "藤にホトトギス", "Cuckoo", Ribbon.NONE),
    (4, _R, "藤に短冊", "Wisteria Ribbon", Ribbon.PLAIN),
    (4, _C, "藤のカス1", "Wisteria Chaff 1", Ribbon.NONE),
    (4, _C, "藤のカス2", "Wisteria Chaff 2", Ribbon.NONE),
    # 5 菖蒲 Iris
    (5, _A, "菖蒲に八橋", "Eight-plank Bridge", Ribbon.NONE),
    (5, _R, "菖蒲に短冊", "Iris Ribbon", Ribbon.PLAIN),
    (5, _C, "菖蒲のカス1", "Iris Chaff 1", Ribbon.NONE),
    (5, _C, "菖蒲のカス2", "Iris Chaff 2", Ribbon.NONE),
    # 6 牡丹 Peony
    (6, _A, "牡丹に蝶", "Butterflies", Ribbon.NONE),
    (6, _R, "牡丹に青短", "Peony Blue Ribbon", Ribbon.BLUE),
    (6, _C, "牡丹のカス1", "Peony Chaff 1", Ribbon.NONE),
    (6, _C, "牡丹のカス2", "Peony Chaff 2", Ribbon.NONE),
    # 7 萩 Bush clover
    (7, _A, "萩に猪", "Boar", Ribbon.NONE),
    (7, _R, "萩に短冊", "Clover Ribbon", Ribbon.PLAIN),
    (7, _C, "萩のカス1", "Clover Chaff 1", Ribbon.NONE),
    (7, _C, "萩のカス2", "Clover Chaff 2", Ribbon.NONE),
    # 8 芒 Susuki grass
    (8, _L, "芒に月", "Full Moon", Ribbon.NONE),
    (8, _A, "芒に雁", "Geese", Ribbon.NONE),
    (8, _C, "芒のカス1", "Susuki Chaff 1", Ribbon.NONE),
    (8, _C, "芒のカス2", "Susuki Chaff 2", Ribbon.NONE),
    # 9 菊 Chrysanthemum
    (9, _A, "菊に盃", "Sake Cup", Ribbon.NONE),
    (9, _R, "菊に青短", "Chrysanthemum Blue Ribbon", Ribbon.BLUE),
    (9, _C, "菊のカス1", "Chrysanthemum Chaff 1", Ribbon.NONE),
    (9, _C, "菊のカス2", "Chrysanthemum Chaff 2", Ribbon.NONE),
    # 10 紅葉 Maple
    (10, _A, "紅葉に鹿", "Deer", Ribbon.NONE),
    (10, _R, "紅葉に青短", "Maple Blue Ribbon", Ribbon.BLUE),
    (10, _C, "紅葉のカス1", "Maple Chaff 1", Ribbon.NONE),
    (10, _C, "紅葉のカス2", "Maple Chaff 2", Ribbon.NONE),
    # 11 柳 Willow
    (11, _L, "柳に小野道風", "Rain Man", Ribbon.NONE),
    (11, _A, "柳に燕", "Swallow", Ribbon.NONE),
    (11, _R, "柳に短冊", "Willow Ribbon", Ribbon.PLAIN),
    (11, _C, "柳のカス(雷)", "Lightning", Ribbon.NONE),
    # 12 桐 Paulownia
    (12, _L, "桐に鳳凰", "Phoenix", Ribbon.NONE),
    (12, _C, "桐のカス1", "Paulownia Chaff 1", Ribbon.NONE),
    (12, _C, "桐のカス2", "Paulownia Chaff 2", Ribbon.NONE),
    (12, _C, "桐のカス3", "Paulownia Chaff 3", Ribbon.NONE),
]

CARDS: tuple[Card, ...] = tuple(
    Card(i, m, k, ja, en, r) for i, (m, k, ja, en, r) in enumerate(_SPEC)
)
assert len(CARDS) == NUM_CARDS
assert all(c.month_index == c.id // 4 for c in CARDS)

# Named special cards
CRANE = 0
CURTAIN = 8
MOON = 28
RAIN_MAN = 40
PHOENIX = 44
SAKE_CUP = 32
BOAR = 24
DEER = 36
BUTTERFLY = 20

LIGHTS = frozenset(c.id for c in CARDS if c.kind == Kind.LIGHT)
ANIMALS = frozenset(c.id for c in CARDS if c.kind == Kind.ANIMAL)
RIBBONS = frozenset(c.id for c in CARDS if c.kind == Kind.RIBBON)
CHAFF = frozenset(c.id for c in CARDS if c.kind == Kind.CHAFF)
RED_POEMS = frozenset(c.id for c in CARDS if c.ribbon == Ribbon.RED_POEM)
BLUE_RIBBONS = frozenset(c.id for c in CARDS if c.ribbon == Ribbon.BLUE)
INOSHIKACHO = frozenset({BOAR, DEER, BUTTERFLY})


def month_of(card_id: int) -> int:
    """Month index 0..11."""
    return card_id // 4


def card_str(card_id: int) -> str:
    return str(CARDS[card_id])
