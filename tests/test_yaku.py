from koikoi_ai import yaku as Y
from koikoi_ai.cards import (
    ANIMALS, BLUE_RIBBONS, BOAR, BUTTERFLY, CHAFF, CRANE, CURTAIN, DEER, LIGHTS, MOON,
    PHOENIX, RAIN_MAN, RED_POEMS, RIBBONS, SAKE_CUP,
)
from koikoi_ai.rules import RuleConfig


def ev(cards, **kw):
    return Y.evaluate(cards, RuleConfig(**kw))


def test_card_counts():
    assert len(LIGHTS) == 5 and len(ANIMALS) == 9 and len(RIBBONS) == 10 and len(CHAFF) == 24


def test_lights():
    assert ev(LIGHTS) == {Y.GOKO: 10}
    assert ev(LIGHTS - {RAIN_MAN}) == {Y.SHIKO: 8}
    assert ev({CRANE, CURTAIN, RAIN_MAN, PHOENIX}) == {Y.AME_SHIKO: 7}
    assert ev({CRANE, CURTAIN, MOON}) == {Y.SANKO: 5}
    assert ev({CRANE, CURTAIN, RAIN_MAN}) == {}


def test_sake_viewing():
    assert ev({CURTAIN, SAKE_CUP}) == {Y.HANAMI: 5}
    assert ev({MOON, SAKE_CUP}) == {Y.TSUKIMI: 5}
    assert ev({CURTAIN, SAKE_CUP}, hanami_zake=False) == {}


def test_inoshikacho_and_tane():
    assert ev({BOAR, DEER, BUTTERFLY}) == {Y.INOSHIKACHO_Y: 5}
    five = {BOAR, DEER, BUTTERFLY, 4, 12}
    assert ev(five) == {Y.INOSHIKACHO_Y: 7, Y.TANE: 1}
    assert ev(five, extra_card_bonus=False) == {Y.INOSHIKACHO_Y: 5, Y.TANE: 1}


def test_ribbons():
    assert ev(RED_POEMS) == {Y.AKATAN: 5}
    assert ev(BLUE_RIBBONS) == {Y.AOTAN: 5}
    assert ev(RED_POEMS | {13}) == {Y.AKATAN: 6}
    assert ev(RED_POEMS | BLUE_RIBBONS) == {Y.AKA_AO: 10, Y.TAN: 2}
    assert ev(RED_POEMS | BLUE_RIBBONS, akatan_aotan_combo_points=0) == {Y.AKATAN: 8, Y.AOTAN: 8, Y.TAN: 2}
    plain5 = {13, 17, 25, 42, 1}
    assert ev(plain5) == {Y.TAN: 1}


def test_chaff_and_sake_cup():
    chaff9 = set(sorted(CHAFF)[:9])
    assert ev(chaff9) == {}
    assert ev(chaff9 | {SAKE_CUP}) == {Y.KASU: 1}
    assert ev(chaff9 | {SAKE_CUP}, sake_cup_counts_as_chaff=False) == {}
    assert ev(CHAFF) == {Y.KASU: 15}


def test_tsukifuda():
    r = RuleConfig(tsukifuda=True)
    assert Y.evaluate({0, 1, 2, 3}, r, round_month=0) == {Y.TSUKIFUDA: 4}
    assert Y.evaluate({0, 1, 2, 3}, r, round_month=1) == {}


def test_teyaku():
    assert Y.teyaku([0, 1, 2, 3, 4, 8, 12, 16]) == Y.TESHI
    assert Y.teyaku([0, 1, 4, 5, 8, 9, 12, 13]) == Y.KUTTSUKI
    assert Y.teyaku([0, 1, 2, 3, 4, 5, 6, 7]) == Y.TESHI  # two 手四 also form くっつき
    assert Y.teyaku([0, 1, 2, 4, 5, 8, 9, 12]) is None
    assert Y.teyaku([0, 1, 4, 5, 8, 9, 12, 16]) is None
    assert Y.teyaku([]) is None
