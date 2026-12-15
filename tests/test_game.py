import numpy as np
import pytest

from koikoi_ai import (
    ACTION_KOIKOI, ACTION_STOP, GreedyAgent, KoiKoiEnv, KoiKoiGame, OBS_DIM, Phase, RandomAgent, RuleConfig,
)
from koikoi_ai.arena import evaluate, play_match
from koikoi_ai.cards import month_of
from koikoi_ai import yaku as Y
from koikoi_ai.game import IllegalActionError


def all_cards(g: KoiKoiGame) -> list[int]:
    cards = list(g.hands[0]) + list(g.hands[1]) + list(g.field) + list(g.deck)
    cards += list(g.captured[0]) + list(g.captured[1])
    if g.pending is not None and g.phase in (Phase.CAPTURE_PLAYED, Phase.CAPTURE_DRAWN):
        cards.append(g.pending)
    return cards


@pytest.mark.parametrize("seed", range(200))
def test_card_conservation_random_games(seed):
    g = KoiKoiGame(RuleConfig(n_rounds=3), seed=seed)
    rng = np.random.default_rng(seed)
    while not g.done:
        cards = all_cards(g)
        assert sorted(cards) == list(range(48)), "every card exactly once"
        assert len(g.hands[0]) - len(g.hands[1]) in (-1, 0, 1)
        legal = g.legal_actions()
        assert legal
        g.step(legal[rng.integers(len(legal))])
    assert len(g.history) == 3


def test_deal_has_no_four_of_a_month():
    for s in range(300):
        g = KoiKoiGame(seed=s)
        counts = np.bincount([month_of(c) for c in g.field], minlength=12)
        assert counts.max() < 4


def test_illegal_action_raises():
    g = KoiKoiGame(seed=0)
    bad = next(c for c in range(48) if c not in g.hands[g.current_player])
    with pytest.raises(IllegalActionError):
        g.step(bad)


def test_match_points_are_consistent():
    rules = RuleConfig(n_rounds=12)
    for s in range(50):
        g = play_match(GreedyAgent(), RandomAgent(s), rules, seed=s)
        assert sum(r.points for r in g.history if r.winner == 0) == g.scores[0]
        assert sum(r.points for r in g.history if r.winner == 1) == g.scores[1]
        for r in g.history:
            if r.winner is not None and not r.exhausted:
                assert r.base_points > 0
                exp = r.base_points * (2 if r.base_points >= 7 else 1)
                exp *= 2 if r.koikoi_counts[1 - r.winner] > 0 else 1
                assert r.points == exp


def test_koikoi_decision_only_when_score_rises():
    rng = np.random.default_rng(1)
    for s in range(100):
        g = KoiKoiGame(RuleConfig(n_rounds=1), seed=s)
        while not g.done:
            if g.phase == Phase.KOIKOI:
                p = g.current_player
                assert sum(g.yaku_of(p).values()) > g.prev_total[p]
            legal = g.legal_actions()
            g.step(legal[rng.integers(len(legal))])


def test_single_koikoi_rule():
    rules = RuleConfig(n_rounds=1, allow_multiple_koikoi=False)
    rng = np.random.default_rng(0)
    for s in range(100):
        g = KoiKoiGame(rules, seed=s)
        while not g.done:
            if g.phase == Phase.KOIKOI and g.koikoi_counts[g.current_player] > 0:
                pytest.fail("second koi-koi decision offered")
            legal = g.legal_actions()
            a = ACTION_KOIKOI if ACTION_KOIKOI in legal else legal[rng.integers(len(legal))]
            g.step(a)


def test_env_aec_loop_zero_sum():
    env = KoiKoiEnv(RuleConfig(n_rounds=4))
    for seed in range(20):
        env.reset(seed=seed)
        totals = {a: 0.0 for a in env.possible_agents}
        rng = np.random.default_rng(seed)
        steps = 0
        for agent in env.agent_iter():
            obs, rew, term, trunc, info = env.last()
            totals[agent] += rew
            assert obs["observation"].shape == (OBS_DIM,)
            if term or trunc:
                action = None
            else:
                legal = np.flatnonzero(obs["action_mask"])
                assert len(legal) > 0
                action = int(rng.choice(legal))
            env.step(action)
            steps += 1
        g = env.game
        assert totals["player_0"] == pytest.approx(g.scores[0] - g.scores[1])
        assert totals["player_1"] == pytest.approx(g.scores[1] - g.scores[0])


def test_observation_hides_opponent_hand():
    env = KoiKoiEnv()
    env.reset(seed=3)
    g = env.game
    me = g.current_player
    obs = env.observe(env.agent_selection)["observation"]
    opp_hand = sorted(g.hands[1 - me])
    # opponent hand cards only appear in the 'unseen' block (index 4)
    for block in (0, 1, 2, 3, 5):
        assert obs[block * 48 + np.array(opp_hand)].sum() == 0
    assert obs[4 * 48 + np.array(opp_hand)].sum() == len(opp_hand)


def test_greedy_beats_random():
    s = evaluate(GreedyAgent(), RandomAgent(0), n_games=100, rules=RuleConfig(n_rounds=12))
    assert s.win_rate > 0.7


def _teyaku_games(rules, n=3000):
    for s in range(n):
        g = KoiKoiGame(rules, seed=s)
        if any(e.kind == "teyaku" for e in g.log):
            yield s, g


def test_teyaku_ends_round_at_deal():
    rules = RuleConfig(n_rounds=1, teyaku=True, teyaku_points=6)
    found = 0
    for _, g in _teyaku_games(rules):
        found += 1
        deal = next(e for e in g.log if e.kind == "deal")
        hands = deal.extra["hands"]
        oya = deal.player
        res = g.history[0]
        assert g.done and len(g.history) == 1
        # the dealer is checked first
        expected = oya if Y.teyaku(hands[oya]) else 1 - oya
        assert res.winner == expected
        name = Y.teyaku(hands[expected])
        assert name is not None
        assert res.yaku == {name: 6} and res.points == res.base_points == 6
        assert g.scores[expected] == 6 and g.scores[1 - expected] == 0
        assert not res.exhausted
    assert found > 0


def test_teyaku_off_by_default():
    for s in range(3000):
        g = KoiKoiGame(RuleConfig(n_rounds=1), seed=s)
        assert not any(e.kind == "teyaku" for e in g.log)


@pytest.mark.parametrize("n_rounds", [1, 4])
def test_env_zero_sum_with_teyaku(n_rounds):
    rules = RuleConfig(n_rounds=n_rounds, teyaku=True)
    env = KoiKoiEnv(rules)
    seeds = [s for s, _ in _teyaku_games(rules, 1500)][:10] + list(range(10))
    assert len(seeds) > 10
    for seed in seeds:
        env.reset(seed=seed)
        totals = {a: 0.0 for a in env.possible_agents}
        rng = np.random.default_rng(seed)
        for agent in env.agent_iter():
            obs, rew, term, trunc, info = env.last()
            totals[agent] += rew
            if term or trunc:
                action = None
            else:
                action = int(rng.choice(np.flatnonzero(obs["action_mask"])))
            env.step(action)
        g = env.game
        assert totals["player_0"] == pytest.approx(g.scores[0] - g.scores[1])
        assert totals["player_1"] == pytest.approx(g.scores[1] - g.scores[0])
