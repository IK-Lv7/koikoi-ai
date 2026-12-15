import hashlib

import numpy as np
import pytest

from koikoi_ai import OBS_DIM, OBS_VERSION, KoiKoiGame, RuleConfig, SubprocVecKoiKoi, VecKoiKoi
from koikoi_ai.env import encode_observation


def test_observation_encoding_is_pinned():
    """Trained models depend on the exact encoding. If this fails, bump OBS_VERSION
    and update the digest; never change the encoding silently."""
    h = hashlib.sha256()
    g = KoiKoiGame(RuleConfig(n_rounds=3), seed=0)
    rng = np.random.default_rng(0)
    while not g.done:
        for p in (0, 1):
            h.update(encode_observation(g, p).tobytes())
        legal = g.legal_actions()
        g.step(legal[rng.integers(len(legal))])
    assert OBS_VERSION == 1
    assert h.hexdigest() == "64435636e1e742ff37d80e03b301731538cee39af0500a1bf6c47b48d4443cb3"


def _random_actions(mask, rng):
    return np.array([rng.choice(np.flatnonzero(m)) for m in mask])


def test_vec_rows_match_games():
    env = VecKoiKoi(8, RuleConfig(n_rounds=2), seed=0)
    obs, mask, player = env.reset()
    rng = np.random.default_rng(0)
    for _ in range(300):
        for i, g in enumerate(env.games):
            assert player[i] == g.current_player
            assert np.array_equal(obs[i], encode_observation(g, g.current_player))
            assert sorted(np.flatnonzero(mask[i])) == g.legal_actions()
            assert mask[i].sum() >= 2  # forced moves are skipped
        obs, mask, player, rewards, dones, round_dones = env.step(_random_actions(mask, rng))
        assert np.all(round_dones[dones])
        assert np.all(rewards[~round_dones] == 0)
        assert obs.shape == (8, OBS_DIM) and rewards.shape == (8, 2)


def test_vec_rewards_sum_to_match_scores():
    env = VecKoiKoi(16, RuleConfig(n_rounds=2), seed=1)
    _, mask, _ = env.reset()
    rng = np.random.default_rng(1)
    acc = np.zeros((16, 2))
    n_checked = 0
    for _ in range(2000):
        _, mask, _, rewards, dones, _ = env.step(_random_actions(mask, rng))
        acc += rewards
        assert np.allclose(rewards.sum(axis=1), 0)
        finished = iter(env.pop_finished())
        for i in np.flatnonzero(dones):
            s0, s1 = next(finished)
            assert acc[i, 0] == s0 - s1 and acc[i, 1] == s1 - s0
            acc[i] = 0
            n_checked += 1
    assert n_checked > 100


def test_vec_win_mode():
    env = VecKoiKoi(8, RuleConfig(n_rounds=2, reward_mode="win"), seed=2)
    _, mask, _ = env.reset()
    rng = np.random.default_rng(2)
    for _ in range(500):
        _, mask, _, rewards, dones, _ = env.step(_random_actions(mask, rng))
        assert np.all(rewards[~dones] == 0)
        assert set(np.abs(rewards[dones]).ravel()) <= {0.0, 1.0}


def test_vec_is_deterministic():
    def run(seed):
        env = VecKoiKoi(4, RuleConfig(n_rounds=2), seed=seed)
        obs, mask, _ = env.reset()
        rng = np.random.default_rng(0)
        for _ in range(50):
            obs, mask, *_ = env.step(_random_actions(mask, rng))
        return obs.copy()

    assert np.array_equal(run(5), run(5))
    assert not np.array_equal(run(5), run(6))


def test_subproc_vec():
    with SubprocVecKoiKoi(2, 4, RuleConfig(n_rounds=1), seed=0) as env:
        obs, mask, player = env.reset()
        assert obs.shape == (8, OBS_DIM) and mask.shape == (8, 50) and player.shape == (8,)
        rng = np.random.default_rng(0)
        total = 0.0
        for _ in range(200):
            obs, mask, player, rewards, dones, _ = env.step(_random_actions(mask, rng))
            total += rewards.sum()
        assert total == 0
        assert len(env.pop_finished()) > 0
