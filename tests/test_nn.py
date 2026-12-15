import numpy as np
import pytest

from koikoi_ai import OBS_DIM, KoiKoiGame, RuleConfig
from koikoi_ai.arena import play_match
from koikoi_ai.env import OBS_VERSION, encode_observation
from koikoi_ai.game import NUM_ACTIONS
from koikoi_ai.nn import MLPPolicy, NNAgent, load_agent


def random_policy(seed=0, hidden=(32, 16)):
    rng = np.random.default_rng(seed)
    dims = (OBS_DIM, *hidden)
    layers = [(rng.normal(size=(a, b)).astype(np.float32) * 0.1, np.zeros(b, np.float32))
              for a, b in zip(dims, dims[1:])]
    ph = (rng.normal(size=(hidden[-1], NUM_ACTIONS)).astype(np.float32), np.zeros(NUM_ACTIONS, np.float32))
    vh = (rng.normal(size=(hidden[-1], 1)).astype(np.float32), np.zeros(1, np.float32))
    return MLPPolicy(layers, ph, vh, {"obs_version": OBS_VERSION, "name": "test"})


def test_save_load_roundtrip(tmp_path):
    pol = random_policy()
    pol.save(tmp_path / "m.npz")
    agent = load_agent(tmp_path / "m.npz")
    g = KoiKoiGame(seed=0)
    obs = encode_observation(g, g.current_player)[None]
    assert np.allclose(agent.policy.forward(obs)[0], pol.forward(obs)[0])
    assert agent.name == "test"


def test_obs_version_mismatch_is_rejected(tmp_path):
    pol = random_policy()
    pol.meta["obs_version"] = OBS_VERSION + 1
    pol.save(tmp_path / "m.npz")
    with pytest.raises(ValueError, match="observation version"):
        load_agent(tmp_path / "m.npz")


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_nn_agent_plays_legal_moves(temperature):
    agent = NNAgent(random_policy(), temperature=temperature, seed=0)
    g = play_match(agent, agent, RuleConfig(n_rounds=2), seed=0)  # raises on an illegal move
    assert g.done


def test_unknown_bundled_model():
    with pytest.raises(FileNotFoundError):
        load_agent("no-such-model")


def test_torch_export_matches():
    torch = pytest.importorskip("torch")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
    from ppo import Net, compute_gae  # noqa: F401

    net = Net((64, 32))
    pol = net.to_numpy_policy({"obs_version": OBS_VERSION})
    x = np.random.default_rng(0).random((5, OBS_DIM), dtype=np.float32)
    with torch.no_grad():
        tl, tv = net(torch.as_tensor(x))
    nl, nv = pol.forward(x)
    assert np.allclose(tl.numpy(), nl, atol=1e-5) and np.allclose(tv.numpy(), nv, atol=1e-5)
    net2 = Net((64, 32))
    net2.load_numpy_policy(pol)
    with torch.no_grad():
        assert torch.allclose(net2(torch.as_tensor(x))[0], tl)


def test_compute_gae_per_seat_chains():
    pytest.importorskip("torch")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
    from ppo import compute_gae

    # one env; seats alternate 0,1,0,1,0; seat 0's 2nd decision ends its episode
    seat = np.array([[0], [1], [0], [1], [0]])
    rew = np.array([[1.0], [2.0], [3.0], [0.0], [5.0]], np.float32)
    val = np.array([[0.5], [0.2], [0.1], [0.3], [0.4]], np.float32)
    term = np.array([[False], [False], [True], [False], [False]])
    adv, ret, valid = compute_gae(seat, rew, val, term, gamma=1.0, lam=1.0)
    # seat 0: t=0 -> t=2 (terminal); t=4 is open (no next, not terminal) -> invalid
    assert valid[:, 0].tolist() == [True, True, True, False, False]
    assert ret[2, 0] == pytest.approx(3.0)
    assert ret[0, 0] == pytest.approx(1.0 + 3.0)
    # seat 1: t=1 -> t=3 (open, value 0.3 bootstraps t=1)
    assert ret[1, 0] == pytest.approx(2.0 + 0.3)


@pytest.mark.parametrize("name", ["ppo-v1-weak", "ppo-v1-medium", "ppo-v1-strong"])
def test_bundled_models_load_and_play(name):
    agent = load_agent(name)
    assert agent.name == name and agent.policy.meta["obs_version"] == OBS_VERSION
    g = play_match(agent, agent, RuleConfig(n_rounds=1), seed=0)
    assert g.done


def test_rule_mismatch_warns_once():
    pol = random_policy()
    pol.meta["rules"] = RuleConfig().to_dict()
    agent = NNAgent(pol)
    with pytest.warns(UserWarning, match="teyaku"):
        play_match(agent, agent, RuleConfig(n_rounds=1, teyaku=True), seed=0)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        play_match(agent, agent, RuleConfig(n_rounds=3), seed=0)  # n_rounds is ignored


def test_resmlp_export_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
    from ppo import ResNet, net_from_policy

    net = ResNet(64, 2)
    for p in net.parameters():  # non-trivial weights (the residual branches start at zero)
        torch.nn.init.normal_(p, std=0.1)
    pol = net.to_numpy_policy({"obs_version": OBS_VERSION, "name": "res"})
    pol.save(tmp_path / "r.npz")
    agent = load_agent(tmp_path / "r.npz")
    x = np.random.default_rng(0).random((5, OBS_DIM), dtype=np.float32)
    with torch.no_grad():
        tl, tv = net(torch.as_tensor(x))
        tl2, _ = net_from_policy(agent.policy)(torch.as_tensor(x))
    nl, nv = agent.policy.forward(x)
    assert np.allclose(tl.numpy(), nl, atol=1e-4) and np.allclose(tv.numpy(), nv, atol=1e-4)
    assert torch.allclose(tl, tl2, atol=1e-5)
    g = play_match(agent, agent, RuleConfig(n_rounds=1), seed=0)
    assert g.done


def test_unknown_arch_is_rejected(tmp_path):
    import json

    np.savez(tmp_path / "x.npz", meta=np.array(json.dumps({"obs_version": OBS_VERSION, "arch": "nope"})))
    with pytest.raises(ValueError, match="architecture"):
        load_agent(tmp_path / "x.npz")


def test_cardformer_export_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
    from ppo import CardFormer, net_from_policy

    net = CardFormer(d=32, n_layers=2, n_heads=4, ff=48)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.2)
    pol = net.to_numpy_policy({"obs_version": OBS_VERSION, "name": "cf"})
    pol.save(tmp_path / "c.npz")
    agent = load_agent(tmp_path / "c.npz")
    games = [KoiKoiGame(seed=s) for s in range(4)]
    x = np.stack([encode_observation(g, g.current_player) for g in games])
    with torch.no_grad():
        tl, tv = net(torch.as_tensor(x))
        tl2, _ = net_from_policy(agent.policy)(torch.as_tensor(x))
    nl, nv = agent.policy.forward(x)
    assert np.allclose(tl.numpy(), nl, atol=1e-4) and np.allclose(tv.numpy(), nv, atol=1e-4)
    assert torch.allclose(tl, tl2, atol=1e-5)
    g = play_match(agent, agent, RuleConfig(n_rounds=1), seed=0)
    assert g.done
