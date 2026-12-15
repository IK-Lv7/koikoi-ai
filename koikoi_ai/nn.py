"""Learned agents (NumPy-only inference).

A model file is an ``.npz`` holding network weights with a policy head
(``NUM_ACTIONS`` logits) and a value head, plus a JSON ``meta`` entry recording the
architecture (``meta["arch"]``; files without it are plain MLPs), the observation
version and the rules it was trained under::

    from koikoi_ai import load_agent
    agent = load_agent("path/to/model.npz")
    action = agent.act(game, player)

Training code (PyTorch) lives outside the package, in ``training/``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from .cards import NUM_CARDS
from .env import _SETS, OBS_VERSION, encode_observation
from .game import KoiKoiGame

MODELS_DIR = Path(__file__).parent / "models"

# Rule fields that do not change how a single decision should be made.
_RULES_IGNORED = {"n_rounds", "reward_mode"}


class MLPPolicy:
    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], policy_head, value_head, meta: dict):
        self.layers = layers
        self.policy_head = policy_head
        self.value_head = value_head
        self.meta = meta

    arch = "mlp"

    @classmethod
    def load(cls, path: str | Path) -> MLPPolicy:
        pol = load_policy(path)
        if not isinstance(pol, cls):
            raise TypeError(f"{path} holds a {pol.arch!r} model, not {cls.arch!r}")
        return pol

    @classmethod
    def from_arrays(cls, z, meta: dict) -> MLPPolicy:
        n = meta["n_hidden_layers"]
        layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]
        return cls(layers, (z["policy_w"], z["policy_b"]), (z["value_w"], z["value_b"]), meta)

    def save(self, path: str | Path) -> None:
        arrays = {}
        for i, (w, b) in enumerate(self.layers):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        arrays["policy_w"], arrays["policy_b"] = self.policy_head
        arrays["value_w"], arrays["value_b"] = self.value_head
        meta = {**self.meta, "n_hidden_layers": len(self.layers)}
        np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)

    def forward(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``obs`` (B, OBS_DIM) -> masked-free logits (B, NUM_ACTIONS), values (B,)."""
        h = obs.astype(np.float32, copy=False)
        for w, b in self.layers:
            h = np.maximum(h @ w + b, 0.0)
        logits = h @ self.policy_head[0] + self.policy_head[1]
        value = (h @ self.value_head[0] + self.value_head[1])[:, 0]
        return logits, value


def _layer_norm(h: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = h.mean(axis=-1, keepdims=True)
    var = h.var(axis=-1, keepdims=True)
    return (h - mu) / np.sqrt(var + eps) * g + b


class ResMLPPolicy:
    """Pre-norm residual MLP::

        h = x @ W_in + b_in
        h = h + W2 relu(W1 LN(h))        (per block)
        h = relu(LN(h)); heads on h
    """

    arch = "resmlp"

    def __init__(self, arrays: dict[str, np.ndarray], meta: dict):
        self.arrays = arrays
        self.meta = meta
        self.n_blocks = meta["n_blocks"]

    @classmethod
    def from_arrays(cls, z, meta: dict) -> ResMLPPolicy:
        return cls({k: z[k] for k in z.files if k != "meta"}, meta)

    def save(self, path: str | Path) -> None:
        meta = {**self.meta, "arch": self.arch, "n_blocks": self.n_blocks}
        np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **self.arrays)

    def forward(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = self.arrays
        h = obs.astype(np.float32, copy=False) @ a["in_w"] + a["in_b"]
        for i in range(self.n_blocks):
            y = _layer_norm(h, a[f"ln{i}_g"], a[f"ln{i}_b"])
            y = np.maximum(y @ a[f"fc{i}a_w"] + a[f"fc{i}a_b"], 0.0)
            h = h + y @ a[f"fc{i}b_w"] + a[f"fc{i}b_b"]
        h = np.maximum(_layer_norm(h, a["out_ln_g"], a["out_ln_b"]), 0.0)
        logits = h @ a["policy_w"] + a["policy_b"]
        value = (h @ a["value_w"] + a["value_b"])[:, 0]
        return logits, value


class CardFormerPolicy:
    """Transformer over the 48 cards plus one global token.

    Each card token is ``card_emb[c] + loc(location bits of c)`` where the location
    bits are the card's entries in the six card sets of the observation; the global
    token embeds the remaining (non-card) features. Pre-norm blocks with multi-head
    self-attention and a ReLU feed-forward. Card tokens give the logits of actions
    0..47, the global token those of STOP / KOIKOI and the value.
    """

    arch = "cardformer"
    _N_CARD_FEATS = NUM_CARDS * len(_SETS)

    def __init__(self, arrays: dict[str, np.ndarray], meta: dict):
        self.arrays = arrays
        self.meta = meta
        self.n_layers = meta["n_layers"]
        self.n_heads = meta["n_heads"]

    @classmethod
    def from_arrays(cls, z, meta: dict) -> CardFormerPolicy:
        return cls({k: z[k] for k in z.files if k != "meta"}, meta)

    def save(self, path: str | Path) -> None:
        meta = {**self.meta, "arch": self.arch, "n_layers": self.n_layers, "n_heads": self.n_heads}
        np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **self.arrays)

    def forward(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = self.arrays
        x = obs.astype(np.float32, copy=False)
        B = x.shape[0]
        k = self._N_CARD_FEATS
        loc = x[:, :k].reshape(B, len(_SETS), NUM_CARDS).transpose(0, 2, 1)  # (B, 48, 6)
        cards = a["card_emb"] + loc @ a["loc_w"] + a["loc_b"]
        glob = (x[:, k:] @ a["glob_w"] + a["glob_b"])[:, None]
        h = np.concatenate([cards, glob], axis=1)  # (B, 49, d)
        d = h.shape[-1]
        nh = self.n_heads
        dh = d // nh
        for i in range(self.n_layers):
            y = _layer_norm(h, a[f"l{i}_ln1_g"], a[f"l{i}_ln1_b"])
            qkv = y @ a[f"l{i}_qkv_w"] + a[f"l{i}_qkv_b"]  # (B, T, 3d)
            q, kk, v = (qkv[..., j * d : (j + 1) * d].reshape(B, -1, nh, dh).transpose(0, 2, 1, 3)
                        for j in range(3))
            att = q @ kk.transpose(0, 1, 3, 2) / np.sqrt(dh)
            att = np.exp(att - att.max(axis=-1, keepdims=True))
            att /= att.sum(axis=-1, keepdims=True)
            y = (att @ v).transpose(0, 2, 1, 3).reshape(B, -1, d)
            h = h + y @ a[f"l{i}_proj_w"] + a[f"l{i}_proj_b"]
            y = _layer_norm(h, a[f"l{i}_ln2_g"], a[f"l{i}_ln2_b"])
            y = np.maximum(y @ a[f"l{i}_ff1_w"] + a[f"l{i}_ff1_b"], 0.0)
            h = h + y @ a[f"l{i}_ff2_w"] + a[f"l{i}_ff2_b"]
        h = _layer_norm(h, a["out_ln_g"], a["out_ln_b"])
        card_logits = (h[:, :NUM_CARDS] @ a["card_head_w"] + a["card_head_b"])[..., 0]
        g = h[:, NUM_CARDS]
        logits = np.concatenate([card_logits, g @ a["glob_head_w"] + a["glob_head_b"]], axis=1)
        value = (g @ a["value_w"] + a["value_b"])[:, 0]
        return logits, value


_ARCHS = {"mlp": MLPPolicy, "resmlp": ResMLPPolicy, "cardformer": CardFormerPolicy}


def load_policy(path: str | Path):
    """Load a model file of any supported architecture."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta["obs_version"] != OBS_VERSION:
            raise ValueError(
                f"{path} was trained on observation version {meta['obs_version']}, "
                f"but this koikoi-ai encodes version {OBS_VERSION}"
            )
        arch = meta.get("arch", "mlp")
        if arch not in _ARCHS:
            raise ValueError(f"{path} uses architecture {arch!r}; this koikoi-ai supports {sorted(_ARCHS)}")
        return _ARCHS[arch].from_arrays(z, meta)


def masked_probs(logits: np.ndarray, mask: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.where(mask > 0, logits / max(temperature, 1e-8), -np.inf)
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


class NNAgent:
    """Plays a trained policy. ``temperature=0`` (default) picks the most likely action,
    which makes the agent deterministic; ``temperature>0`` samples (seeded by ``seed``)."""

    def __init__(self, policy, temperature: float = 0.0, seed: int | None = None,
                 name: str | None = None):
        self.policy = policy
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.name = name or policy.meta.get("name", "nn")
        self._checked_rules: set[int] = set()

    def _check_rules(self, game: KoiKoiGame) -> None:
        trained = self.policy.meta.get("rules")
        if trained is None or id(game.rules) in self._checked_rules:
            return
        self._checked_rules.add(id(game.rules))
        now = game.rules.to_dict()
        diff = sorted(k for k in now if k not in _RULES_IGNORED and trained.get(k) != now[k])
        if diff:
            warnings.warn(f"{self.name} was trained with different rules ({', '.join(diff)}); "
                          "its play under these rules is untested", stacklevel=3)

    def act(self, game: KoiKoiGame, player: int) -> int:
        self._check_rules(game)
        obs = encode_observation(game, player)[None]
        mask = game.action_mask()[None]
        logits, _ = self.policy.forward(obs)
        if self.temperature <= 0:
            return int(np.argmax(np.where(mask[0] > 0, logits[0], -np.inf)))
        p = masked_probs(logits, mask, self.temperature)[0]
        return int(self.rng.choice(len(p), p=p))


def load_agent(name_or_path: str | Path, **kwargs) -> NNAgent:
    """Load a bundled model by name (e.g. ``"ppo-v1"``) or an ``.npz`` file path."""
    p = Path(name_or_path)
    if not p.suffix:
        p = MODELS_DIR / f"{name_or_path}.npz"
        if not p.exists():
            available = sorted(f.stem for f in MODELS_DIR.glob("*.npz"))
            raise FileNotFoundError(f"no bundled model {name_or_path!r}; available: {available}")
    return NNAgent(load_policy(p), **kwargs)
