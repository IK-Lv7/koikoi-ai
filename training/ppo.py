"""PPO self-play training for Koi-Koi.

    python training/ppo.py --out runs/ppo1 --hours 1

Both seats are played by the current policy and both seats' decisions are training
data. A seat's transition runs from one of its decisions to its next one; the reward
is the round points it gained or lost in between (whoever acted). Transitions still
open when a rollout ends are left out of that update.

With ``--episode round`` (default) value targets stop at the end of each round:
a decision barely affects later rounds, so their points would only add noise. The
match situation (scores, round number) is still part of the observation.

With ``--pool-frac`` > 0 that share of the matches pits the learner against a frozen
past snapshot (one sampled per rollout); only the learner's decisions there are
training data. This keeps the policy from drifting into strategies that only work
against its current self.

``--fixed-opponent model.npz`` trains a fresh learner against that one frozen model
in every match (a best-response run). How far it ends up beating the model measures
how exploitable the model is.

Checkpoints are written as NumPy ``.npz`` files loadable with
``koikoi_ai.load_agent`` (no PyTorch needed to play).

A run can be stopped (Ctrl+C or ``kill``) and continued with ``--resume runs/ppo1``:
``resume.pt`` holds the weights, optimiser, snapshot pool, RNG states and the
training time used, so the lr / entropy schedules carry on where they were. It is
rewritten at every evaluation and on exit, so a crash loses at most ``--eval-every``
iterations. The rollout envs start fresh matches, so a resumed run is not
bit-identical to an uninterrupted one.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from koikoi_ai import OBS_DIM, OBS_VERSION, KoiKoiGame, RuleConfig, SubprocVecKoiKoi
from koikoi_ai.agents import make_agent
from koikoi_ai.env import encode_observation
from koikoi_ai.game import NUM_ACTIONS
from koikoi_ai.cards import NUM_CARDS
from koikoi_ai.nn import CardFormerPolicy, MLPPolicy, NNAgent, ResMLPPolicy, load_policy


class Net(nn.Module):
    def __init__(self, hidden=(512, 512, 256)):
        super().__init__()
        dims = (OBS_DIM, *hidden)
        self.body = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.pi = nn.Linear(hidden[-1], NUM_ACTIONS)
        self.v = nn.Linear(hidden[-1], 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, x):
        for layer in self.body:
            x = F.relu(layer(x))
        return self.pi(x), self.v(x).squeeze(-1)

    def to_numpy_policy(self, meta: dict) -> MLPPolicy:
        def wb(layer):
            return (layer.weight.detach().cpu().numpy().T.copy(), layer.bias.detach().cpu().numpy().copy())

        return MLPPolicy([wb(l) for l in self.body], wb(self.pi), wb(self.v), meta)

    def load_numpy_policy(self, pol: MLPPolicy) -> None:
        def put(layer, wb):
            layer.weight.data.copy_(torch.as_tensor(wb[0].T))
            layer.bias.data.copy_(torch.as_tensor(wb[1]))

        for layer, wb in zip(self.body, pol.layers, strict=True):
            put(layer, wb)
        put(self.pi, pol.policy_head)
        put(self.v, pol.value_head)


class ResNet(nn.Module):
    """Pre-norm residual MLP; mirrors :class:`koikoi_ai.nn.ResMLPPolicy`."""

    def __init__(self, width=512, n_blocks=4):
        super().__init__()
        self.inp = nn.Linear(OBS_DIM, width)
        self.lns = nn.ModuleList(nn.LayerNorm(width) for _ in range(n_blocks))
        self.fca = nn.ModuleList(nn.Linear(width, width) for _ in range(n_blocks))
        self.fcb = nn.ModuleList(nn.Linear(width, width) for _ in range(n_blocks))
        self.out_ln = nn.LayerNorm(width)
        self.pi = nn.Linear(width, NUM_ACTIONS)
        self.v = nn.Linear(width, 1)
        for fc in self.fcb:  # blocks start close to identity
            nn.init.zeros_(fc.weight)
            nn.init.zeros_(fc.bias)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, x):
        h = self.inp(x)
        for ln, fa, fb in zip(self.lns, self.fca, self.fcb):
            h = h + fb(F.relu(fa(ln(h))))
        h = F.relu(self.out_ln(h))
        return self.pi(h), self.v(h).squeeze(-1)

    def _pairs(self):
        yield "in", self.inp
        for i, (ln, fa, fb) in enumerate(zip(self.lns, self.fca, self.fcb)):
            yield f"ln{i}", ln
            yield f"fc{i}a", fa
            yield f"fc{i}b", fb
        yield "out_ln", self.out_ln
        yield "policy", self.pi
        yield "value", self.v

    def to_numpy_policy(self, meta: dict) -> ResMLPPolicy:
        arrays = {}
        for name, mod in self._pairs():
            w, b = mod.weight.detach().cpu().numpy(), mod.bias.detach().cpu().numpy()
            if isinstance(mod, nn.LayerNorm):
                arrays[f"{name}_g"], arrays[f"{name}_b"] = w.copy(), b.copy()
            else:
                arrays[f"{name}_w"], arrays[f"{name}_b"] = w.T.copy(), b.copy()
        return ResMLPPolicy(arrays, {**meta, "n_blocks": len(self.lns)})

    def load_numpy_policy(self, pol: ResMLPPolicy) -> None:
        a = pol.arrays
        for name, mod in self._pairs():
            if isinstance(mod, nn.LayerNorm):
                w, b = a[f"{name}_g"], a[f"{name}_b"]
            else:
                w, b = a[f"{name}_w"].T, a[f"{name}_b"]
            mod.weight.data.copy_(torch.as_tensor(w))
            mod.bias.data.copy_(torch.as_tensor(b))


class CardFormer(nn.Module):
    """Transformer over cards; mirrors :class:`koikoi_ai.nn.CardFormerPolicy`."""

    N_CARD_FEATS = CardFormerPolicy._N_CARD_FEATS

    def __init__(self, d=128, n_layers=4, n_heads=4, ff=256):
        super().__init__()
        n_sets = self.N_CARD_FEATS // NUM_CARDS
        self.n_heads = n_heads
        self.card_emb = nn.Parameter(torch.randn(NUM_CARDS, d) * 0.02)
        self.loc = nn.Linear(n_sets, d)
        self.glob = nn.Linear(OBS_DIM - self.N_CARD_FEATS, d)
        self.ln1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.qkv = nn.ModuleList(nn.Linear(d, 3 * d) for _ in range(n_layers))
        self.proj = nn.ModuleList(nn.Linear(d, d) for _ in range(n_layers))
        self.ln2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.ff1 = nn.ModuleList(nn.Linear(d, ff) for _ in range(n_layers))
        self.ff2 = nn.ModuleList(nn.Linear(ff, d) for _ in range(n_layers))
        self.out_ln = nn.LayerNorm(d)
        self.card_head = nn.Linear(d, 1)
        self.glob_head = nn.Linear(d, 2)
        self.v = nn.Linear(d, 1)
        for head in (self.card_head, self.glob_head):
            nn.init.orthogonal_(head.weight, 0.01)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        B = x.shape[0]
        k = self.N_CARD_FEATS
        loc = x[:, :k].reshape(B, -1, NUM_CARDS).transpose(1, 2)
        h = torch.cat([self.card_emb + self.loc(loc), self.glob(x[:, k:])[:, None]], dim=1)
        nh = self.n_heads
        for ln1, qkv, proj, ln2, ff1, ff2 in zip(self.ln1, self.qkv, self.proj, self.ln2, self.ff1, self.ff2):
            q, kk, v = qkv(ln1(h)).reshape(B, h.shape[1], 3, nh, -1).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(q, kk, v)
            h = h + proj(y.transpose(1, 2).reshape(B, h.shape[1], -1))
            h = h + ff2(F.relu(ff1(ln2(h))))
        h = self.out_ln(h)
        g = h[:, NUM_CARDS]
        logits = torch.cat([self.card_head(h[:, :NUM_CARDS]).squeeze(-1), self.glob_head(g)], dim=1)
        return logits, self.v(g).squeeze(-1)

    def _mods(self):
        yield "loc", self.loc
        yield "glob", self.glob
        for i in range(len(self.qkv)):
            for name in ("ln1", "qkv", "proj", "ln2", "ff1", "ff2"):
                yield f"l{i}_{name}", getattr(self, name)[i]
        yield "out_ln", self.out_ln
        yield "card_head", self.card_head
        yield "glob_head", self.glob_head
        yield "value", self.v

    def to_numpy_policy(self, meta: dict) -> CardFormerPolicy:
        arrays = {"card_emb": self.card_emb.detach().cpu().numpy().copy()}
        for name, mod in self._mods():
            w, b = mod.weight.detach().cpu().numpy(), mod.bias.detach().cpu().numpy()
            if isinstance(mod, nn.LayerNorm):
                arrays[f"{name}_g"], arrays[f"{name}_b"] = w.copy(), b.copy()
            else:
                arrays[f"{name}_w"], arrays[f"{name}_b"] = w.T.copy(), b.copy()
        return CardFormerPolicy(arrays, {**meta, "n_layers": len(self.qkv), "n_heads": self.n_heads})

    def load_numpy_policy(self, pol: CardFormerPolicy) -> None:
        a = pol.arrays
        self.card_emb.data.copy_(torch.as_tensor(a["card_emb"]))
        for name, mod in self._mods():
            if isinstance(mod, nn.LayerNorm):
                w, b = a[f"{name}_g"], a[f"{name}_b"]
            else:
                w, b = a[f"{name}_w"].T, a[f"{name}_b"]
            mod.weight.data.copy_(torch.as_tensor(w))
            mod.bias.data.copy_(torch.as_tensor(b))


def build_net(arch: str, width: int, blocks: int, heads: int = 4) -> nn.Module:
    if arch == "mlp":
        return Net((512, 512, 256))
    if arch == "resmlp":
        return ResNet(width, blocks)
    return CardFormer(width, blocks, heads, 2 * width)


def arch_meta(arch: str, width: int, blocks: int, heads: int = 4) -> dict:
    if arch == "mlp":
        return {"arch": "mlp", "hidden": [512, 512, 256]}
    if arch == "resmlp":
        return {"arch": "resmlp", "width": width, "n_blocks": blocks}
    return {"arch": "cardformer", "d_model": width, "n_layers": blocks, "n_heads": heads}


def net_from_policy(pol) -> nn.Module:
    """Torch copy of a loaded NumPy policy (for frozen opponents)."""
    if isinstance(pol, MLPPolicy):
        net = Net(tuple(w.shape[1] for w, _ in pol.layers))
    elif isinstance(pol, ResMLPPolicy):
        net = ResNet(pol.arrays["in_w"].shape[1], pol.n_blocks)
    else:
        a = pol.arrays
        net = CardFormer(a["card_emb"].shape[1], pol.n_layers, pol.n_heads, a["l0_ff1_w"].shape[1])
    net.load_numpy_policy(pol)
    return net


def masked_logits(logits, mask):
    return logits.masked_fill(mask == 0, -1e9)


# ------------------------------------------------------------------ evaluation
def evaluate_vs(net, opponent, n_matches, rules, device, seed=10_000):
    """Model vs ``opponent`` (an ``act(game, player)`` agent), greedy decoding, seats
    alternating by match. Returns win rate (draws = 0.5) and mean point diff."""
    games = [KoiKoiGame(rules, seed=seed + i) for i in range(n_matches)]
    seat = [i % 2 for i in range(n_matches)]
    active = list(range(n_matches))
    net.eval()
    while active:
        rows, obs, masks = [], [], []
        still = []
        for i in active:
            g = games[i]
            while not g.done and g.current_player != seat[i]:
                g.step(opponent.act(g, g.current_player))
            if g.done:
                continue
            still.append(i)
            rows.append(i)
            obs.append(encode_observation(g, seat[i]))
            masks.append(g.action_mask())
        active = still
        if not rows:
            break
        with torch.no_grad():
            o = torch.as_tensor(np.stack(obs), device=device)
            m = torch.as_tensor(np.stack(masks), device=device)
            logits, _ = net(o)
            acts = masked_logits(logits, m).argmax(-1).cpu().numpy()
        for i, a in zip(rows, acts):
            games[i].step(int(a))
    net.train()
    diffs = np.array([g.scores[s] - g.scores[1 - s] for g, s in zip(games, seat)], dtype=float)
    win_rate = float(((diffs > 0) + 0.5 * (diffs == 0)).mean())
    return win_rate, float(diffs.mean()), float(diffs.std(ddof=1) / np.sqrt(len(diffs)))


# ----------------------------------------------------------------------- PPO
def compute_gae(seat, rew, val, term, gamma, lam):
    """Per-seat GAE over a (T, N) rollout. Returns advantages, returns, valid mask."""
    T, N = seat.shape
    nxt = np.full((T, N), -1, dtype=np.int64)
    upcoming = np.full((N, 2), -1, dtype=np.int64)
    cols = np.arange(N)
    for t in range(T - 1, -1, -1):
        nxt[t] = upcoming[cols, seat[t]]
        upcoming[cols, seat[t]] = t
    valid = term | (nxt >= 0)
    adv = np.zeros((T, N), dtype=np.float32)
    for t in range(T - 1, -1, -1):
        has_next = (nxt[t] >= 0) & ~term[t]
        j = np.where(has_next, nxt[t], 0)
        next_v = np.where(has_next, val[j, cols], 0.0)
        next_adv = np.where(has_next, adv[j, cols], 0.0)
        delta = rew[t] + gamma * next_v - val[t]
        # an open transition has no target; predecessors bootstrap from its value alone
        adv[t] = np.where(valid[t], delta + gamma * lam * next_adv, 0.0)
    return adv, adv + val, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="run directory (required unless --resume)")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--envs-per-worker", type=int, default=64)
    ap.add_argument("--rollout", type=int, default=128, help="env steps per update")
    ap.add_argument("--arch", choices=("mlp", "resmlp", "cardformer"), default="mlp")
    ap.add_argument("--width", type=int, default=512, help="resmlp width / cardformer d_model")
    ap.add_argument("--blocks", type=int, default=4, help="resmlp residual blocks / cardformer layers")
    ap.add_argument("--heads", type=int, default=4, help="cardformer attention heads")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-final", type=float, help="anneal lr linearly to this by the end (default: constant)")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--ent-final", type=float, help="anneal the entropy bonus linearly to this")
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--reward-scale", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-matches", type=int, default=400)
    ap.add_argument("--eval-opponent", default="greedy",
                    help="agent to evaluate against: a baseline, bundled model name or .npz")
    ap.add_argument("--episode", choices=("round", "match"), default="round",
                    help="where value targets stop (see module docstring)")
    ap.add_argument("--pool-frac", type=float, default=0.25,
                    help="share of matches played against a past snapshot")
    ap.add_argument("--pool-every", type=int, default=20, help="iterations between snapshots")
    ap.add_argument("--pool-size", type=int, default=50)
    ap.add_argument("--init", help="start from the weights of a last.pt")
    ap.add_argument("--fixed-opponent", help="best-response run against this .npz model")
    ap.add_argument("--opponent-temp", type=float, default=1.0,
                    help="sampling temperature of the fixed opponent (0 = always its top action)")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA (for cardformer)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", metavar="RUN_DIR",
                    help="continue the run in RUN_DIR with its saved arguments (other options are ignored)")
    ap.add_argument("--hours-total", type=float,
                    help="with --resume: change the run's total length (the schedules stretch to it)")
    args = ap.parse_args()
    state = None
    if args.resume:
        run_dir, hours_total = args.resume, args.hours_total
        args = argparse.Namespace(**json.loads((Path(run_dir) / "args.json").read_text()))
        args.out = run_dir
        if hours_total is not None:
            args.hours = hours_total
        state = torch.load(Path(run_dir) / "resume.pt", map_location="cpu", weights_only=False)
    elif not args.out:
        ap.error("--out is required")
    if args.fixed_opponent:
        args.pool_frac = 1.0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved_args = {k: v for k, v in vars(args).items() if k not in ("resume", "hours_total")}
    (out / "args.json").write_text(json.dumps(saved_args, indent=2))
    # ``kill`` (SIGTERM) should save like Ctrl+C does
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rules = RuleConfig()
    net = build_net(args.arch, args.width, args.blocks, args.heads).to(device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=device)["net"])
    pool: list[dict] = []  # past snapshots (state dicts on the CPU)
    if args.fixed_opponent:
        fixed = load_policy(args.fixed_opponent)
        opp_net = net_from_policy(fixed).to(device).eval()
    else:
        opp_net = build_net(args.arch, args.width, args.blocks, args.heads).to(device).eval()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    meta = {"obs_version": OBS_VERSION, "rules": rules.to_dict(), **arch_meta(args.arch, args.width, args.blocks, args.heads),
            "algo": "ppo-selfplay", "train_args": saved_args}
    it, total_steps, elapsed0, best = 0, 0, 0.0, -1.0
    if state is not None:
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        pool = state["pool"]
        it, total_steps, elapsed0, best = state["iter"], state["steps"], state["elapsed"], state["best"]
        torch.set_rng_state(state["torch_rng"])
        rng.bit_generator.state = state["np_rng"]
        print(f"resumed {out} at iteration {it} ({elapsed0 / 3600:.2f} of {args.hours} h)", flush=True)
    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}", flush=True)

    def run(model, x):
        if not args.amp:
            return model(x)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            lg, vv = model(x)
        return lg.float(), vv.float()
    log = open(out / "log.jsonl", "a")

    env = SubprocVecKoiKoi(args.workers, args.envs_per_worker, rules, seed=args.seed)
    N, T = env.n_envs, args.rollout
    obs, mask, player = env.reset()
    b_obs = np.zeros((T, N, OBS_DIM), np.float32)
    b_mask = np.zeros((T, N, NUM_ACTIONS), np.int8)
    b_act = np.zeros((T, N), np.int64)
    b_logp = np.zeros((T, N), np.float32)
    b_val = np.zeros((T, N), np.float32)
    b_seat = np.zeros((T, N), np.int64)
    b_rew = np.zeros((T, N), np.float32)
    b_term = np.zeros((T, N), bool)
    b_own = np.ones((T, N), bool)  # False for decisions made by the pool opponent
    cols = np.arange(N)
    n_pool = int(N * args.pool_frac)
    pool_rows = cols < n_pool
    learner_seat = cols % 2  # only used on pool rows

    t_start = time.time() - elapsed0

    def save_resume():
        tmp = out / "resume.pt.tmp"
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "pool": pool, "iter": it,
                    "steps": total_steps, "elapsed": time.time() - t_start, "best": best,
                    "torch_rng": torch.get_rng_state(), "np_rng": rng.bit_generator.state}, tmp)
        tmp.replace(out / "resume.pt")

    try:
        while time.time() - t_start < args.hours * 3600:
            it += 1
            t0 = time.time()
            frac = min((t0 - t_start) / (args.hours * 3600), 1.0)
            if args.lr_final is not None:
                for g in opt.param_groups:
                    g["lr"] = args.lr + (args.lr_final - args.lr) * frac
            ent_coef = args.ent if args.ent_final is None else args.ent + (args.ent_final - args.ent) * frac
            b_rew[:] = 0
            b_term[:] = False
            last = np.full((N, 2), -1, np.int64)  # rollout index of each seat's open transition
            use_pool = bool(args.fixed_opponent) or (n_pool > 0 and len(pool) > 0)
            if use_pool and not args.fixed_opponent:
                opp_net.load_state_dict(pool[rng.integers(len(pool))])
            net.eval()
            for t in range(T):
                with torch.no_grad():
                    o = torch.as_tensor(obs, device=device)
                    m = torch.as_tensor(mask, device=device)
                    logits, v = run(net, o)
                    dist = torch.distributions.Categorical(logits=masked_logits(logits, m))
                    a = dist.sample()
                    b_logp[t] = dist.log_prob(a).cpu().numpy()
                    b_val[t] = v.cpu().numpy()
                    a = a.cpu().numpy()
                    opp = pool_rows & (player != learner_seat) if use_pool else np.zeros(N, bool)
                    if opp.any():
                        ol = masked_logits(run(opp_net, o[opp])[0], m[opp])
                        if args.fixed_opponent and args.opponent_temp <= 0:
                            a[opp] = ol.argmax(-1).cpu().numpy()
                        else:
                            temp = args.opponent_temp if args.fixed_opponent else 1.0
                            a[opp] = torch.distributions.Categorical(logits=ol / temp).sample().cpu().numpy()
                b_obs[t], b_mask[t], b_seat[t], b_act[t], b_own[t] = obs, mask, player, a, ~opp
                last[cols[~opp], player[~opp]] = t
                obs, mask, player, rewards, dones, round_dones = env.step(a)
                cut = round_dones if args.episode == "round" else dones
                for s in (0, 1):
                    has = last[:, s] >= 0
                    b_rew[last[has, s], cols[has]] += rewards[has, s] * args.reward_scale
                    ended = has & cut
                    b_term[last[ended, s], cols[ended]] = True
                last[cut] = -1
            net.train()
            t_roll = time.time() - t0

            adv, ret, valid = compute_gae(b_seat, b_rew, b_val, b_term, args.gamma, args.lam)
            idx = np.flatnonzero((valid & b_own).ravel())
            f_obs = torch.as_tensor(b_obs.reshape(T * N, -1)[idx], device=device)
            f_mask = torch.as_tensor(b_mask.reshape(T * N, -1)[idx], device=device)
            f_act = torch.as_tensor(b_act.ravel()[idx], device=device)
            f_logp = torch.as_tensor(b_logp.ravel()[idx], device=device)
            f_adv = torch.as_tensor(adv.ravel()[idx], device=device)
            f_ret = torch.as_tensor(ret.ravel()[idx], device=device)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            n = len(idx)
            stats = []
            for _ in range(args.epochs):
                perm = torch.randperm(n, device=device)
                for k in range(0, n, args.minibatch):
                    j = perm[k : k + args.minibatch]
                    logits, v = run(net, f_obs[j])
                    dist = torch.distributions.Categorical(logits=masked_logits(logits, f_mask[j]))
                    logp = dist.log_prob(f_act[j])
                    ratio = (logp - f_logp[j]).exp()
                    pg = -torch.min(ratio * f_adv[j], ratio.clamp(1 - args.clip, 1 + args.clip) * f_adv[j]).mean()
                    vl = F.mse_loss(v, f_ret[j])
                    # entropy only over legal actions (masked logits give ~0 prob elsewhere)
                    ent = dist.entropy().mean()
                    loss = pg + args.vf * vl - ent_coef * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    with torch.no_grad():
                        kl = (f_logp[j] - logp).mean().item()
                    stats.append((pg.item(), vl.item(), ent.item(), kl))
            total_steps += T * N
            if n_pool > 0 and not args.fixed_opponent and it % args.pool_every == 0:
                pool.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
                del pool[: -args.pool_size]
            pg, vl, ent, kl = np.mean(stats, axis=0)
            rec = {"iter": it, "steps": total_steps, "elapsed": round(time.time() - t_start, 1),
                   "sps": round(T * N / (time.time() - t0)), "rollout_s": round(t_roll, 2),
                   "pg": round(pg, 4), "vf": round(vl, 4), "ent": round(ent, 4), "kl": round(kl, 5),
                   "matches": len(env.pop_finished())}
            if it % args.eval_every == 0:
                eval_opp = (NNAgent(fixed, temperature=args.opponent_temp, seed=it) if args.fixed_opponent
                            else make_agent(args.eval_opponent))
                wr, diff, se = evaluate_vs(net, eval_opp, args.eval_matches, rules, device)
                rec.update(eval_vs=getattr(eval_opp, "name", "?"), eval_wr=round(wr, 4),
                           eval_diff=round(diff, 2), eval_se=round(se, 2))
                net.to_numpy_policy({**meta, "iter": it, "steps": total_steps}).save(out / f"ckpt_{it:05d}.npz")
                if wr > best:
                    best = wr
                    net.to_numpy_policy({**meta, "iter": it, "steps": total_steps}).save(out / "best.npz")
                save_resume()
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    finally:
        env.close()
        save_resume()
        net.to_numpy_policy({**meta, "iter": it, "steps": total_steps}).save(out / "last.npz")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "iter": it, "steps": total_steps},
                   out / "last.pt")


if __name__ == "__main__":
    main()
