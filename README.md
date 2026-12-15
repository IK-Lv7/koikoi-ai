# koikoi-ai

花札「こいこい」のゲームAI・強化学習用の環境です。学習済みの対戦相手AIを同梱しています。

A Hanafuda Koi-Koi environment for game-AI and reinforcement-learning research, with bundled opponent models.

- 依存は NumPy のみ
- PettingZoo AEC 形式の API（action mask 付き、PettingZoo 本体は不要）
- ルールは `RuleConfig` で切り替え可能
- 対戦相手AIは3段階。CPU だけで動き、PyTorch は不要（[Hugging Face](https://huggingface.co/IKLv7/koikoi-ai) にも公開）

## インストール

```bash
pip install git+https://github.com/IK-Lv7/koikoi-ai
```

## 使い方

対戦相手AIに手を選ばせる:

```python
from koikoi_ai import KoiKoiGame, load_agent

game = KoiKoiGame(seed=0)
ai = load_agent("ppo-v1-strong")
action = ai.act(game, game.current_player)
```

環境のループ:

```python
import numpy as np
from koikoi_ai import KoiKoiEnv, RuleConfig

env = KoiKoiEnv(RuleConfig())
env.reset(seed=0)
rng = np.random.default_rng(0)
for agent in env.agent_iter():
    obs, reward, term, trunc, info = env.last()
    action = None if term or trunc else int(rng.choice(np.flatnonzero(obs["action_mask"])))
    env.step(action)
print(env.game.scores)
```

ターミナルで対戦・評価:

```bash
koikoi-play --opponent ppo-v1-medium
koikoi-arena ppo-v1-strong greedy -n 4000
```

## 対戦相手AI

| 名前 | モデル | 対 greedy | 対 random |
|---|---|---|---|
| `ppo-v1-strong` | Transformer | 76.1%（+26.7点） | 99.5%（+116.8点） |
| `ppo-v1-medium` | MLP | 49.2%（+0.2点） | 96.9%（+82.6点） |
| `ppo-v1-weak` | MLP | 25.1%（−19.6点） | 89.7%（+54.7点） |

勝率は行のAIから見た値で、括弧内は1試合あたりの平均点差です。

- 研究で使う場合は、モデル名を明記してください。`ppo-v1-*` の中身は今後変更しません。改良版は別の名前で追加します。
- 既定では最も確率の高い手を選ぶので、毎回同じ手を打ちます。`load_agent(name, temperature=1.0, seed=0)` とすると、確率に従って手を選びます。
- 既定のルール（`RuleConfig()`）で学習しています。ほかのルールで使うと警告が出ます（`n_rounds` と `reward_mode` は除きます）。
- `strong` だけを相手に1時間学習させた攻略用のAIを2種類（Transformer と MLP）作りましたが、どちらも `strong` に勝ち越せませんでした。

## 評価方法

結果を比べるときは、次の条件にそろえてください。

```python
from koikoi_ai import RuleConfig
from koikoi_ai.arena import evaluate

stats = evaluate(agent_a, agent_b, n_games=4000, rules=RuleConfig(), seed=0)
```

12局 × 4,000試合、席は1試合ごとに交代、試合のシードは0〜3999です。

## 行動と観測

- 行動: `Discrete(50)`。0〜47 は札（出す札、または取る札）、48 は STOP（あがり）、49 は KOIKOI です。
- 観測: `float32[315]`。自分の手札、場、両者の取り札、未公開の札、手番の段階、月、点数などを並べたものです。相手の手札は見えません。形式は `OBS_VERSION = 1` で固定しています。
- 報酬: 既定では各局の終わりに、その局で動いた点数（ゼロサム）が入ります。

## ルール

既定は 12局、手札・場札とも8枚、こいこいは何回でも可、7点以上で2倍、相手がこいこいしていればさらに2倍です。花見で一杯・月見で一杯あり、手役なし。すべて `RuleConfig` で変更できます。結果を報告するときは `RuleConfig().to_dict()` も添えてください。

## 学習

`training/ppo.py` に PPO の自己対戦スクリプトがあります（`pip install -e ".[train]"`）。

## ライセンス

MIT
