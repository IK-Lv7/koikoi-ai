"""Play Koi-Koi against a baseline agent in the terminal: ``koikoi-play``."""

from __future__ import annotations

import argparse

from .agents import agent_names, make_agent
from .cards import card_str
from .game import ACTION_KOIKOI, ACTION_STOP, KoiKoiGame, Phase
from .render import render_text
from .rules import RuleConfig


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="greedy",
                    help=f"{', '.join(agent_names())}, or a .npz model path")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    g = KoiKoiGame(RuleConfig(n_rounds=args.rounds), seed=args.seed)
    bot = make_agent(args.opponent)
    me = 0
    n_hist = 0
    while not g.done:
        if g.current_player != me:
            g.step(bot.act(g, 1 - me))
        else:
            print("\n" + render_text(g, me))
            legal = g.legal_actions()
            if g.phase == Phase.KOIKOI:
                prompt = f"役ができました {g.yaku_of(me)}。 0=あがり 1=こいこい > "
                choice = input(prompt).strip()
                g.step(ACTION_KOIKOI if choice == "1" and ACTION_KOIKOI in legal else ACTION_STOP)
            else:
                what = "出す札" if g.phase == Phase.PLAY else "取る札"
                opts = " ".join(f"{a}:{card_str(a)}" for a in legal)
                while True:
                    s = input(f"{what}の番号 ({opts}) > ").strip()
                    if s.isdigit() and int(s) in legal:
                        g.step(int(s))
                        break
        while n_hist < len(g.history):
            r = g.history[n_hist]
            n_hist += 1
            who = "引き分け" if r.winner is None else ("あなた" if r.winner == me else "相手")
            print(f"\n--- 第{r.round_index + 1}局 終了: 勝者 {who} {r.points}点 {r.yaku} ---")
    print(f"\n最終スコア あなた {g.scores[me]} - 相手 {g.scores[1 - me]}")


if __name__ == "__main__":
    main()
