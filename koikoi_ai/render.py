"""Plain-text rendering (from one player's point of view)."""

from __future__ import annotations

from . import yaku as Y
from .cards import card_str
from .game import KoiKoiGame


def _cards(s) -> str:
    return " ".join(f"[{c:2d}]{card_str(c)}" for c in sorted(s)) or "-"


def render_text(game: KoiKoiGame, player: int) -> str:
    opp = 1 - player
    lines = [
        f"=== 第{game.round_index + 1}/{game.rules.n_rounds}局  得点 あなた {game.scores[player]} - 相手 {game.scores[opp]}"
        f"  親: {'あなた' if game.oya == player else '相手'}  山札 {len(game.deck)} ===",
        f"相手の取り札: {_cards(game.captured[opp])}  役 {Y.evaluate(game.captured[opp], game.rules) or '-'}",
        f"相手の手札: {len(game.hands[opp])}枚  こいこい {game.koikoi_counts[opp]}回",
        f"場: {_cards(game.field)}",
        f"あなたの取り札: {_cards(game.captured[player])}  役 {Y.evaluate(game.captured[player], game.rules) or '-'}",
        f"あなたの手札: {_cards(game.hands[player])}",
    ]
    if game.pending is not None:
        lines.append(f"取り合わせ中の札: [{game.pending:2d}]{card_str(game.pending)}")
    return "\n".join(lines)
