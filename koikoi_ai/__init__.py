"""koikoi-ai: a Hanafuda Koi-Koi environment for game-AI research."""

from .agents import GreedyAgent, RandomAgent
from .cards import CARDS, Card, Kind
from .env import OBS_DIM, OBS_VERSION, KoiKoiEnv, encode_observation
from .game import ACTION_KOIKOI, ACTION_STOP, NUM_ACTIONS, KoiKoiGame, Phase, RoundResult
from .nn import NNAgent, load_agent
from .rules import DEFAULT_RULES, RuleConfig
from .vec import SubprocVecKoiKoi, VecKoiKoi
from .yaku import evaluate as evaluate_yaku

__version__ = "1.0.0"

__all__ = [
    "ACTION_KOIKOI", "ACTION_STOP", "CARDS", "Card", "DEFAULT_RULES", "GreedyAgent", "Kind",
    "KoiKoiEnv", "KoiKoiGame", "NNAgent", "NUM_ACTIONS", "OBS_DIM", "OBS_VERSION", "Phase", "RandomAgent", "RoundResult",
    "RuleConfig", "SubprocVecKoiKoi", "VecKoiKoi", "encode_observation", "evaluate_yaku", "load_agent",
]
