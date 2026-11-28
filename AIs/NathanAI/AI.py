"""
Nathan AI - NEAT version.

Same shape as before: an OVERLORD picks a strategy each turn (explore / build / combat) and
the chosen SPECIALIST picks the move. What changed:

  * All four brains are NEAT genomes (see neat.py), so their topology evolves.
  * A specialist no longer maps "output k -> k-th candidate move". It scores EVERY legal move
    with one small shared network (move features + situation features -> one number) and
    plays the best-scoring one. That is a far better fit for NEAT: tiny inputs, one output,
    and the same skill applies wherever on the board the move is.
  * Decisions only use what the fogged observation shows (no peeking at the true board).
    The true board is still used to compute REWARDS, which is fine because rewards are only
    a training signal.
  * Fixed from the old version: neutral tiles were never counted, the neutral/castle move
    bonuses never fired, the overlord fitness counted the per-turn rewards twice, and
    total_eliminations was never incremented.
"""

import math
import random
from dataclasses import dataclass

import numpy as np

from . import helpers
from .neat import FeedForwardNetwork
from Game.generals_game import Action

PLAYER_ID = 0

# The overlord ignores its network this often and picks a random strategy (kept from the old AI).
RANDOM_STRATEGY_CHANCE = 0.20

STRATEGY_NAMES = {0: "explore", 1: "build", 2: "combat"}


# ============================================================
# Metrics
# ============================================================

class GameMetrics:
    def __init__(self):
        self.records = []
        self.explore_fitness = 0.0
        self.build_fitness = 0.0
        self.combat_fitness = 0.0
        self.overlord_fitness = 0.0
        self.strategy_usage = {0: 0, 1: 0, 2: 0}
        self.combat_opportunities = 0
        self.strategy_history = []
        self.total_eliminations = 0
        self.pending_record = None


@dataclass
class TurnRecord:
    turn: int
    strategy_id: int
    before: dict          # true-state snapshot when the move was chosen
    enemy_seen: bool
    neutral_seen: int


# ============================================================
# Brains
# ============================================================

class OverlordAI:
    def __init__(self, genome, rng=None):
        self.net = FeedForwardNetwork(genome)
        self.rng = rng or random.Random()
        self.last_random = False          # True when the last pick was the random-strategy override

    def choose_strategy(self, global_vec):
        self.last_random = self.rng.random() < RANDOM_STRATEGY_CHANCE
        if self.last_random:
            return self.rng.randrange(3)
        return int(np.argmax(self.net.forward(global_vec[None, :])[0]))


class SpecialistAI:
    def __init__(self, genome):
        self.net = FeedForwardNetwork(genome)

    def choose_move(self, inputs):
        """inputs: (n_moves, N_ACTION + N_GLOBAL) -> index of the best-scoring move."""
        return int(np.argmax(self.net.forward(inputs)[:, 0]))


# ============================================================
# AI container
# ============================================================

def _round_values(values):
    return {n: round(v, 4) for n, v in values.items()}


class AI:
    def __init__(self, genome_package, player_id=PLAYER_ID, rng=None, record_trace=False):
        self.player_id = player_id
        # When record_trace is on (main.py does this for the one game that gets replayed), every
        # decision is stored with the real network values, so the visualizer can show the brain
        # "thinking". It is off for normal training games.
        self.trace = [] if record_trace else None
        self.overlord = OverlordAI(genome_package["overlord"], rng)
        self.specialists = {
            0: SpecialistAI(genome_package["explore"]),
            1: SpecialistAI(genome_package["build"]),
            2: SpecialistAI(genome_package["combat"]),
        }
        self.metrics = GameMetrics()
        self._seen_turn = None
        self._finalized = False

    # ---------- one turn ----------
    def take_turn(self, env):
        pid = self.player_id
        if env.game_over or pid in env.eliminated_players or env.has_player_submitted(pid):
            return None

        obs = env.get_observation(pid)
        grid = helpers.parse_observation(obs)
        sit = helpers.analyze(obs, grid, pid)

        after = self._snapshot(env, obs, sit)
        credited = self._new_eliminations(env)
        if self.metrics.pending_record is not None:
            process_record(self.metrics, self.metrics.pending_record, after, credited)
            self.metrics.pending_record = None

        cand = helpers.candidate_moves(grid, pid)
        if cand is None:
            if self.trace is not None:
                self.trace.append({"turn": env.turn, "pass": True})
            env.submit_action(pid, Action.pass_action())
            return None

        strategy = self.overlord.choose_strategy(sit.global_vec)

        feats = helpers.action_features(grid, cand, sit, pid)
        inputs = np.hstack([feats, np.broadcast_to(sit.global_vec, (feats.shape[0], sit.global_vec.size))])
        k = self.specialists[strategy].choose_move(inputs)

        sy, sx, dy, dx, half = cand
        action = Action(source=(int(sx[k]), int(sy[k])), destination=(int(dx[k]), int(dy[k])), half=bool(half[k]))

        if self.trace is not None:
            self.trace.append({
                "turn": env.turn,
                "strategy": strategy,
                "random": self.overlord.last_random,
                "ov": _round_values(self.overlord.net.node_values(sit.global_vec)),
                "sp": _round_values(self.specialists[strategy].net.node_values(inputs[k])),
                "move": [int(sx[k]), int(sy[k]), int(dx[k]), int(dy[k]), bool(half[k])],
            })

        self.metrics.strategy_usage[strategy] += 1
        self.metrics.strategy_history.append(strategy)
        env.submit_action(pid, action)

        self.metrics.pending_record = TurnRecord(env.turn, strategy, after, sit.enemy_seen, sit.neutral_seen)
        return action

    # ---------- bookkeeping ----------
    def _snapshot(self, env, obs, sit):
        """True-state numbers used ONLY for rewards (never fed to the networks)."""
        stats = obs["stats"]
        enemy_land = enemy_army = max_enemy_army = 0
        for p in env.get_active_players():
            if p == self.player_id:
                continue
            land, army, _ = env.get_stats(p)
            enemy_land += land
            enemy_army += army
            max_enemy_army = max(max_enemy_army, army)
        return {
            "land": stats["territory"],
            "army": stats["total_army"],
            "castles": stats["castles"],
            "frontline_army": sit.frontline_army,
            "enemy_land": enemy_land,
            "enemy_army": enemy_army,
            "max_enemy_army": max_enemy_army,
        }

    def _new_eliminations(self, env):
        """Eliminations THIS player caused since the last call (read from the engine's turn log)."""
        result = getattr(env, "last_turn_result", None) or {}
        turn = result.get("resolved_turn")
        if turn is None or turn == self._seen_turn:
            return 0
        self._seen_turn = turn
        n = sum(1 for e in result.get("eliminations", ()) if e.get("capturing_player") == self.player_id)
        self.metrics.total_eliminations += n
        return n

    # ---------- end of game ----------
    def get_overlord_fitness(self, env):
        if self._finalized:
            return self.metrics.overlord_fitness
        self._finalized = True

        pid = self.player_id
        m = self.metrics

        # score the very last move too (it may have won the game)
        if m.pending_record is not None:
            obs = env.get_observation(pid)
            grid = helpers.parse_observation(obs)
            sit = helpers.analyze(obs, grid, pid)
            process_record(m, m.pending_record, self._snapshot(env, obs, sit), self._new_eliminations(env))
            m.pending_record = None

        return finalize_overlord_fitness(env, m, pid)

    def print_fitness_breakdown(self):
        m = self.metrics
        print("\n========== FITNESS ==========")
        print(f"Explore:  {m.explore_fitness:.2f}")
        print(f"Build:    {m.build_fitness:.2f}")
        print(f"Combat:   {m.combat_fitness:.2f}")
        print(f"Overlord: {m.overlord_fitness:.2f}")
        print(f"Strategy Usage: {m.strategy_usage}")
        total = sum(m.strategy_usage.values())
        if total > 0:
            for sid, name in STRATEGY_NAMES.items():
                print(f"{name.capitalize():8s}%: {100 * m.strategy_usage[sid] / total:.1f}")
        print("=============================\n")


# ============================================================
# Fitness
# ============================================================

def process_record(metrics, rec, after, credited_eliminations):
    """Reward the strategy that was chosen, based on what happened over the following turn."""
    b = rec.before
    land_delta = after["land"] - b["land"]
    castle_delta = after["castles"] - b["castles"]
    army_delta = after["army"] - b["army"]
    frontline_delta = after["frontline_army"] - b["frontline_army"]
    enemy_land_delta = b["enemy_land"] - after["enemy_land"]
    sid = rec.strategy_id

    if land_delta > 0:
        metrics.overlord_fitness += 10

    if sid == 0:                                   # explore
        if rec.turn < 20:
            metrics.overlord_fitness += 2
        if rec.neutral_seen > 10:
            metrics.overlord_fitness += 1
        metrics.explore_fitness += land_delta * 250

    elif sid == 1:                                 # build
        reward = 0
        if army_delta > 0:
            reward += army_delta * 0.5
        if frontline_delta > 0:
            reward += frontline_delta
        reward += castle_delta * 1000
        metrics.build_fitness += reward

    elif sid == 2:                                 # combat
        if rec.enemy_seen:
            metrics.overlord_fitness += 0.5
        if b["max_enemy_army"] > b["army"]:
            metrics.overlord_fitness -= 2
        if b["max_enemy_army"] * 2 < b["army"]:
            metrics.overlord_fitness += 5

        reward = 0
        if enemy_land_delta > 0:
            reward += enemy_land_delta * 250
        reward += credited_eliminations * 50000
        metrics.overlord_fitness += credited_eliminations * 100
        metrics.combat_fitness += reward


def finalize_overlord_fitness(env, metrics, pid=PLAYER_ID):
    used_strategies = sum(1 for turns in metrics.strategy_usage.values() if turns > 20)

    bonus = used_strategies * 100
    bonus += metrics.total_eliminations * 5000

    territory, army, castles = env.get_stats(pid)
    bonus += territory * 1.2
    bonus += army * 0.1
    bonus += castles * 1.5

    total_turns = sum(metrics.strategy_usage.values())
    if total_turns > 0:
        entropy = 0.0
        for turns in metrics.strategy_usage.values():
            if turns == 0:
                continue
            p = turns / total_turns
            entropy -= p * math.log(p)
        bonus += entropy * 50                      # reward using more than one strategy

    if env.winner == pid:
        bonus += 25000
    elif pid not in env.eliminated_players:
        bonus += 1000

    metrics.overlord_fitness = (metrics.overlord_fitness + bonus) / 10

    # specialists are judged per turn they actually played
    metrics.explore_fitness /= max(1, metrics.strategy_usage[0])
    metrics.build_fitness /= max(1, metrics.strategy_usage[1])
    metrics.combat_fitness /= max(1, metrics.strategy_usage[2])

    return metrics.overlord_fitness
