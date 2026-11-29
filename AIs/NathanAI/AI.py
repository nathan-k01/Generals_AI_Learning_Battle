"""
Nathan AI - ONE NEAT network.

There is no overlord and no explore/build/combat split any more. Nathan is a single NEAT genome
(see neat.py) that looks at every legal move, gives each one a score, and plays the best one:

    inputs : 32 numbers describing ONE candidate move  +  18 numbers describing the whole board
    output : 1 number, "how good is this move"

The board numbers include the turn, whether an enemy has been seen, how far away it is and the
army ratio, and some of the move numbers combine those with the move itself (see helpers.py), so the
network CAN learn "grab land early, hit the enemy once I'm stronger" - but nothing in the code says so.
The move numbers also say which way a move heads (walking around mountains), whether it undoes the
last move, and whether it leads into a dead end. What leans it that way is the fitness function
below, which pays for outcomes (land early, share of the board, enemy land taken, kills, winning,
staying alive) and never for a particular kind of move.

Decisions use only the fogged observation (no peeking at the true board). The true board is used
only to compute the fitness, which is just a training signal.
"""

import numpy as np

from . import helpers
from .neat import FeedForwardNetwork
from Game.generals_game import Action, Terrain

PLAYER_ID = 0

# --- what a move was *for* (only used to describe behaviour afterwards; the network never sees it) ---
INTENT_NAMES = ("expand", "reposition", "attack")      # onto unowned/unknown land, within my land, onto an enemy tile
_COL_MINE = helpers.ACTION_FEATURES.index("dest_mine")
_COL_ENEMY = helpers.ACTION_FEATURES.index("dest_enemy")

# --- fitness ---------------------------------------------------------------------------------
EARLY_TURNS = 100      # the "early game" for the expansion reward (a game is 400 turns)

# Points each part is worth. A hand-written "expand, don't fight" policy scores about 25-30 against Kal
# and Justin, so the points beyond that have to come from beating the other players (taking their land,
# eliminating them, winning). Expansion is weighted heavily on purpose: it is the first thing the AI has
# to get right, and it is the cleanest signal (early land depends on the network, not on the opponents).
FITNESS_WEIGHTS = {
    "expansion": 100.0,   # x average share of the map owned during the first EARLY_TURNS turns (0..~0.4)
    "dominance": 30.0,    # x average share of land+army held against the other players, whole game (0..1)
    "conquest": 60.0,     # x (enemy tiles captured - tiles lost to enemies) / map size
    "kills": 20.0,        # per player eliminated by Nathan
    "victory": 30.0,      # for winning, plus up to 20 more for winning sooner
    "survival": 12.0,     # x fraction of the game Nathan stayed alive
}
FITNESS_PARTS = tuple(FITNESS_WEIGHTS)
WIN_SPEED_BONUS = 20.0


# ============================================================
# Metrics
# ============================================================

class GameMetrics:
    """Everything one game tells us about Nathan. `fitness` is the number evolution uses."""

    def __init__(self):
        self.fitness = 0.0
        self.parts = {p: 0.0 for p in FITNESS_PARTS}     # points earned per part (they add up to `fitness`)
        self.raw = {}                                    # the un-weighted numbers behind each part
        self.intents = [[0, 0, 0], [0, 0, 0]]            # [early, late] x [expand, reposition, attack] move counts
        self.passes = 0
        self.eliminations = 0


class FitnessTracker:
    """Collects the numbers behind the fitness while the game is played, then scores it."""

    def __init__(self, pid, env):
        self.pid = pid
        self.max_turns = env.max_turns
        self.passable = max(1, sum(1 for row in env.board for t in row if t.terrain != Terrain.MOUNTAIN))

        self.early_cover = []        # my land / passable on each early turn
        self.dominance_sum = 0.0     # sum over turns of my share of land+army
        self.last_turn = 0           # last turn Nathan was alive to be observed
        self.last_share = 0.0
        self.last_cover = 0.0
        self.captured = 0            # enemy tiles Nathan took in battle
        self.lost = 0                # Nathan tiles that enemies took in battle
        self.eliminations = 0
        self._seen_result = None

    # ---- called once per turn, from AI.take_turn ----
    def observe(self, env, land, army):
        self._read_turn_result(env)
        turn = env.turn
        if turn <= self.last_turn:
            return

        enemy_land = enemy_army = 0
        for p in env.get_active_players():
            if p != self.pid:
                l, a, _ = env.get_stats(p)
                enemy_land += l
                enemy_army += a

        land_share = land / (land + enemy_land) if land + enemy_land else 0.0
        army_share = army / (army + enemy_army) if army + enemy_army else 0.0
        share = 0.5 * land_share + 0.5 * army_share
        cover = land / self.passable

        # If a turn was never observed (the game loop skipped it), count it as the previous turn again.
        for skipped in range(self.last_turn + 1, turn):
            if skipped <= EARLY_TURNS:
                self.early_cover.append(self.last_cover)
            self.dominance_sum += self.last_share
        if turn <= EARLY_TURNS:
            self.early_cover.append(cover)
        self.dominance_sum += share
        self.last_turn = turn
        self.last_share = share
        self.last_cover = cover

    def _read_turn_result(self, env):
        """Battles and eliminations from the engine's log of the turn that was just resolved."""
        result = getattr(env, "last_turn_result", None) or {}
        turn = result.get("resolved_turn")
        if turn is None or turn == self._seen_result:
            return
        self._seen_result = turn
        pid = self.pid
        for b in result.get("battles", ()):
            before, after = b["previous_owner"], b["new_owner"]
            if after == pid and before >= 0 and before != pid:
                self.captured += 1
            elif before == pid and after >= 0 and after != pid:
                self.lost += 1
        for e in result.get("eliminations", ()):
            if e.get("capturing_player") == pid:
                self.eliminations += 1

    # ---- called once, when the game is over ----
    def score(self, env, metrics):
        pid = self.pid
        alive = pid not in env.eliminated_players
        winner = env.winner == pid
        end_turn = env.turn

        if alive:
            land, army, _ = env.get_stats(pid)
            self.observe(env, land, army)             # the final position (also reads the last turn's log)
        else:
            self._read_turn_result(env)

        # Turns that were never observed: a winner keeps winning until the clock runs out, an
        # eliminated player holds nothing, and a timed-out game has none left.
        if alive:
            self.dominance_sum += (self.max_turns - self.last_turn) * (1.0 if winner else self.last_share)
        early = list(self.early_cover)
        if alive and early and len(early) < EARLY_TURNS:
            early += [early[-1]] * (EARLY_TURNS - len(early))
        expansion = sum(early) / EARLY_TURNS            # missing turns (eliminated early) count as 0

        dominance = self.dominance_sum / self.max_turns
        swing = self.captured - self.lost
        conquest = max(-0.3, min(0.6, swing / self.passable))
        survival = 1.0 if alive else self.last_turn / self.max_turns
        victory = (1.0 + WIN_SPEED_BONUS / FITNESS_WEIGHTS["victory"] * (1.0 - end_turn / self.max_turns)) if winner else 0.0

        terms = {
            "expansion": expansion,
            "dominance": dominance,
            "conquest": conquest,
            "kills": float(self.eliminations),
            "victory": victory,
            "survival": survival,
        }
        for p in FITNESS_PARTS:
            metrics.parts[p] = FITNESS_WEIGHTS[p] * terms[p]
        metrics.fitness = sum(metrics.parts.values())
        metrics.eliminations = self.eliminations
        metrics.raw = {
            "early_land": expansion,                     # average share of the map owned in the first EARLY_TURNS turns
            "dominance": dominance,
            "captured": self.captured,
            "lost": self.lost,
            "eliminations": self.eliminations,
            "winner": bool(winner),
            "alive": bool(alive),
            "turns": end_turn,
        }
        return metrics.fitness


# ============================================================
# The AI
# ============================================================

def _round_values(values):
    return {n: round(v, 4) for n, v in values.items()}


class AI:
    def __init__(self, genome, player_id=PLAYER_ID, record_trace=False):
        self.player_id = player_id
        self.net = FeedForwardNetwork(genome)
        # When record_trace is on (main.py does this for the one game that gets replayed), every
        # decision is stored with the real network values, so the visualizer can show the brain
        # "thinking". It is off for normal training games.
        self.trace = [] if record_trace else None
        self.memory = helpers.MoveMemory()      # my own recent moves (the network itself remembers nothing)
        self.metrics = GameMetrics()
        self.tracker = None
        self._finished = False

    # ---------- one turn ----------
    def take_turn(self, env):
        pid = self.player_id
        if env.game_over or pid in env.eliminated_players or env.has_player_submitted(pid):
            return None

        obs = env.get_observation(pid)
        if self.tracker is None:
            self.tracker = FitnessTracker(pid, env)
        stats = obs["stats"]
        self.tracker.observe(env, stats["territory"], stats["total_army"])

        grid = helpers.parse_observation(obs)
        cand = helpers.candidate_moves(grid, pid)
        if cand is None:
            self.metrics.passes += 1
            self.memory.forget_last()
            if self.trace is not None:
                self.trace.append({"turn": env.turn, "pass": True})
            env.submit_action(pid, Action.pass_action())
            return None

        sit = helpers.analyze(obs, grid, pid)
        feats = helpers.action_features(grid, cand, sit, pid, self.memory)
        inputs = np.hstack([feats, np.broadcast_to(sit.global_vec, (feats.shape[0], sit.global_vec.size))])

        scores = self.net.forward(inputs)[:, 0]
        k = int(np.argmax(scores))

        sy, sx, dy, dx, half = cand
        action = Action(source=(int(sx[k]), int(sy[k])), destination=(int(dx[k]), int(dy[k])), half=bool(half[k]))

        # what kind of move was it (for the behaviour stats and the visualizer; not used to decide anything)
        if feats[k, _COL_ENEMY] > 0.5:
            intent = 2
        elif feats[k, _COL_MINE] > 0.5:
            intent = 1
        else:
            intent = 0
        self.metrics.intents[0 if env.turn <= EARLY_TURNS else 1][intent] += 1

        if self.trace is not None:
            self.trace.append({
                "turn": env.turn,
                "intent": intent,
                "score": round(float(scores[k]), 4),
                "n_moves": int(scores.size),
                "v": _round_values(self.net.node_values(inputs[k])),
                "move": [int(sx[k]), int(sy[k]), int(dx[k]), int(dy[k]), bool(half[k])],
            })

        self.memory.record(env.turn, int(sx[k]), int(sy[k]), int(dx[k]), int(dy[k]), grid.owner.shape)
        env.submit_action(pid, action)
        return action

    # ---------- end of game ----------
    def finish_game(self, env):
        """Score the finished game. Returns the fitness (also kept in self.metrics)."""
        if self._finished:
            return self.metrics.fitness
        self._finished = True
        if self.tracker is None:
            self.tracker = FitnessTracker(self.player_id, env)
        return self.tracker.score(env, self.metrics)

    def print_fitness_breakdown(self):
        m = self.metrics
        print("\n========== FITNESS ==========")
        for p in FITNESS_PARTS:
            print(f"{p.capitalize():10s} {m.parts[p]:7.2f}   (max weight {FITNESS_WEIGHTS[p]:.0f})")
        print(f"{'TOTAL':10s} {m.fitness:7.2f}")
        for label, counts in zip(("Early", "Late"), m.intents):
            total = sum(counts) or 1
            print(f"{label:5s} moves: " + "  ".join(f"{n} {100 * c / total:.0f}%" for n, c in zip(INTENT_NAMES, counts)))
        print("=============================\n")
