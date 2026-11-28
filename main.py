# ==========================================================================
# main.py  -  training script (Nathan = NEAT, Kal = greedy weights, Justin = his own AI)
# ==========================================================================
import os

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pickle
import random
import time
from multiprocessing import Pool

from Game import generals_game

from AIs.JustinAI.AI import AI as JustinAI

import AIs.NathanAI.AI as ai1
import AIs.NathanAI.helpers as ai1_helpers
import AIs.NathanAI.trainer as ai1_trainer

import AIs.Kal_AI.AI as ai2
import AIs.Kal_AI.Trainer as ai2_trainer

NATHAN_ID = 0
KAL_ID = 1
JUSTIN_ID = 2
ALL_IDS = (NATHAN_ID, KAL_ID, JUSTIN_ID)

CHAMPION_FILE = "best_ever.pkl"
CHECKPOINT_FILE = "nathan_neat_state.pkl"     # every NEAT population, so a restart continues where it stopped
BEST_KAL_FILE = "best_kal.pkl"
HISTORY_FILE = "training_history.pkl"
REPLAY_FILE = "live_replay.pkl"
HISTORY_LIMIT = 500

POPULATION_SIZE = 50

# Names the visualizer puts on each brain's inputs and outputs. A specialist is fed the 19 per-move
# features first and then the 18 whole-board features (same order as AIs/NathanAI/AI.py).
_GLOBAL = list(ai1_helpers.GLOBAL_FEATURES)
_ACTION = list(ai1_helpers.ACTION_FEATURES)
BRAIN_LABELS = {
    "overlord": {"inputs": _GLOBAL, "outputs": ["Explore", "Build", "Combat"]},
    "explore": {"inputs": _ACTION + _GLOBAL, "outputs": ["Move score"]},
    "build": {"inputs": _ACTION + _GLOBAL, "outputs": ["Move score"]},
    "combat": {"inputs": _ACTION + _GLOBAL, "outputs": ["Move score"]},
}

# Your original main.py never called Kal's next_generation(), so Kal's 50 weight sets stayed fixed.
# Set this to True if you want Kal to evolve as well (Kal's files are not touched either way).
EVOLVE_KAL = True


# ==========================================================
# Helpers
# ==========================================================
def random_ai_move(environment, player_id):
    legal = environment.get_legal_actions(player_id, include_pass=True)
    if legal:
        environment.submit_action(player_id, random.choice(legal))


def atomic_pickle_dump(obj, path, retries=20):
    """Write to a temp file then swap it in, so the visualizer never reads a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)

    for _ in range(retries):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:      # visualizer has it open for a moment (Windows)
            time.sleep(0.05)

    print(f"Warning: could not replace {path} (file busy)")
    return False


def archive_old_file(path, label):
    """Rename a file that this version can't use (instead of deleting it)."""
    if not os.path.exists(path):
        return None
    base, ext = os.path.splitext(path)
    new_path = f"{base}_{label}_{time.strftime('%Y%m%d-%H%M%S')}{ext}"
    os.replace(path, new_path)
    print(f"Archived {path} -> {new_path}")
    return new_path


def brains_to_dicts(team):
    """A team of NEAT genomes as plain dicts, so the visualizer can load them without the AI code."""
    return {part: team[part].to_dict() for part in ai1_trainer.PARTS}


def flatten_neat_summary(neat_summary):
    """One flat row of NEAT numbers for the training history (the graphs read flat keys)."""
    row = {}
    for part, s in neat_summary.items():
        row[f"neat_{part}_species"] = s["species"]
        row[f"neat_{part}_threshold"] = s["threshold"]
        row[f"neat_{part}_avg_hidden"] = s["avg_hidden"]
        row[f"neat_{part}_max_hidden"] = s["max_hidden"]
        row[f"neat_{part}_avg_conns"] = s["avg_connections"]
        row[f"neat_{part}_max_conns"] = s["max_connections"]
        row[f"neat_{part}_sizes"] = s["species_sizes"]
    return row


def compute_board_stats(board):
    stats = {pid: {"land": 0, "army": 0, "castles": 0} for pid in ALL_IDS}
    passable = 0

    for row in board:
        for tile in row:
            if tile["terrain"] != "mountain":
                passable += 1

            owner = tile["owner"]
            if owner in stats:
                stats[owner]["land"] += 1
                stats[owner]["army"] += tile["army"]
                if tile["terrain"] == "castle":
                    stats[owner]["castles"] += 1

    return stats, max(passable, 1)


def determine_winner(env, kal_outcome):
    """Returns the winning player id, or None for a draw / timeout."""
    if kal_outcome == "win":
        return KAL_ID

    winner = getattr(env, "winner", None)
    if winner in ALL_IDS:
        return winner

    eliminated = set(getattr(env, "eliminated_players", ()))
    alive = [p for p in ALL_IDS if p not in eliminated]
    if len(alive) == 1:
        return alive[0]

    return None


def summarize_player(results, pid):
    n = len(results)
    wins = sum(1 for r in results if r["winner"] == pid)
    return {
        "wins": wins,
        "games": n,
        "win_rate": wins / n,
        "land_share": sum(r["final"][pid]["land_share"] for r in results) / n,
        "army": sum(r["final"][pid]["army"] for r in results) / n,
        "castles": sum(r["final"][pid]["castles"] for r in results) / n,
        "survival": sum(1 for r in results if r["final"][pid]["survived"]) / n,
    }


def load_best_kal():
    if os.path.exists(BEST_KAL_FILE):
        try:
            with open(BEST_KAL_FILE, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print("Could not read best_kal.pkl:", e)
    return {"generation": 0, "fitness": 0}


def load_champion():
    """The saved best Nathan team, or None. A champion from the old (non-NEAT) Nathan is archived."""
    if not os.path.exists(CHAMPION_FILE):
        return None
    try:
        with open(CHAMPION_FILE, "rb") as f:
            champion = pickle.load(f)
        if ai1_trainer.is_neat_individual(champion.get("genome")):
            return champion
        reason = "pre_neat"
    except Exception as e:
        print("Could not read best_ever.pkl:", e)
        reason = "unreadable"

    print("The saved champion is not a NEAT champion (old Nathan format or unreadable) - starting a new lineage.")
    archive_old_file(CHAMPION_FILE, reason)
    return None


def load_history():
    """Training history for the graphs. History from the old Nathan is on a different fitness scale, so it is archived."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "rb") as f:
            history = pickle.load(f)
        if not history or history[0].get("engine") == "neat":
            return history
        reason = "pre_neat"
    except Exception as e:
        print("Could not read training_history.pkl:", e)
        reason = "unreadable"

    archive_old_file(HISTORY_FILE, reason)
    return []


# ==========================================================
# One game
# ==========================================================
def evaluate_individual(individual, kal_weights, record_replay=False):
    turn_history = []
    env = generals_game.GeneralsEnvironment()

    # The game that gets replayed also records what Nathan's networks computed on every turn.
    nathan_ai = ai1.AI(individual, player_id=NATHAN_ID, record_trace=record_replay)
    kal_ai = ai2.AI(weights=kal_weights, player_id=KAL_ID)
    justin_ai = JustinAI(player_id=JUSTIN_ID, iterations=2)

    while not env.game_over:
        if env.turn == 0:
            for p in env.get_active_players():
                env.submit_action(p, env.get_legal_actions(p, include_pass=True)[0])

        justin_ai.take_turn(env)
        kal_ai.take_turn(env)
        nathan_ai.take_turn(env)

        if (not env.game_over and not env.has_player_submitted(NATHAN_ID)
                and NATHAN_ID not in env.eliminated_players):
            env.submit_action(NATHAN_ID, generals_game.Action.pass_action())

        if record_replay:
            turn_history.append(env.get_full_state())

    nathan_ai.get_overlord_fitness(env)
    kal_ai.finish_game(env)

    # Final standings for all three players (used for win rate / land share graphs)
    final_state = env.get_full_state()
    board_stats, passable = compute_board_stats(final_state["board"])
    eliminated = set(getattr(env, "eliminated_players", ()))

    final = {
        pid: {
            "land_share": s["land"] / passable,
            "army": s["army"],
            "castles": s["castles"],
            "survived": pid not in eliminated,
        }
        for pid, s in board_stats.items()
    }

    return {
        "individual": individual,
        "metrics": {
            "explore": nathan_ai.metrics.explore_fitness,
            "build": nathan_ai.metrics.build_fitness,
            "combat": nathan_ai.metrics.combat_fitness,
            "overlord": nathan_ai.metrics.overlord_fitness,
            "usage": nathan_ai.metrics.strategy_usage.copy(),
            "eliminations": nathan_ai.metrics.total_eliminations,
        },
        "kal_outcome": kal_ai.outcome,
        "kal_land_share": kal_ai.final_territory_share,
        "kal_weights": kal_weights,
        "kal_fitness_raw": kal_ai.get_fitness(env),
        "winner": determine_winner(env, kal_ai.outcome),
        "final": final,
        "turns": env.turn,
        "turn_history": turn_history,
        "trace": nathan_ai.trace,          # None except for the replayed game
    }


# ==========================================================
# Training loop
# ==========================================================
if __name__ == "__main__":
    nate_trainer = ai1_trainer.NathanTrainer(population_size=POPULATION_SIZE)
    kal_trainer = ai2_trainer.KalTrainer(population_size=POPULATION_SIZE)

    champion = load_champion()
    highest_fitness = champion["fitness"] if champion else float("-inf")
    generation = 0

    # --- bring Nathan's NEAT populations back, or start them ---
    if nate_trainer.load_state(CHECKPOINT_FILE):
        generation = nate_trainer.generation
        print(f"Resumed NEAT populations at generation {generation}  ({nate_trainer.summary_line()})")
    elif champion is not None:
        nate_trainer.seed(champion["genome"])
        generation = champion["generation"] + 1
        print(f"No checkpoint found - seeded slot 0 with the saved champion (generation {champion['generation']}, "
              f"fitness {champion['fitness']:.2f}); the rest start fresh.")
    else:
        print("Starting a new NEAT lineage.")
    nate_trainer.generation = generation

    training_history = load_history()

    with Pool() as pool:

        while True:
            generation_start = time.time()

            # Slot 0 is always the best team of the previous generation, so that is the game that gets replayed.
            args = [
                (individual, kal_weights, i == 0)
                for i, (individual, kal_weights)
                in enumerate(zip(nate_trainer.population, kal_trainer.population))
            ]

            eval_start = time.time()
            results = pool.starmap(evaluate_individual, args)
            print(f"Evaluation Time: {time.time() - eval_start:.2f}s")

            processing_start = time.time()
            n_games = len(results)

            # ---------------- Win rates / final standings (all 3 AIs) ----------------
            nathan_summary = summarize_player(results, NATHAN_ID)
            kal_summary = summarize_player(results, KAL_ID)
            justin_summary = summarize_player(results, JUSTIN_ID)

            draws = sum(1 for r in results if r["winner"] is None)
            draw_rate = draws / n_games

            # ---------------- Nathan fitness ----------------
            scored = sorted(results, key=lambda r: r["metrics"]["overlord"], reverse=True)

            best_result = scored[0]
            best_individual = best_result["individual"]
            best_metrics = best_result["metrics"]
            best_fitness = best_metrics["overlord"]

            nathan_fitnesses = [r["metrics"]["overlord"] for r in results]
            average_fitness = sum(nathan_fitnesses) / n_games
            worst_fitness = min(nathan_fitnesses)

            recorded_result = next((r for r in results if r["turn_history"]), None)
            first_match_history = recorded_result["turn_history"] if recorded_result else []

            if best_fitness > highest_fitness:
                highest_fitness = best_fitness

                champion = {
                    "generation": generation,
                    "fitness": best_fitness,
                    "explore": best_metrics["explore"],
                    "build": best_metrics["build"],
                    "combat": best_metrics["combat"],
                    "genome": best_individual,
                }

                atomic_pickle_dump(champion, CHAMPION_FILE)

            # ---------------- Kal fitness ----------------
            kal_scored = [
                (r["kal_weights"], r["kal_land_share"] + (1.0 if r["kal_outcome"] == "win" else 0.0))
                for r in results
            ]

            kal_best = max(kal_scored, key=lambda x: x[1])
            kal_trainer.save_best(kal_best[0], kal_best[1])

            best_kal_fitness = kal_best[1]
            kal_scores = [score for _, score in kal_scored]
            kal_avg_fitness = sum(kal_scores) / n_games
            kal_worst_fitness = min(kal_scores)

            best_kal = load_best_kal()

            if best_kal_fitness > best_kal["fitness"]:
                best_kal = {
                    "generation": generation,
                    "fitness": best_kal_fitness,
                    "weights": kal_best[0],
                }
                atomic_pickle_dump(best_kal, BEST_KAL_FILE)

            print(f"Result Processing: {time.time() - processing_start:.2f}s")

            # ---------------- Evolve ----------------
            evolve_start = time.time()

            nate_trainer.next_generation([
                (r["individual"], {
                    "overlord": r["metrics"]["overlord"],
                    "explore": r["metrics"]["explore"],
                    "build": r["metrics"]["build"],
                    "combat": r["metrics"]["combat"],
                })
                for r in results
            ])
            nate_trainer.save_state(CHECKPOINT_FILE)

            if EVOLVE_KAL:
                kal_trainer.next_generation(kal_scored)

            neat_summary = nate_trainer.summary()
            print(f"Evolution Time: {time.time() - evolve_start:.2f}s")

            generation_time = time.time() - generation_start

            # ---------------- History (for the growth graphs) ----------------
            training_history.append({
                "engine": "neat",
                "generation": generation,
                "generation_time": generation_time,

                "nathan_win_rate": nathan_summary["win_rate"],
                "kal_win_rate": kal_summary["win_rate"],
                "justin_win_rate": justin_summary["win_rate"],
                "draw_rate": draw_rate,

                "nathan_land_share": nathan_summary["land_share"],
                "kal_land_share": kal_summary["land_share"],
                "justin_land_share": justin_summary["land_share"],

                "nathan_best_fitness": best_fitness,
                "nathan_avg_fitness": average_fitness,
                "kal_best_fitness": best_kal_fitness,
                "kal_avg_fitness": kal_avg_fitness,

                **flatten_neat_summary(neat_summary),
            })

            training_history = training_history[-HISTORY_LIMIT:]
            atomic_pickle_dump(training_history, HISTORY_FILE)

            # ---------------- Packet for the visualizer ----------------
            replay_packet = {
                "generation": generation,
                "generation_time": generation_time,
                "games": n_games,
                "draws": draws,
                "draw_rate": draw_rate,

                "history": first_match_history,

                "nathan": {
                    **nathan_summary,
                    "best_fitness": best_fitness,
                    "avg_fitness": average_fitness,
                    "worst_fitness": worst_fitness,
                    "explore": best_metrics["explore"],
                    "build": best_metrics["build"],
                    "combat": best_metrics["combat"],
                    "overlord": best_metrics["overlord"],
                    "usage": best_metrics["usage"],
                },
                "kal": {
                    **kal_summary,
                    "best_fitness": best_kal_fitness,
                    "avg_fitness": kal_avg_fitness,
                    "worst_fitness": kal_worst_fitness,
                },
                "justin": justin_summary,

                "best_nathan": {
                    "generation": champion["generation"],
                    "fitness": champion["fitness"],
                    "explore": champion["explore"],
                    "build": champion["build"],
                    "combat": champion["combat"],
                    # [hidden nodes, enabled connections] of each of the champion's four brains
                    "complexity": {
                        part: list(champion["genome"][part].complexity())
                        for part in ai1_trainer.PARTS
                    },
                },
                "best_kal": best_kal,     # generation, fitness, weights

                # NEAT growth of the population that will play the NEXT generation
                # {overlord/explore/build/combat: {species, threshold, avg_hidden, avg_connections,
                #                                  max_hidden, max_connections, species_sizes}}
                "neat": neat_summary,

                # What the visualizer needs to draw Nathan's brains
                "nathan_brains": {
                    "labels": BRAIN_LABELS,
                    "replay": brains_to_dicts(recorded_result["individual"]) if recorded_result else None,
                    "replay_trace": recorded_result["trace"] if recorded_result else None,
                    "replay_metrics": recorded_result["metrics"] if recorded_result else None,
                    "champion": brains_to_dicts(champion["genome"]),
                },

                "generation_history": training_history,
            }

            save_start = time.time()
            atomic_pickle_dump(replay_packet, REPLAY_FILE)
            print(f"Save Time: {time.time() - save_start:.2f}s")

            print(
                f"Generation {generation} completed in {generation_time:.2f}s | "
                f"Win: Nathan {nathan_summary['win_rate']:.0%} "
                f"Kal {kal_summary['win_rate']:.0%} "
                f"Justin {justin_summary['win_rate']:.0%} "
                f"Draw {draw_rate:.0%} | "
                f"Best fitness: Nathan {best_fitness:.2f} Kal {best_kal_fitness:.3f}"
            )
            print(nate_trainer.summary_line())

            generation += 1
