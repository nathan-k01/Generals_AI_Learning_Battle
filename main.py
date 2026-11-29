# ==========================================================================
# main.py  -  training script (Nathan = one NEAT network, Kal = greedy weights, Justin = his own AI)
# ==========================================================================
import math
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
CHECKPOINT_FILE = "nathan_neat_state.pkl"     # the whole NEAT population, so a restart continues where it stopped
ENGINE_TAG = "neat-single"                    # marks training_history.pkl as made by the single-network Nathan
BEST_KAL_FILE = "best_kal.pkl"
HISTORY_FILE = "training_history.pkl"
REPLAY_FILE = "live_replay.pkl"
HISTORY_LIMIT = 500

POPULATION_SIZE = 50

# True: every game in a generation is played on the SAME map (a new map each generation). Selection compares
# Nathans within a generation, so this takes map luck out of the comparison - in tests, the early-game land
# number then depends only on the network, not on which map it drew. The side effect is that the generation
# average on the graphs now moves a little with how easy that generation's map was.
# False: a different random map for every game (the old behaviour).
SHARED_MAP_PER_GENERATION = True

# Names the visualizer puts on Nathan's inputs and output. The network is fed the 19 per-move features
# first and then the 18 whole-board features (same order as AIs/NathanAI/AI.py).
BRAIN_LABELS = {
    "inputs": list(ai1_helpers.ACTION_FEATURES) + list(ai1_helpers.GLOBAL_FEATURES),
    "outputs": ["Move score"],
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


def flatten_neat_summary(neat_summary):
    """One flat row of NEAT numbers for the training history (the graphs read flat keys)."""
    s_ = neat_summary
    return {
        "neat_species": s_["species"],
        "neat_threshold": s_["threshold"],
        "neat_avg_hidden": s_["avg_hidden"],
        "neat_max_hidden": s_["max_hidden"],
        "neat_avg_conns": s_["avg_connections"],
        "neat_max_conns": s_["max_connections"],
        "neat_sizes": s_["species_sizes"],
    }


def behaviour_summary(results):
    """
    What Nathan's moves were FOR, over the whole population: how often a move reached for new land,
    shuffled troops around, or hit an enemy tile - separately for the early game and the rest.
    Nothing forces these numbers; they show what evolution has found.
    """
    out = {}
    for phase, label in ((0, "early"), (1, "late")):
        counts = [sum(r["metrics"]["intents"][phase][i] for r in results) for i in range(3)]
        total = sum(counts) or 1
        for i, name in enumerate(ai1.INTENT_NAMES):
            out[f"{label}_{name}"] = counts[i] / total
    return out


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
    """The saved best Nathan, or None. A champion from an older Nathan (list of weights, or the four-brain NEAT one) is archived."""
    if not os.path.exists(CHAMPION_FILE):
        return None
    try:
        with open(CHAMPION_FILE, "rb") as f:
            champion = pickle.load(f)
        if ai1_trainer.is_neat_individual(champion.get("genome")):
            return champion
        reason = "older_nathan"
    except Exception as e:
        print("Could not read best_ever.pkl:", e)
        reason = "unreadable"

    print("The saved champion is not from this version of Nathan (older format or unreadable) - starting a new lineage.")
    archive_old_file(CHAMPION_FILE, reason)
    return None


def load_history():
    """Training history for the graphs. History from an older Nathan is on a different fitness scale, so it is archived."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "rb") as f:
            history = pickle.load(f)
        if not history or history[0].get("engine") == ENGINE_TAG:
            return history
        reason = "older_nathan"
    except Exception as e:
        print("Could not read training_history.pkl:", e)
        reason = "unreadable"

    archive_old_file(HISTORY_FILE, reason)
    return []


# ==========================================================
# One game
# ==========================================================
def evaluate_individual(genome, kal_weights, gen, record_replay=False, map_seed=None):
    turn_history = []
    env = generals_game.GeneralsEnvironment(seed=map_seed)

    # The game that gets replayed also records what Nathan's network computed on every turn.
    nathan_ai = ai1.AI(genome, player_id=NATHAN_ID, record_trace=record_replay)
    kal_ai = ai2.AI(weights=kal_weights, player_id=KAL_ID)
    justin_ai = JustinAI(player_id=JUSTIN_ID, iterations=20)

    while not env.game_over:
        max_turns = math.ceil((gen + 1) / 100) * 100
        env.max_turns = max_turns

        if env.turn == 0:
            for p in env.get_active_players():
                env.submit_action(p, env.get_legal_actions(p, include_pass=True)[0])

        justin_ai.take_turn(env)
        kal_ai.take_turn(env)
        nathan_ai.take_turn(env)      # always submits (a move or a pass), so no fallback is needed

        if record_replay:
            turn_history.append(env.get_full_state())

    nathan_ai.finish_game(env)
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
        "individual": genome,
        "metrics": {
            "fitness": nathan_ai.metrics.fitness,
            "parts": dict(nathan_ai.metrics.parts),        # points earned per fitness part (they add up to fitness)
            "raw": dict(nathan_ai.metrics.raw),            # the numbers behind each part
            "intents": [list(row) for row in nathan_ai.metrics.intents],
            "eliminations": nathan_ai.metrics.eliminations,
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

    # --- bring Nathan's NEAT population back, or start it ---
    if nate_trainer.load_state(CHECKPOINT_FILE):
        generation = nate_trainer.generation
        print(f"Resumed the NEAT population at generation {generation}  ({nate_trainer.summary_line()})")
    else:
        if os.path.exists(CHECKPOINT_FILE):          # there is a checkpoint but it can't be used: keep it, don't overwrite it
            archive_old_file(CHECKPOINT_FILE, "unusable")
        if champion is not None:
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

            # Slot 0 is always the best Nathan of the previous generation, so that is the game that gets replayed.
            map_seed = random.randrange(1 << 62) if SHARED_MAP_PER_GENERATION else None
            args = [
                (individual, kal_weights, generation, i == 0, map_seed)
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
            scored = sorted(results, key=lambda r: r["metrics"]["fitness"], reverse=True)

            best_result = scored[0]
            best_individual = best_result["individual"]
            best_metrics = best_result["metrics"]
            best_fitness = best_metrics["fitness"]

            nathan_fitnesses = [r["metrics"]["fitness"] for r in results]
            average_fitness = sum(nathan_fitnesses) / n_games
            worst_fitness = min(nathan_fitnesses)

            # average points each fitness part contributed across the population, and what the moves were for
            avg_parts = {p: sum(r["metrics"]["parts"][p] for r in results) / n_games for p in ai1.FITNESS_PARTS}
            behaviour = behaviour_summary(results)
            avg_early_land = sum(r["metrics"]["raw"]["early_land"] for r in results) / n_games
            avg_captured = sum(r["metrics"]["raw"]["captured"] for r in results) / n_games
            total_kills = sum(r["metrics"]["eliminations"] for r in results)

            recorded_result = next((r for r in results if r["turn_history"]), None)
            first_match_history = recorded_result["turn_history"] if recorded_result else []

            if best_fitness > highest_fitness:
                highest_fitness = best_fitness

                champion = {
                    "generation": generation,
                    "fitness": best_fitness,
                    "parts": best_metrics["parts"],
                    "raw": best_metrics["raw"],
                    "intents": best_metrics["intents"],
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

            nate_trainer.next_generation([(r["individual"], r["metrics"]["fitness"]) for r in results])
            nate_trainer.save_state(CHECKPOINT_FILE)

            if EVOLVE_KAL:
                kal_trainer.next_generation(kal_scored)

            neat_summary = nate_trainer.summary()
            print(f"Evolution Time: {time.time() - evolve_start:.2f}s")

            generation_time = time.time() - generation_start

            # ---------------- History (for the growth graphs) ----------------
            training_history.append({
                "engine": ENGINE_TAG,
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

                # points each fitness part added, on average, across the 50 games
                **{f"nathan_part_{p}": v for p, v in avg_parts.items()},
                # what Nathan's moves were for: share of moves that expanded / reshuffled / attacked, early vs later
                **{f"nathan_move_{k}": v for k, v in behaviour.items()},
                "nathan_captured": avg_captured,
                "nathan_kills": total_kills,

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
                    "parts": best_metrics["parts"],          # fitness points per part for this generation's best game
                    "raw": best_metrics["raw"],
                    "intents": best_metrics["intents"],
                    "avg_parts": avg_parts,
                    "behaviour": behaviour,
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
                    "parts": champion["parts"],
                    "raw": champion["raw"],
                    "intents": champion["intents"],
                    # [hidden nodes, enabled connections] of the champion's network
                    "complexity": list(champion["genome"].complexity()),
                },
                "best_kal": best_kal,     # generation, fitness, weights

                # NEAT growth of the population that will play the NEXT generation
                # {species, threshold, avg_hidden, avg_connections, max_hidden, max_connections, species_sizes}
                "neat": neat_summary,

                # What the visualizer needs to draw Nathan's network
                "nathan_brain": {
                    "labels": BRAIN_LABELS,
                    "replay": recorded_result["individual"].to_dict() if recorded_result else None,
                    "replay_trace": recorded_result["trace"] if recorded_result else None,
                    "replay_metrics": recorded_result["metrics"] if recorded_result else None,
                    "champion": champion["genome"].to_dict(),
                },

                # So the visualizer can label the fitness breakdown
                "fitness_spec": {
                    "weights": dict(ai1.FITNESS_WEIGHTS),
                    "early_turns": ai1.EARLY_TURNS,
                    "intent_names": list(ai1.INTENT_NAMES),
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
            print(
                f"Nathan avg {average_fitness:.1f} | avg points: "
                + " ".join(f"{p[:4]} {v:.1f}" for p, v in avg_parts.items())
                + f" | early land {avg_early_land:.1%} of map"
                + f" | early moves expand {behaviour['early_expand']:.0%}"
                + f" | later moves attack {behaviour['late_attack']:.0%} | kills {total_kills}"
            )
            print(nate_trainer.summary_line())

            generation += 1
