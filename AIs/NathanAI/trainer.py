"""
Nathan's NEAT trainer.

Nathan is four brains - an overlord and three specialists (explore / build / combat) - and
each brain is evolved by its own NEAT population (see neat.py). Each generation the four
populations are lined up by index to make `population_size` complete "teams"; each team plays
one game; each brain is then scored on its own fitness and the four populations evolve.

Same surface as the old trainer, so main.py barely changes:

    trainer.population                      list of teams: {"overlord", "explore", "build", "combat"}
    trainer.next_generation(scored)         scored = [(team, {"overlord": f, "explore": f, ...}), ...]

New:

    trainer.seed(team)                      drop a saved champion team into slot 0
    trainer.save_state(path) / load_state   full checkpoint (every population, species, innovation ids)
    trainer.summary()                       species / hidden-node counts, for the console and the visualizer
"""

import os
import pickle
import random

from . import helpers
from .neat import Genome, NeatConfig, NeatPopulation

PARTS = ("overlord", "explore", "build", "combat")

# (inputs, outputs) of each brain
SHAPES = {
    "overlord": (helpers.N_GLOBAL, 3),
    "explore": (helpers.N_GLOBAL + helpers.N_ACTION, 1),
    "build": (helpers.N_GLOBAL + helpers.N_ACTION, 1),
    "combat": (helpers.N_GLOBAL + helpers.N_ACTION, 1),
}

CHECKPOINT_VERSION = 1


def is_neat_individual(obj):
    """True for a team made of NEAT genomes (False for the old list-of-floats teams)."""
    return (
        isinstance(obj, dict)
        and all(part in obj and isinstance(obj[part], Genome) for part in PARTS)
        and all(
            (obj[part].n_in, obj[part].n_out) == SHAPES[part] for part in PARTS
        )
    )


class NathanTrainer:
    def __init__(self, population_size=50, seed=None):
        rng = random.Random(seed)
        self.population_size = population_size
        self.generation = 0
        self.pops = {}
        for part in PARTS:
            n_in, n_out = SHAPES[part]
            cfg = NeatConfig(pop_size=population_size)
            # each part gets its own random stream so they evolve independently
            self.pops[part] = NeatPopulation(n_in, n_out, cfg, random.Random(rng.random()))
        self._refresh()

    # ---------- teams ----------
    def _refresh(self):
        """Build the list of teams by lining the four populations up by index."""
        self.population = [
            {part: self.pops[part].genomes[i] for part in PARTS}
            for i in range(self.population_size)
        ]

    def seed(self, team, index=0):
        """Put a copy of a saved team into the populations (e.g. the champion from an earlier run)."""
        if not is_neat_individual(team):
            raise ValueError("not a NEAT team (old-format champions can't be loaded)")
        for part in PARTS:
            self.pops[part].adopt(team[part], index)
        self._refresh()

    # ---------- evolution ----------
    def next_generation(self, scored_individuals):
        """
        scored_individuals: [(team, fitness_dict), ...] or [(team, fitness_dict, anything), ...]
        fitness_dict needs the keys "overlord", "explore", "build", "combat".
        """
        fitness = {part: {} for part in PARTS}
        for item in scored_individuals:
            team, scores = item[0], item[1]
            for part in PARTS:
                fitness[part][team[part].key] = float(scores[part])

        for part in PARTS:
            self.pops[part].next_generation(fitness[part])

        self.generation += 1
        self._refresh()

    # ---------- reporting ----------
    def summary(self):
        """{part: {generation, species, threshold, avg_hidden, avg_connections, max_hidden, max_connections}}"""
        return {part: self.pops[part].summary() for part in PARTS}

    def summary_line(self):
        s = self.summary()
        species = "/".join(str(s[p]["species"]) for p in PARTS)
        hidden = "/".join(f"{s[p]['avg_hidden']:.1f}" for p in PARTS)
        conns = "/".join(f"{s[p]['avg_connections']:.0f}" for p in PARTS)
        return f"NEAT species o/e/b/c {species} | avg hidden {hidden} | avg connections {conns}"

    # ---------- checkpoint ----------
    def save_state(self, path):
        data = {
            "version": CHECKPOINT_VERSION,
            "generation": self.generation,
            "population_size": self.population_size,
            "shapes": SHAPES,
            "pops": self.pops,
        }
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(data, f)
        os.replace(tmp, path)

    def load_state(self, path):
        """Restore a checkpoint. Returns True if loaded; False (and keeps the current state) if the
        file is missing, unreadable, or was made with a different population size / feature set."""
        if not os.path.exists(path):
            return False
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
        except Exception as error:
            print(f"Could not read NEAT checkpoint {path}: {error}")
            return False

        problem = None
        if not isinstance(data, dict) or data.get("version") != CHECKPOINT_VERSION:
            problem = "unknown checkpoint version"
        elif data.get("shapes") != SHAPES:
            problem = "the AI's input/output layout has changed"
        elif data.get("population_size") != self.population_size:
            problem = (f"it was made for population size {data.get('population_size')}, "
                       f"this run uses {self.population_size}")
        if problem:
            print(f"Ignoring NEAT checkpoint {path}: {problem}.")
            return False

        self.pops = data["pops"]
        self.generation = data["generation"]
        self._refresh()
        return True