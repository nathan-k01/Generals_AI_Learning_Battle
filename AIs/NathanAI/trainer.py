"""
Nathan's NEAT trainer - ONE population of single-network AIs (see AI.py and neat.py).

Each generation every genome plays one game; its fitness comes from AI.FitnessTracker; then the
population evolves (speciation, crossover, mutation that can add nodes and connections).

    trainer.population                      list of Genomes (one game each)
    trainer.next_generation(scored)         scored = [(genome, fitness), ...]
    trainer.seed(genome)                    drop a saved champion into slot 0
    trainer.save_state(path) / load_state   full checkpoint (species, innovation ids, ...)
    trainer.summary()                       species / hidden-node / connection counts
"""

import os
import pickle
import random

from . import helpers
from .neat import Genome, NeatConfig, NeatPopulation

# (inputs, outputs): 19 move features + 18 board features -> one move score
SHAPE = (helpers.N_ACTION + helpers.N_GLOBAL, 1)

CHECKPOINT_VERSION = 2          # 1 was the four-brain Nathan


def is_neat_individual(obj):
    """True for a single-network NEAT genome of the right shape (False for the old four-brain teams)."""
    return isinstance(obj, Genome) and (obj.n_in, obj.n_out) == SHAPE


class NathanTrainer:
    def __init__(self, population_size=50, seed=None):
        self.population_size = population_size
        self.generation = 0
        cfg = NeatConfig(pop_size=population_size)
        self.pop = NeatPopulation(SHAPE[0], SHAPE[1], cfg, random.Random(seed))
        self._refresh()

    def _refresh(self):
        self.population = list(self.pop.genomes)

    def seed(self, genome, index=0):
        """Put a copy of a saved genome into the population (e.g. the champion from an earlier run)."""
        if not is_neat_individual(genome):
            raise ValueError("not a single-network NEAT genome (old four-brain champions can't be loaded)")
        self.pop.adopt(genome, index)
        self._refresh()

    # ---------- evolution ----------
    def next_generation(self, scored_individuals):
        """scored_individuals: [(genome, fitness), ...] (extra tuple items are ignored)."""
        self.pop.next_generation({item[0].key: float(item[1]) for item in scored_individuals})
        self.generation += 1
        self._refresh()

    # ---------- reporting ----------
    def summary(self):
        """{generation, species, threshold, avg_hidden, avg_connections, max_hidden, max_connections, species_sizes}"""
        return self.pop.summary()

    def summary_line(self):
        s = self.summary()
        return (f"NEAT species {s['species']} | hidden nodes avg {s['avg_hidden']:.1f} (max {s['max_hidden']}) | "
                f"connections avg {s['avg_connections']:.0f} (max {s['max_connections']}) | "
                f"compat threshold {s['threshold']:.1f}")

    # ---------- checkpoint ----------
    def save_state(self, path):
        data = {
            "version": CHECKPOINT_VERSION,
            "generation": self.generation,
            "population_size": self.population_size,
            "shape": SHAPE,
            "pop": self.pop,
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
            problem = "it is from a different version of Nathan (the old four-brain one?)"
        elif tuple(data.get("shape", ())) != SHAPE:
            problem = "the AI's input/output layout has changed"
        elif data.get("population_size") != self.population_size:
            problem = (f"it was made for population size {data.get('population_size')}, "
                       f"this run uses {self.population_size}")
        if problem:
            print(f"Ignoring NEAT checkpoint {path}: {problem}.")
            return False

        self.pop = data["pop"]
        self.generation = data["generation"]
        self._refresh()
        return True
