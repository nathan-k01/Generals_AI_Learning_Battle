"""
neat.py - a small, self-contained NEAT (NeuroEvolution of Augmenting Topologies).

Only needs numpy. Nothing here knows about Generals; AI.py / trainer.py use it.

What makes this NEAT (and not just a genetic algorithm on weights):
  * Networks start minimal (inputs wired straight to outputs) and GROW: mutations can
    add a connection or split a connection with a new hidden node.
  * Every connection is identified by its (source node, destination node) pair, and the
    same split of the same connection gets the same new node id within a generation
    (the "innovation" record). That is what lets crossover line genes up.
  * Genomes are grouped into species by genetic distance, and each species competes
    mostly with itself (fitness sharing), so a new structure gets time to be tuned
    before it has to beat the established ones.
  * Species that stop improving are retired, the best species are never retired.

Node ids:  inputs are -1 .. -n_in,  outputs are 0 .. n_out-1,  hidden nodes are >= n_out.
Networks are strictly feed-forward: the gene graph is kept acyclic at all times.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


# ============================================================
# Activations
# ============================================================

def _identity(x):
    return x


def _tanh(x):
    return np.tanh(x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(4.9 * x, -60.0, 60.0)))


def _relu(x):
    return np.maximum(x, 0.0)


def _gauss(x):
    return np.exp(-np.clip(x, -6.0, 6.0) ** 2)


ACTIVATIONS = {
    "identity": _identity,
    "tanh": _tanh,
    "sigmoid": _sigmoid,
    "relu": _relu,
    "gauss": _gauss,
}

HIDDEN_ACTIVATIONS = ("tanh", "sigmoid", "relu", "gauss")


# ============================================================
# Config
# ============================================================

@dataclass
class NeatConfig:
    pop_size: int = 50

    # starting values / limits
    init_weight_std: float = 1.0
    init_bias_std: float = 0.5
    weight_limit: float = 8.0
    bias_limit: float = 8.0

    # mutation (applied to every non-elite offspring)
    weight_mutate_rate: float = 0.6      # per connection
    weight_perturb_prob: float = 0.9     # otherwise the weight is replaced outright
    weight_sigma: float = 0.4
    bias_mutate_rate: float = 0.3        # per node
    bias_sigma: float = 0.4
    add_connection_prob: float = 0.15    # per offspring
    add_node_prob: float = 0.07          # per offspring
    toggle_enable_prob: float = 0.02     # per offspring
    activation_mutate_prob: float = 0.03 # per offspring (hidden nodes only)

    # crossover
    crossover_prob: float = 0.75
    disable_inherit_prob: float = 0.75   # gene disabled in a parent -> disabled in child

    # speciation
    c_disjoint: float = 1.0
    c_weight: float = 0.5
    c_enabled: float = 0.5
    compat_threshold: float = 3.0
    target_species: int = 6              # threshold is nudged to keep about this many
    threshold_step: float = 0.3
    min_threshold: float = 0.5
    max_threshold: float = 30.0

    # reproduction
    survival_threshold: float = 0.30     # top fraction of a species allowed to breed
    elitism: int = 1                     # per species, copied unchanged
    min_species_size: int = 2
    max_stagnation: int = 15             # generations without improvement
    species_elitism: int = 2             # best species that can never be retired


# ============================================================
# Genome
# ============================================================

class Genome:
    """
    nodes: {node_id: [bias, activation_name]}        (outputs + hidden)
    conns: {(src, dst): [weight, enabled]}
    """

    __slots__ = ("key", "n_in", "n_out", "nodes", "conns", "fitness")

    def __init__(self, key, n_in, n_out):
        self.key = key
        self.n_in = n_in
        self.n_out = n_out
        self.nodes = {}
        self.conns = {}
        self.fitness = None

    # ---------- construction ----------
    @classmethod
    def minimal(cls, key, n_in, n_out, rng, cfg):
        g = cls(key, n_in, n_out)
        for o in range(n_out):
            g.nodes[o] = [_clip(rng.gauss(0.0, cfg.init_bias_std), cfg.bias_limit), "identity"]
        for i in g.input_ids:
            for o in range(n_out):
                g.conns[(i, o)] = [_clip(rng.gauss(0.0, cfg.init_weight_std), cfg.weight_limit), True]
        return g

    def copy(self, key=None):
        g = Genome(self.key if key is None else key, self.n_in, self.n_out)
        g.nodes = {n: v[:] for n, v in self.nodes.items()}
        g.conns = {k: v[:] for k, v in self.conns.items()}
        return g

    # ---------- info ----------
    @property
    def input_ids(self):
        return [-(i + 1) for i in range(self.n_in)]

    @property
    def output_ids(self):
        return list(range(self.n_out))

    def hidden_ids(self):
        return [n for n in self.nodes if n >= self.n_out]

    def complexity(self):
        """(hidden nodes, enabled connections)"""
        return len(self.hidden_ids()), sum(1 for c in self.conns.values() if c[1])

    def to_dict(self):
        """Plain-python copy (no classes) so the visualizer can load it without importing the AI code."""
        return {
            "n_in": self.n_in,
            "n_out": self.n_out,
            "nodes": {n: [v[0], v[1]] for n, v in self.nodes.items()},
            "conns": [[s, d, c[0], bool(c[1])] for (s, d), c in self.conns.items()],
        }

    # ---------- mutation ----------
    def mutate(self, rng, cfg, pop):
        if rng.random() < cfg.add_node_prob:
            self.mutate_add_node(rng, cfg, pop)
        if rng.random() < cfg.add_connection_prob:
            self.mutate_add_connection(rng, cfg)
        if rng.random() < cfg.toggle_enable_prob:
            self.mutate_toggle(rng)
        if rng.random() < cfg.activation_mutate_prob:
            self.mutate_activation(rng)
        self.mutate_weights(rng, cfg)

    def mutate_weights(self, rng, cfg):
        for c in self.conns.values():
            if rng.random() < cfg.weight_mutate_rate:
                if rng.random() < cfg.weight_perturb_prob:
                    c[0] += rng.gauss(0.0, cfg.weight_sigma)
                else:
                    c[0] = rng.gauss(0.0, cfg.init_weight_std)
                c[0] = _clip(c[0], cfg.weight_limit)
        for v in self.nodes.values():
            if rng.random() < cfg.bias_mutate_rate:
                v[0] = _clip(v[0] + rng.gauss(0.0, cfg.bias_sigma), cfg.bias_limit)

    def mutate_add_connection(self, rng, cfg):
        sources = self.input_ids + self.hidden_ids()
        targets = self.hidden_ids() + self.output_ids
        for _ in range(20):
            s = rng.choice(sources)
            d = rng.choice(targets)
            if (s, d) in self.conns:
                continue
            if _creates_cycle(self.conns, s, d):
                continue
            self.conns[(s, d)] = [_clip(rng.gauss(0.0, cfg.init_weight_std), cfg.weight_limit), True]
            return True
        return False

    def mutate_add_node(self, rng, cfg, pop):
        enabled = [k for k, c in self.conns.items() if c[1]]
        if not enabled:
            return False
        src, dst = rng.choice(enabled)
        new_id = pop.node_for_split(src, dst)
        if new_id in self.nodes:                 # this genome already split it before
            new_id = pop.fresh_node_id()
        old_weight = self.conns[(src, dst)][0]
        self.conns[(src, dst)][1] = False
        self.nodes[new_id] = [0.0, "tanh"]
        self.conns[(src, new_id)] = [1.0, True]
        self.conns[(new_id, dst)] = [old_weight, True]
        return True

    def mutate_toggle(self, rng):
        if not self.conns:
            return
        key = rng.choice(list(self.conns))
        self.conns[key][1] = not self.conns[key][1]

    def mutate_activation(self, rng):
        hidden = self.hidden_ids()
        if hidden:
            self.nodes[rng.choice(hidden)][1] = rng.choice(HIDDEN_ACTIVATIONS)


def _clip(x, limit):
    return max(-limit, min(limit, x))


def _creates_cycle(conns, src, dst):
    """True if adding src -> dst would close a loop (checked against ALL genes, enabled or not,
    so re-enabling a gene later can never create a loop either)."""
    if src == dst:
        return True
    adj = defaultdict(list)
    for a, b in conns:
        adj[a].append(b)
    stack = [dst]
    seen = {dst}
    while stack:
        n = stack.pop()
        if n == src:
            return True
        for m in adj.get(n, ()):
            if m not in seen:
                seen.add(m)
                stack.append(m)
    return False


def crossover(fitter, other, rng, cfg, key):
    """
    The child has the fitter parent's structure (so it is always a valid, acyclic network).
    Where both parents have the same gene, weight/bias/activation come from either at random;
    a gene disabled in either parent is usually disabled in the child.
    """
    child = fitter.copy(key)
    for k, c in child.conns.items():
        o = other.conns.get(k)
        if o is None:
            continue
        if rng.random() < 0.5:
            c[0] = o[0]
        if (not c[1]) or (not o[1]):
            c[1] = rng.random() > cfg.disable_inherit_prob
    for n, v in child.nodes.items():
        o = other.nodes.get(n)
        if o is not None and rng.random() < 0.5:
            v[0] = o[0]
            if n >= child.n_out:
                v[1] = o[1]
    return child


def distance(a, b, cfg):
    """Genetic distance: structural differences + average weight difference of shared genes."""
    ka, kb = a.conns, b.conns
    shared = [k for k in ka if k in kb]
    disjoint = (len(ka) - len(shared)) + (len(kb) - len(shared))
    if shared:
        w_diff = sum(abs(ka[k][0] - kb[k][0]) for k in shared) / len(shared)
        en_diff = sum(1 for k in shared if ka[k][1] != kb[k][1])
    else:
        w_diff = 0.0
        en_diff = 0
    return cfg.c_disjoint * disjoint + cfg.c_weight * w_diff + cfg.c_enabled * en_diff


# ============================================================
# Feed-forward network (batched)
# ============================================================

class FeedForwardNetwork:
    """
    Compiled from a Genome. Only nodes that can influence an output are kept, they are
    grouped into layers by depth, and a whole batch of input rows is evaluated at once.
    """

    def __init__(self, genome):
        n_in, n_out = genome.n_in, genome.n_out
        self.n_in = n_in
        self.n_out = n_out

        incoming = defaultdict(list)
        for (s, d), (w, en) in genome.conns.items():
            if en:
                incoming[d].append((s, w))

        required = set()
        stack = list(range(n_out))
        while stack:
            n = stack.pop()
            if n in required:
                continue
            required.add(n)
            for s, _ in incoming.get(n, ()):
                if s >= 0:
                    stack.append(s)

        depth = {}

        def node_depth(n):
            if n in depth:
                return depth[n]
            d = 1
            for s, _ in incoming.get(n, ()):
                if s >= 0:
                    d = max(d, node_depth(s) + 1)
            depth[n] = d
            return d

        for n in required:
            node_depth(n)

        by_layer = defaultdict(list)
        for n in sorted(required):
            by_layer[depth[n]].append(n)

        index = {-(i + 1): i for i in range(n_in)}
        nxt = n_in
        for layer in sorted(by_layer):
            for n in by_layer[layer]:
                index[n] = nxt
                nxt += 1
        self.total = nxt

        self.layers = []
        for layer in sorted(by_layer):
            nodes = by_layer[layer]
            lo = index[nodes[0]]
            hi = lo + len(nodes)
            W = np.zeros((len(nodes), lo))
            b = np.zeros(len(nodes))
            acts = []
            for r, n in enumerate(nodes):
                b[r] = genome.nodes[n][0]
                acts.append(genome.nodes[n][1])
                for s, w in incoming.get(n, ()):
                    W[r, index[s]] += w
            groups = {}
            for r, a in enumerate(acts):
                groups.setdefault(a, []).append(r)
            groups = [(ACTIVATIONS[a], np.array(rows)) for a, rows in groups.items()]
            self.layers.append((lo, hi, W, b[:, None], groups))

        self.out_rows = [index[o] for o in range(n_out)]
        self.index = index                       # node id -> row in the value table

    def _run(self, X):
        X = np.asarray(X, dtype=np.float64)
        V = np.zeros((self.total, X.shape[0]))
        V[:self.n_in] = X.T
        for lo, hi, W, b, groups in self.layers:
            Z = W @ V[:lo] + b
            if len(groups) == 1:
                V[lo:hi] = groups[0][0](Z)
            else:
                for fn, rows in groups:
                    V[lo + rows] = fn(Z[rows])
        return V

    def forward(self, X):
        """X: (batch, n_in)  ->  (batch, n_out)"""
        return self._run(X)[self.out_rows].T

    def node_values(self, x):
        """For ONE input row: {node id: value} for every input and every node that influences an
        output. Only used to draw the network in the visualizer."""
        V = self._run(np.asarray(x, dtype=np.float64).reshape(1, -1))
        return {n: float(V[r, 0]) for n, r in self.index.items()}


# ============================================================
# Population
# ============================================================

class Species:
    def __init__(self, key, representative, generation):
        self.key = key
        self.representative = representative
        self.created = generation
        self.members = []
        self.best_fitness = None
        self.last_improved = generation


class NeatPopulation:
    def __init__(self, n_in, n_out, config=None, rng=None):
        self.cfg = config or NeatConfig()
        self.rng = rng or random.Random()
        self.n_in = n_in
        self.n_out = n_out

        self.generation = 0
        self.next_key = 0
        self.next_node_id = n_out
        self.split_ids = {}
        self.species = []
        self.next_species_key = 1
        self.threshold = self.cfg.compat_threshold

        self.genomes = [
            Genome.minimal(self.new_key(), n_in, n_out, self.rng, self.cfg)
            for _ in range(self.cfg.pop_size)
        ]

    # ---------- id bookkeeping ----------
    def new_key(self):
        k = self.next_key
        self.next_key += 1
        return k

    def fresh_node_id(self):
        n = self.next_node_id
        self.next_node_id += 1
        return n

    def node_for_split(self, src, dst):
        """Same split of the same connection -> same node id (within one generation)."""
        n = self.split_ids.get((src, dst))
        if n is None:
            n = self.fresh_node_id()
            self.split_ids[(src, dst)] = n
        return n

    def adopt(self, genome, index=0):
        """Put a copy of an outside genome (e.g. a saved champion) into the population."""
        if genome.n_in != self.n_in or genome.n_out != self.n_out:
            raise ValueError("genome has a different input/output size than this population")
        g = genome.copy(self.new_key())
        g.fitness = None
        top = max(g.nodes, default=-1)
        self.next_node_id = max(self.next_node_id, top + 1)
        self.genomes[index] = g
        return g

    # ---------- evolution ----------
    def next_generation(self, fitness_by_key):
        """fitness_by_key: {genome.key: fitness}. Replaces self.genomes with the next generation."""
        cfg, rng = self.cfg, self.rng

        floor = min(fitness_by_key.values()) if fitness_by_key else 0.0
        for g in self.genomes:
            g.fitness = fitness_by_key.get(g.key, floor)

        self._speciate()
        self._update_stagnation()
        species = self._surviving_species()

        fits = [g.fitness for sp in species for g in sp.members]
        fmin, fmax = min(fits), max(fits)
        span = fmax - fmin

        def norm(f):
            return (f - fmin) / span if span > 1e-12 else 1.0

        adj = [sum(norm(g.fitness) for g in sp.members) / len(sp.members) for sp in species]
        spawn = self._allocate(adj, cfg.pop_size)

        best_overall = max((g for sp in species for g in sp.members), key=lambda g: g.fitness)

        self.split_ids = {}
        new_genomes = []

        for sp, n in zip(species, spawn):
            if n <= 0:
                continue
            ranked = sorted(sp.members, key=lambda g: g.fitness, reverse=True)

            elites = ranked[:min(cfg.elitism, n)]
            for e in elites:
                c = e.copy()
                c.fitness = None
                new_genomes.append(c)

            cutoff = max(2, int(math.ceil(cfg.survival_threshold * len(ranked))))
            parents = ranked[:cutoff]

            for _ in range(n - len(elites)):
                if len(parents) >= 2 and rng.random() < cfg.crossover_prob:
                    a, b = rng.sample(parents, 2)
                    if b.fitness > a.fitness:
                        a, b = b, a
                    child = crossover(a, b, rng, cfg, self.new_key())
                else:
                    child = rng.choice(parents).copy(self.new_key())
                child.fitness = None
                child.mutate(rng, cfg, self)
                new_genomes.append(child)

        rng.shuffle(new_genomes)

        # the previous generation's best genome goes to slot 0 (it was kept as an elite)
        for i, g in enumerate(new_genomes):
            if g.key == best_overall.key:
                new_genomes[0], new_genomes[i] = new_genomes[i], new_genomes[0]
                break

        self.genomes = new_genomes
        self.generation += 1

    def _speciate(self):
        cfg, rng = self.cfg, self.rng
        for sp in self.species:
            sp.members = []

        for g in self.genomes:
            # first fit, oldest species first (as in the original NEAT paper): when the
            # threshold is raised, young species fold into older ones instead of lingering
            best_sp = None
            for sp in self.species:
                if distance(g, sp.representative, cfg) < self.threshold:
                    best_sp = sp
                    break
            if best_sp is None:
                best_sp = Species(self.next_species_key, g.copy(), self.generation)
                self.next_species_key += 1
                self.species.append(best_sp)
            best_sp.members.append(g)

        self.species = [sp for sp in self.species if sp.members]
        for sp in self.species:
            sp.representative = rng.choice(sp.members).copy()

        # nudge the threshold toward the target species count; the further off, the bigger the nudge
        # (a fixed small step let the count overshoot to 2x the target for ~20 generations)
        # up fast, down gently (cutting hard when there are too few species just makes the next
        # generation explode into too many)
        diff = len(self.species) - cfg.target_species
        if diff > 0:
            self.threshold = min(cfg.max_threshold, self.threshold + cfg.threshold_step * min(diff, 4))
        elif diff < 0:
            self.threshold = max(cfg.min_threshold, self.threshold - cfg.threshold_step)

    def _update_stagnation(self):
        for sp in self.species:
            best = max(g.fitness for g in sp.members)
            if sp.best_fitness is None or best > sp.best_fitness + 1e-9:
                sp.best_fitness = best
                sp.last_improved = self.generation

    def _surviving_species(self):
        cfg = self.cfg
        ranked = sorted(self.species, key=lambda s: s.best_fitness, reverse=True)
        keep = []
        for i, sp in enumerate(ranked):
            stagnant = (self.generation - sp.last_improved) >= cfg.max_stagnation
            if i < cfg.species_elitism or not stagnant:
                keep.append(sp)
        self.species = keep
        return keep

    @staticmethod
    def _allocate(adj, total, min_size=None):
        """Split `total` offspring between species in proportion to their adjusted fitness."""
        n = len(adj)
        min_size = 2 if min_size is None else min_size
        s = sum(adj)
        raw = [total / n] * n if s <= 1e-12 else [a / s * total for a in adj]
        floor = min(min_size, total // n)
        spawn = [max(floor, int(round(r))) for r in raw]
        while sum(spawn) > total:
            i = max((i for i in range(n) if spawn[i] > floor), key=lambda i: spawn[i], default=None)
            if i is None:
                break
            spawn[i] -= 1
        while sum(spawn) < total:
            i = max(range(n), key=lambda i: raw[i] - spawn[i])
            spawn[i] += 1
        return spawn

    # ---------- reporting ----------
    def summary(self):
        cx = [g.complexity() for g in self.genomes]
        return {
            "generation": self.generation,
            "species": len(self.species),
            "threshold": self.threshold,
            "avg_hidden": sum(c[0] for c in cx) / len(cx),
            "avg_connections": sum(c[1] for c in cx) / len(cx),
            "max_hidden": max(c[0] for c in cx),
            "max_connections": max(c[1] for c in cx),
            # (species id, members) of the generation that was just evaluated, oldest species first
            "species_sizes": [(sp.key, len(sp.members)) for sp in self.species],
        }
