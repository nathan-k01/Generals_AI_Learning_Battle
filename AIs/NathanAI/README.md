# Nathan AI (NEAT)

Nathan is a single NEAT network that plays Generals against Kal and Justin. Every turn it gives every legal move a score and plays the highest one. Nothing in the code tells it when to expand or when to attack. That has to come from the fitness function, which only pays for outcomes like land, kills and winning.

Nathan used to be four networks (an overlord plus explore, build and combat networks). I switched to one network because I wanted the strategy to come out of evolution instead of being split up by hand.

## NEAT in short

NEAT (NeuroEvolution of Augmenting Topologies) evolves the structure of a network along with its weights [1]. It rests on three ideas:

1. **Start small and grow.** Every network starts with its inputs wired straight to its output. Mutations add connections and hidden nodes over time.
2. **Historical markings.** Every gene has an id that says where it came from, so two networks with different shapes can still be lined up gene by gene for crossover.
3. **Speciation.** Networks are grouped into species by how similar they are and mostly compete inside their own species. A new structure gets a few generations to tune its weights before it has to beat the networks that are already good.

Stanley and Miikkulainen later showed that this kind of growth finds more sophisticated strategies than fixed networks when networks are evolved against each other [2], and NEAT has been used to train agents inside a real video game [3].

## How Nathan picks a move

This all happens in `AI.take_turn()` with the functions in `helpers.py`.

1. **Read the fogged board.** `parse_observation()` turns `env.get_observation()` into numpy arrays. Decisions only use this fogged view, the same one Kal gets. The true board is only used to score fitness.
2. **Describe the situation.** `analyze()` builds 18 global features once per turn (turn, land, army, how much is explored, visible enemies, army ratio and more). It also runs a BFS out from the things worth heading toward (enemies, fog, the frontier, my general, castles) so distances are measured by walking around mountains instead of in a straight line.
3. **List every legal move.** `candidate_moves()` returns every move the engine would accept, in both the "all but one" and the "half" version.
4. **Describe each move.** `action_features()` builds 32 features per move: how much it sends, what is on the destination, whether it can capture it, whether it heads toward the enemy, fog, castles or home, and a few memory features.
5. **Score and pick.** Each move becomes one row of 32 + 18 = 50 inputs. All the rows go through the network at once, the network outputs one score per row, and Nathan plays the highest.

Two parts of this matter more than they look:

- **Global features cannot pick a move by themselves.** They are the same in every row, so in a network with no hidden nodes they just shift every score by the same amount. That is why some move features already combine the two, like `neutral_early` (destination is neutral times how early it is) and `attack_ratio` (destination is an enemy times my army vs the enemy army I can see). Hidden nodes can learn other combinations as they show up.
- **The network has no memory.** Left alone, a stack could step between two tiles forever. `MoveMemory` keeps track of Nathan's own recent moves and feeds them in as `reverses_last`, `src_just_arrived` and `dest_recent`, and `dest_exits` flags dead ends.

## The NEAT code (`neat.py`)

`neat.py` is a small NEAT written from scratch that only needs numpy. It follows the original paper [1] closely, with a few changes noted below.

| Piece | How it works here |
|---|---|
| Genome | `nodes = {id: [bias, activation]}` and `conns = {(src, dst): [weight, enabled]}`. Inputs are ids `-1` to `-50`, the output is `0`, and hidden nodes are `1` and up. |
| Starting network | All 50 inputs connected straight to the one output, no hidden nodes. |
| Historical markings | A connection is identified by its `(src, dst)` pair instead of a global innovation number. When two genomes split the same connection in the same generation they get the same new node id (`node_for_split`), which is what the paper's innovation list does [1]. |
| Add node | The old connection is disabled, and the new node gets an incoming weight of 1 and an outgoing weight equal to the old one [1]. New nodes start as `tanh`. |
| Other mutations | Per child: add a connection (15%), add a node (7%), flip a gene on or off (2%), switch a hidden node to `tanh`, `sigmoid`, `relu` or `gauss` (3%). Every connection has a 60% chance to get its weight nudged (or reset, 10% of the time) and every node has a 30% chance for its bias. The sigmoid uses the paper's 4.9 slope [1]. |
| No loops | A new connection is rejected if it would make a cycle with any gene, enabled or not, so the network is always feed-forward and turning a gene back on can never make a loop. |
| Crossover | 75% of children come from crossover. The child copies the fitter parent's structure, shared genes take their weight from either parent at random, and a gene disabled in either parent stays disabled 75% of the time [1]. |
| Distance | `1.0 * (genes only one genome has) + 0.5 * (avg weight difference of shared genes) + 0.5 * (shared genes enabled in only one)`. Unlike the paper, it is not divided by genome size, and the last term is extra. |
| Speciation | A genome joins the first (oldest) species it is close enough to [1]. The threshold is adjusted every generation to keep about 6 species. It goes up fast and comes down slowly, because cutting it hard made the next generation explode into too many species. |
| Fitness sharing | Fitness is scaled to 0 to 1 and averaged inside each species, and each species gets children in proportion to that average, so a species cannot take over just by being big [1]. |
| Selection | The best genome in each species is copied unchanged, only the top 30% of a species breed, and a species that has not improved in 15 generations is dropped (the 2 best species are always kept). |
| Running it | `FeedForwardNetwork` drops nodes that cannot reach the output, sorts the rest into layers by depth, and scores every legal move with one matrix multiply per layer. |

`trainer.py` is a thin wrapper around `NeatPopulation`. It also saves and loads the whole population (species, ids, random state) so training can be stopped and picked back up.

## Fitness (`AI.py`)

`FitnessTracker` watches every turn and scores the game when it ends. It only pays for outcomes, never for a type of move.

| Part | Points | Measured as |
|---|---|---|
| Expansion | 100 | average share of the open (non-mountain) tiles owned over the first 100 turns |
| Dominance | 30 | average share of land + army held against the other players, whole game |
| Conquest | 60 | (enemy tiles taken - tiles lost to enemies) / open tiles, clipped to -0.3 to 0.6 |
| Kills | 20 each | players Nathan eliminated |
| Victory | 30, plus up to 20 | for winning, with the extra for winning sooner |
| Survival | 12 | fraction of the game Nathan stayed alive |

Expansion is weighted the heaviest on purpose. It is the first thing the AI has to get right, and early land depends on the network instead of the opponents, so it is the cleanest signal. A hand-written bot that only expands and never fights scores about 25 to 30, so anything past that has to come from actually beating Kal and Justin.

## Training loop (`main.py`)

- 50 genomes per generation, and each one plays one full three-player game. The games run in parallel with `multiprocessing`.
- Every game in a generation is played on the same map, so map luck is taken out of the comparison.
- Kal's weights evolve at the same time, so the opponent Nathan is scored against keeps changing. It is a loose version of the arms race setup in [2].
- Games get longer as training goes: 100 turns for generations 0 to 99, 200 turns for 100 to 199, and so on.
- The previous generation's best genome always sits in slot 0, and that game is the one the visualizer replays.

## References

[1] K. O. Stanley and R. Miikkulainen, "Evolving Neural Networks through Augmenting Topologies," *Evolutionary Computation*, vol. 10, no. 2, pp. 99-127, 2002. https://doi.org/10.1162/106365602320169811

[2] K. O. Stanley and R. Miikkulainen, "Competitive Coevolution through Evolutionary Complexification," *Journal of Artificial Intelligence Research*, vol. 21, pp. 63-100, 2004. https://doi.org/10.1613/jair.1338

[3] K. O. Stanley, B. D. Bryant, and R. Miikkulainen, "Real-Time Neuroevolution in the NERO Video Game," *IEEE Transactions on Evolutionary Computation*, vol. 9, no. 6, pp. 653-668, 2005. https://www.cse.unr.edu/~bdbryant/papers/stanley-2005-tec.pdf
