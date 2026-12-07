# Kal_AI: Greedy Weighted Move Scorer

Kal_AI is a **one-step greedy agent** for the Generals environment. Each turn it scores
every legal move using a small set of tunable weights and plays the move with the highest
score. Ties are broken at random. A **genetic algorithm** then evolves those weights by
playing games against the other AIs (NathanAI's NEAT network and JustinAI's MCTS).

It has no neural network and does no lookahead. Its strength comes from tuning the
eight weights.

---

## Files

| File | Purpose |
|------|---------|
| [AI.py](AI.py) | The agent (`GreedyAI`, exported as `AI`). Parses the board, scores moves, and records the outcome and fitness. |
| [Trainer.py](Trainer.py) | `KalTrainer`: the genetic algorithm (mutation, crossover, elitism) and saving/loading of `kal_best.json`. |

Files it produces in the repo root:

| File | Written by | Contents |
|------|-----------|----------|
| `kal_best.json` | `main.py` (through `KalTrainer.save_best`) | Best weights found during joint training, with their fitness |
| `best_kal.pkl` | `main.py` | Best Kal individual, used by the visualizer and for reporting |

---

## How it decides a move

On each turn `take_turn(env)`:

1. Reads the observation and the list of legal moves (passing is not offered as a choice).
2. Converts the board into numpy grids (`owner`, `army`, `terrain`, `visible`).
3. Builds two **Manhattan distance fields**: one to the nearest visible enemy tile or enemy
   general, and one to the nearest unknown (fogged) tile.
4. Scores every legal move at once, in vectorized form, according to what is at the
   destination:

| Destination | Score |
|-------------|-------|
| **Not visible (fog)** | `explore + 0.01 × troops_sent` |
| **Own tile** (moving troops) | `toward_enemy × Δdist_enemy + toward_unknown × Δdist_unknown − 1 (if sending < 3 troops) + 0.01 × troops_sent` |
| **Enemy/neutral tile, attack wins** (`sent > defenders`) | `enemy` or `neutral` + `castle` (if castle) + `general` (if general) − `0.1 × defenders` − `1 (if half-move)` |
| **Enemy/neutral tile, attack loses** | `losing_attack` |

`Δdist` is clipped to `[-1, 1]`, so it rewards a move one step closer to the target
and penalizes a move one step away. `troops_sent` is `army − 1` for a full move and
`army // 2` for a half move.

### Weights

| Key | Default | Meaning |
|-----|---------|---------|
| `general` | 1000.0 | Bonus for capturing a general (wins the game) |
| `enemy` | 20.0 | Bonus for capturing an enemy tile |
| `neutral` | 10.0 | Bonus for capturing a neutral tile |
| `castle` | 15.0 | Extra bonus when the captured tile is a castle |
| `explore` | 3.0 | Value of moving into fog |
| `losing_attack` | -8.0 | Penalty for an attack that cannot win |
| `toward_enemy` | 0.6 | Reward for moving own troops toward the enemy |
| `toward_unknown` | 0.3 | Reward for moving own troops toward unexplored tiles |

Any weight missing from a saved file falls back to `DEFAULT_WEIGHTS`, so adding a new
weight later does not break old save files.

---

## Fitness

- **In training** (`main.py`): `land_share + 1.0 if win`, where `land_share`
  is the fraction of the map Kal owns at the end of the game. The range is 0 to about 2.
- **`get_fitness(env)`** (the score shared across models): `1.0` for a win, `land_share` for a
  draw or timeout, and `0` otherwise.

---

## Training (genetic algorithm)

`KalTrainer(population_size=50)`:

- **Seeding:** starts from `kal_best.json` if it exists, otherwise from `DEFAULT_WEIGHTS`.
  The rest of the population consists of heavily mutated copies of that start
  (`rate=1.0, sigma=0.5`).
- **Each generation** (`next_generation`):
  - The top `SURVIVORS = 10` become parents.
  - The single best individual is copied unchanged into the next generation (elitism).
  - Each child is made by uniform crossover of two random survivors, then mutation.
- **Mutation:** each weight changes with probability `MUTATION_RATE = 0.3`:
  `w = w × (1 + N(0, SIGMA=0.25)) + N(0, 0.05)`.
- **Saving:** `save_best` writes `kal_best.json` only when a new fitness beats the saved one.

> Note: `Trainer.py` uses the relative path `kal_best.json`, so run `main.py` from the
> **repo root**.

### Running training

From the repo root:

```bash
python main.py
```

Kal plays in slot 1 against NathanAI (slot 0) and JustinAI (slot 2). Kal's weights evolve
only when `EVOLVE_KAL = True` in `main.py`. This is the default.

---

## Using Kal in your own code

```python
from AIs.Kal_AI.AI import AI as KalAI
from AIs.Kal_AI.Trainer import KalTrainer

weights = KalTrainer.load_best()          # or None for DEFAULT_WEIGHTS
kal = KalAI(weights=weights, player_id=1, seed=0)

while not env.game_over:
    # ... other players submit ...
    kal.take_turn(env)                    # submits Kal's action to env

kal.finish_game(env)                      # call once at the end
print(kal.get_fitness(env))
kal.print_fitness_breakdown()
```

`take_turn` does nothing if the game is over, Kal has been eliminated, or Kal has already
submitted an action this turn.

---

## Current best weights

As of the last training run, `kal_best.json` has fitness **≈ 1.79**. The main changes from
the defaults:

- `general` rose to about 7600: capturing a general outweighs every other option.
- `castle` fell to about 0: castles are no longer favored, probably because they cost too
  many troops this early.
- `losing_attack` moved toward 0 (about -1.7): failed attacks are penalized less.
- `explore` rose to about 5.8: Kal pushes into the fog more aggressively.
