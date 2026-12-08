# Generals Arena

Three AIs play a three-player version of Generals.io against each other and train at the same time:

- **Nathan** (player 0, blue): one NEAT network.
- **Kal** (player 1, red): a greedy AI whose weights also evolve during training.
- **Justin** (player 2, purple): a fixed baseline that does not train.

## Setup

You need Python 3 (3.10 or newer is safest) and two packages:

```
python -m pip install numpy pygame
```

pygame is needed even if you only train, because the game engine imports it. Run everything from the project root, the folder with `main.py` in it:

```
main.py                  training loop
training_visualizer.py   live dashboard
Game/generals_game.py    game engine
AIs/NathanAI/            AI.py, helpers.py, neat.py, trainer.py
AIs/Kal_AI/              AI.py, Trainer.py
AIs/JustinAI/            AI.py
```

## Training

```
python main.py
```

Each generation plays 50 games in parallel (one per Nathan genome), evolves Nathan and Kal, saves everything, and prints win rates, fitness and NEAT stats. It keeps going until you stop it with `Ctrl+C`. Running it again picks up from the last finished generation.

| File it writes | What it is |
|---|---|
| `nathan_neat_state.pkl` | the whole NEAT population, used to resume |
| `best_ever.pkl` | the best Nathan genome so far and its fitness breakdown |
| `best_kal.pkl` | the best Kal weights so far |
| `training_history.pkl` | stats per generation for the graphs (last 500) |
| `live_replay.pkl` | what the visualizer reads |

To start completely over, delete those files. If only `nathan_neat_state.pkl` is gone, a new population starts with the old champion copied into slot 0. Files that do not fit the current version (a different population size, input count, or an older Nathan) are renamed with a timestamp instead of deleted.

## Visualizer

In a second terminal, from the same folder:

```
python training_visualizer.py
```

It waits for the first generation to finish, then replays one game from each generation (the previous generation's best Nathan). If a new generation finishes during a replay, it lets the current game end first.

- **Training view:** the live game, win rates, fitness graphs for each AI, land share, and the best Nathan and Kal so far.
- **NEAT Lab view:** Nathan's network drawn live as the replay plays, so you can see which inputs fire for each move it picks. It also shows hidden node and connection growth, species over time, the fitness breakdown, and what Nathan's moves were for (expand, reposition or attack).

| Key | Action |
|---|---|
| `TAB` | switch between Training and NEAT Lab |
| `B` | NEAT Lab: switch between the replay's network and the best Nathan ever |
| `SPACE` | pause |
| `LEFT` / `RIGHT` | step one frame |
| `UP` / `DOWN` | replay speed |
| `R` | restart the current replay |
| `N` | jump to the newest game |

## Settings to experiment with

| Setting | Where | Default | What it changes |
|---|---|---|---|
| `POPULATION_SIZE` | `main.py` | 50 | genomes per generation (Kal uses the same number) |
| `SHARED_MAP_PER_GENERATION` | `main.py` | `True` | `False` gives every game its own random map |
| `EVOLVE_KAL` | `main.py` | `True` | `False` freezes Kal, so Nathan trains against a fixed opponent |
| `max_turns = ...` | `evaluate_individual()` in `main.py` | +100 turns every 100 generations | game length; there is no cap, so set a fixed number to stop the ramp |
| `Pool()` | `main.py` | all CPU cores | `Pool(processes=4)` leaves some CPU free |
| `FITNESS_WEIGHTS` | `AIs/NathanAI/AI.py` | see the file | what Nathan gets rewarded for |
| `EARLY_TURNS` | `AIs/NathanAI/AI.py` | 100 | how long the "early game" lasts for the expansion reward |
| `NeatConfig` | `AIs/NathanAI/neat.py` | see the file | mutation rates, crossover, species, stagnation |
| `RECENT_FADE` | `MoveMemory` in `helpers.py` | 8 | how many turns Nathan remembers a tile it moved through |
| `SPEEDS` | `training_visualizer.py` | 2 to 40 fps | replay speeds |

A few things to know before changing them:

- **NEAT settings are saved inside the checkpoint.** A resumed run keeps using the old `NeatConfig`, so delete `nathan_neat_state.pkl` for new values to take effect.
- **Changing the fitness changes the scale.** Rename or delete `best_ever.pkl`, or a new champion will not be saved until it beats the old score. Changing `ENGINE_TAG` in `main.py` archives the old history so the graphs do not mix the two.
- **Adding or removing features** in `helpers.py` changes the number of inputs. The old checkpoint and champion cannot be loaded, so `main.py` archives them and starts a new lineage on its own.
- **Changing `POPULATION_SIZE`** makes the checkpoint unusable too. It gets archived and the champion is seeded into a fresh population.
