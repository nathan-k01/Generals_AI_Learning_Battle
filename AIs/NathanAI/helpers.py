"""
helpers.py - features for Nathan's NEAT AI.

Everything a DECISION is based on comes from env.get_observation(), i.e. the same fogged
view Kal gets. (The old helpers read the true board for enemy positions and enemy army
totals; that leak is gone. The AI only reads the true state for REWARDS, in AI.py.)

All features are small, roughly 0..1 numbers. NEAT starts with every input wired to every
output, so a compact, normalized input vector matters far more than it did for the old
463-input network.

  GLOBAL features  - describe the whole situation; fed to the overlord and to every specialist
  ACTION features  - describe one candidate move; fed to the specialist (one score per move)
"""

import numpy as np

NEUTRAL = -1
UNKNOWN = -2
T_MOUNTAIN, T_CASTLE, T_GENERAL = 1, 2, 3
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))

GLOBAL_FEATURES = (
    "turn", "land", "army", "castles", "explored",
    "enemy_tiles_seen", "enemy_army_seen", "neutral_tiles_seen", "castles_seen",
    "border_share", "biggest_stack", "stack_share",
    "enemy_seen", "enemy_distance", "enemy_dx", "enemy_dy",
    "players_alive", "army_vs_enemy",
)

ACTION_FEATURES = (
    "sent", "source_army", "dest_mine", "dest_neutral", "dest_enemy",
    "dest_castle", "dest_general", "dest_next_to_fog", "half",
    "capture_margin", "can_capture", "toward_enemy", "toward_fog",
    "dest_friend_nbrs", "dest_enemy_nbrs", "dest_neutral_nbrs",
    "source_on_border", "source_vs_biggest", "dest_army",
)

N_GLOBAL = len(GLOBAL_FEATURES)
N_ACTION = len(ACTION_FEATURES)


# ============================================================
# Observation -> numpy
# ============================================================

class Grid:
    __slots__ = ("H", "W", "owner", "army", "terrain", "visible")


def parse_observation(obs):
    board = obs["board"]
    H, W = len(board), len(board[0])
    flat = np.array(
        [(c["owner"], c["army"], c["terrain_id"], c["visible"]) for row in board for c in row],
        dtype=np.int64,
    ).reshape(H, W, 4)
    g = Grid()
    g.H, g.W = H, W
    g.owner = flat[:, :, 0]
    g.visible = flat[:, :, 3] > 0
    g.army = np.where(g.visible, flat[:, :, 1], 0)      # fogged cells report -2
    g.terrain = flat[:, :, 2]
    return g


def neighbor_count(mask):
    m = mask.astype(np.int16)
    out = np.zeros_like(m)
    out[1:] += m[:-1]
    out[:-1] += m[1:]
    out[:, 1:] += m[:, :-1]
    out[:, :-1] += m[:, 1:]
    return out


def l1_distance(mask):
    """Manhattan distance from every cell to the nearest True cell (terrain ignored). None if empty."""
    if not mask.any():
        return None
    H, W = mask.shape
    far = 4 * (H + W + 10)
    ys = np.arange(H)[:, None]
    xs = np.arange(W)[None, :]
    last = np.maximum.accumulate(np.where(mask, ys, -far), axis=0)
    nxt = np.minimum.accumulate(np.where(mask, ys, far)[::-1], axis=0)[::-1]
    col = np.minimum(ys - last, nxt - ys)
    left = np.minimum.accumulate(col - xs, axis=1) + xs
    right = np.minimum.accumulate((col + xs)[:, ::-1], axis=1)[:, ::-1] - xs
    return np.minimum(left, right).astype(np.float64)


def _lg(x):
    return np.log1p(np.maximum(x, 0)) / 8.0


# ============================================================
# Situation (computed once per turn)
# ============================================================

class Situation:
    pass


def analyze(obs, grid, pid):
    H, W = grid.H, grid.W
    owner, army, terrain, vis = grid.owner, grid.army, grid.terrain, grid.visible
    cells = H * W

    mine = owner == pid
    enemy = vis & (owner >= 0) & ~mine
    passable = terrain != T_MOUNTAIN
    neutral_open = vis & (owner == NEUTRAL) & passable
    unknown = terrain == UNKNOWN

    stats = obs["stats"]
    my_land = stats["territory"]
    my_army = stats["total_army"]
    my_castles = stats["castles"]

    gy, gx = np.nonzero(mine & (terrain == T_GENERAL))
    if gx.size:
        gx0, gy0 = int(gx[0]), int(gy[0])
    else:
        my_y, my_x = np.nonzero(mine)
        if my_x.size:
            gx0, gy0 = int(my_x.mean()), int(my_y.mean())
        else:
            gx0, gy0 = W // 2, H // 2

    ey, ex = np.nonzero(enemy)
    enemy_count = int(ex.size)
    if enemy_count:
        d = np.abs(ex - gx0) + np.abs(ey - gy0)
        i = int(d.argmin())
        enemy_dist = float(d[i])
        edx, edy = float(ex[i] - gx0), float(ey[i] - gy0)
    else:
        enemy_dist, edx, edy = float(H + W), 0.0, 0.0
    enemy_army = int(army[enemy].sum()) if enemy_count else 0

    border = mine & (neighbor_count(passable & ~mine) > 0)
    biggest = int(army[mine].max()) if my_land else 0

    s = Situation()
    s.H, s.W = H, W
    s.mine, s.enemy, s.unknown, s.border = mine, enemy, unknown, border
    s.my_land, s.my_army, s.my_castles = my_land, my_army, my_castles
    s.biggest = biggest
    s.enemy_seen = enemy_count > 0
    s.enemy_army_seen = enemy_army
    s.neutral_seen = int(neutral_open.sum())
    s.frontline_army = int(army[border].sum())

    s.dist_enemy = l1_distance(enemy)
    s.dist_unknown = l1_distance(unknown)
    s.friend_nb = neighbor_count(mine)
    s.enemy_nb = neighbor_count(enemy)
    s.neutral_nb = neighbor_count(neutral_open)
    s.fog_nb = neighbor_count(unknown) > 0

    if s.enemy_seen:
        ratio = float(np.tanh(np.log((my_army + 1.0) / (enemy_army + 1.0))))
    else:
        ratio = 0.0

    seen_castles = int((vis & (terrain == T_CASTLE) & ~mine).sum())

    s.global_vec = np.array([
        obs["turn"] / max(1, obs["max_turns"]),
        4.0 * my_land / cells,
        float(_lg(my_army)),
        min(my_castles / 5.0, 1.0),
        1.0 - float(unknown.sum()) / cells,
        min(enemy_count / 40.0, 1.0),
        float(_lg(enemy_army)),
        min(4.0 * s.neutral_seen / cells, 1.0),
        min(seen_castles / 5.0, 1.0),
        float(border.sum()) / max(my_land, 1),
        float(_lg(biggest)),
        biggest / max(my_army, 1),
        1.0 if s.enemy_seen else 0.0,
        enemy_dist / (H + W),
        edx / W,
        edy / H,
        len(obs["active_players"]) / 3.0,
        ratio,
    ], dtype=np.float64)
    return s


# ============================================================
# Candidate moves (vectorized; identical to the engine's get_legal_actions)
# ============================================================

def candidate_moves(grid, pid):
    """
    Every move the engine would call legal for this player, as arrays
    (source_y, source_x, dest_y, dest_x, half). None if there is no move.

    Rule (same as the engine): an owned tile with more than 1 army may move one step
    orthogonally onto any tile whose terrain is not a KNOWN mountain.
    """
    H, W = grid.H, grid.W
    sy, sx = np.nonzero((grid.owner == pid) & (grid.army > 1))
    if sy.size == 0:
        return None

    parts = []
    for dx, dy in DIRECTIONS:
        ny, nx = sy + dy, sx + dx
        ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        ok[ok] &= grid.terrain[ny[ok], nx[ok]] != T_MOUNTAIN
        parts.append((sy[ok], sx[ok], ny[ok], nx[ok]))

    csy = np.concatenate([p[0] for p in parts])
    if csy.size == 0:
        return None
    csx = np.concatenate([p[1] for p in parts])
    cdy = np.concatenate([p[2] for p in parts])
    cdx = np.concatenate([p[3] for p in parts])

    n = csy.size
    half = np.concatenate([np.zeros(n, bool), np.ones(n, bool)])
    return (np.concatenate([csy, csy]), np.concatenate([csx, csx]),
            np.concatenate([cdy, cdy]), np.concatenate([cdx, cdx]), half)


def action_features(grid, cand, sit, pid):
    sy, sx, dy, dx, half = cand
    owner, army, terrain = grid.owner, grid.army, grid.terrain

    src_army = army[sy, sx]
    sent = np.where(half, src_army // 2, src_army - 1)

    d_owner = owner[dy, dx]
    d_terrain = terrain[dy, dx]
    d_army = army[dy, dx]

    dest_mine = d_owner == pid
    dest_neutral = d_owner == NEUTRAL
    dest_enemy = (d_owner >= 0) & ~dest_mine
    not_mine = ~dest_mine
    can_capture = not_mine & (sent > d_army)

    if sit.dist_enemy is not None:
        toward_enemy = np.clip(sit.dist_enemy[sy, sx] - sit.dist_enemy[dy, dx], -1, 1)
    else:
        toward_enemy = np.zeros(sy.size)
    if sit.dist_unknown is not None:
        toward_fog = np.clip(sit.dist_unknown[sy, sx] - sit.dist_unknown[dy, dx], -1, 1)
    else:
        toward_fog = np.zeros(sy.size)

    margin = np.where(not_mine, np.tanh((sent - d_army) / 20.0), 0.0)

    cols = [
        _lg(sent),
        _lg(src_army),
        dest_mine,
        dest_neutral,
        dest_enemy,
        d_terrain == T_CASTLE,
        (d_terrain == T_GENERAL) & not_mine,
        sit.fog_nb[dy, dx],
        half,
        margin,
        can_capture,
        toward_enemy,
        toward_fog,
        sit.friend_nb[dy, dx] / 4.0,
        sit.enemy_nb[dy, dx] / 4.0,
        sit.neutral_nb[dy, dx] / 4.0,
        sit.border[sy, sx],
        src_army / max(sit.biggest, 1),
        _lg(d_army),
    ]
    return np.column_stack(cols).astype(np.float64)