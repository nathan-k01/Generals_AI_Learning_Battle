"""
helpers.py - features for Nathan's NEAT AI.

Everything a DECISION is based on comes from env.get_observation(), i.e. the same fogged
view Kal gets. (The old helpers read the true board for enemy positions and enemy army
totals; that leak is gone. The AI only reads the true state for REWARDS, in AI.py.)

All features are small, roughly 0..1 numbers. NEAT starts with every input wired to every
output, so a compact, normalized input vector matters far more than it did for the old
463-input network.

  GLOBAL features  - describe the whole situation (the same numbers for every candidate move)
  ACTION features  - describe one candidate move (one row per legal move)

The network scores every legal move from [action features + global features] and plays the best one.
Because the global numbers are identical for every move, they cannot change WHICH move wins by
themselves - they only matter when they are combined with a move feature. So a few ACTION features
below are those combinations ("dest_neutral x how early it is", "attack x who is stronger"). They are
just inputs: nothing says what weight to give them.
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
    # the move itself
    "sent", "source_army", "dest_mine", "dest_neutral", "dest_enemy",
    "dest_castle", "dest_general", "dest_next_to_fog", "half",
    "capture_margin", "can_capture",
    # which way is this move heading? (+1 closer, 0 same, -1 farther; measured by WALKING around
    # mountains, not in a straight line)
    "toward_enemy", "toward_fog",
    "dest_friend_nbrs", "dest_enemy_nbrs", "dest_neutral_nbrs",
    "source_on_border", "source_vs_biggest", "dest_army",
    "toward_frontier",        # nearest tile I could expand into (unowned or still unseen)
    "toward_home",            # my general
    "toward_enemy_general",   # an enemy general I have seen
    "toward_castle",          # a castle I do not own
    # memory of my own recent moves, and dead ends
    "reverses_last",          # this move undoes the move I made last turn
    "src_just_arrived",       # the stack I'm moving is the one I moved last turn
    "dest_recent",            # I moved into/out of the destination tile recently (1 = last turn, fades)
    "dest_exits",             # ways onward from the destination (0 = dead end, 1 = fully open)
    # global situation x move (so the board-level numbers can influence the choice)
    "neutral_early",          # dest_neutral x how early in the game it is
    "fog_early",              # toward_fog x how early it is
    "attack_late",            # dest_enemy x how late it is
    "attack_ratio",           # dest_enemy x my army vs the enemy army I can see (+ stronger / - weaker)
    "chase_ratio",            # toward_enemy x the same ratio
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


UNREACHABLE = 1000.0      # "distance" to a target that can't be walked to (differences of two of these are 0)

_GRAPHS = {}              # passable-mask bytes -> (cell -> list index, neighbour lists)
_LAST_FIELD = {}          # field name -> (cache key, distance array)


def _graph(passable):
    key = (passable.shape, passable.tobytes())
    hit = _GRAPHS.get(key)
    if hit is not None:
        return hit
    H, W = passable.shape
    flat = np.flatnonzero(passable.ravel())
    index = {int(c): i for i, c in enumerate(flat)}
    nbrs = []
    for c in flat:
        y, x = divmod(int(c), W)
        row = []
        for dx, dy in DIRECTIONS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and passable[ny, nx]:
                row.append(index[ny * W + nx])
        nbrs.append(row)
    if len(_GRAPHS) > 32:
        _GRAPHS.clear()
    _GRAPHS[key] = (flat, nbrs)
    return _GRAPHS[key]


def path_distance(name, passable, target):
    """
    Steps needed to WALK from every cell to the nearest `target` cell, moving one tile at a time
    over passable cells (so mountains are walls, unlike l1_distance). Cells that can't reach any
    target get UNREACHABLE. Returns None if there is no reachable target at all.

    `name` is just a cache label: a field whose inputs didn't change since last turn (my general,
    a castle I have already seen...) is reused instead of recomputed.
    """
    target = target & passable
    if not target.any():
        return None
    key = (passable.shape, passable.tobytes(), target.tobytes())
    hit = _LAST_FIELD.get(name)
    if hit is not None and hit[0] == key:
        return hit[1]

    flat, nbrs = _graph(passable)
    tflat = target.ravel()[flat]
    dist = [-1] * len(nbrs)
    queue = []
    for i in np.flatnonzero(tflat).tolist():
        dist[i] = 0
        queue.append(i)
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        du = dist[u] + 1
        for v in nbrs[u]:
            if dist[v] < 0:
                dist[v] = du
                queue.append(v)

    out = np.full(passable.size, UNREACHABLE)
    d = np.asarray(dist, dtype=np.float64)
    out[flat] = np.where(d < 0, UNREACHABLE, d)
    out = out.reshape(passable.shape)
    _LAST_FIELD[name] = (key, out)
    return out


class MoveMemory:
    """
    What Nathan remembers about ITS OWN recent moves (the network has no memory of its own, so a
    stack could otherwise step to a tile and straight back, forever). AI.py calls record() after
    each move and forget_last() after a pass.
    """
    RECENT_FADE = 8.0       # turns for the "dest_recent" signal to fade to 37%

    def __init__(self):
        self.last = None        # (source_x, source_y, dest_x, dest_y) of last turn's move, or None
        self.touched = None     # H x W: the turn a tile was last a source or destination of my moves

    def record(self, turn, sx, sy, dx, dy, shape):
        if self.touched is None or self.touched.shape != shape:
            self.touched = np.full(shape, -1e6)
        self.touched[sy, sx] = turn
        self.touched[dy, dx] = turn
        self.last = (sx, sy, dx, dy)

    def forget_last(self):
        self.last = None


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

    # Walking distances (mountains are walls). One field per thing worth heading for; each is None
    # when there is nothing of that kind to head for.
    s.dist_enemy = path_distance("enemy", passable, enemy)
    s.dist_unknown = path_distance("unknown", passable, unknown)
    s.dist_frontier = path_distance("frontier", passable, neutral_open | unknown)
    s.dist_home = path_distance("home", passable, mine & (terrain == T_GENERAL))
    s.dist_enemy_general = path_distance("enemy_general", passable, ~mine & (terrain == T_GENERAL))
    s.dist_castle = path_distance("castle", passable, ~mine & (terrain == T_CASTLE))
    s.open_nb = neighbor_count(passable)          # how many neighbours a tile can be left through
    s.friend_nb = neighbor_count(mine)
    s.enemy_nb = neighbor_count(enemy)
    s.neutral_nb = neighbor_count(neutral_open)
    s.fog_nb = neighbor_count(unknown) > 0

    if s.enemy_seen:
        ratio = float(np.tanh(np.log((my_army + 1.0) / (enemy_army + 1.0))))
    else:
        ratio = 0.0

    seen_castles = int((vis & (terrain == T_CASTLE) & ~mine).sum())
    s.turn = int(obs["turn"])
    s.turn_frac = obs["turn"] / max(1, obs["max_turns"])
    s.ratio = ratio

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


def _toward(field, sy, sx, dy, dx):
    """+1 if the move ends closer to the target than it started, -1 if farther, 0 if the same / no target."""
    if field is None:
        return np.zeros(sy.size)
    return np.clip(field[sy, sx] - field[dy, dx], -1, 1)


def action_features(grid, cand, sit, pid, memory=None):
    """One row of ACTION_FEATURES per candidate move. `memory` is a MoveMemory (or None = no memory)."""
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

    toward_enemy = _toward(sit.dist_enemy, sy, sx, dy, dx)
    toward_fog = _toward(sit.dist_unknown, sy, sx, dy, dx)

    margin = np.where(not_mine, np.tanh((sent - d_army) / 20.0), 0.0)

    # --- memory of my own recent moves ---
    n = sy.size
    reverses_last = np.zeros(n)
    src_just_arrived = np.zeros(n)
    dest_recent = np.zeros(n)
    if memory is not None:
        if memory.last is not None:
            lsx, lsy, ldx, ldy = memory.last
            reverses_last = ((sx == ldx) & (sy == ldy) & (dx == lsx) & (dy == lsy)).astype(np.float64)
            src_just_arrived = ((sx == ldx) & (sy == ldy)).astype(np.float64)
        if memory.touched is not None and memory.touched.shape == owner.shape:
            dest_recent = np.exp(-(sit.turn - memory.touched[dy, dx]) / MoveMemory.RECENT_FADE)

    # ways onward from the destination: its walkable neighbours, not counting the tile I come from
    dest_exits = np.clip((sit.open_nb[dy, dx] - 1) / 3.0, 0.0, 1.0)

    early = 1.0 - sit.turn_frac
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
        _toward(sit.dist_frontier, sy, sx, dy, dx),
        _toward(sit.dist_home, sy, sx, dy, dx),
        _toward(sit.dist_enemy_general, sy, sx, dy, dx),
        _toward(sit.dist_castle, sy, sx, dy, dx),
        reverses_last,
        src_just_arrived,
        dest_recent,
        dest_exits,
        dest_neutral * early,
        toward_fog * early,
        dest_enemy * sit.turn_frac,
        dest_enemy * sit.ratio,
        toward_enemy * sit.ratio,
    ]
    out = np.column_stack(cols).astype(np.float64)
    assert out.shape[1] == N_ACTION, (out.shape, N_ACTION)
    return out