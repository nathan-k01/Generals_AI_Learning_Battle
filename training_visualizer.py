# ==========================================================================
# visualizer.py        (run this in its own terminal, next to main.py)
#
#   TAB            switch between the TRAINING view and the NEAT LAB view
#   1 2 3 4        NEAT lab: show the Overlord / Explore / Build / Combat brain
#   B              NEAT lab: brains of the replayed team  <->  best Nathan ever
#   SPACE          pause        LEFT / RIGHT  step a frame
#   UP / DOWN      replay speed R restart this game    N jump to the newest game
# ==========================================================================
import json
import os
import pickle
from functools import lru_cache
from types import SimpleNamespace

import pygame

pygame.init()

WIDTH = 1800
HEIGHT = 1000

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Generals AI Training Dashboard")
clock = pygame.time.Clock()

# ----------------------------------------------------------
# Settings
# ----------------------------------------------------------
REPLAY_FILE = "live_replay.pkl"
KAL_JSON_CANDIDATES = ("Kal_best.json", "kal_best.json", "best_kal.json")
SPEEDS = [2, 5, 10, 20, 40]      # replay frames per second (UP / DOWN keys)
HOLD_LAST_FRAME_MS = 2000        # pause on the final frame before the next game

# Player ids: 0 = Nathan, 1 = Kal, 2 = Justin  (no green anywhere)
PLAYER_NAMES = {0: "Nathan", 1: "Kal", 2: "Justin"}
PLAYER_COLORS = {
    0: (70, 140, 255),    # blue
    1: (235, 80, 80),     # red
    2: (190, 100, 235),   # purple
}

# Nathan's four brains
BRAIN_ORDER = ("overlord", "explore", "build", "combat")
BRAIN_TITLES = {"overlord": "Overlord", "explore": "Explore", "build": "Build", "combat": "Combat"}
BRAIN_SHORT = {"overlord": "Ovl", "explore": "Exp", "build": "Bld", "combat": "Cmb"}
STRAT_NAMES = {0: "Explore", 1: "Build", 2: "Combat"}
STRAT_COLORS = {
    0: (64, 196, 214),    # teal
    1: (236, 196, 64),    # gold
    2: (240, 110, 190),   # pink
}
BRAIN_COLORS = {
    "overlord": (235, 235, 245),
    "explore": STRAT_COLORS[0],
    "build": STRAT_COLORS[1],
    "combat": STRAT_COLORS[2],
}
BRAIN_STRATEGY = {"explore": 0, "build": 1, "combat": 2}

POS_COLOR = (110, 175, 255)   # positive connection weight
NEG_COLOR = (255, 150, 50)    # negative connection weight
SPECIES_COLORS = [
    (255, 170, 60), (90, 170, 255), (240, 110, 190), (180, 130, 255), (240, 220, 90),
    (90, 210, 230), (230, 130, 110), (170, 170, 210), (250, 200, 150), (130, 200, 255),
]

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GOLD = (255, 215, 0)
BG = (20, 20, 25)
PANEL = (50, 50, 65)
PANEL_DARK = (40, 40, 50)
BORDER = (120, 120, 140)
TEXT = (230, 230, 235)
MUTED = (160, 160, 175)
NEUTRAL_TILE = (95, 95, 105)
MOUNTAIN_TILE = (45, 45, 50)
MOUNTAIN_PEAK = (110, 110, 120)
GRID = (70, 70, 85)
NODE_OFF = (62, 62, 78)
NO_DATA = (80, 80, 96)

# ----------------------------------------------------------
# Layout
# ----------------------------------------------------------
BOARD_X, BOARD_Y, BOARD_SIZE = 10, 10, 900
TIMELINE_H = 12

RX = 960
COL_W = 267
COL_GAP = 12
COLS = [RX, RX + COL_W + COL_GAP, RX + 2 * (COL_W + COL_GAP)]
RIGHT_EDGE = COLS[2] + COL_W

# ----------------------------------------------------------
# Fonts
# ----------------------------------------------------------
_fonts = {}


def get_font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.SysFont("consolas", size, bold=bold)
    return _fonts[key]


BIG = get_font(28, True)
TITLE_FONT = get_font(18, True)
MID = get_font(17)
BODY = get_font(15)
TINY = get_font(12)

# ----------------------------------------------------------
# Shared state
# ----------------------------------------------------------
S = SimpleNamespace(
    stats=None,         # newest packet: drives panels and graphs
    replay=None,        # packet whose game is currently on the board
    pending=None,       # newer game waiting for the current replay to finish
    kal_best=None,      # best Kal (fitness + weights) resolved for display
    generation=None,
    mtime=None,
    error_mtime=None,
    frame=0,
    paused=False,
    speed_idx=2,
    accum=0.0,
    finished_at=None,
    # NEAT lab
    view="training",            # "training" | "neat"
    brain="overlord",           # which brain the lab shows
    brain_source="replay",      # "replay" (team that played the board) | "champion" (best ever)
    trace_by_turn={},           # turn -> what Nathan's networks did on that turn (replayed game)
    timeline=None,              # (bright surface, dim surface) strategy strip under the board
    layouts={},                 # cached network layouts
    charts={},                  # cached species charts
    hit=[],                     # clickable rectangles, rebuilt every frame
)


# ==========================================================
# Small helpers
# ==========================================================
def draw_text(text, font, color, pos, anchor="topleft"):
    surf = font.render(text, True, color)
    rect = surf.get_rect(**{anchor: pos})
    screen.blit(surf, rect)
    return rect


def pct(v):
    return f"{v * 100:.1f}%"


def fmt_num(v):
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def fmt_army(n):
    n = int(n)
    return str(n) if n < 10000 else f"{n / 1000:.0f}k"


def dim(color, factor=0.6):
    return tuple(int(c * factor) for c in color)


def lerp(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def add_button(rect, action):
    S.hit.append((pygame.Rect(*rect), action))


# ==========================================================
# Loading
# ==========================================================
def load_kal_best_json():
    for path in KAL_JSON_CANDIDATES:
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Could not read {path}:", e)
    return None


def resolve_kal_best(packet):
    """Best Kal ever: use the packet, fall back to Kal_best.json if weights are missing."""
    best = dict(packet.get("best_kal") or {})
    if not best.get("weights"):
        disk = load_kal_best_json()
        if disk:
            best["weights"] = disk.get("weights")
            if disk.get("fitness") is not None:
                best["fitness"] = disk["fitness"]
    return best


def build_timeline(packet):
    """Strategy strip: one coloured slice per replay frame (which brain the overlord picked)."""
    history = packet["history"]
    n = max(len(history), 1)
    trace = (packet.get("nathan_brains") or {}).get("replay_trace") or []
    by_turn = {e["turn"]: e for e in trace}

    bright = pygame.Surface((BOARD_SIZE, TIMELINE_H))
    faded = pygame.Surface((BOARD_SIZE, TIMELINE_H))
    for f, state in enumerate(history):
        entry = by_turn.get(state.get("turn"))
        if entry is not None and "strategy" in entry:
            color = STRAT_COLORS[entry["strategy"]]
        elif by_turn:
            color = NO_DATA                      # a pass, or Nathan is out
        else:
            color = BORDER                       # old packet without brain data
        x0 = int(f * BOARD_SIZE / n)
        x1 = max(x0 + 1, int((f + 1) * BOARD_SIZE / n))
        bright.fill(color, (x0, 0, x1 - x0, TIMELINE_H))
        faded.fill(dim(color, 0.32), (x0, 0, x1 - x0, TIMELINE_H))

    S.trace_by_turn = by_turn
    S.timeline = (bright, faded)


def start_replay(packet):
    S.replay = packet
    S.pending = None
    S.frame = 0
    S.accum = 0.0
    S.finished_at = None
    build_timeline(packet)


def load_replay():
    try:
        mtime = os.path.getmtime(REPLAY_FILE)
    except OSError:
        return

    if mtime == S.mtime:
        return

    try:
        with open(REPLAY_FILE, "rb") as f:
            packet = pickle.load(f)
    except Exception as e:
        if S.error_mtime != mtime:
            print("Replay load error (will retry):", e)
            S.error_mtime = mtime
        return

    S.mtime = mtime
    generation = packet.get("generation")
    if generation == S.generation:
        return

    S.generation = generation
    S.stats = packet
    S.kal_best = resolve_kal_best(packet)

    if len(S.layouts) > 60:
        S.layouts.clear()
    if len(S.charts) > 12:
        S.charts.clear()

    if packet.get("history"):
        if S.replay is None:
            start_replay(packet)
        else:
            S.pending = packet   # let the current game finish first

    print(f"Loaded generation {generation}")


def advance_playback(dt_ms):
    if S.replay is None:
        return

    last = len(S.replay["history"]) - 1

    if S.frame < last:
        S.finished_at = None

    if S.frame >= last:
        now = pygame.time.get_ticks()
        if S.finished_at is None:
            S.finished_at = now
        if S.pending is not None and not S.paused and now - S.finished_at >= HOLD_LAST_FRAME_MS:
            start_replay(S.pending)
        return

    if S.paused:
        return

    S.accum += dt_ms
    step_ms = 1000.0 / SPEEDS[S.speed_idx]
    while S.accum >= step_ms and S.frame < last:
        S.frame += 1
        S.accum -= step_ms


def current_entry(state):
    """What Nathan's brains did on the turn shown on the board (None if unknown)."""
    if state is None:
        return None
    return S.trace_by_turn.get(state.get("turn"))


# ==========================================================
# Board stats
# ==========================================================
def get_stats(board):
    stats = {pid: {"land": 0, "army": 0, "castles": 0} for pid in PLAYER_NAMES}
    passable = 0

    for row in board:
        for tile in row:
            if tile["terrain"] != "mountain":
                passable += 1

            owner = tile["owner"]
            if owner not in stats:
                continue

            stats[owner]["land"] += 1
            stats[owner]["army"] += tile["army"]

            if tile["terrain"] == "castle":
                stats[owner]["castles"] += 1

    return stats, max(passable, 1)


# ==========================================================
# Board drawing
# ==========================================================
_OUTLINE = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


@lru_cache(maxsize=4096)
def render_army(text, size):
    """White bold number with a black outline so it reads on any tile color."""
    font = get_font(size, True)
    fg = font.render(text, True, WHITE)
    shadow = font.render(text, True, BLACK)
    surf = pygame.Surface((fg.get_width() + 4, fg.get_height() + 4), pygame.SRCALPHA)
    for dx, dy in _OUTLINE:
        surf.blit(shadow, (2 + dx, 2 + dy))
    surf.blit(fg, (2, 2))
    return surf


def army_label(text, size, max_w):
    while size > 9 and get_font(size, True).size(text)[0] > max_w:
        size -= 1
    return render_army(text, size)


def draw_crown(rect):
    w = int(rect.w * 0.62)
    h = int(rect.h * 0.34)
    left = rect.centerx - w // 2
    top = rect.y + max(2, int(rect.h * 0.08))
    pts = [
        (left, top + h),
        (left, top + h * 0.2),
        (left + w * 0.25, top + h * 0.55),
        (rect.centerx, top),
        (left + w * 0.75, top + h * 0.55),
        (left + w, top + h * 0.2),
        (left + w, top + h),
    ]
    pygame.draw.polygon(screen, GOLD, pts)
    pygame.draw.polygon(screen, BLACK, pts, 1)


def draw_move_arrow(entry, cell, off_x, off_y):
    """Arrow for the move Nathan's brains are about to play, in the colour of the strategy that chose it."""
    if not entry or "move" not in entry:
        return

    sx, sy, dx, dy, half = entry["move"]
    color = STRAT_COLORS.get(entry.get("strategy"), WHITE)

    def center(cx, cy):
        return (off_x + cx * cell + cell // 2, off_y + cy * cell + cell // 2)

    a = center(sx, sy)
    b = center(dx, dy)
    ux, uy = dx - sx, dy - sy                    # one step, so this is a unit direction
    px, py = -uy, ux

    pygame.draw.rect(screen, color, (off_x + sx * cell, off_y + sy * cell, cell, cell), 3)

    thick = max(4, cell // 7)
    pygame.draw.line(screen, BLACK, a, b, thick + 4)
    pygame.draw.line(screen, color, a, b, thick)

    head = [
        (b[0] + ux * cell * 0.22, b[1] + uy * cell * 0.22),
        (b[0] - ux * cell * 0.12 + px * cell * 0.2, b[1] - uy * cell * 0.12 + py * cell * 0.2),
        (b[0] - ux * cell * 0.12 - px * cell * 0.2, b[1] - uy * cell * 0.12 - py * cell * 0.2),
    ]
    pygame.draw.polygon(screen, color, head)
    pygame.draw.polygon(screen, BLACK, head, 2)

    if half:
        label = render_army("1/2", 13)
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        screen.blit(label, label.get_rect(center=mid))


def draw_board(state, entry=None):
    board = state["board"]
    bw, bh = state["width"], state["height"]

    cell = max(4, int(min(BOARD_SIZE / bw, BOARD_SIZE / bh)))
    off_x = BOARD_X + (BOARD_SIZE - cell * bw) // 2
    off_y = BOARD_Y + (BOARD_SIZE - cell * bh) // 2
    army_size = max(12, min(30, int(cell * 0.48)))

    for row in board:
        for tile in row:
            owner = tile["owner"]
            terrain = tile["terrain"]

            rect = pygame.Rect(off_x + tile["x"] * cell, off_y + tile["y"] * cell, cell, cell)

            if owner in PLAYER_COLORS:
                color = PLAYER_COLORS[owner]
            elif terrain == "mountain":
                color = MOUNTAIN_TILE
            else:
                color = NEUTRAL_TILE

            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, BG, rect, 1)

            if terrain == "mountain":
                pts = [
                    (rect.x + cell * 0.15, rect.bottom - cell * 0.2),
                    (rect.centerx, rect.y + cell * 0.2),
                    (rect.right - cell * 0.15, rect.bottom - cell * 0.2),
                ]
                pygame.draw.polygon(screen, MOUNTAIN_PEAK, pts)
                continue

            if terrain == "general":
                draw_crown(rect)
            elif terrain == "castle":
                pygame.draw.circle(screen, GOLD, rect.center, max(4, int(cell * 0.42)), 2)

            army = tile["army"]
            if army > 0:
                label = army_label(fmt_army(army), army_size, cell - 4)
                if terrain == "general":
                    center = (rect.centerx, rect.y + int(cell * 0.70))
                else:
                    center = rect.center
                screen.blit(label, label.get_rect(center=center))

    draw_move_arrow(entry, cell, off_x, off_y)


def draw_replay_bar(state):
    history = S.replay["history"]
    n = len(history)
    status = "PAUSED" if S.paused else f"{SPEEDS[S.speed_idx]} fps"

    # strategy timeline (which brain the overlord picked, turn by turn) with a play head
    bar_y = BOARD_Y + BOARD_SIZE + 8
    done = int(BOARD_SIZE * (S.frame + 1) / max(n, 1))
    if S.timeline is not None:
        bright, faded = S.timeline
        screen.blit(bright, (BOARD_X, bar_y), pygame.Rect(0, 0, done, TIMELINE_H))
        screen.blit(faded, (BOARD_X + done, bar_y), pygame.Rect(done, 0, BOARD_SIZE - done, TIMELINE_H))
    pygame.draw.rect(screen, WHITE, (BOARD_X + max(0, done - 2), bar_y - 3, 3, TIMELINE_H + 6))

    line1 = f"Replay gen {S.replay['generation']}   frame {S.frame + 1}/{n}   turn {state.get('turn', 0)}   [{status}]"
    if S.pending is not None:
        queued = f"   (gen {S.pending['generation']} queued)"
        if MID.size(line1 + queued)[0] < 560:
            line1 += queued
    draw_text(line1, MID, WHITE, (BOARD_X, bar_y + 18))

    # legend for the strip, right aligned
    lx = BOARD_X + BOARD_SIZE
    for sid in (2, 1, 0):
        name = STRAT_NAMES[sid]
        w = BODY.size(name)[0]
        lx -= w
        draw_text(name, BODY, TEXT, (lx, bar_y + 20))
        lx -= 16
        pygame.draw.rect(screen, STRAT_COLORS[sid], (lx, bar_y + 23, 11, 11))
        lx -= 14

    draw_text(
        "SPACE pause  LEFT/RIGHT step  UP/DOWN speed  R restart  N newest game  TAB view",
        BODY, MUTED, (BOARD_X, bar_y + 44),
    )


# ==========================================================
# Panels
# ==========================================================
def draw_panel(x, y, w, h, title, lines, title_color=WHITE, accent=BORDER):
    pygame.draw.rect(screen, PANEL, (x, y, w, h), border_radius=6)
    pygame.draw.rect(screen, accent, (x, y, w, h), 2, border_radius=6)
    draw_text(title, TITLE_FONT, title_color, (x + 10, y + 8))

    yy = y + 36
    for line in lines:
        if isinstance(line, tuple):
            text, color = line
        else:
            text, color = line, TEXT
        draw_text(text, BODY, color, (x + 10, yy))
        yy += 19


def draw_live_box(x, y, w, h, state):
    pygame.draw.rect(screen, PANEL, (x, y, w, h), border_radius=6)
    pygame.draw.rect(screen, BORDER, (x, y, w, h), 2, border_radius=6)
    draw_text(
        f"LIVE GAME   gen {S.replay['generation']}   turn {state.get('turn', 0)}",
        TITLE_FONT, WHITE, (x + 10, y + 8),
    )

    stats, passable = get_stats(state["board"])

    hy = y + 36
    draw_text("Player", BODY, MUTED, (x + 40, hy))
    draw_text("Land", BODY, MUTED, (x + 235, hy), "topright")
    draw_text("Army", BODY, MUTED, (x + 335, hy), "topright")
    draw_text("Castles", BODY, MUTED, (x + 435, hy), "topright")

    yy = hy + 22
    for pid, name in PLAYER_NAMES.items():
        s = stats[pid]
        pygame.draw.rect(screen, PLAYER_COLORS[pid], (x + 12, yy + 1, 18, 18), border_radius=3)
        draw_text(name, MID, WHITE, (x + 40, yy))
        draw_text(str(s["land"]), MID, WHITE, (x + 235, yy), "topright")
        draw_text(f"{s['army']:,}", MID, WHITE, (x + 335, yy), "topright")
        draw_text(str(s["castles"]), MID, WHITE, (x + 435, yy), "topright")
        if s["land"] == 0:
            draw_text("OUT", MID, (255, 120, 120), (x + 455, yy))
        yy += 26

    # land share bar
    bar_x, bar_y, bar_w = x + 12, y + h - 20, w - 24
    pygame.draw.rect(screen, PANEL_DARK, (bar_x, bar_y, bar_w, 10))
    cx = bar_x
    for pid in PLAYER_NAMES:
        seg = int(bar_w * stats[pid]["land"] / passable)
        if seg > 0:
            pygame.draw.rect(screen, PLAYER_COLORS[pid], (cx, bar_y, seg, 10))
            cx += seg
    pygame.draw.rect(screen, BORDER, (bar_x, bar_y, bar_w, 10), 1)


def ai_panel(x, y, w, h, title, pid, info, extra):
    color = PLAYER_COLORS[pid]
    lines = [
        f"Win rate : {pct(info.get('win_rate', 0))} ({info.get('wins', 0)}/{info.get('games', 0)})",
        f"Avg land : {pct(info.get('land_share', 0))}",
        f"Survived : {pct(info.get('survival', 0))}",
    ] + list(extra)
    draw_panel(x, y, w, h, title, lines, color, color)


def draw_kal_best_box(x, y, w, h):
    color = PLAYER_COLORS[1]
    kb = S.kal_best or {}

    pygame.draw.rect(screen, PANEL, (x, y, w, h), border_radius=6)
    pygame.draw.rect(screen, color, (x, y, w, h), 2, border_radius=6)
    draw_text("BEST KAL EVER", TITLE_FONT, color, (x + 10, y + 8))

    fit = kb.get("fitness")
    fit_txt = f"{fit:.4f}" if isinstance(fit, (int, float)) else "?"
    draw_text(f"Generation: {kb.get('generation', '?')}   Fitness: {fit_txt}", BODY, TEXT, (x + 10, y + 36))

    weights = kb.get("weights")
    if isinstance(weights, dict) and weights:
        items = list(weights.items())[:8]
        col_w = (w - 20) // 2
        for i, (name, val) in enumerate(items):
            col, row = divmod(i, 4)
            if isinstance(val, (int, float)):
                val_txt = f"{val:.3f}"
                val_color = TEXT if val >= 0 else (255, 150, 150)
            else:
                val_txt, val_color = str(val), TEXT
            draw_text(
                f"{str(name)[:14]:<14}{val_txt:>10}",
                BODY, val_color, (x + 10 + col * col_w, y + 62 + row * 19),
            )
    elif weights:
        draw_text(str(weights)[:60], BODY, TEXT, (x + 10, y + 62))
    else:
        draw_text("(weights not available yet)", BODY, MUTED, (x + 10, y + 62))


def draw_nathan_best_box(x, y, w, h, bn):
    color = PLAYER_COLORS[0]
    fit = bn.get("fitness")
    fit_txt = fmt_num(fit) if isinstance(fit, (int, float)) else "?"
    lines = [
        f"Generation: {bn.get('generation', '?')}",
        f"Fitness   : {fit_txt}",
        f"Explore   : {fmt_num(bn.get('explore', 0))}",
        f"Build     : {fmt_num(bn.get('build', 0))}",
        f"Combat    : {fmt_num(bn.get('combat', 0))}",
    ]
    cx = bn.get("complexity")
    if cx:
        hidden = " ".join(f"{BRAIN_SHORT[p]}{cx[p][0]}" for p in BRAIN_ORDER if p in cx)
        lines.append((f"Hid: {hidden}", MUTED))
    draw_panel(x, y, w, h, "BEST NATHAN EVER", lines, color, color)


# ==========================================================
# Graphs
# ==========================================================
def series_from_history(history, key, label, color, width=3):
    pts = [(h["generation"], h[key]) for h in history if h.get(key) is not None]
    return {"label": label, "color": color, "width": width, "points": pts}


def draw_line_graph(x, y, w, h, title, series, y_min=None, y_max=None, pct_axis=False, fmt=None):
    pygame.draw.rect(screen, PANEL_DARK, (x, y, w, h), border_radius=6)
    pygame.draw.rect(screen, BORDER, (x, y, w, h), 2, border_radius=6)
    draw_text(title, TITLE_FONT, WHITE, (x + 10, y + 5))

    def number(v):
        if pct_axis:
            return f"{v * 100:.0f}%"
        return fmt(v) if fmt else fmt_num(v)

    # legend with latest values (wraps to a second row if it does not fit)
    lx, ly = x + 12, y + 27
    for s in series:
        pts = s["points"]
        if pts:
            last = pts[-1][1]
            val = f"{last * 100:.1f}%" if pct_axis else number(last)
        else:
            val = "-"
        text = f"{s['label']} {val}"
        tw = BODY.size(text)[0]
        if lx > x + 12 and lx + 15 + tw > x + w - 8:
            lx, ly = x + 12, ly + 17
        pygame.draw.rect(screen, s["color"], (lx, ly + 3, 10, 10))
        draw_text(text, BODY, TEXT, (lx + 15, ly))
        lx += 15 + tw + 14

    left, right = x + 54, x + w - 14
    top, bottom = ly + 24, y + h - 22

    all_pts = [p for s in series for p in s["points"]]
    gens = sorted({p[0] for p in all_pts})
    if len(gens) < 2:
        draw_text("Waiting for more generations...", BODY, MUTED,
                  ((left + right) // 2, (top + bottom) // 2), "center")
        return

    g_min, g_max = gens[0], gens[-1]
    vals = [p[1] for p in all_pts]

    lo = y_min if y_min is not None else min(vals)
    hi = y_max if y_max is not None else max(vals)
    span = hi - lo
    if span < 1e-9:
        lo, hi = lo - 1, hi + 1
    else:
        if y_min is None:
            lo -= span * 0.05
        if y_max is None:
            hi += span * 0.08

    def sx(g):
        return left + (g - g_min) / (g_max - g_min) * (right - left)

    def sy(v):
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    for i in range(5):
        frac = i / 4
        gy = int(bottom - frac * (bottom - top))
        pygame.draw.line(screen, GRID, (left, gy), (right, gy), 1)
        v = lo + (hi - lo) * frac
        draw_text(number(v), TINY, MUTED, (left - 6, gy), "midright")

    draw_text(f"Gen {g_min}", TINY, MUTED, (left, bottom + 4))
    draw_text(f"Gen {g_max}", TINY, MUTED, (right, bottom + 4), "topright")

    for s in series:
        pts = [(int(sx(g)), int(sy(v))) for g, v in s["points"]]
        if len(pts) >= 2:
            pygame.draw.lines(screen, s["color"], False, pts, s["width"])
        if pts:
            pygame.draw.circle(screen, s["color"], pts[-1], 4)


# ==========================================================
# NEAT lab
# ==========================================================
def pick_brains():
    """
    Which brains to draw. Returns (brains, labels, source_text, cache_key, live) where `live` says
    whether they are the ones that played the game on the board (so the recorded values apply).
    """
    replay_nb = (S.replay or {}).get("nathan_brains") or {}
    newest_nb = (S.stats or {}).get("nathan_brains") or {}
    labels = replay_nb.get("labels") or newest_nb.get("labels")

    champion = newest_nb.get("champion")
    replay_team = replay_nb.get("replay")

    if S.brain_source == "champion" and champion:
        bn = S.stats.get("best_nathan", {})
        text = f"best ever - gen {bn.get('generation', '?')}, fitness {fmt_num(bn.get('fitness', 0))}"
        return champion, labels, text, ("champion", bn.get("generation"), bn.get("fitness")), False

    if replay_team:
        gen = S.replay["generation"]
        return replay_team, labels, f"team that played this replay (gen {gen})", ("replay", gen), True

    if champion:
        bn = S.stats.get("best_nathan", {})
        text = f"best ever - gen {bn.get('generation', '?')}, fitness {fmt_num(bn.get('fitness', 0))}"
        return champion, labels, text, ("champion", bn.get("generation"), bn.get("fitness")), False

    return None, labels, "", None, False


def build_layout(genome, box):
    """
    Place the nodes of a genome (plain dict from Genome.to_dict()):
    inputs on the left, outputs on the right, hidden nodes in columns by depth, ordered by the
    average height of what feeds them so lines cross less. Only nodes that can influence an
    output are drawn (the same ones the real network uses).
    """
    n_in, n_out = genome["n_in"], genome["n_out"]
    node_info = genome["nodes"]
    genes = genome["conns"]
    enabled = [(s, d, w) for s, d, w, on in genes if on]

    incoming = {}
    for s, d, w in enabled:
        incoming.setdefault(d, []).append(s)

    keep = set(range(n_out))
    stack = list(keep)
    while stack:
        n = stack.pop()
        for s in incoming.get(n, ()):
            if s not in keep:
                keep.add(s)
                stack.append(s)

    hidden = sorted(n for n in keep if n >= n_out)

    depth = {}

    def depth_of(n):
        if n in depth:
            return depth[n]
        best = 1
        for s in incoming.get(n, ()):
            if s >= n_out:
                best = max(best, depth_of(s) + 1)
        depth[n] = best
        return best

    for n in hidden:
        depth_of(n)
    max_d = max(depth.values(), default=0)

    left, top, right, bottom = box

    def col_x(c):
        return left + (right - left) * c / (max_d + 1)

    pos = {}
    for i in range(n_in):
        pos[-(i + 1)] = (col_x(0), top + (bottom - top) * (i + 0.5) / n_in)

    gap = 34          # leaves room for the activation-function label under each hidden node
    for d in range(1, max_d + 1):
        layer = [n for n in hidden if depth[n] == d]
        want = {}
        for n in layer:
            ys = [pos[s][1] for s in incoming.get(n, ()) if s in pos]
            want[n] = sum(ys) / len(ys) if ys else (top + bottom) / 2
        order = sorted(layer, key=lambda n: want[n])

        ys, prev = [], top - gap
        for n in order:
            y = max(want[n], prev + gap)
            ys.append(y)
            prev = y
        if ys and ys[-1] > bottom - 8:
            shift = ys[-1] - (bottom - 8)
            ys = [y - shift for y in ys]
            for i in range(len(ys) - 2, -1, -1):
                ys[i] = min(ys[i], ys[i + 1] - gap)
        if ys and ys[0] < top + 8:          # does not fit: spread evenly instead
            step = (bottom - top) / len(order)
            ys = [top + step * (i + 0.5) for i in range(len(order))]
        for n, y in zip(order, ys):
            pos[n] = (col_x(d), y)

    spacing = min(120, (bottom - top) / max(n_out, 1))
    mid = (top + bottom) / 2
    for o in range(n_out):
        pos[o] = (col_x(max_d + 1), mid + (o - (n_out - 1) / 2) * spacing)

    edges = [(s, d, w) for s, d, w in enabled if d in keep and s in pos]
    wmax = max((abs(w) for _, _, w in edges), default=1.0) or 1.0

    return {
        "pos": {n: (int(p[0]), int(p[1])) for n, p in pos.items()},
        "edges": edges,
        "wmax": wmax,
        "hidden": hidden,
        "act": {n: node_info[n][1] for n in hidden if n in node_info},
        "n_hidden": sum(1 for n in node_info if n >= n_out),
        "n_enabled": len(enabled),
        "n_genes": len(genes),
        "n_in": n_in,
        "n_out": n_out,
    }


ACT_ABBR = {"tanh": "tanh", "sigmoid": "sig", "relu": "relu", "gauss": "gauss", "identity": "id"}


def draw_brain(x, y, w, h):
    brains, labels, source_text, cache_key, live = pick_brains()

    pygame.draw.rect(screen, PANEL_DARK, (x, y, w, h), border_radius=6)
    pygame.draw.rect(screen, BORDER, (x, y, w, h), 2, border_radius=6)

    part = S.brain
    color = BRAIN_COLORS[part]

    if not brains or part not in brains:
        draw_text(f"{BRAIN_TITLES[part].upper()} BRAIN", TITLE_FONT, color, (x + 10, y + 8))
        draw_text("Waiting for brain data from main.py (run the new main.py).", BODY, MUTED,
                  (x + w // 2, y + h // 2), "center")
        return

    genome = brains[part]
    label_in = (labels or {}).get(part, {}).get("inputs") or [f"in {i}" for i in range(genome["n_in"])]
    label_out = (labels or {}).get(part, {}).get("outputs") or [f"out {i}" for i in range(genome["n_out"])]

    box = (x + 222, y + 68, x + w - 168, y + h - 26)
    ckey = (cache_key, part, genome["n_in"], len(genome["conns"]))
    layout = S.layouts.get(ckey)
    if layout is None:
        layout = S.layouts[ckey] = build_layout(genome, box)

    # what the real network computed on the turn shown on the board
    state = None
    if S.replay is not None:
        history = S.replay["history"]
        state = history[max(0, min(S.frame, len(history) - 1))]
    entry = current_entry(state) if live else None

    values = None
    chosen = None
    note = ""
    if entry is not None and "strategy" in entry:
        chosen = entry["strategy"]
        if part == "overlord":
            values = entry["ov"]
        elif BRAIN_STRATEGY[part] == chosen:
            values = entry["sp"]
        else:
            note = f"not used this turn (overlord picked {STRAT_NAMES[chosen]})"
    elif entry is not None and entry.get("pass"):
        note = "no legal move this turn"
    elif live and S.trace_by_turn:
        note = "Nathan is out of the game"

    # ---- header ----
    draw_text(f"{BRAIN_TITLES[part].upper()} BRAIN", TITLE_FONT, color, (x + 10, y + 8))
    draw_text(source_text, BODY, MUTED, (x + w - 10, y + 10), "topright")
    draw_text(
        f"{layout['n_hidden']} hidden nodes   {layout['n_enabled']} connections on "
        f"({layout['n_genes']} genes)   {layout['n_in']} inputs -> {layout['n_out']} outputs",
        BODY, TEXT, (x + 10, y + 29),
    )

    if values is not None:
        if part == "overlord":
            info = f"turn {state['turn']}: picked {STRAT_NAMES[chosen]}"
            if entry.get("random"):
                info += "  (random 20% override)"
        else:
            sx, sy, dx, dy, half = entry["move"]
            info = f"turn {state['turn']}: played ({sx},{sy}) -> ({dx},{dy})" + ("  half" if half else "")
        draw_text(info, BODY, STRAT_COLORS.get(chosen, WHITE), (x + 10, y + 46))
    elif note:
        draw_text(note, BODY, MUTED, (x + 10, y + 46))

    pos = layout["pos"]
    label_font = TINY if layout["n_in"] <= 26 else get_font(11)       # 37 inputs need a smaller font

    # ---- connections (dimmer = weak, brighter = more signal right now) ----
    edges = layout["edges"]
    wmax = layout["wmax"]
    if values is not None:
        signals = [abs(wt * values.get(s, 0.0)) for s, d, wt in edges]
        scale = max(1.0, max(signals, default=1.0))
    items = []
    for i, (s, d, wt) in enumerate(edges):
        if values is not None:
            inten = 0.16 + 0.84 * min(1.0, signals[i] / scale) ** 0.5
        else:
            inten = 0.25 + 0.75 * min(1.0, abs(wt) / wmax)
        items.append((inten, s, d, wt))
    items.sort(key=lambda t: t[0])

    for inten, s, d, wt in items:
        col = lerp(PANEL_DARK, POS_COLOR if wt >= 0 else NEG_COLOR, inten)
        width = 1 + int(2.99 * min(1.0, abs(wt) / wmax))
        pygame.draw.line(screen, col, pos[s], pos[d], width)

    # ---- nodes ----
    def signed(v):
        return POS_COLOR if v >= 0 else NEG_COLOR

    for i in range(layout["n_in"]):
        nid = -(i + 1)
        px, py = pos[nid]
        if values is not None and nid in values:
            v = values[nid]
            fill = lerp(NODE_OFF, signed(v), min(1.0, abs(v)))
            vtxt = f"{v:5.2f}"
        else:
            fill = (95, 95, 112)
            vtxt = ""
        pygame.draw.circle(screen, fill, (px, py), 4)
        pygame.draw.circle(screen, MUTED, (px, py), 4, 1)
        name = label_in[i] if i < len(label_in) else f"in {i}"
        draw_text(name, label_font, TEXT if values is not None else MUTED, (px - 58, py), "midright")
        if vtxt:
            draw_text(vtxt, label_font, MUTED, (px - 10, py), "midright")

    show_act = len(layout["hidden"]) <= 14
    for nid in layout["hidden"]:
        px, py = pos[nid]
        if values is not None and nid in values:
            v = values[nid]
            fill = lerp(NODE_OFF, signed(v), min(1.0, abs(v)))
        else:
            fill = (95, 95, 112)
        pygame.draw.circle(screen, fill, (px, py), 8)
        pygame.draw.circle(screen, TEXT, (px, py), 8, 1)
        if show_act:
            draw_text(ACT_ABBR.get(layout["act"].get(nid), "?"), TINY, MUTED, (px, py + 10), "midtop")

    for o in range(layout["n_out"]):
        px, py = pos[o]
        if part == "overlord":
            ring = STRAT_COLORS.get(o, WHITE)
            is_chosen = values is not None and o == chosen
            fill = lerp(NODE_OFF, ring, 0.95 if is_chosen else (0.18 if values is not None else 0.45))
        else:
            ring = color
            is_chosen = values is not None
            fill = lerp(NODE_OFF, ring, 0.9 if is_chosen else 0.4)
        pygame.draw.circle(screen, fill, (px, py), 12)
        pygame.draw.circle(screen, ring, (px, py), 12, 3 if is_chosen else 2)

        name = label_out[o] if o < len(label_out) else f"out {o}"
        if values is not None and o in values:
            name = f"{name} {values[o]:+.2f}"
        draw_text(name, TINY, WHITE if is_chosen or values is None else MUTED, (px + 18, py - 6))
        if part == "overlord" and is_chosen:
            tag = "<- random pick" if entry.get("random") else "<- picked"
            draw_text(tag, TINY, ring, (px + 18, py + 7))

    # ---- legend ----
    ly = y + h - 20
    pygame.draw.line(screen, POS_COLOR, (x + 12, ly + 7), (x + 34, ly + 7), 3)
    draw_text("positive weight", TINY, MUTED, (x + 40, ly))
    pygame.draw.line(screen, NEG_COLOR, (x + 170, ly + 7), (x + 192, ly + 7), 3)
    draw_text("negative weight", TINY, MUTED, (x + 198, ly))
    tip = "line brightness = signal right now, node brightness = value" if values is not None \
        else "line thickness = weight size"
    draw_text(tip, TINY, MUTED, (x + w - 12, ly), "topright")


def draw_brain_tabs(x, y):
    """Four brain tabs + the source switch, returns nothing (registers clickable areas)."""
    entry = current_entry(S.replay["history"][max(0, min(S.frame, len(S.replay["history"]) - 1))]) \
        if S.replay is not None else None
    _, _, _, _, live = pick_brains()
    active_strategy = entry.get("strategy") if (entry and live) else None

    tab_w, tab_h, gap = 152, 36, 6
    for i, part in enumerate(BRAIN_ORDER):
        tx = x + i * (tab_w + gap)
        selected = S.brain == part
        color = BRAIN_COLORS[part]
        pygame.draw.rect(screen, PANEL if selected else PANEL_DARK, (tx, y, tab_w, tab_h), border_radius=6)
        pygame.draw.rect(screen, color if selected else dim(color, 0.5), (tx, y, tab_w, tab_h),
                         3 if selected else 1, border_radius=6)
        draw_text(f"{i + 1}  {BRAIN_TITLES[part]}", TITLE_FONT, color if selected else TEXT, (tx + 12, y + 8))

        working = (part == "overlord" and entry is not None and live) or \
                  (part != "overlord" and BRAIN_STRATEGY[part] == active_strategy)
        if working:                                   # bright bar = this brain is making the move shown
            pygame.draw.rect(screen, color, (tx + 8, y + tab_h - 7, tab_w - 16, 4), border_radius=2)
        add_button((tx, y, tab_w, tab_h), ("brain", part))

    # source switch
    sx = x + 4 * (tab_w + gap)
    sw = RIGHT_EDGE - sx
    pygame.draw.rect(screen, PANEL, (sx, y, sw, tab_h), border_radius=6)
    pygame.draw.rect(screen, BORDER, (sx, y, sw, tab_h), 1, border_radius=6)
    label = "B  replay team" if S.brain_source == "replay" else "B  best ever"
    draw_text(label, BODY, WHITE, (sx + sw // 2, y + tab_h // 2), "center")
    add_button((sx, y, sw, tab_h), ("source", None))


def neat_rows(packet):
    return (packet or {}).get("neat") or {}


def draw_neat_table(x, y, w, h):
    pygame.draw.rect(screen, PANEL, (x, y, w, h), border_radius=6)
    pygame.draw.rect(screen, BORDER, (x, y, w, h), 2, border_radius=6)
    draw_text("NEAT POPULATIONS", TITLE_FONT, WHITE, (x + 10, y + 4))
    draw_text("(the population that plays the next generation)", TINY, MUTED, (x + 190, y + 9))

    cols = [("Brain", 12, "topleft"), ("Species", 170, "topright"), ("Thresh", 260, "topright"),
            ("Hidden avg/max", 410, "topright"), ("Conns avg/max", 580, "topright"),
            ("Shown hid/conn", w - 14, "topright")]
    for name, cx, anchor in cols:
        draw_text(name, TINY, MUTED, (x + cx, y + 27), anchor)

    neat = neat_rows(S.stats)
    cx_best = ((S.stats or {}).get("best_nathan") or {}).get("complexity") or {}
    brains, _, _, _, _ = pick_brains()

    yy = y + 42
    for part in BRAIN_ORDER:
        s = neat.get(part)
        color = BRAIN_COLORS[part]
        pygame.draw.rect(screen, color, (x + 12, yy + 3, 10, 10))
        draw_text(BRAIN_TITLES[part], BODY, color, (x + 28, yy))
        if s:
            draw_text(str(s["species"]), BODY, TEXT, (x + 170, yy), "topright")
            draw_text(f"{s['threshold']:.1f}", BODY, TEXT, (x + 260, yy), "topright")
            draw_text(f"{s['avg_hidden']:.1f} / {s['max_hidden']}", BODY, TEXT, (x + 410, yy), "topright")
            draw_text(f"{s['avg_connections']:.0f} / {s['max_connections']}", BODY, TEXT, (x + 580, yy), "topright")
        else:
            draw_text("-", BODY, MUTED, (x + 170, yy), "topright")
        if brains and part in brains:
            g = brains[part]
            hid = sum(1 for n in g["nodes"] if n >= g["n_out"])
            on = sum(1 for c in g["conns"] if c[3])
            draw_text(f"{hid} / {on}", BODY, TEXT, (x + w - 14, yy), "topright")
        yy += 17


def get_species_chart(part, w, h):
    """Stacked columns: one colour per species, one column per generation (cached)."""
    hist = [(e["generation"], e.get(f"neat_{part}_sizes")) for e in (S.stats or {}).get("generation_history", [])]
    hist = [(g, s) for g, s in hist if s]
    if not hist:
        return None, 0

    key = (part, len(hist), hist[-1][0], w, h)
    cached = S.charts.get(key)
    if cached is not None:
        return cached, len(hist[-1][1])

    plot_w, plot_h = w, h
    cols = min(len(hist), max(1, plot_w // 3))
    recent = hist[-cols:]
    peak = max(1, max(sum(n for _, n in s) for _, s in recent))

    surf = pygame.Surface((plot_w, plot_h))
    surf.fill(PANEL_DARK)
    for i, (_, sizes) in enumerate(recent):
        x0 = int(i * plot_w / cols)
        x1 = max(x0 + 1, int((i + 1) * plot_w / cols))
        used = 0
        for sid, n in sorted(sizes):
            y_top = plot_h - int(plot_h * (used + n) / peak)
            y_bot = plot_h - int(plot_h * used / peak)
            surf.fill(SPECIES_COLORS[sid % len(SPECIES_COLORS)], (x0, y_top, x1 - x0, max(1, y_bot - y_top)))
            used += n

    if len(S.charts) > 12:
        S.charts.clear()
    S.charts[key] = surf
    return surf, len(hist[-1][1])


def draw_species_chart(x, y, w, h):
    part = S.brain
    pygame.draw.rect(screen, PANEL_DARK, (x, y, w, h), border_radius=6)
    pygame.draw.rect(screen, BORDER, (x, y, w, h), 2, border_radius=6)
    draw_text(f"Species over time: {BRAIN_TITLES[part]}", TITLE_FONT, BRAIN_COLORS[part], (x + 10, y + 5))

    left, top, right, bottom = x + 14, y + 52, x + w - 14, y + h - 22
    surf, now = get_species_chart(part, right - left, bottom - top)
    if surf is None:
        draw_text("Waiting for more generations...", BODY, MUTED, ((left + right) // 2, (top + bottom) // 2), "center")
        return

    draw_text(f"{now} species now (one colour per species)", TINY, MUTED, (x + 12, y + 30))
    screen.blit(surf, (left, top))
    pygame.draw.rect(screen, BORDER, (left, top, right - left, bottom - top), 1)

    gens = [e["generation"] for e in S.stats.get("generation_history", []) if e.get(f"neat_{part}_sizes")]
    shown = gens[-max(1, (right - left) // 3):]
    draw_text(f"Gen {shown[0]}", TINY, MUTED, (left, bottom + 4))
    draw_text(f"Gen {shown[-1]}", TINY, MUTED, (right, bottom + 4), "topright")


def draw_neat_view():
    packet = S.stats
    gen_hist = packet.get("generation_history", [])

    draw_brain_tabs(RX, 48)

    draw_brain(RX, 92, RIGHT_EDGE - RX, 590)

    gw = (RIGHT_EDGE - RX - 12) // 2
    gx1, gx2 = RX, RX + gw + 12
    gy = 690
    gh = 176

    draw_line_graph(gx1, gy, gw, gh, "Hidden nodes (avg per brain)", [
        series_from_history(gen_hist, f"neat_{p}_avg_hidden", BRAIN_SHORT[p], BRAIN_COLORS[p], 3)
        for p in BRAIN_ORDER
    ], y_min=0, fmt=lambda v: f"{v:.1f}")
    draw_species_chart(gx2, gy, gw, gh)

    draw_neat_table(RX, 874, RIGHT_EDGE - RX, 116)


# ==========================================================
# Dashboard
# ==========================================================
def draw_view_switch():
    w = 150
    x2 = RIGHT_EDGE - w
    x1 = x2 - w - 6
    for x, name, key in ((x1, "TRAINING", "training"), (x2, "NEAT LAB", "neat")):
        selected = S.view == key
        pygame.draw.rect(screen, PANEL if selected else PANEL_DARK, (x, 12, w, 30), border_radius=6)
        pygame.draw.rect(screen, WHITE if selected else BORDER, (x, 12, w, 30), 2 if selected else 1, border_radius=6)
        draw_text(name, BODY, WHITE if selected else MUTED, (x + w // 2, 27), "center")
        add_button((x, 12, w, 30), ("view", key))
    draw_text("TAB", TINY, MUTED, (x1 - 8, 27), "midright")


def draw_training_view():
    packet = S.stats
    state = S.replay["history"][S.frame] if S.replay is not None else None

    nathan = packet.get("nathan", {})
    kal = packet.get("kal", {})
    justin = packet.get("justin", {})
    gen_hist = packet.get("generation_history", [])

    # ---- Row A: generation info + live game --------------------------------
    replay_gen = S.replay["generation"] if S.replay else "-"
    neat = neat_rows(packet)
    generation_lines = [
        f"Generation : {packet.get('generation', '?')}",
        f"Games/gen  : {packet.get('games', 0)}",
        f"Gen time   : {packet.get('generation_time', 0):.1f}s",
        f"Draws      : {pct(packet.get('draw_rate', 0))}",
        f"Replaying  : gen {replay_gen}",
    ]
    if neat:
        species = "/".join(str(neat[p]["species"]) for p in BRAIN_ORDER if p in neat)
        generation_lines.append((f"Species    : {species}", MUTED))
    draw_panel(COLS[0], 48, COL_W, 160, "GENERATION", generation_lines)

    live_w = RIGHT_EDGE - COLS[1]
    if state is not None:
        draw_live_box(COLS[1], 48, live_w, 160, state)
    else:
        draw_panel(COLS[1], 48, live_w, 160, "LIVE GAME", [("No replay recorded yet", MUTED)])

    # ---- Row B: one panel per AI ------------------------------------------
    ai_panel(COLS[0], 218, COL_W, 200, "NATHAN AI", 0, nathan, [
        f"Fit best  : {fmt_num(nathan.get('best_fitness', 0))}",
        f"Fit avg   : {fmt_num(nathan.get('avg_fitness', 0))}",
        f"Fit worst : {fmt_num(nathan.get('worst_fitness', 0))}",
        (f"Top Exp {fmt_num(nathan.get('explore', 0))} Bld {fmt_num(nathan.get('build', 0))}", MUTED),
        (f"Top Cmb {fmt_num(nathan.get('combat', 0))} Ovl {fmt_num(nathan.get('overlord', 0))}", MUTED),
    ])

    ai_panel(COLS[1], 218, COL_W, 200, "KAL AI", 1, kal, [
        f"Fit best  : {fmt_num(kal.get('best_fitness', 0))}",
        f"Fit avg   : {fmt_num(kal.get('avg_fitness', 0))}",
        f"Fit worst : {fmt_num(kal.get('worst_fitness', 0))}",
        ("fitness = land + win bonus", MUTED),
    ])

    ai_panel(COLS[2], 218, COL_W, 200, "JUSTIN AI (baseline)", 2, justin, [
        f"Avg army  : {fmt_num(justin.get('army', 0))}",
        f"Avg castle: {justin.get('castles', 0):.1f}",
        ("Not trained - no fitness", MUTED),
    ])

    # ---- Row C: graphs (each AI against itself, then shared metrics) --------
    gw = (RIGHT_EDGE - RX - 12) // 2
    gh = 190
    gx1, gx2 = RX, RX + gw + 12
    gy1, gy2 = 428, 628

    nc, kc, jc = PLAYER_COLORS[0], PLAYER_COLORS[1], PLAYER_COLORS[2]

    draw_line_graph(gx1, gy1, gw, gh, "Nathan fitness (own scale)", [
        series_from_history(gen_hist, "nathan_best_fitness", "Best", nc, 3),
        series_from_history(gen_hist, "nathan_avg_fitness", "Avg", dim(nc, 0.65), 2),
    ])
    draw_line_graph(gx2, gy1, gw, gh, "Kal fitness (own scale)", [
        series_from_history(gen_hist, "kal_best_fitness", "Best", kc, 3),
        series_from_history(gen_hist, "kal_avg_fitness", "Avg", dim(kc, 0.65), 2),
    ])
    draw_line_graph(gx1, gy2, gw, gh, "Win rate (all AIs)", [
        series_from_history(gen_hist, "nathan_win_rate", "Nathan", nc),
        series_from_history(gen_hist, "kal_win_rate", "Kal", kc),
        series_from_history(gen_hist, "justin_win_rate", "Justin", jc),
    ], y_min=0, y_max=1, pct_axis=True)
    draw_line_graph(gx2, gy2, gw, gh, "Final land share (all AIs)", [
        series_from_history(gen_hist, "nathan_land_share", "Nathan", nc),
        series_from_history(gen_hist, "kal_land_share", "Kal", kc),
        series_from_history(gen_hist, "justin_land_share", "Justin", jc),
    ], y_min=0, pct_axis=True)

    # ---- Row D: best ever ---------------------------------------------------
    draw_nathan_best_box(COLS[0], 828, COL_W, 160, packet.get("best_nathan", {}))
    draw_kal_best_box(COLS[1], 828, RIGHT_EDGE - COLS[1], 160)


def draw_dashboard():
    S.hit = []
    state = None
    entry = None

    if S.replay is not None:
        history = S.replay["history"]
        S.frame = max(0, min(S.frame, len(history) - 1))
        state = history[S.frame]
        entry = current_entry(state)
        draw_board(state, entry)
        draw_replay_bar(state)
    else:
        draw_text("No replay recorded yet...", MID, MUTED, (BOARD_X + 10, BOARD_Y + 10))

    title = "AI TRAINING DASHBOARD" if S.view == "training" else "NATHAN NEAT LAB"
    draw_text(title, BIG, WHITE, (RX, 10))
    draw_view_switch()

    if S.view == "neat":
        draw_neat_view()
    else:
        draw_training_view()


# ==========================================================
# Input
# ==========================================================
def handle_action(action):
    kind, value = action
    if kind == "view":
        S.view = value
    elif kind == "brain":
        S.brain = value
        S.view = "neat"
    elif kind == "source":
        S.brain_source = "champion" if S.brain_source == "replay" else "replay"


def handle_key(key):
    if key == pygame.K_SPACE:
        S.paused = not S.paused
    elif key == pygame.K_TAB:
        S.view = "neat" if S.view == "training" else "training"
    elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
        S.brain = BRAIN_ORDER[key - pygame.K_1]
        S.view = "neat"
    elif key == pygame.K_b:
        handle_action(("source", None))
        S.view = "neat"
    elif key == pygame.K_UP:
        S.speed_idx = min(len(SPEEDS) - 1, S.speed_idx + 1)
    elif key == pygame.K_DOWN:
        S.speed_idx = max(0, S.speed_idx - 1)
    elif key == pygame.K_RIGHT and S.replay:
        S.frame = min(S.frame + 1, len(S.replay["history"]) - 1)
    elif key == pygame.K_LEFT and S.replay:
        S.frame = max(S.frame - 1, 0)
    elif key == pygame.K_r and S.replay:
        S.frame = 0
        S.accum = 0.0
    elif key == pygame.K_n and S.pending is not None:
        start_replay(S.pending)


# ==========================================================
# Main loop
# ==========================================================
running = True

while running:
    dt = clock.tick(30)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN:
            handle_key(event.key)

        elif event.type == pygame.MOUSEBUTTONDOWN and getattr(event, "button", 1) == 1:
            for rect, action in S.hit:
                if rect.collidepoint(event.pos):
                    handle_action(action)
                    break

    load_replay()
    advance_playback(dt)

    screen.fill(BG)

    if S.stats is None:
        draw_text("Waiting for live_replay.pkl...", BIG, WHITE, (50, 50))
    else:
        draw_dashboard()

    pygame.display.flip()

pygame.quit()
