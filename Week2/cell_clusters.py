"""
Living cell-cluster network  (v2 - glow, membranes, pulses, mouse interaction)

Terminal :  python cell_clusters.py
4K video :  python cell_clusters.py --save cells.mp4 --frames 300   (pip install imageio-ffmpeg)
4K image :  python cell_clusters.py --save cells.png
Speed    :  live view runs in FAST mode (G = toggle pretty/fast, --pretty to start pretty)
Live 4K  :  python cell_clusters.py --live4k    (or set LIVE_4K = True below; needs a 4K screen)
Snapshot :  press K while it runs -> saves the CURRENT state as a 4K PNG
Jupyter  :  %matplotlib widget      (pip install ipympl)
            import cell_clusters as c
            anim = c.run()

Mouse:  hover = cells get pushed away | drag = move a whole cluster
        drag a cluster INTO another: red collision warning -> keep pushing -> MERGE
        shift+drag = pull out a cell | D / ctrl+click = delete cell | U = undo | R = reset
Needs: pip install numpy matplotlib   (pillow for --save)
"""
import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle
from matplotlib.lines import Line2D

plt.rcParams["toolbar"] = "None"
plt.rcParams["keymap.home"] = []     # free the 'r' key
plt.rcParams["keymap.xscale"] = []   # free the 'k' key
plt.rcParams["keymap.yscale"] = []
plt.rcParams["keymap.grid"] = []     # free 'g'

FAST = "--pretty" not in sys.argv    # live mode: no glow layer, fewer edges, no antialiasing
LIVE_4K = "--live4k" in sys.argv     # True -> the live window itself is 3840x2160 (slow!)

rng = np.random.default_rng(7)
XS = (16 / 9) / (3 / 2)                 # stretch layout to 16:9
W, H = 100.0 * XS, 66.7                 # world size (16:9)

# ---------------- cluster definitions: label, x, y (px), nodes, radius, color
PX = 23.52
RAW = [
    ("9.435856", 310, 430, 130, 200, "#ff3b5c"),
    ("4.470732", 690, 530, 35, 80, "#ffa04d"),
    ("6.3510284", 440, 770, 70, 130, "#ff5a4f"),
    ("6.5601497", 750, 930, 70, 140, "#ffa070"),
    ("2.011162", 310, 990, 12, 35, "#ff6a6a"),
    ("3.2405043", 240, 1130, 25, 60, "#ff4466"),
    ("1.9279203", 435, 1110, 12, 35, "#ff7a7a"),
    ("4.034736", 230, 1300, 40, 80, "#ff3b5c"),
    ("2.4371912", 390, 1380, 18, 50, "#ff6a5a"),
    ("3.301215", 540, 1280, 25, 60, "#e8a58a"),
    ("1.5722786", 665, 1365, 12, 35, "#f0b070"),
    ("3.4089184", 850, 1390, 30, 70, "#f0b070"),
    ("2.202127", 945, 1220, 15, 45, "#e8d8a0"),
    ("1.8581811", 1160, 1385, 10, 40, "#e8f0a0"),
    ("3.5096521", 1190, 380, 40, 80, "#e8f08a"),
    ("2.1776056", 1270, 260, 10, 40, "#dfe89a"),
    ("2.4625342", 1160, 640, 14, 50, "#e0e890"),
    ("1.4556874", 1050, 720, 8, 35, "#e8e8a0"),
    ("5.5538325", 1520, 500, 70, 130, "#8fd8b0"),
    ("5.5684457", 1860, 320, 60, 120, "#1ec0e0"),
    ("1.5441579", 1830, 650, 8, 30, "#20c0d8"),
    ("5.784018", 2060, 730, 60, 120, "#1f6fe0"),
    ("1.3594581", 1470, 770, 8, 30, "#9fe0b0"),
    ("11.870548", 1510, 1080, 200, 230, "#5ff0a0"),
    ("1.5797284", 1820, 960, 8, 30, "#20c0d8"),
    ("4.3223295", 2150, 1050, 40, 100, "#2a50e0"),
]
LINKS = [
    ("9.435856", "4.470732"), ("9.435856", "6.3510284"), ("6.3510284", "6.5601497"),
    ("4.470732", "6.5601497"), ("6.5601497", "11.870548"), ("6.5601497", "2.202127"),
    ("6.3510284", "2.011162"), ("2.011162", "3.2405043"), ("3.2405043", "4.034736"),
    ("4.034736", "2.4371912"), ("2.4371912", "3.301215"), ("3.301215", "6.5601497"),
    ("3.301215", "1.5722786"), ("1.5722786", "3.4089184"), ("3.4089184", "2.202127"),
    ("2.202127", "11.870548"), ("1.8581811", "11.870548"), ("1.9279203", "6.3510284"),
    ("11.870548", "1.3594581"), ("1.3594581", "5.5538325"), ("5.5538325", "5.5684457"),
    ("5.5538325", "3.5096521"), ("3.5096521", "2.1776056"), ("2.4625342", "1.4556874"),
    ("5.5684457", "5.784018"), ("5.784018", "4.3223295"), ("11.870548", "5.784018"),
    ("11.870548", "1.5797284"), ("1.5797284", "5.784018"), ("1.5441579", "5.784018"),
    ("1.5441579", "5.5538325"), ("11.870548", "5.5538325"),
]

# ---------------- build nodes
labels, centers, cid, home, size = [], [], [], [], []
for i, (lab, x, y, n, r, col) in enumerate(RAW):
    labels.append(lab)
    centers.append([x / PX * XS, (1568 - y) / PX])
    ang = rng.uniform(0, 2 * np.pi, n)
    rad = (r / PX) * np.sqrt(rng.uniform(0, 1, n)) * 0.95
    home.append(np.c_[np.cos(ang) * rad, np.sin(ang) * rad])
    size.append(rng.lognormal(0.0, 0.7, n) * (1 + n / 90))   # a few big hub cells
    cid += [i] * n

centers = np.array(centers)
home = np.vstack(home)
size = np.concatenate(size)
cid = np.array(cid)
N = len(cid)
cl_rgb = np.array([to_rgb(r[5]) for r in RAW])
base_rgb = cl_rgb[cid]
core_rgb = np.clip(base_rgb * 0.6 + 0.4, 0, 1)               # brighter core

pos = centers[cid] + home + rng.normal(0, 0.3, (N, 2))
vel = np.zeros((N, 2))
noise = np.zeros((N, 2))
cell_phase = rng.uniform(0, 2 * np.pi, (N, 2))
phase = rng.uniform(0, 2 * np.pi, (len(RAW), 2))
mouse = None
grab_cluster = grab_node = None      # what the user is dragging
grab_off = np.zeros(2)
alive = np.ones(N, bool)           # False = removed cell
life = np.ones(N)                 # 1 -> 0 fade-out animation
removed = []                      # undo stack
centers0, home0 = centers.copy(), home.copy()
cid0 = cid.copy()
base0 = base_rgb.copy()
warn_pair = None                     # (dragged, other) while colliding
merge_prog = 0.0                     # 0..1 overlap hold-time before merge
ok_timer, ok_msg = 0, ""
ripple_age, ripple_c = -1, np.zeros(2)

# ---------------- edges
idx_by_c = [np.where(cid == i)[0] for i in range(len(RAW))]
edges = []
for idx in idx_by_c:
    k = min(len(idx) - 1, 4)
    for a in idx:
        for b in rng.choice(idx[idx != a], k, replace=False):
            edges.append((a, b))
n_intra = len(edges)
name2i = {l: i for i, l in enumerate(labels)}
for la, lb in LINKS:
    A, B = idx_by_c[name2i[la]], idx_by_c[name2i[lb]]
    for _ in range(int(min(len(A), len(B)) * 1.2) + 3):
        edges.append((rng.choice(A), rng.choice(B)))
edges = np.array(edges)
edge_rgba = np.c_[(base_rgb[edges[:, 0]] + base_rgb[edges[:, 1]]) / 2,
                  np.full(len(edges), 0.2)]
inter_ids = np.arange(n_intra, len(edges))
n_edges0 = len(edges)

# signal pulses travelling between clusters
NP = 55
pulse_e = rng.choice(inter_ids, NP)
pulse_s = rng.uniform(0, 1, NP)
pulse_v = rng.uniform(0.006, 0.02, NP)

# ---------------- removing cells
def _live():
    """Indices of cells still alive, per cluster."""
    return [ix[alive[ix]] for ix in idx_by_c]

def remove_cell(j):
    """Remove one cell by index (0 .. N-1)."""
    if alive[j]:
        alive[j] = False
        removed.append([int(j)])

def remove_near(x, y, radius=4.0):
    """Remove the closest cell to (x, y). Returns its index or None."""
    d2 = ((pos - [x, y]) ** 2).sum(1)
    d2[~alive] = 1e9
    j = int(d2.argmin())
    if d2[j] <= radius ** 2:
        remove_cell(j)
        return j

def remove_cluster(label):
    """Remove a whole cluster by its label, e.g. remove_cluster('9.435856')."""
    ix = idx_by_c[name2i[label]]
    ix = ix[alive[ix]]
    alive[ix] = False
    removed.append(list(map(int, ix)))

def remove_random(n=10):
    """Remove n random cells."""
    for j in rng.choice(np.where(alive)[0], min(n, alive.sum()), replace=False):
        remove_cell(j)

def undo():
    """Bring back the last removed cell(s)."""
    if removed:
        alive[removed.pop()] = True

def restore():
    """Bring everything back."""
    alive[:] = True
    removed.clear()

# ---------------- physics
_tick, _rep = 0, None

def step(t, dt=0.05):
    global pos, vel, noise
    drift = np.c_[np.sin(t * 0.35 + phase[:, 0]), np.cos(t * 0.30 + phase[:, 1])] * 0.9
    breathe = (1 + 0.06 * np.sin(t * 0.8 + cid))[:, None]
    target = centers[cid] + drift[cid] + home * breathe
    f = (target - pos) * 1.6                                   # membrane spring
    noise = noise * 0.94 + rng.normal(0, 0.35, (N, 2))         # smooth random walk
    f += noise * 1.4
    f += 0.9 * np.c_[np.sin(0.18 * pos[:, 1] + t * 0.6),       # slow swirling flow
                     np.cos(0.18 * pos[:, 0] + t * 0.5)]
    global _tick, _rep
    _tick += 1
    if _tick % 2 == 0 or _rep is None or len(_rep) != N:       # soft repulsion (every 2nd frame = fast)
        _rep = np.zeros((N, 2))
        for ix in _live():
            if len(ix) < 2:
                continue
            p = pos[ix]
            d = p[:, None, :] - p[None, :, :]
            dist2 = (d ** 2).sum(-1) + 1e-3
            _rep[ix] = (np.where(dist2 < 1.6, 1.0 / dist2, 0.0)[..., None] * d).sum(1) * 0.08
    f += _rep
    if mouse is not None:                                      # poke with cursor
        dm = pos - mouse
        r2 = (dm ** 2).sum(1)
        m = r2 < 60
        f[m] += dm[m] / (r2[m, None] + 0.6) * 22
    vel = vel * 0.86 + f * dt
    pos = pos + vel * dt * 4

# ---------------- drawing
fig, ax = plt.subplots(figsize=(16, 9), dpi=240 if LIVE_4K else 72)   # 1152x648 live (3840x2160 if LIVE_4K)
fig.patch.set_facecolor("#0c1417")
fig.subplots_adjust(0, 0, 1, 1)

yy, xx = np.mgrid[0:1:200j, 0:1:300j]
v = np.exp(-(((xx - .5) / .6) ** 2 + ((yy - .5) / .65) ** 2) * 1.3)
c0, c1 = np.array([0x0b, 0x12, 0x15]) / 255, np.array([0x1b, 0x2b, 0x31]) / 255
ax.imshow(c0 + (c1 - c0) * v[..., None], extent=[0, W, 0, H],
          origin="lower", zorder=0, aspect="auto")
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
gx, gy = np.arange(0, W + 1, 8.33), np.arange(0, H + 1, 8.33)
ax.set_xticks(gx); ax.set_yticks(gy)
ax.grid(color="#8a9a9a", alpha=0.28, lw=0.7)
ax.scatter(*np.meshgrid(gx, gy), s=6, c="#9fb0b0", alpha=0.45, zorder=1)
ax.tick_params(length=0, labelleft=False, labelbottom=False)
for s in ax.spines.values():
    s.set_visible(False)

# cell membranes (soft aura + ring per cluster)
rad0 = np.array([r[4] / PX * 1.12 for r in RAW])
rad, rad_tgt = rad0.copy(), rad0.copy()
auras = []
for i in range(len(RAW)):
    a = Circle(centers[i], rad0[i], fc=(*cl_rgb[i], 0.05), ec=(*cl_rgb[i], 0.22),
               lw=0.9, zorder=2)
    ax.add_patch(a)
    auras.append(a)

lc = LineCollection(pos[edges], colors=edge_rgba, linewidths=0.55, zorder=3)
ax.add_collection(lc)

S = size * 14
mid = ax.scatter(pos[:, 0], pos[:, 1], s=S * 2.6, c=base_rgb, alpha=0.20, lw=0, zorder=5)  # glow
core = ax.scatter(pos[:, 0], pos[:, 1], s=S, c=core_rgb, alpha=0.95, lw=0, zorder=6)
p_halo = ax.scatter(np.zeros(NP), np.zeros(NP), s=70, lw=0, zorder=7)
p_core = ax.scatter(np.zeros(NP), np.zeros(NP), s=14, lw=0, zorder=8)

texts = [ax.text(*centers[i], lab, color="#e8eeee", fontsize=12, ha="center",
                 va="center", zorder=10,
                 bbox=dict(boxstyle="square,pad=0.35", fc="#080d0f", ec="none", alpha=0.72))
         for i, lab in enumerate(labels)]

# ---- collision / merge alerts
labels0 = [t.get_text() for t in texts]
warn_text = ax.text(W / 2, H - 4.0, "", color="#ff5555", fontsize=15, fontweight="bold",
                    ha="center", va="center", zorder=20, visible=False,
                    bbox=dict(boxstyle="round,pad=0.6", fc="#2a070c", ec="#ff2d2d", lw=2))
ok_text = ax.text(W / 2, H - 4.0, "", color="#9dffcf", fontsize=15, fontweight="bold",
                  ha="center", va="center", zorder=20, visible=False,
                  bbox=dict(boxstyle="round,pad=0.6", fc="#06241a", ec="#3dffa5", lw=2))
bar_bg = Rectangle((W / 2 - 14, H - 9.6), 28, 0.9, fc="#3a0f14", ec="#ff2d2d", lw=1,
                   zorder=20, visible=False)
bar_fg = Rectangle((W / 2 - 14, H - 9.6), 0, 0.9, fc="#ff3b3b", ec="none",
                   zorder=21, visible=False)
ax.add_patch(bar_bg); ax.add_patch(bar_fg)
warn_line = Line2D([0, 0], [0, 0], color="#ff3b3b", lw=1.8, ls=(0, (4, 3)),
                   zorder=15, visible=False)
ax.add_line(warn_line)
ripple = Circle((0, 0), 1, fc="none", ec="white", lw=2.5, zorder=14, visible=False)
ax.add_patch(ripple)

mouse_xy = [None]

def _cents():
    return np.array([pos[ix].mean(0) if len(ix) else (1e9, 1e9) for ix in _live()])

def reset():
    """Undo everything: positions, merges, labels, colours, removed cells."""
    global edges, edge_rgba, warn_pair, merge_prog, ok_timer
    centers[:] = centers0
    home[:] = home0
    cid[:] = cid0
    idx_by_c[:] = [np.where(cid == i)[0] for i in range(len(RAW))]
    rad_tgt[:] = rad0
    base_rgb[:] = base0
    edges, edge_rgba = edges[:n_edges0], edge_rgba[:n_edges0]
    for i, tx in enumerate(texts):
        tx.set_text(labels0[i]); tx.set_visible(True)
    restore()
    warn_pair, merge_prog, ok_timer = None, 0.0, 0

def merge(g, k):
    """Cluster g overlaps cluster k long enough -> fuse them into k."""
    global edges, edge_rgba, warn_pair, merge_prog, grab_cluster, ok_timer, ok_msg
    global ripple_age, ripple_c
    ig, ik = idx_by_c[g], idx_by_c[k]
    igl, ikl = ig[alive[ig]], ik[alive[ik]]
    ng, nk = len(igl), len(ikl)
    la, lb = texts[k].get_text(), texts[g].get_text()
    new_label = f"{float(la) + float(lb):.7g}"
    cid[ig] = k
    centers[k] = (centers[k] * nk + centers[g] * ng) / (nk + ng)
    rad_tgt[k] = np.hypot(rad_tgt[k], rad_tgt[g]); rad_tgt[g] = 0
    idx = np.concatenate([ik, ig])
    idx_by_c[k] = idx; idx_by_c[g] = np.array([], dtype=int)
    ang = rng.uniform(0, 2 * np.pi, len(idx))                      # re-mix into one bigger blob
    rr = rad_tgt[k] / 1.12 * np.sqrt(rng.uniform(0, 1, len(idx))) * 0.95
    home[idx] = np.c_[np.cos(ang) * rr, np.sin(ang) * rr]
    extra = np.array([(a, rng.choice(ikl)) for a in igl for _ in range(3)])   # new fused links
    edges = np.vstack([edges, extra])
    edge_rgba = np.vstack([edge_rgba, np.c_[(base_rgb[extra[:, 0]] + base_rgb[extra[:, 1]]) / 2,
                                            np.full(len(extra), 0.2)]])
    texts[k].set_text(new_label)
    ok_msg = (f"\u2714  MERGED  \u00b7  {la} + {lb}  \u2192  {new_label}\n"
              f"data clustering complete \u00b7 clusters fused into one")
    ok_timer = 110
    ripple_age, ripple_c = 0, centers[k].copy()
    warn_pair, merge_prog, grab_cluster = None, 0.0, None


def _xy(ev):
    return np.array([ev.xdata, ev.ydata])

def on_press(ev):
    """Left-drag = move a whole cluster.  Shift+left-drag = pull out a single cell."""
    global grab_cluster, grab_node, grab_off, mouse
    if not ev.inaxes or ev.xdata is None:
        return
    p = _xy(ev)
    mouse_xy[0] = p
    if ev.button == 3 or ev.key in ("control", "ctrl"):  # right-click / Ctrl+click = delete
        remove_near(*p)
        return
    if ev.button != 1:
        return
    d2 = ((pos - p) ** 2).sum(1)
    d2[~alive] = 1e9
    j = int(d2.argmin())
    if ev.key == "shift" and d2[j] < 9:                  # single cell
        grab_node = j
        return
    if d2[j] < 9:                                        # clicked on a cell -> its cluster
        grab_cluster = int(cid[j])
    else:                                                # clicked inside a membrane
        dist = np.linalg.norm(_cents() - p, axis=1) / np.maximum(rad, 1e-6)
        if dist.min() < 1:
            grab_cluster = int(dist.argmin())
    if grab_cluster is not None:
        grab_off = centers[grab_cluster] - p
        mouse = None

def on_move(ev):
    global mouse
    if not ev.inaxes or ev.xdata is None:
        mouse = None
        return
    p = _xy(ev)
    mouse_xy[0] = p
    if grab_cluster is not None:                         # drag whole cluster
        centers[grab_cluster] = np.clip(p + grab_off, [2, 2], [W - 2, H - 2])
    elif grab_node is None:
        mouse = p                                        # otherwise: poke cells

def on_release(ev):
    global grab_cluster, grab_node, warn_pair, merge_prog
    if grab_node is not None:                            # drop cell where it is
        home[grab_node] = pos[grab_node] - centers[cid[grab_node]]
    if grab_cluster is not None and warn_pair is not None:   # released mid-collision: bounce apart
        g, k = warn_pair
        dv = centers[g] - centers[k]
        nv = np.linalg.norm(dv)
        dv = dv / nv if nv > 1e-6 else np.array([1.0, 0.0])
        centers[g] = np.clip(centers[k] + dv * (rad[g] + rad[k]) * 1.03, [2, 2], [W - 2, H - 2])
    grab_cluster = grab_node = None
    warn_pair, merge_prog = None, 0.0

def set_quality(fast):
    """fast: no glow layer, 1/3 of the edges, no antialiasing  ->  much higher FPS."""
    global FAST
    FAST = bool(fast)
    mid.set_visible(not FAST)
    lc.set_antialiased(not FAST)

_snap_n = [0]

def snapshot(path=None, dpi=240):
    """Save the CURRENT state (merges, deleted cells, positions) as a 4K PNG."""
    if path is None:
        _snap_n[0] += 1
        path = f"cells_4k_{_snap_n[0]}.png"
    was, was_fast = hint.get_visible(), FAST
    hint.set_visible(False)
    set_quality(False); update(10 ** 6)                  # full quality for the picture
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    hint.set_visible(was); set_quality(was_fast)
    print("saved", path, f"({int(16 * dpi)}x{int(9 * dpi)})")
    return path

def on_key(ev):
    if ev.key == "k":                                    # 4K snapshot of what you see now
        snapshot()
    elif ev.key == "g":                                  # toggle fast / pretty
        set_quality(not FAST)
    elif ev.key == "r":                                    # reset layout, un-merge, bring cells back
        reset()
    elif ev.key in ("d", "delete", "backspace") and mouse_xy[0] is not None:
        remove_near(*mouse_xy[0])                        # delete cell under cursor
    elif ev.key == "u":
        undo()

fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("motion_notify_event", on_move)
fig.canvas.mpl_connect("button_release_event", on_release)
fig.canvas.mpl_connect("key_press_event", on_key)
fig.canvas.mpl_connect("axes_leave_event", lambda e: globals().update(mouse=None))

hint = ax.text(1.2, 1.0, "drag a cluster onto another to merge  \u00b7  shift+drag cell  \u00b7  D / ctrl+click = delete  \u00b7  U = undo  \u00b7  K = 4K snapshot  \u00b7  R = reset",
               color="#9fb0b0", alpha=0.6, fontsize=9, zorder=10)

def update(frame):
    global pulse_e, pulse_s, warn_pair, merge_prog
    t = frame * 0.05
    step(t)
    if grab_node is not None and mouse_xy[0] is not None:
        pos[grab_node] = mouse_xy[0]; vel[grab_node] = 0

    life[:] += (alive - life) * 0.18                                  # smooth fade out / in
    live = _live()
    has = np.array([len(ix) > 0 for ix in live])
    cent = np.array([pos[ix].mean(0) if len(ix) else centers[i] for i, ix in enumerate(live)])
    rad[:] += (rad_tgt - rad) * 0.08

    # ---- collision detection while dragging a cluster
    warn_pair = None
    if grab_cluster is not None and has[grab_cluster]:
        g = grab_cluster
        ratio = np.linalg.norm(cent - cent[g], axis=1) / np.maximum(rad + rad[g], 1e-6)
        ratio[g] = np.inf; ratio[~has] = np.inf
        k = int(ratio.argmin())
        if ratio[k] < 0.95:                              # membranes touching -> WARNING
            warn_pair = (g, k)
            if ratio[k] < 0.55:                          # deep overlap -> merge timer
                merge_prog += 1 / 18
            else:
                merge_prog = max(0.0, merge_prog - 0.12)
            if merge_prog >= 1:
                merge(g, k)
                warn_pair = None
                live = _live(); has = np.array([len(ix) > 0 for ix in live])
                cent = np.array([pos[ix].mean(0) if len(ix) else centers[i] for i, ix in enumerate(live)])
        else:
            merge_prog = 0.0
    else:
        merge_prog = 0.0

    blink = 0.5 + 0.5 * np.sin(frame * 0.55)
    hot = set(warn_pair) if warn_pair else set()
    for i, a in enumerate(auras):
        show = bool(has[i]) and rad[i] > 0.3
        a.set_visible(show)
        texts[i].set_visible(bool(has[i]))
        a.center = cent[i]
        a.set_radius(max(rad[i], 1e-3) * (1 + 0.025 * np.sin(t * 0.9 + i)))
        if i in hot:                                     # RED collision rings
            a.set_linewidth(2.2 + 2.0 * blink)
            a.set_edgecolor((1, 0.16, 0.16, 0.65 + 0.35 * blink))
            a.set_facecolor((1, 0.1, 0.1, 0.06 + 0.10 * blink))
        else:
            a.set_linewidth(2.4 if i == grab_cluster else 0.9)
            a.set_edgecolor((*cl_rgb[i], 0.8 if i == grab_cluster else 0.22))
            a.set_facecolor((*cl_rgb[i], 0.05))
        texts[i].set_position(cent[i])

    # ---- banners
    if warn_pair:
        g, k = warn_pair
        l1 = "\u26a0  WARNING  \u00b7  DATA CLUSTERING COLLISION"
        l2 = (f"OVERLAP DETECTED  \u00b7  MERGING {int(merge_prog * 100)}%" if merge_prog > 0
              else f"{texts[g].get_text()}  \u2715  {texts[k].get_text()}  \u00b7  push closer to merge")
        warn_text.set_text(l1 + "\n" + l2)
        warn_text.set_color((1, 0.35 + 0.3 * blink, 0.35 + 0.3 * blink))
        warn_text.get_bbox_patch().set_edgecolor((1, 0.15, 0.15, 0.5 + 0.5 * blink))
        warn_text.set_visible(True)
        bar_bg.set_visible(True); bar_fg.set_visible(True)
        bar_fg.set_width(28 * min(merge_prog, 1.0))
        warn_line.set_data([cent[g][0], cent[k][0]], [cent[g][1], cent[k][1]])
        warn_line.set_visible(True)
    else:
        for w in (warn_text, bar_bg, bar_fg, warn_line):
            w.set_visible(False)

    global ok_timer, ripple_age
    if ok_timer > 0:
        ok_text.set_text(ok_msg); ok_text.set_visible(True)
        fa = min(1.0, ok_timer / 25)
        ok_text.set_alpha(fa); ok_text.get_bbox_patch().set_alpha(fa)
        ok_timer -= 1
    else:
        ok_text.set_visible(False)
    if ripple_age >= 0:
        q = ripple_age / 45
        ripple.center = ripple_c
        ripple.set_radius(3 + 20 * q)
        ripple.set_edgecolor((0.6, 1, 0.8, max(0.0, 1 - q)))
        ripple.set_linewidth(3 * (1 - q) + 0.5)
        ripple.set_visible(True)
        ripple_age = ripple_age + 1 if ripple_age < 45 else -1
    else:
        ripple.set_visible(False)

    # smoothly recolour cells that joined another cluster
    dc = cl_rgb[cid] - base_rgb
    if np.abs(dc).max() > 0.004:
        base_rgb[:] += dc * 0.05
        core_rgb[:] = np.clip(base_rgb * 0.6 + 0.4, 0, 1)
        mid.set_facecolor(base_rgb); core.set_facecolor(core_rgb)
        edge_rgba[:, :3] = (base_rgb[edges[:, 0]] + base_rgb[edges[:, 1]]) / 2

    sel = np.arange(0, len(edges), 3) if FAST else np.arange(len(edges))
    E = edges[sel]
    ea, eb = E[:, 0], E[:, 1]
    L = np.linalg.norm(pos[ea] - pos[eb], axis=1)                     # near = bright
    edge_rgba[sel, 3] = (0.05 + 0.26 * np.exp(-L / 16)) * np.minimum(life[ea], life[eb]) * (1.5 if FAST else 1.0)
    lc.set_segments(pos[E]); lc.set_color(edge_rgba[sel])

    tw = 1 + 0.15 * np.sin(t * 2.2 + cell_phase[:, 0])                # twinkle
    for sc_, k in (((core, 1),) if FAST else ((mid, 2.6), (core, 1))):
        sc_.set_offsets(pos); sc_.set_sizes(S * k * tw * life)

    pulse_s = pulse_s + pulse_v
    done = pulse_s >= 1
    if done.any():
        pulse_e[done] = rng.choice(inter_ids, done.sum()); pulse_s[done] = 0
    a_, b_ = edges[pulse_e, 0], edges[pulse_e, 1]
    pp = pos[a_] * (1 - pulse_s)[:, None] + pos[b_] * pulse_s[:, None]
    fade = np.sin(np.pi * pulse_s) * np.minimum(life[a_], life[b_])
    p_halo.set_offsets(pp); p_core.set_offsets(pp)
    p_halo.set_facecolor(np.c_[base_rgb[a_], fade * 0.25])
    p_core.set_facecolor(np.c_[np.clip(base_rgb[a_] * 0.3 + 0.7, 0, 1), fade])
    return [lc, mid, core, p_halo, p_core, *texts, *auras, warn_text, ok_text,
            bar_bg, bar_fg, warn_line, ripple]

def run(frames=None, interval=30, settle=60):
    """Start the live animation (keep the returned object alive!)."""
    for _ in range(settle):
        step(0)
    set_quality(FAST)
    anim = FuncAnimation(fig, update, frames=frames, interval=interval,
                         blit=True, cache_frame_data=False)   # blit = only redraw moving things
    plt.show()
    return anim

def export(path, frames=300, fps=30, dpi=240):
    """Offline render. dpi=240 -> 3840x2160 (4K), dpi=120 -> 1920x1080."""
    hint.set_visible(False)
    set_quality(False)                                 # exports are always full quality
    for _ in range(60):
        step(0)
    if path.lower().endswith((".png", ".jpg")):
        for f in range(120):                       # let it evolve a little
            update(f)
        fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
        print("saved", path)
        return
    if path.lower().endswith(".mp4"):
        try:                                       # bundled ffmpeg, no manual install
            import imageio_ffmpeg
            plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    anim.save(path, fps=fps, dpi=dpi)
    print("saved", path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="output file: .mp4 (best), .gif or .png (still)")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--live4k", action="store_true", help="make the live window 3840x2160")
    ap.add_argument("--dpi", type=int, default=240, help="240 = 4K, 120 = 1080p")
    a = ap.parse_args()
    if a.save:
        export(a.save, a.frames, a.fps, a.dpi)
    else:
        anim = run()