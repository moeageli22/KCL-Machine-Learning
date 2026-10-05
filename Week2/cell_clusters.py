"""
Living cell-cluster network  (v2 - glow, membranes, pulses, mouse interaction)

Terminal :  python cell_clusters.py
4K video :  python cell_clusters.py --save cells.mp4 --frames 300   (pip install imageio-ffmpeg)
4K image :  python cell_clusters.py --save cells.png
Jupyter  :  %matplotlib widget      (pip install ipympl)
            import cell_clusters as c
            anim = c.run()

Move the mouse over the plot: cells get pushed away like you're poking them.
Needs: pip install numpy matplotlib   (pillow for --save)
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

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

# signal pulses travelling between clusters
NP = 55
pulse_e = rng.choice(inter_ids, NP)
pulse_s = rng.uniform(0, 1, NP)
pulse_v = rng.uniform(0.006, 0.02, NP)

# ---------------- physics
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
    for ix in idx_by_c:                                        # soft repulsion (per cluster = fast)
        p = pos[ix]
        d = p[:, None, :] - p[None, :, :]
        dist2 = (d ** 2).sum(-1) + 1e-3
        f[ix] += (np.where(dist2 < 1.6, 1.0 / dist2, 0.0)[..., None] * d).sum(1) * 0.08
    if mouse is not None:                                      # poke with cursor
        dm = pos - mouse
        r2 = (dm ** 2).sum(1)
        m = r2 < 60
        f[m] += dm[m] / (r2[m, None] + 0.6) * 22
    vel = vel * 0.86 + f * dt
    pos = pos + vel * dt * 4

# ---------------- drawing
fig, ax = plt.subplots(figsize=(16, 9), dpi=80)   # 1280x720 live; export dpi=240 -> 4K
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
auras = []
for i, r in enumerate(RAW):
    rad = r[4] / PX * 1.12
    a = Circle(centers[i], rad, fc=(*cl_rgb[i], 0.05), ec=(*cl_rgb[i], 0.22),
               lw=0.9, zorder=2)
    ax.add_patch(a)
    auras.append((a, rad))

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

def on_move(ev):
    global mouse
    mouse = np.array([ev.xdata, ev.ydata]) if ev.inaxes else None
fig.canvas.mpl_connect("motion_notify_event", on_move)
fig.canvas.mpl_connect("axes_leave_event", lambda e: globals().update(mouse=None))

def update(frame):
    global pulse_e, pulse_s
    t = frame * 0.05
    step(t)

    cent = np.array([pos[ix].mean(0) for ix in idx_by_c])
    for i, (a, rad) in enumerate(auras):
        a.center = cent[i]
        a.set_radius(rad * (1 + 0.025 * np.sin(t * 0.9 + i)))
        texts[i].set_position(cent[i])

    L = np.linalg.norm(pos[edges[:, 0]] - pos[edges[:, 1]], axis=1)   # near = bright
    edge_rgba[:, 3] = 0.05 + 0.26 * np.exp(-L / 16)
    lc.set_segments(pos[edges]); lc.set_color(edge_rgba)

    tw = 1 + 0.15 * np.sin(t * 2.2 + cell_phase[:, 0])                # twinkle
    for sc_, k in ((mid, 2.6), (core, 1)):
        sc_.set_offsets(pos); sc_.set_sizes(S * k * tw)

    pulse_s = pulse_s + pulse_v
    done = pulse_s >= 1
    if done.any():
        pulse_e[done] = rng.choice(inter_ids, done.sum()); pulse_s[done] = 0
    a_, b_ = edges[pulse_e, 0], edges[pulse_e, 1]
    pp = pos[a_] * (1 - pulse_s)[:, None] + pos[b_] * pulse_s[:, None]
    fade = np.sin(np.pi * pulse_s)
    p_halo.set_offsets(pp); p_core.set_offsets(pp)
    p_halo.set_facecolor(np.c_[base_rgb[a_], fade * 0.25])
    p_core.set_facecolor(np.c_[np.clip(base_rgb[a_] * 0.3 + 0.7, 0, 1), fade])
    return [lc, mid, core, p_halo, p_core, *texts]

def run(frames=None, interval=30, settle=60):
    """Start the live animation (keep the returned object alive!)."""
    for _ in range(settle):
        step(0)
    anim = FuncAnimation(fig, update, frames=frames, interval=interval,
                         blit=False, cache_frame_data=False)
    plt.show()
    return anim

def export(path, frames=300, fps=30, dpi=240):
    """Offline render. dpi=240 -> 3840x2160 (4K), dpi=120 -> 1920x1080."""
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
    ap.add_argument("--dpi", type=int, default=240, help="240 = 4K, 120 = 1080p")
    a = ap.parse_args()
    if a.save:
        export(a.save, a.frames, a.fps, a.dpi)
    else:
        anim = run()