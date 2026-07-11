import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ── neighbourhood positions (local frame: ego at origin) ─────────────────────
# x = longitudinal (arc length from ego), y = lateral from y_min
# K=3: ego + virtual leader L_i + N1 + N2

np.random.seed(42)

# t0 positions (x, y) in metres
pos_t0 = {
    'ego': (0.0,  0.5),
    'L_i': (3.1,  0.4),   # virtual leader — furthest ahead, close laterally
    'N1':  (2.0,  1.3),   # neighbour 1 — ahead, outer
    'N2':  (1.4, -0.1),   # neighbour 2 — ahead, inner
}

# t1 = t0 + dt positions — slight movement
dt = 0.1
vel = {
    'ego': (3.8,   0.01),   # steady, slight outward drift
    'L_i': (4.1,  -0.02),   # slightly faster, drifting inward
    'N1':  (3.9,  0.1),   # similar speed, drifting outward
    'N2':  (4.0,  -0.2),   # similar speed, slight inward
}

# Lagrangian frame (ego fixed at origin):
pos_t1 = {}
for key, value in pos_t0.items():
    x, y = value
    vx, vy = vel[key]
    next_x, next_y = x + dt*vx, y + dt*vy
    pos_t1[key] = (next_x, next_y)

def bbox(pos):
    xs = [v[0] for v in pos.values()]
    ys = [v[1] for v in pos.values()]
    # s_i = max x among non-ego (leader x)
    s = pos['L_i'][0]
    d_min = min(ys)
    d_max = max(ys)
    return s, d_min, d_max

s0, y0_min, y0_max = bbox(pos_t0)
s1, y1_min, y1_max = bbox(pos_t1)
t0, t1 = 0.0, dt

# ── 8 corners of the trapezoid volume ─────────────────────────────────────────
# x: 0 → s_i,  y: y_min → y_max,  z: t0 → t1
hl_bike, hw_bike = 1.0, 0.5
P = np.array([
    [0,   y0_min, t0],  # 0
    [s0,  y0_min, t0],  # 1
    [s0,  y0_max, t0],  # 2
    [0,   y0_max, t0],  # 3
    [0,   y1_min, t1],  # 4
    [s1,  y1_min, t1],  # 5
    [s1,  y1_max, t1],  # 6
    [0,   y1_max, t1],  # 7
])

faces = [
    [P[0], P[1], P[2], P[3]],  # t0 slice
    [P[4], P[5], P[6], P[7]],  # t1 slice
    [P[0], P[1], P[5], P[4]],  # front  (y_min)
    [P[3], P[2], P[6], P[7]],  # back   (y_max)
    [P[0], P[3], P[7], P[4]],  # left   (x=0)
    [P[1], P[2], P[6], P[5]],  # right  (x=s)
]

# ── figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(9, 7))
ax  = fig.add_subplot(111, projection='3d')
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# volume
poly = Poly3DCollection(faces, facecolor='#8e44ad', alpha=0.12,
                        edgecolor='#8e44ad', linewidth=1.2)
ax.add_collection3d(poly)

# ── cyclist dots ──────────────────────────────────────────────────────────────
colors  = {'ego': 'black', 'L_i': '#c0392b', 'N1': '#24730a', 'N2': '#24730a'}
labels  = {'ego': 'Ego $i$', 'L_i': '$L_i$', 'N1': '$N_1$', 'N2': '$N_2$'}
sizes   = {'ego': 60, 'L_i': 60, 'N1': 50, 'N2': 50}
dys_fdt = {'ego': (0.3, 0.7), 'L_i': (0.25, 0.7), 'N1': (0.25, 0.7), 'N2': (0.2, 0.6)}

for key, (x, y) in pos_t0.items():
    ax.scatter([x], [y], [t0], color=colors[key], s=sizes[key], zorder=6, depthshade=False)

for key, (x, y) in pos_t1.items():
    ax.scatter([x], [y], [t1], color=colors[key], s=sizes[key], zorder=6,
               depthshade=False, alpha=0.6)
    x0, y0 = pos_t0[key]
    dy, fdt = dys_fdt[key]
    ax.text(0.5*(x0+x), 0.5*(y0+y)+dy, t0+dt*fdt, labels[key], fontsize=9,
            color=colors[key], ha='center', va='top', fontweight='bold')

# trajectories (vertical lines connecting t0 → t1 for each cyclist)
for key in pos_t0:
    x0, y0 = pos_t0[key]; x1, y1 = pos_t1[key]
    ax.plot([x0, x1], [y0, y1], [t0, t1],
            color=colors[key], lw=1.2, ls='-', alpha=0.5)

# ── bounding box edges at t0 (solid purple) ───────────────────────────────────
bb_corners_t0 = [
    [0,    y0_min, t0], [s0,   y0_min, t0],
    [s0,   y0_max, t0], [0,    y0_max, t0], [0, y0_min, t0]
]
bb_x = [c[0] for c in bb_corners_t0]
bb_y = [c[1] for c in bb_corners_t0]
bb_z = [c[2] for c in bb_corners_t0]
ax.plot(bb_x, bb_y, bb_z, color='#8e44ad', lw=2.0, ls='-', zorder=5)

# ── s_i annotation (bottom face, along x) ─────────────────────────────────────
y_mid0 = (y0_min + y0_max)/2
ax.plot([0, s0], [y0_min-0.15, y0_min-0.15], [t0, t0],
        color='#8e44ad', lw=1.5, zorder=9)
ax.plot([0, 0],   [y0_min-0.1, y0_min-0.2], [t0, t0], color='#8e44ad', lw=1.5)
ax.plot([s0, s0], [y0_min-0.1, y0_min-0.2], [t0, t0], color='#8e44ad', lw=1.5)
ax.text(s0/2, y0_min-0.35, t0, r'$s_i(t)$',
        fontsize=11, fontweight='bold', color='#8e44ad', ha='center', va='top')

# ── d_i annotation (bottom face, along y) ─────────────────────────────────────
ax.plot([s0+0.18, s0+0.18], [y0_min, y0_max], [t0, t0],
        color='#8e44ad', lw=1.5, zorder=9)
ax.plot([s0+0.12, s0+0.24], [y0_min, y0_min], [t0, t0], color='#8e44ad', lw=1.5)
ax.plot([s0+0.12, s0+0.24], [y0_max, y0_max], [t0, t0], color='#8e44ad', lw=1.5)
ax.text(s0+0.45, (y0_min+y0_max)/2, t0, r'$d_i(t)$',
        fontsize=11, fontweight='bold', color='#8e44ad', va='center')

# ── bounding box edges at t1 (dashed purple) ──────────────────────────────────
bb_corners_t1 = [
    [0,    y1_min, t1], [s1,   y1_min, t1],
    [s1,   y1_max, t1], [0,    y1_max, t1], [0, y1_min, t1]
]
ax.plot([c[0] for c in bb_corners_t1],
        [c[1] for c in bb_corners_t1],
        [c[2] for c in bb_corners_t1],
        color='#8e44ad', lw=1.5, ls='--', zorder=5)

# ── s_i(t+dt) annotation (top face, along x, opposite side = y_max) ──────────
ax.plot([0, s1], [y1_max+0.15, y1_max+0.15], [t1, t1],
        color='#8e44ad', lw=1.5, zorder=9)
ax.plot([0,  0 ], [y1_max+0.1, y1_max+0.2], [t1, t1], color='#8e44ad', lw=1.5)
ax.plot([s1, s1], [y1_max+0.1, y1_max+0.2], [t1, t1], color='#8e44ad', lw=1.5)
ax.text(s1/2, y1_max+0.35, t1, r'$s_i(t+\delta t)$',
        fontsize=11, fontweight='bold', color='#8e44ad', ha='center', va='bottom')

# ── d_i(t+dt) annotation (top face, along y) ──────────────────────────────────
ax.plot([s1+0.18, s1+0.18], [y1_min, y1_max], [t1, t1],
        color='#8e44ad', lw=1.5, zorder=9)
ax.plot([s1+0.12, s1+0.24], [y1_min, y1_min], [t1, t1], color='#8e44ad', lw=1.5)
ax.plot([s1+0.12, s1+0.24], [y1_max, y1_max], [t1, t1], color='#8e44ad', lw=1.5)
ax.text(s1+0.45, (y1_min+y1_max)/2, t1, r'$d_i(t+\delta t)$',
        fontsize=11, fontweight='bold', color='#8e44ad', va='center')

# ── δt annotation (along time axis) ──────────────────────────────────────────
ax.plot([-0.35, -0.35], [y0_min, y0_min], [t0, t1],
        color='#555555', lw=1.5, zorder=9)
ax.plot([-0.28, -0.42], [y0_min, y0_min], [t0, t0], color='#555555', lw=1.5)
ax.plot([-0.28, -0.42], [y0_min, y0_min], [t1, t1], color='#555555', lw=1.5)
ax.text(-0.6, y0_min, (t0+t1)/2, r'$\delta t$',
        fontsize=12, fontweight='bold', color='#555555', ha='center', va='center')

# ── volume label ──────────────────────────────────────────────────────────────
ax.text(s0*0.5, (y0_min+y0_max)/2 * 1.9, (t0+t1)/2,
        r'$|\mathcal{V}(t,\mathcal{N}_i)|$',
        fontsize=12, fontweight='bold', color='#8e44ad',
        ha='center', va='center', alpha=0.9)

# ── axes ──────────────────────────────────────────────────────────────────────
ax.set_xlabel(r'Longitudinal $x$ (m)', fontsize=10, labelpad=10)
ax.set_ylabel(r'Lateral $y$ (m)',      fontsize=10, labelpad=10)
ax.set_zlabel(r'Time $t$ (s)',         fontsize=10, labelpad=10)

ax.set_xlim(-0.5, s0*1.2)
ax.set_ylim(y0_min - 0.6, y0_max + 0.5)
ax.set_zlim(t0 - dt*0.8, t1 + dt*0.5)

ax.set_xticks([0, s0])
ax.set_xticklabels([r'$x_i(t)$', r'$x_{L_i}(t)$'], fontsize=8)
ax.set_yticks([y0_min, y0_max])
ax.set_yticklabels([r'$y_{\min}(t)$', r'$y_{\max}(t)$'], fontsize=8)
ax.set_zticks([t0, t1])
ax.set_zticklabels([r'$t$', r'$t+\delta t$'], fontsize=9)

# ── legend ────────────────────────────────────────────────────────────────────
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
leg = [
    mpatches.Patch(color='black',   label='Ego cyclist $i$'),
    mpatches.Patch(color='#c0392b', label='Virtual leader $L_i$'),
    mpatches.Patch(color='#24730a', label='Neighbours $N_1$, $N_2$'),
    mpatches.Patch(facecolor='#8e44ad', alpha=0.3, edgecolor='#8e44ad',
                   label=r'Volume $|\mathcal{V}(t,\mathcal{N}_i)|$'),
    Line2D([0],[0], color='k', lw=1.2, ls='-', marker='o', markersize=5, 
           label='Trajectory $t\\to t+\\delta t$'),
]
ax.legend(handles=leg, loc='upper left', fontsize=8.5,
          framealpha=0.93, edgecolor='#cccccc', ncols=3)

ax.view_init(elev=22, azim=-55)
ax.grid(True, alpha=0.2)

# plt.savefig('/mnt/user-data/outputs/volume_viz2.pdf', bbox_inches='tight', dpi=300)
# plt.savefig('/mnt/user-data/outputs/volume_viz2.png', bbox_inches='tight', dpi=300)
print("Done.")