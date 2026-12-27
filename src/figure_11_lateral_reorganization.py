"""Weight density across the lane, after Guo et al. (2021), Eq. 5, Figs. 13 and 14."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from _constants import CRB_Config

CRB_Config = CRB_Config()
TRAJ = "../data/crb_traj/{video}_{part}_LF_VisThreshold60.txt"
R_OUT, MARGIN, FPS = 15.0, 0.25, 25
BETA = 5.0                 # kernel decay [1/m]
N_TARGETS = (6, 11, 17)    # cyclists on track (both lanes cover 6-17)
FRAME_STEP = 5             # 0.2 s
T_MAX = 60                 # length shown in the time plot [s]
WIDTHS = (2.5, 3.75)


def weight_density(r, grid):
    """Guo et al. (2021), Eq. 5, divided by the number of cyclists."""
    return np.exp(-BETA * np.abs(r[:, None] - grid[None, :])).mean(axis=0)


def uniform_density(grid, r_in):
    """Expected curve if cyclists were spread evenly across the lane."""
    a, b = np.clip(grid - r_in, 0, None), np.clip(R_OUT - grid, 0, None)
    return (2 - np.exp(-BETA * a) - np.exp(-BETA * b)) / (BETA * (R_OUT - r_in))


# ---- Load -------------------------------------------------------------------
parts = []
for video in CRB_Config.videos:
    w = CRB_Config.video_lane_widths[video]
    for part in CRB_Config.video_parts_X[video]:
        df = pd.read_csv(TRAJ.format(video=video, part=part),
                         usecols=['Frame_ID', 'Vehicle_ID', 'Polar_Y'])
        df = df[df['Polar_Y'].between(R_OUT - w - MARGIN, R_OUT + MARGIN)]
        parts.append({'width': w, 'name': f'{video}_{part}', 'df': df,
                      'n': df.groupby('Frame_ID').size()})


def closest_n(width, target):
    """Closest cyclist count observed for at least 10 s in total."""
    counts = pd.concat([p['n'] for p in parts if p['width'] == width]).value_counts()
    counts = counts[counts >= 10 * FPS]
    return min(counts.index, key=lambda n: abs(n - target))


# ---- Figure A: across the lane (cf. Fig. 13) ---------------------------------
fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey=True, sharex='row')
for row, w in zip(axs, WIDTHS):
    r_in = R_OUT - w
    grid = np.linspace(r_in, R_OUT, 200)
    for ax, target in zip(row, N_TARGETS):
        n = closest_n(w, target)
        curves, names = [], set()
        for p in parts:
            if p['width'] != w:
                continue
            frames = p['n'].index[p['n'] == n][::FPS]          # one per second
            for _, g in p['df'][p['df']['Frame_ID'].isin(frames)].groupby('Frame_ID'):
                curves.append(weight_density(g['Polar_Y'].to_numpy(), grid))
                names.add(p['name'])
        curves = np.array(curves)
        ax.plot(grid, curves[::max(1, len(curves) // 15)].T, color='0.8', lw=0.8)
        ax.plot(grid, curves.mean(axis=0), color='tab:blue', lw=2.2, label='Mean')
        ax.plot(grid, uniform_density(grid, r_in), 'k:', label='Even spread')
        ax.set_title(f'$lw$ = {w} m, N = {n}')
        print(f'lw={w}, N={n}: {len(curves)} snapshots, {len(names)} recordings')
    row[0].set_ylabel('Weight density per cyclist [-]')
for ax in axs[1]:
    ax.set_xlabel('Polar radius [m]')
axs[0, 0].legend(fontsize=9)
fig.tight_layout()
fig.savefig('../figures/Weight_Density_Profiles.pdf', dpi=300, bbox_inches='tight')


# ---- Figure B: time evolution relative to an even spread ---------------------
def longest_run(width, n, max_gap=FPS):
    """Longest period with n cyclists (gaps up to 1 s allowed)."""
    best = (None, 0, 0)
    for p in parts:
        if p['width'] != width:
            continue
        f = np.sort(p['n'].index[p['n'] == n].to_numpy())
        if len(f) == 0:
            continue
        for run in np.split(f, np.where(np.diff(f) > max_gap)[0] + 1):
            if run[-1] - run[0] > best[2] - best[1]:
                best = (p, run[0], run[-1])
    return best


fig, axs = plt.subplots(2, len(N_TARGETS), figsize=(12, 6), sharey='row',
                        layout='constrained')
for row, w in zip(axs, WIDTHS):
    r_in = R_OUT - w
    grid = np.linspace(r_in, R_OUT, 120)
    even = uniform_density(grid, r_in)
    for ax, target in zip(row, N_TARGETS):
        n = closest_n(w, target)
        p, f0, f1 = longest_run(w, n)
        frames = np.arange(f0, f1 + 1, FRAME_STEP)
        groups = dict(tuple(p['df'][p['df']['Frame_ID'].isin(frames)].groupby('Frame_ID')))
        z = np.array([weight_density(groups[f]['Polar_Y'].to_numpy(), grid) - even
                      if f in groups else np.full(len(grid), np.nan) for f in frames])
        mean_r = np.array([groups[f]['Polar_Y'].mean() if f in groups else np.nan
                           for f in frames])
        t = (frames - f0) / FPS
        im = ax.pcolormesh(t, grid, z.T, cmap='RdBu_r', vmin=-0.3, vmax=0.3,
                           shading='auto', rasterized=True)
        ax.plot(t, mean_r, 'k-', lw=1.5, label='Mean radius')
        ax.set_title(f'$lw$ = {w} m, N = {n}')
        print(f'lw={w}, N={n}: {p["name"]}, {t[-1]:.0f} s')
    row[0].set_ylabel('Polar radius [m]')
for ax in axs[1]:
    ax.set_xlabel('Time [s]')
axs[0, 0].legend(fontsize=9, loc='lower left')
fig.colorbar(im, ax=axs, label='Weight density per cyclist, relative to even spread [-]')
fig.savefig('../figures/Weight_Density_Time.pdf', dpi=300, bbox_inches='tight')
plt.show()

# -----------------------------------------------------------------------------
# Overtaking
TH = 1.8 / 13.75        # one bicycle length as an angle [rad]
N_BINS, N_LABELS = [0, 8, 14, 30], ['N <= 8', '9-14', 'N >= 15']
rows = []
for video in CRB_Config.videos:
    w = CRB_Config.video_lane_widths[video]
    for part in CRB_Config.video_parts_X[video]:
        df = pd.read_csv(TRAJ.format(video=video, part=part),
                         usecols=['Frame_ID', 'Vehicle_ID', 'Polar_X', 'Polar_Y', 'v_Vel'])
        df = df[df['Polar_Y'].between(R_OUT - w - MARGIN, R_OUT + MARGIN)]
        df = df[df['v_Vel'] > 1.0]        # riding only
        ang = df.pivot_table(index='Frame_ID', columns='Vehicle_ID', values='Polar_X').iloc[::5]
        n = ang.notna().sum(axis=1).to_numpy()
        a = ang.to_numpy()
        events = []
        for i in range(a.shape[1]):
            for j in range(i + 1, a.shape[1]):
                d = (a[:, i] - a[:, j] + np.pi) % (2 * np.pi) - np.pi
                last = 0                                   # -1 behind, +1 ahead
                for k, x in enumerate(d):
                    if np.isnan(x) or abs(x) > np.pi / 2:
                        last = 0                           # far apart or missing: reset
                    elif abs(x) > TH:
                        s = 1 if x > 0 else -1
                        if last == -s:
                            events.append(n[k])
                        last = s
        exposure = pd.Series(n).groupby(pd.cut(n, N_BINS, labels=N_LABELS), observed=False).sum() * 5 / 25 / 60
        count = pd.cut(pd.Series(events, dtype=float), N_BINS, labels=N_LABELS).value_counts()
        for lab in N_LABELS:
            rows.append({'width': w, 'part': f'{video}_{part}', 'N': lab,
                         'events': count[lab], 'cyclist_min': exposure[lab]})
ov = pd.DataFrame(rows).groupby(['width', 'N'], sort=False)[['events', 'cyclist_min']].sum()
ov['per cyclist-min'] = ov['events'] / ov['cyclist_min']
print(ov.round(2))


d = pd.DataFrame(rows)
rng = np.random.default_rng(42)
for lab in N_LABELS[1:]:
    r = []
    for _ in range(1000):
        rate = {}
        for w, g in d[d['N'] == lab].groupby('width'):
            s = g.iloc[rng.integers(0, len(g), len(g))]
            rate[w] = s['events'].sum() / max(s['cyclist_min'].sum(), 1e-9)
        if rate[2.5] > 0:
            r.append(rate[3.75] / rate[2.5])
    print(lab, np.percentile(r, [2.5, 50, 97.5]).round(2))