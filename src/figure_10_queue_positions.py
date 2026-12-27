"""
Quantifying Bicycle Flow Efficiency: Inference of the Fundamental Diagram from Experimental Observations
-------------------------------------------
Authors:        Shaimaa K. El-Baklish, Ying-Chuan Ni, Kevin Riehl, Anastasios Kouvelas, Michail A. Makridis
Organization:   ETH Zürich, Switzerland, IVT - Institute for Transportation Planning and Systems
Development:    2025
Submitted to:   JOURNAL
-------------------------------------------
"""

# #############################################################################
# IMPORTS
# #############################################################################
import os
import random
from itertools import combinations
import warnings
warnings.simplefilter('ignore', RuntimeWarning) # Ignore all RuntimeWarnings
warnings.simplefilter('ignore', UserWarning) # Ignore all UserWarning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Affine2D

from _constants import CRB_Config

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# lane configurations
LANE_CONFIGS  = {
    'Lane Width = 2.5 m':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Lane Width = 3.75 m': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}
# The queues to draw, one panel each. target_kmh picks the measurable wave with the closest speed.
PANELS = [
    {'video': 7,  'width': 2.5,  'target_kmh': 12.9},
    {'video': 10, 'width': 3.75, 'target_kmh': 17.0},
    {'video': 11, 'width': 3.75, 'target_kmh': 25.0},
]
TARGET_TOL = 0.05                                          # warn if the speed is further off than this share

polarX_max_threshold_deg = 60
LAP = 2 * np.pi * CRB_Config.circle_outer_radius
QUEUE_GAP, MIN_QUEUE = 5.0, 3

# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE   = 13   # subplot titles
FS_LABEL   = 12   # axis labels
FS_ANNOT   = 12   # annotations
FS_TICK    = 10   # axis tick labels
FS_LEGEND  = 10   # legend entries

# ── figure ────────────────────────────────────────────────────────────────────
FIG_W, FIG_H = 210 / 25.4, 3.6                             # A4 page width, in inches
PAD = 1.6                                                  # space around the outermost cyclists (m)
CMAP = 'viridis_r'
# Radius of the outer lane edge (m). The inner edge is one lane width further in.
R_OUTER = 15.0
EDGE_TOL = 0.25                                            # cyclists further than this outside the lane are not drawn (m)
OUT_DIR = '../figures'
OUT_NAME = 'fig_queue_positions'

plt.rcParams['pdf.fonttype'] = 42                          # keep text as text in the PDF

# ── queue layout ──────────────────────────────────────────────────────────────
V_STOP = 0.5                                               # standing: slower than this (m/s)
EDGE = 1.0                                                 # cyclists up to this far beyond the fitted ones count (m)
BEHIND_LAT, BEHIND_GAP = 0.64, 0.5                         # "behind": closer sideways than a bicycle width, further back than this (m)

# #############################################################################
# METHODS: wave detection (as in restart_waves_mine.py)
# #############################################################################
def smooth(v):
    kernel = np.hanning(9) / np.hanning(9).sum()
    return np.convolve(np.pad(v.to_numpy(), 4, "edge"), kernel, "valid")


def unwrap_near(x, centre):
    return centre + (x - centre + LAP / 2) % LAP - LAP / 2


def find_queues(df, pos_col="Lane_Y_Outer", v_stop=0.5, min_stop_s=0.25):
    """Queues as lists of (Vehicle_ID, first Frame_ID, last Frame_ID, position in m)."""
    FPS = CRB_Config.sampling_freq

    # 1. every stop of every rider
    stops = []
    for bid, g in df.groupby("Vehicle_ID"):
        g = g.sort_values("Frame_ID")
        frame = g["Frame_ID"].to_numpy()
        pos = g[pos_col].to_numpy()
        slow = g["v_Vel_smooth"].to_numpy() < v_stop
        # a new run starts when slow/moving changes, or when frames are missing
        new_run = np.r_[True, (np.diff(slow.astype(int)) != 0) | (np.diff(frame) > 1)]
        starts = np.flatnonzero(new_run)
        ends = np.r_[starts[1:], len(g)] - 1
        for s, e in zip(starts, ends):
            if slow[s] and frame[e] - frame[s] >= min_stop_s * FPS:
                stops.append((bid, frame[s], frame[e], pos[(s + e) // 2] % LAP))

    # 2. link stops that are close in space and time
    label = list(range(len(stops)))
    for m, (_, a, b, x) in enumerate(stops):
        for n, (_, c, d, y) in enumerate(stops[:m]):
            if (abs(unwrap_near(x, y) - y) < QUEUE_GAP and a < d + FPS and c < b + FPS
                    and label[m] != label[n]):
                old, new = label[m], label[n]
                label = [new if k == old else k for k in label]

    # 3. keep groups with enough different riders
    groups = [[s for s, k in zip(stops, label) if k == q] for q in sorted(set(label))]
    groups = [g for g in groups if len({s[0] for s in g}) >= MIN_QUEUE]
    return sorted(groups, key=lambda g: min(s[1] for s in g))


def find_speed_up_events(bik_vel, a_min=0.2, a_max=1.0, da=0.1,
                         min_energy=0.1, event_gap=0.5):
    """Row positions where a rider starts speeding up, and their wavelet energy."""
    FPS = CRB_Config.sampling_freq
    vel = np.asarray(bik_vel, dtype=float)
    scales = np.arange(a_min, a_max + da / 2, da)

    # signed coefficients T(a, b), one row per scale
    T = np.zeros((scales.size, vel.size))
    for i, a in enumerate(scales):
        m = int(5 * a * FPS)
        u = np.arange(-m, m + 1) / FPS / a
        hat = (1 - u**2) * np.exp(-u**2 / 2)
        hat -= hat.mean()
        T[i] = np.convolve(np.pad(vel, m, "edge"), hat, "valid") / FPS / np.sqrt(a)

    E = (T**2).sum(axis=0) * da / a_max        # E(b) = 1/a_max * integral of T^2 da
    bends_up = T.mean(axis=0) < 0              # energy has no sign, so take it from T

    peaks = np.flatnonzero((E[1:-1] > E[:-2]) & (E[1:-1] >= E[2:]) & (E[1:-1] > min_energy)) + 1

    # keep starts of speeding up: speed bends up and is higher after than before
    h = int(1.2 * FPS)
    peaks = np.array([j for j in peaks if h <= j < vel.size - h
                      and bends_up[j] and vel[j + h] > vel[j - h]], dtype=int)

    kept = []
    for j in peaks[np.argsort(-E[peaks])]:     # strongest first
        if all(abs(j - k) > event_gap * FPS for k in kept):
            kept.append(j)
    kept = np.array(kept, dtype=int)
    return kept, E[kept]


def match_restarts(df, stops_df, wavelet_res, lap, match_s=2.0, late_s=3.0):
    """One row per rider and queue: restart time t (s) and position x (m)."""
    FPS = CRB_Config.sampling_freq
    last_seen = df.groupby("Vehicle_ID")["Frame_ID"].max()
    pos = df.set_index(["Vehicle_ID", "Frame_ID"])["Lane_Y_Outer"]
    lat = df.set_index(["Vehicle_ID", "Frame_ID"])["Polar_Y"]
    rows = []
    for qid, q_df in stops_df.groupby("queue"):
        x0 = q_df["pos_m"].iloc[0]
        for bid, end in q_df.groupby("Vehicle_ID")["end_frame"].max().items():
            if last_seen[bid] - end < FPS:
                continue                                   # never seen leaving
            ev = wavelet_res[(wavelet_res["Vehicle_ID"] == bid)
                             & ((wavelet_res["Frame_ID"] - end).abs() < match_s * FPS)]
            if ev.empty:
                continue
            best = ev.loc[ev["Wavelet_Strength"].idxmax(), "Frame_ID"]
            x = x0 + (pos[(bid, end)] - x0 + lap / 2) % lap - lap / 2
            rows.append((qid, bid, best / FPS, x, lat[(bid, end)], end))
    R = pd.DataFrame(rows, columns=["queue", "Vehicle_ID", "t", "x", "y", "frame"])
    R["used"] = (R["t"] - R.groupby("queue")["t"].transform("median")).abs() < late_s
    return R


def queue_delay(x, t):
    """Restart delay per metre toward the tail (s/m): weighted median of pair slopes."""
    a, b = np.triu_indices(len(t), 1)
    d = x[b] - x[a]
    ok = np.abs(d) > 0.5
    if not ok.any():
        return np.nan
    slope, weight = -(t[b] - t[a])[ok] / d[ok], np.abs(d[ok])
    order = np.argsort(slope)
    total = np.cumsum(weight[order])
    return slope[order][np.searchsorted(total, total[-1] / 2)]


def clean_riders(R, stops_df, min_stop_s=0.5, max_offset_s=1.0, k=4.0, floor_s=1.0):
    """Mark unusable riders in every queue, by rules that ignore the sign of the delay."""
    FPS = CRB_Config.sampling_freq
    R = R.copy()
    s = stops_df.assign(stop_s=(stops_df["end_frame"] - stops_df["start_frame"]) / FPS)
    stop_s = s.groupby(["queue", "Vehicle_ID"])["stop_s"].sum()
    R["stop_s"] = [stop_s[(q, b)] for q, b in zip(R["queue"], R["Vehicle_ID"])]
    R["offset_s"] = R["t"] - R["frame"] / FPS              # event time minus last stopped frame
    R["reason"] = ""
    R.loc[~R["used"], "reason"] = "far from queue median"
    R.loc[R["used"] & (R["stop_s"] < min_stop_s), "reason"] = "short stop"
    R.loc[(R["reason"] == "") & (R["offset_s"].abs() > max_offset_s), "reason"] = "event far from stop end"
    for qid, g in R[R["reason"] == ""].groupby("queue"):
        if len(g) < 5:
            continue
        x, t = g["x"].to_numpy(), g["t"].to_numpy()
        res = t + queue_delay(x, t) * x                    # distance from a robust line, in seconds
        res = np.abs(res - np.median(res))
        limit = max(k * 1.48 * np.median(res), floor_s)
        R.loc[g.index[res > limit], "reason"] = "off the fitted line"
    R["used"] = R["reason"] == ""
    return R


def line_delay(x, t):
    """Least-squares slope of t = t0 - delay * x, through all riders (s/m)."""
    dx = x - x.mean()
    if (dx**2).sum() < 1e-9:
        return np.nan
    return -(dx * (t - t.mean())).sum() / (dx**2).sum()


def fit_queues(R, min_fit=5, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for qid, g in R[R["used"]].groupby("queue"):
        if len(g) < min_fit:
            continue
        x, t = g["x"].to_numpy(), g["t"].to_numpy()
        delay = line_delay(x, t)
        t0 = t.mean() + delay * x.mean()
        boot = [line_delay(x[i], t[i]) for i in rng.integers(len(t), size=(n_boot, len(t)))]
        lo, hi = np.nanquantile(boot, [0.05, 0.95])
        speed = 3.6 / delay if lo > 0 or hi < 0 else np.nan
        rows.append((qid, len(g), delay, lo, hi, speed, t0))
    return pd.DataFrame(rows, columns=["queue", "riders", "delay", "lo", "hi", "speed_kmh", "t0"])


# #############################################################################
# METHODS: figure
# #############################################################################
def video_waves(video_num):
    """Every fitted restart wave of one video, with the data needed to draw it."""
    video = next(v for v in CRB_Config.videos if v.endswith(f"_{video_num:04d}_D.MP4"))
    waves = []
    for part in CRB_Config.video_parts_X[video]:
        df = pd.read_csv(f"../data/crb_traj/{video}_{part}_LF_VisThreshold{polarX_max_threshold_deg}.txt")
        df["Cartesian_Y"] = -df["Cartesian_Y"]             # image coordinates: y points down
        df = df.sort_values(["Vehicle_ID", "Frame_ID"])
        df["v_Vel_smooth"] = df.groupby("Vehicle_ID")["v_Vel"].transform(smooth)

        found = []
        for bid, bik_df in df.groupby("Vehicle_ID"):
            kept, w = find_speed_up_events(bik_df["v_Vel_smooth"].to_numpy(), a_min=0.1, a_max=1.0)
            found.append(pd.DataFrame({"Vehicle_ID": bid, "Frame_ID": bik_df["Frame_ID"].to_numpy()[kept],
                                       "Wavelet_Strength": w}))
        wavelet_res = pd.concat(found, ignore_index=True)

        rows = [(q, *stop) for q, queue in enumerate(find_queues(df)) for stop in queue]
        if not rows:
            continue
        stops_df = pd.DataFrame(rows, columns=["queue", "Vehicle_ID", "start_frame", "end_frame", "pos_m"])
        R = match_restarts(df, stops_df, wavelet_res, LAP)
        R = clean_riders(R, stops_df)
        for _, fit in fit_queues(R).iterrows():
            in_queue = stops_df.loc[stops_df["queue"] == fit["queue"], "Vehicle_ID"].unique()
            waves.append({"part": part, "df": df, "bikes": in_queue, "R": R[R["queue"] == fit["queue"]], "fit": fit})
    return waves


def pick_wave(waves, panel):
    """The measurable backward wave closest to the target speed. Says which one, and warns if it is off."""
    waves = [w for w in waves if w["fit"]["speed_kmh"] > 0]
    if not waves:
        raise ValueError(f"Video {panel['video']}: no measurable backward wave")
    target = panel["target_kmh"]
    best = min(waves, key=lambda w: abs(w["fit"]["speed_kmh"] - target))
    if abs(best["fit"]["speed_kmh"] / target - 1) > TARGET_TOL:
        print(f"!!! WARNING, video {panel['video']}: wanted {target} km/h, closest wave is "
              f"{best['fit']['speed_kmh']:.1f} km/h. This may be a different queue.")
    return best


def snapshot(wave):
    """All cyclists near the queue at the moment the first one restarts."""
    FPS = CRB_Config.sampling_freq
    used = wave["R"][wave["R"]["used"]]
    df = wave["df"]
    S = df[df["Frame_ID"] == int(round(used["t"].min() * FPS))].copy()
    S["x"] = unwrap_near(S["Lane_Y_Outer"], used["x"].mean())
    S = S[S["x"].between(used["x"].min() - EDGE, used["x"].max() + EDGE)]
    S["standing"] = S["v_Vel_smooth"] < V_STOP
    return S


def outside_by(S, width):
    """How far the tracked position lies beyond the nearest lane edge (m). Zero or less is inside the lane."""
    return np.maximum(S["Polar_Y"] - R_OUTER, (R_OUTER - width) - S["Polar_Y"])


def queue_for_figure(wave, width):
    """Positions and restart times of every standing cyclist, whether or not they are in the wave fit.

    Cyclists whose tracked position is more than EDGE_TOL outside the lane are returned separately and not drawn.

    Cyclists without a detected wavelet event get the end of their stop plus the usual offset between
    the two in this queue. The figure shows the moment of the first restart among all of them.
    """
    FPS = CRB_Config.sampling_freq
    S, df = snapshot(wave), wave["df"]
    event = wave["R"].set_index("Vehicle_ID")["t"]
    now = S["Frame_ID"].iloc[0]
    stop_end = {}
    for bid in S.loc[S["standing"], "Vehicle_ID"]:
        g = df[(df["Vehicle_ID"] == bid) & (df["Frame_ID"] >= now)]
        moving = g.loc[g["v_Vel_smooth"] >= V_STOP, "Frame_ID"]
        if len(moving):                                    # otherwise never seen leaving
            stop_end[bid] = (moving.iloc[0] - 1) / FPS
    stop_end = pd.Series(stop_end)
    offset = (event - stop_end).median()                   # speeding up starts before the stop speed is exceeded
    restart = event.reindex(stop_end.index).fillna(stop_end + offset)
    in_lane = S.loc[outside_by(S, width) <= EDGE_TOL, "Vehicle_ID"]
    t0 = restart[restart.index.isin(in_lane)].min()        # first restart among the cyclists that are drawn

    F = df[df["Frame_ID"] == int(round(t0 * FPS))].copy()
    F["x"] = unwrap_near(F["Lane_Y_Outer"], S["x"].mean())
    F = F[F["x"].between(S["x"].min() - EDGE, S["x"].max() + EDGE)]
    F["standing"] = F["v_Vel_smooth"] < V_STOP
    F["restart_s"] = F["Vehicle_ID"].map(restart - t0)
    F["estimated"] = F["Vehicle_ID"].isin(restart.index.difference(event.index))
    F["in_fit"] = F["Vehicle_ID"].isin(wave["R"].loc[wave["R"]["used"], "Vehicle_ID"])
    F["outside_m"] = outside_by(F, width)
    return F[F["outside_m"] <= EDGE_TOL], F[F["outside_m"] > EDGE_TOL], t0, offset


def layout(S):
    """How the standing cyclists are arranged across and along the lane."""
    S = S[S["standing"]].sort_values("x", ascending=False)
    x, y = S["x"].to_numpy(), S["Polar_Y"].to_numpy()
    length = x.max() - x.min()
    row = np.ones(len(x))                                  # place in the longest line of cyclists behind each other
    for i in range(len(x)):
        behind = (x[:i] - x[i] > BEHIND_GAP) & (np.abs(y[:i] - y[i]) < BEHIND_LAT)
        if behind.any():
            row[i] = row[:i][behind].max() + 1
    return {"cyclists": len(x), "length_m": length,
            "lateral_sd_m": y.std(ddof=1),                 # sideways spread
            "per_m": (len(x) - 1) / length,                # cyclists per metre of queue
            "successive_per_m": (row.max() - 1) / length}  # cyclists directly behind one another, per metre of queue


def permutation_p(a, b):
    """Share of all regroupings of the queues with a difference in means at least this large."""
    v = np.r_[a, b]
    diffs = []
    for i in combinations(range(len(v)), len(a)):
        inside = np.isin(np.arange(len(v)), i)
        diffs.append(abs(v[inside].mean() - v[~inside].mean()))
    return np.mean(np.array(diffs) >= abs(np.mean(a) - np.mean(b)) - 1e-9)


def draw_lane(ax, width):
    phi = np.linspace(0, 2 * np.pi, 1000)
    lane = np.r_[np.column_stack([np.cos(phi), np.sin(phi)]) * R_OUTER,
                 np.column_stack([np.cos(phi), np.sin(phi)])[::-1] * (R_OUTER - width)]
    ax.fill(*lane.T, color='0.95', lw=0, zorder=0)
    for r in (R_OUTER, R_OUTER - width):
        ax.plot(r * np.cos(phi), r * np.sin(phi), color='0.45', lw=1, ls='--', zorder=1)


def draw_cyclist(ax, c, turn, norm, cmap):
    """A bicycle-sized box at the tracked position, pointing along the lane."""
    heading = np.arctan2(c["Cartesian_Y"], c["Cartesian_X"]) + turn * np.pi / 2
    length, width = c["v_Length"], c["v_Width"]
    timed = np.isfinite(c["restart_s"])
    face = cmap(norm(c["restart_s"])) if timed else 'white'
    box = FancyBboxPatch((-length / 2, -width / 2), length, width, boxstyle="round,pad=0,rounding_size=0.3",
                         fc=face, ec='black' if timed else '0.6', lw=0.8, alpha=0.9, zorder=3 if timed else 2)
    box.set_transform(Affine2D().rotate(heading).translate(c["Cartesian_X"], c["Cartesian_Y"]) + ax.transData)
    ax.add_patch(box)


def riding_turn(df):
    """+1 if cyclists ride counter-clockwise in Cartesian coordinates, -1 if clockwise."""
    g = df[df["Vehicle_ID"] == df["Vehicle_ID"].iloc[0]]
    phi = np.unwrap(np.arctan2(g["Cartesian_Y"], g["Cartesian_X"]))
    return np.sign(phi[-1] - phi[0])


# #############################################################################
# MAIN
# #############################################################################
# 1. layout of every queue in the pooled restart fit
rows, drawn = [], {}
for name, cfg in LANE_CONFIGS.items():
    for video in cfg['videos']:
        num = int(video.split("_")[-2])
        waves = video_waves(num)
        for w in waves:
            rows.append({"width": cfg["width"], "video": num, "part": w["part"], "queue": int(w["fit"]["queue"]),
                         **layout(snapshot(w)), "delay_s_per_m": w["fit"]["delay"]})
        for panel in PANELS:
            if panel["video"] == num:
                drawn[num] = pick_wave(waves, panel)
table = pd.DataFrame(rows)
print(table.round(2).to_string(index=False))
print("\nMean per queue, by lane width (p: exact permutation test over queues)")
for col in ("lateral_sd_m", "per_m", "successive_per_m"):
    groups = [table.loc[table["width"] == cfg["width"], col].to_numpy() for cfg in LANE_CONFIGS.values()]
    print(f"  {col:17s} narrow {groups[0].mean():.2f}   wide {groups[1].mean():.2f}   p = {permutation_p(*groups):.2f}")

# 2. positions of the chosen queues
found = [queue_for_figure(drawn[p["video"]], p["width"]) for p in PANELS]
shots = [f[0] for f in found]
norm = Normalize(vmin=0, vmax=np.ceil(max(s["restart_s"].max() for s in shots)))
cmap = plt.get_cmap(CMAP)
span = [max(np.ptp(s[c]) for s in shots) + 2 * PAD for c in ("Cartesian_X", "Cartesian_Y")]
fig, axes = plt.subplots(1, len(PANELS), figsize=(FIG_W, FIG_H))
fig.subplots_adjust(left=0.075, right=0.885, top=0.80, bottom=0.255, wspace=0.24)
for ax, (S, removed, t0, offset), panel, letter in zip(axes, found, PANELS, 'abcdef'):
    wave = drawn[panel["video"]]
    draw_lane(ax, panel["width"])
    turn = riding_turn(wave["df"])
    for _, c in S.iterrows():
        draw_cyclist(ax, c, turn, norm, cmap)
    mid = [(S[c].min() + S[c].max()) / 2 for c in ("Cartesian_X", "Cartesian_Y")]
    ax.set_xlim(mid[0] - span[0] / 2, mid[0] + span[0] / 2)
    ax.set_ylim(mid[1] - span[1] / 2, mid[1] + span[1] / 2)
    ax.set_aspect('equal')
    # riding direction, drawn inside the ring next to the queue
    phi0 = np.arctan2(mid[1], mid[0])
    phi = phi0 + turn * np.linspace(-0.1, 0.1, 30)
    r = R_OUTER - 3.75 - 0.9
    ax.plot(r * np.cos(phi), r * np.sin(phi), color='black', lw=1.5)
    ax.annotate('', xy=(r * np.cos(phi[-1] + turn * 0.03), r * np.sin(phi[-1] + turn * 0.03)),
                xytext=(r * np.cos(phi[-1]), r * np.sin(phi[-1])), arrowprops=dict(arrowstyle='-|>', color='black', lw=1.5))
    ax.set_title(f"({letter}) Video {panel['video']}", fontsize=FS_TITLE)
    ax.set_xlabel('Cartesian X [m]', fontsize=FS_LABEL)
    ax.xaxis.set_major_locator(MultipleLocator(4))
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.tick_params(labelsize=FS_TICK)
    timed, est = S[S["restart_s"].notna()], S[S["estimated"]]
    print(f"Video {panel['video']}, {wave['part']}, queue {wave['fit']['queue']:.0f}: positions at {t0:.2f} s, "
          f"{len(timed)} standing cyclists ({timed['in_fit'].sum()} in the fit), last restart after {timed['restart_s'].max():.2f} s")
    if len(est):
        print(f"  no wavelet event, time from the end of the stop {offset:+.2f} s: "
              + ", ".join(f"{b} at {v:.2f} s" for b, v in zip(est["Vehicle_ID"], est["restart_s"])))
    for _, c in removed.iterrows():
        print(f"  not drawn, outside the lane: {c['Vehicle_ID']}, {c['outside_m']:.2f} m beyond the "
              f"{'outer' if c['Polar_Y'] > R_OUTER else 'inner'} edge, {'standing' if c['standing'] else 'moving'}, "
              f"{'IN THE FIT' if c['in_fit'] else 'not in the fit'}, restart at {c['restart_s']:.2f} s")
    if (S["standing"] & S["restart_s"].isna()).any():
        print("  !!! standing cyclists without a restart time are drawn white")
axes[0].set_ylabel('Cartesian Y [m]', fontsize=FS_LABEL)

fig.canvas.draw()
# lane width above the panels it applies to
for width in dict.fromkeys(p['width'] for p in PANELS):
    group = [ax.get_position() for ax, p in zip(axes, PANELS) if p['width'] == width]
    left, right, top = group[0].x0, group[-1].x1, group[0].y1
    fig.text((left + right) / 2, top + 0.135, f"Lane Width = {width:g} m", ha='center', fontsize=FS_TITLE, fontweight='bold')
    fig.add_artist(Line2D([left, right], [top + 0.115, top + 0.115], color='black', lw=0.8))

box = axes[-1].get_position()
cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=fig.add_axes([0.905, box.y0, 0.016, box.height]))
cbar.set_label('Time After First Restart [s]', fontsize=FS_LABEL)
cbar.ax.tick_params(labelsize=FS_TICK)
handles = [Patch(fc=cmap(0.4), ec='black', label='Standing cyclist'),
           Patch(fc='white', ec='0.6', label='Moving cyclist'),
           Line2D([], [], color='black', lw=1.5, marker='>', markevery=[1], label='Riding direction'),
           Line2D([], [], color='0.45', lw=1, ls='--', label='Lane edge')]
fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=FS_LEGEND, frameon=False, columnspacing=1.4)

os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(f"{OUT_DIR}/{OUT_NAME}.pdf")                   # no bbox_inches='tight': it would change the width
fig.savefig(f"{OUT_DIR}/{OUT_NAME}.png", dpi=300)
plt.show()
