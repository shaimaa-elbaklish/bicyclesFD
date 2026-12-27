"""
Quantifying Bicycle Flow Efficiency: Inference of the Fundamental Diagram from Experimental Observations
-------------------------------------------
Authors:        Shaimaa K. El-Baklish, Ying-Chuan Ni, Kevin Riehl, Anastasios Kouvelas, Michail A. Makridis
Organization:   ETH Zürich, Switzerland, IVT - Institute for Transportation Planning and Systems
Development:    2026
Submitted to:   JOURNAL
-------------------------------------------
"""

# #############################################################################
# IMPORTS
# #############################################################################
import os
import random
import warnings
warnings.simplefilter('ignore', RuntimeWarning) # Ignore all RuntimeWarnings
warnings.simplefilter('ignore', UserWarning) # Ignore all UserWarning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from _constants import CRB_Config

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# One panel per entry. target_kmh picks the measurable wave with the closest speed.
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
FIG_W, FIG_H = 210 / 25.4, 3.9                             # A4 page width, in inches
PAD_BEFORE, PAD_AFTER = 3.0, 4.0                        # time shown around the restart points (s)
PAD_BELOW, PAD_ABOVE = 5.0, 3.0                        # position shown around the restart points (m)
W_LABEL_Y, W_LABEL_VA = 0.04, 'bottom'                      # height of the wave speed label in the panel
SPEED_MAX = 5                                              # top of the colour scale (m/s), same in all panels
WAVE_COLOR, MARKER = 'black', '^'
OUT_DIR = '../figures'
OUT_NAME = 'tsd_restart_waves'

plt.rcParams['pdf.fonttype'] = 42                          # keep text as text in the PDF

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


def window(wave):
    """Time and position range of the points used in the fit."""
    g = wave["R"][wave["R"]["used"]]
    return g["t"].min(), g["t"].max(), g["x"].min(), g["x"].max()


def draw_panel(ax, wave, t_span, x_span, norm, cmap):
    FPS = CRB_Config.sampling_freq
    t_lo, t_hi, x_lo, x_hi = window(wave)
    # the same spans in every panel, so that the slopes of the waves can be compared by eye
    t_min = t_lo - PAD_BEFORE - (t_span - (t_hi - t_lo + PAD_BEFORE + PAD_AFTER)) / 2
    x_mid = (x_lo - PAD_BELOW + x_hi + PAD_ABOVE) / 2

    df = wave["df"]
    df = df[(df["Frame_ID"] >= (t_min - 1) * FPS) & (df["Frame_ID"] <= (t_min + t_span + 1) * FPS)]
    for bid, g in df.groupby("Vehicle_ID"):
        t = g["Frame_ID"].to_numpy() / FPS
        x = unwrap_near(g["Lane_Y_Outer"].to_numpy(), x_mid)
        v = g["v_Vel_smooth"].to_numpy()
        points = np.column_stack((t, x)).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        valid = np.abs(np.diff(x)) < LAP / 2               # remove wrapping segments
        if bid in wave["bikes"]:
            lc = LineCollection(segments[valid], cmap=cmap, norm=norm, linewidths=1.5, zorder=2)
            lc.set_array(((v[:-1] + v[1:]) / 2)[valid])
        else:
            lc = LineCollection(segments[valid], colors='gray', linewidths=0.8, alpha=0.6, zorder=1)
        ax.add_collection(lc)

    R, fit = wave["R"], wave["fit"]
    used, out = R[R["used"]], R[~R["used"]]
    # riders left out of the fit: marked on their own trajectory, at the time of the event
    out_x = [np.interp(r["t"], g["Frame_ID"] / FPS, unwrap_near(g["Lane_Y_Outer"].to_numpy(), x_mid))
             for _, r in out.iterrows() for g in [df[df["Vehicle_ID"] == r["Vehicle_ID"]]]]
    ax.scatter(out["t"], out_x, marker=MARKER, s=36, c='lightgray', edgecolors='black', linewidths=0.8, zorder=5)
    ax.scatter(used["t"], used["x"], marker=MARKER, s=42, c=WAVE_COLOR, edgecolors='white', linewidths=0.8, zorder=6)
    x = np.array([x_lo - 0.8, x_hi + 0.8])
    ax.plot(fit["t0"] - fit["delay"] * x, x, color=WAVE_COLOR, lw=2.2, zorder=4,
            path_effects=[pe.Stroke(linewidth=4.2, foreground='white'), pe.Normal()])
    ax.text(0.96, W_LABEL_Y, f"$w$ = {fit['speed_kmh']:.1f} km/h", transform=ax.transAxes, ha='right', va=W_LABEL_VA, fontsize=FS_ANNOT,
            bbox=dict(fc='white', ec='none', alpha=0.85, pad=2), zorder=7)

    ax.set_xlim(t_min, t_min + t_span)
    ax.set_ylim(x_mid - x_span / 2, x_mid + x_span / 2)
    ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    ticks = MaxNLocator(6, integer=True).tick_values(*ax.get_ylim())
    ax.set_yticks([y for y in ticks if 0 <= y <= LAP and ax.get_ylim()[0] <= y <= ax.get_ylim()[1]])
    ax.tick_params(labelsize=FS_TICK)
    return len(out)


# #############################################################################
# MAIN
# #############################################################################
waves = []
for panel in PANELS:
    wave = pick_wave(video_waves(panel['video']), panel)
    fit = wave["fit"]
    t = wave["R"].loc[wave["R"]["used"], "t"]
    slowest, fastest = 3.6 / fit["hi"], 3.6 / fit["lo"]    # 90% interval, for the caption
    print(f"Video {panel['video']}, {wave['part']}, queue {fit['queue']:.0f}, {t.min():.0f}-{t.max():.0f} s: "
          f"w = {fit['speed_kmh']:.1f} km/h (90% interval {slowest:.1f} to {fastest:.1f}), {fit['riders']:.0f} riders")
    waves.append(wave)

spans = np.array([window(w) for w in waves])
t_span = (spans[:, 1] - spans[:, 0]).max() + PAD_BEFORE + PAD_AFTER
x_span = (spans[:, 3] - spans[:, 2]).max() + PAD_BELOW + PAD_ABOVE

norm, cmap = Normalize(vmin=0, vmax=SPEED_MAX), plt.get_cmap('jet_r')
fig, axes = plt.subplots(1, len(PANELS), figsize=(FIG_W, FIG_H))
fig.subplots_adjust(left=0.075, right=0.885, top=0.80, bottom=0.255, wspace=0.24)
n_out = 0
for ax, wave, panel, letter in zip(axes, waves, PANELS, 'abcdef'):
    n_out += draw_panel(ax, wave, t_span, x_span, norm, cmap)
    ax.set_title(f"({letter}) Video {panel['video']}", fontsize=FS_TITLE)
    ax.set_xlabel('Time [s]', fontsize=FS_LABEL)
axes[0].set_ylabel('Longitudinal Position [m]', fontsize=FS_LABEL)

# lane width above the panels it applies to
for width in dict.fromkeys(p['width'] for p in PANELS):
    group = [ax.get_position() for ax, p in zip(axes, PANELS) if p['width'] == width]
    left, right = group[0].x0, group[-1].x1
    fig.text((left + right) / 2, 0.925, f"Lane Width = {width:g} m", ha='center', fontsize=FS_TITLE, fontweight='bold')
    fig.add_artist(Line2D([left, right], [0.905, 0.905], color='black', lw=0.8))

box = axes[-1].get_position()
cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=fig.add_axes([0.905, box.y0, 0.016, box.height]), extend='max')
cbar.set_label('Speed [m/s]', fontsize=FS_LABEL)
cbar.ax.tick_params(labelsize=FS_TICK)

handles = [Line2D([], [], marker=MARKER, ls='', color=WAVE_COLOR, mec='white', ms=8, label='Rider restarts'),
           Line2D([], [], color=WAVE_COLOR, lw=2.2, label='Fitted restart wave'),
           Line2D([], [], color='gray', lw=1, alpha=0.8, label='Riders outside the queue')]
if n_out:
    handles.insert(1, Line2D([], [], marker=MARKER, ls='', color='lightgray', mec='black', ms=7, label='Not used in the fit'))
fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=FS_LEGEND, frameon=False,
           handletextpad=0.5, columnspacing=1.4)

os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(f"{OUT_DIR}/{OUT_NAME}.pdf")                 # no bbox_inches='tight': it would change the width
fig.savefig(f"{OUT_DIR}/{OUT_NAME}.png", dpi=300)
plt.show()
