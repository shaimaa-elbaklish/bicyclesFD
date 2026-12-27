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
import warnings
warnings.simplefilter('ignore', RuntimeWarning) # Ignore all RuntimeWarnings
warnings.simplefilter('ignore', UserWarning) # Ignore all UserWarning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
WAVES = ['restart', 'stop']                                # which pooled fits to run
polarX_max_threshold_deg = 60
LAP = 2 * np.pi * CRB_Config.circle_outer_radius
QUEUE_GAP, MIN_QUEUE = 5.0, 3
MIN_FIT = 5                                                # riders needed for a queue to enter the pool
N_BOOT = 10000

# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE   = 13   # subplot titles
FS_LABEL   = 12   # axis labels
FS_ANNOT   = 12   # annotations
FS_TICK    = 10   # axis tick labels
FS_LEGEND  = 10   # legend entries

FIG_W, FIG_H = 210 / 25.4, 3.9                             # A4 page width, in inches
OUT_DIR = '../figures'
plt.rcParams['pdf.fonttype'] = 42                          # keep text as text in the PDF

# #############################################################################
# METHODS: wave detection (as in restart_waves_mine.py and stop_waves_mine.py)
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


def find_stop_events(bik_vel, a_min=0.2, a_max=1.0, da=0.1,
                     min_energy=0.1, event_gap=0.5):
    """Row positions where a rider ends braking, and their wavelet energy."""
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

    # keep ends of braking: speed bends up (it levels off) and is lower after than before
    h = int(1.2 * FPS)
    peaks = np.array([j for j in peaks if h <= j < vel.size - h
                      and bends_up[j] and vel[j + h] < vel[j - h]], dtype=int)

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


def match_stops(df, stops_df, wavelet_res, lap, match_s=2.0, late_s=None):
    """One row per rider and queue: stop time t (s) and position x (m)."""
    FPS = CRB_Config.sampling_freq
    first_seen = df.groupby("Vehicle_ID")["Frame_ID"].min()
    pos = df.set_index(["Vehicle_ID", "Frame_ID"])["Lane_Y_Outer"]
    lat = df.set_index(["Vehicle_ID", "Frame_ID"])["Polar_Y"]
    rows = []
    for qid, q_df in stops_df.groupby("queue"):
        x0 = q_df["pos_m"].iloc[0]
        for bid, start in q_df.groupby("Vehicle_ID")["start_frame"].min().items():
            if start - first_seen[bid] < FPS:
                continue                                   # never seen arriving
            ev = wavelet_res[(wavelet_res["Vehicle_ID"] == bid)
                             & ((wavelet_res["Frame_ID"] - start).abs() < match_s * FPS)]
            if ev.empty:
                continue
            best = ev.loc[ev["Wavelet_Strength"].idxmax(), "Frame_ID"]
            x = x0 + (pos[(bid, start)] - x0 + lap / 2) % lap - lap / 2
            rows.append((qid, bid, best / FPS, x, lat[(bid, start)], start))
    R = pd.DataFrame(rows, columns=["queue", "Vehicle_ID", "t", "x", "y", "frame"])
    # Riders can join a queue over many seconds, so late ones are kept unless late_s is set.
    R["used"] = True
    if late_s is not None:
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


# #############################################################################
# METHODS: pooled fit
# #############################################################################
def collect_riders(videos, wave):
    """Event time and position of every usable rider in every queue of these videos."""
    find_events, match = {"restart": (find_speed_up_events, match_restarts),
                          "stop": (find_stop_events, match_stops)}[wave]
    pool = []
    for video in videos:
        for part in CRB_Config.video_parts_X[video]:
            df = pd.read_csv(f"../data/crb_traj/{video}_{part}_LF_VisThreshold{polarX_max_threshold_deg}.txt")
            df = df.sort_values(["Vehicle_ID", "Frame_ID"])
            df["v_Vel_smooth"] = df.groupby("Vehicle_ID")["v_Vel"].transform(smooth)

            found = []
            for bid, bik_df in df.groupby("Vehicle_ID"):
                kept, w = find_events(bik_df["v_Vel_smooth"].to_numpy(), a_min=0.1, a_max=1.0)
                found.append(pd.DataFrame({"Vehicle_ID": bid, "Frame_ID": bik_df["Frame_ID"].to_numpy()[kept],
                                           "Wavelet_Strength": w}))
            wavelet_res = pd.concat(found, ignore_index=True)

            rows = [(q, *stop) for q, queue in enumerate(find_queues(df)) for stop in queue]
            if not rows:
                continue
            stops_df = pd.DataFrame(rows, columns=["queue", "Vehicle_ID", "start_frame", "end_frame", "pos_m"])
            R = match(df, stops_df, wavelet_res, LAP)
            if wave == "restart":
                R = clean_riders(R, stops_df)
            R = R[R["used"]].copy()
            R["video"] = int(video.split("_")[-2])
            R["queue"] = [f"{R_video}_{part}_q{q}" for R_video, q in zip(R["video"], R["queue"])]
            pool.append(R[["video", "queue", "Vehicle_ID", "t", "x"]])
    pool = pd.concat(pool, ignore_index=True)
    # Queues are chosen by size only. Dropping queues whose own speed is not measurable
    # would remove the shortest delays and make the pooled wave too slow.
    pool = pool[pool.groupby("queue")["t"].transform("size") >= MIN_FIT].copy()
    pool[["t", "x"]] = pool[["t", "x"]].astype(float)
    # each queue has its own start time: centre it on its own mean
    pool["dx"] = pool["x"] - pool.groupby("queue")["x"].transform("mean")
    pool["dt"] = pool["t"] - pool.groupby("queue")["t"].transform("mean")
    return pool


def queue_sums(pool):
    """One row per queue. The pooled delay is -sum(Sxt) / sum(Sxx)."""
    g = pool.assign(Sxx=pool["dx"]**2, Sxt=pool["dx"] * pool["dt"]).groupby("queue", sort=False)
    Q = g.agg(video=("video", "first"), riders=("t", "size"), Sxx=("Sxx", "sum"), Sxt=("Sxt", "sum"))
    Q["delay"] = -Q["Sxt"] / Q["Sxx"]                      # the queue's own delay (s/m)
    Q["weight"] = Q["Sxx"] / Q["Sxx"].sum()                # its share of the pooled delay
    Q["delay_without"] = -(Q["Sxt"].sum() - Q["Sxt"]) / (Q["Sxx"].sum() - Q["Sxx"])
    return Q


def pooled_delay(Q):
    return -Q["Sxt"].sum() / Q["Sxx"].sum()


def boot_delays(Q, rng):
    """Pooled delay when whole queues are drawn again with replacement."""
    i = rng.integers(len(Q), size=(N_BOOT, len(Q)))
    return -Q["Sxt"].to_numpy()[i].sum(axis=1) / Q["Sxx"].to_numpy()[i].sum(axis=1)


def kmh(delay):
    """Backward wave speed. A delay of zero or less means there is no upper limit."""
    return 3.6 / delay if delay > 0 else np.inf


def plot_pools(res, wave):
    """Delay against distance for all riders, each queue centred on its own mean."""
    fig, axes = plt.subplots(1, len(res), figsize=(FIG_W, FIG_H), sharex=True, sharey=True, constrained_layout=True)
    x_max = max(r["pool"]["dx"].abs().max() for r in res.values()) * 1.05
    t_max = max(r["pool"]["dt"].abs().max() for r in res.values()) * 1.05
    for ax, (name, r) in zip(axes, res.items()):
        back = np.linspace(-x_max, x_max, 200)             # distance toward the tail
        ax.fill_between(back, np.minimum(r["lo"] * back, r["hi"] * back), np.maximum(r["lo"] * back, r["hi"] * back),
                        color="0.85", lw=0, label="90% interval")
        ax.scatter(-r["pool"]["dx"], r["pool"]["dt"], s=16, c="tab:blue", alpha=0.6, lw=0, label="Rider")
        ax.plot(back, r["delay"] * back, c="black", lw=2.5, label="Pooled fit")
        ax.set_xlim(-x_max, x_max)
        ax.set_ylim(-t_max, t_max * 1.25)
        hi = f"{kmh(r['lo']):.1f}" if r["lo"] > 0 else "no limit"
        ax.text(0.04, 0.96, f"$w$ = {kmh(r['delay']):.1f} km/h ({kmh(r['hi']):.1f} to {hi})",
                transform=ax.transAxes, va="top", fontsize=FS_ANNOT)
        ax.set_title(name, fontsize=FS_TITLE)
        ax.set_xlabel("Distance Toward Tail [m]", fontsize=FS_LABEL)
        ax.tick_params(labelsize=FS_TICK)
    axes[0].set_ylabel(f"{wave.capitalize()} Time (Queue Mean = 0) [s]", fontsize=FS_LABEL)
    axes[-1].legend(loc="lower right", fontsize=FS_LEGEND)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_DIR}/pooled_{wave}.{ext}", dpi=300)
    plt.show()


# #############################################################################
# MAIN
# #############################################################################
for wave in WAVES:
    print(f"\n=== Pooled {wave} wave per lane width ===")
    rng = np.random.default_rng(seed_value)
    res = {}
    for name, cfg in LANE_CONFIGS.items():
        pool = collect_riders(cfg["videos"], wave)
        Q = queue_sums(pool)
        boot = boot_delays(Q, rng)
        lo, hi = np.quantile(boot, [0.05, 0.95])
        res[name] = {"pool": pool, "Q": Q, "delay": pooled_delay(Q), "lo": lo, "hi": hi, "boot": boot}

        without = Q["delay_without"].map(kmh)
        print(f"\n{name}: {len(Q)} queues, {len(pool)} riders, {Q['video'].nunique()} videos")
        print(f"  delay = {pooled_delay(Q):.3f} s/m (90% interval {lo:.3f} to {hi:.3f})")
        print(f"  speed = {kmh(pooled_delay(Q)):.1f} km/h (90% interval {kmh(hi):.1f} to {kmh(lo):.1f})")
        print(f"  leaving out one queue: {without.min():.1f} km/h (without {without.idxmin()}) "
              f"to {without.max():.1f} km/h (without {without.idxmax()})")
        # print(Q[["riders", "delay", "weight"]].round(3).to_string())

    # narrow, wide = res.values()
    # diff = narrow["boot"] - wide["boot"]
    # lo, hi = np.quantile(diff, [0.05, 0.95])
    # print(f"\nDelay difference, narrow minus wide: {narrow['delay'] - wide['delay']:.3f} s/m "
    #       f"(90% interval {lo:.3f} to {hi:.3f}), "
    #       f"{'clear' if lo > 0 or hi < 0 else 'not clear'} at the 90% level")
    # plot_pools(res, wave)
