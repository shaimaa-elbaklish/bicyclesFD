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
import gc
import sys
import random
import warnings
warnings.simplefilter('ignore', RuntimeWarning) # Ignore all RuntimeWarnings
warnings.simplefilter('ignore', UserWarning) # Ignore all UserWarning

import numpy as np
import lmfit as lm
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import savgol_filter
from outliers import smirnov_grubbs as grubbs
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

from _logger import Logger
from _constants import CRB_Config
from tools_data import compute_lane_coordinates
from tools_data import determine_leader
from tools_data import define_neighbourhood
from tools_bfd import compute_bfd_pseudo_states
from tools_bfd import aggregate_fd
from tools_fd_calibration import calibrate_fd
from tools_fd_calibration import _branch_split_kappa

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

# Neighborhood Parameters:
K_max       = 1      # Maximum number of neighbors
R_y         = 1.0    # Elliptical Radius in lateral direction  (m)
R_x_deg_min = 60     # Elliptical Radius in longitudinal direction (deg)

# Leader-Follower Pair Parameters:
polarY_threshold         = 0.5    # Half width in lateral direction  (m)
polarX_max_threshold_deg = 60     # Visibility range in longitudinal direction (deg)

# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
MAX_DENSITY   = 400

# Logger
log = None # Logger("19-05-2026", "CRB_FD_Neighboorhood_VisibilitySensitivity")

# #############################################################################
# METHODS
# #############################################################################
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None


def savgol_deriv(s, window, polyorder, delta, deriv=1):
    """Savitzky-Golay derivative; returns NaN if segment too short."""
    s = s.astype(float)
    if len(s) < window:
        return pd.Series(np.nan, index=s.index)
    return pd.Series(
        savgol_filter(s.values, window, polyorder, deriv=deriv, delta=delta),
        index=s.index
    )


def get_continuous_segments(df_single, dt=0.04, min_len=1):
    """
    Split a single cyclist's trajectory into continuous time segments
    (Global_Time increments by ~dt with no gaps).

    Returns a list of (segment_id, segment_df) sorted by length descending,
    keeping only segments with at least `min_len` frames.
    """
    df_single = df_single.sort_values('Global_Time').reset_index(drop=True)
    gaps = (df_single['Global_Time'].diff() - dt).abs() > dt * 0.5
    seg_id = gaps.cumsum()

    segments = []
    for sid, idx in seg_id.groupby(seg_id).groups.items():
        seg = df_single.loc[idx].copy()
        if len(seg) >= min_len:
            segments.append((sid, seg))

    # sort by length descending
    segments.sort(key=lambda x: len(x[1]), reverse=True)
    return segments


def longest_segment(df_single, dt=0.04):
    """Longest continuous segment (your original behavior)."""
    segs = get_continuous_segments(df_single, dt=dt)
    return segs[0][1] if segs else df_single.iloc[0:0]


def most_congested_segment(df_single, dt=0.04, min_duration=2.0,
                           criterion='density'):
    """
    Among continuous segments lasting at least `min_duration` seconds,
    return the one with the highest mean density (or lowest mean speed).

    criterion : 'density'  -> max mean Density
                'speed'    -> min mean Speed
                'combined' -> max mean (Density / Speed)  [congestion index]
    """
    min_len = int(round(min_duration / dt))
    segs = get_continuous_segments(df_single, dt=dt, min_len=min_len)
    if not segs:
        return df_single.iloc[0:0]

    def score(seg):
        if criterion == 'density':
            return seg['Density'].mean()
        elif criterion == 'speed':
            return -seg['Speed'].mean()          # lower speed = more congested
        elif criterion == 'combined':
            # density/speed ratio; guard against divide-by-zero
            return (seg['Density'] / seg['Speed'].clip(lower=1e-3)).mean()
        else:
            raise ValueError(criterion)

    best = max(segs, key=lambda x: score(x[1]))
    return best[1]


def binned_stats(df_lane, max_density, delta, col, min_count):
    """Per-density-bin mean/std/count/IQR for `col`."""
    d = df_lane.copy()
    bins = np.arange(0, max_density + delta, delta)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    d['Density_Bin'] = (
        np.asarray(
            pd.cut(d['Density'], bins=bins, labels=bin_centers)
        ).astype(float)
    )
    stats = (
        d.groupby('Density_Bin')[col]
         .agg(mean='mean', std='std', count='count', median='median',
              q25=lambda x: x.quantile(0.25),
              q75=lambda x: x.quantile(0.75))
         .reset_index()
    )
    return stats[stats['count'] >= min_count]

# #############################################################################
# MAIN: Compute Pseudo-States for Leader-Follower Pair
# #############################################################################
pfd_df_all = None
for video in CRB_Config.videos:
    print(f"... Processing video {video}.")
    counter = 0
    for part in CRB_Config.video_parts_X[video]:
        if log is not None:
            log.section(f'=== VIDEO/PART = {video}_{part} ===')
        
        traj_filename = f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}.txt"
        df = pd.read_csv(traj_filename)
        
            
        # ── NEW: compute and clip acceleration ────────────────────────────
        POLYORDER = 3

        df = df.sort_values(['Vehicle_ID', 'Frame_ID']).reset_index(drop=True)
        df['v_Accel'] = (
            df.groupby(by='Vehicle_ID')['Lane_Y']
            .transform(lambda g: savgol_deriv(g, 41, POLYORDER, 1/CRB_Config.sampling_freq, deriv=2))
        )
        df['v_Accel'] = df['v_Accel'].clip(lower=-3.5, upper=3.5)
        df['v_Accel'] = (df.groupby('Vehicle_ID')['v_Accel']
                            .transform(lambda x: x.rolling(
                                window=11, center=False, min_periods=1
                            ).mean()))
        
        df['Polar_Y_dot'] = (
            df.groupby(by='Vehicle_ID')['Polar_Y']
            .transform(lambda g: savgol_deriv(g, 21, POLYORDER, 1/CRB_Config.sampling_freq, deriv=1))
        )
        df['Polar_Y_dot'] = df['Polar_Y_dot'].clip(lower=-1.5, upper=1.5)
        df['Polar_Y_dot'] = (df.groupby('Vehicle_ID')['Polar_Y_dot']
                            .transform(lambda x: x.rolling(
                                window=11, center=False, min_periods=1
                            ).mean()))
        # ── END NEW ───────────────────────────────────────────────────────
        
        pfd_df = compute_bfd_pseudo_states(
            df, lane_width=CRB_Config.video_lane_widths[video], 
            config=CRB_Config, log=log,
        )
        pfd_df["Video"] = video
        pfd_df["Video_Part"] = part
        
        pfd_df = pfd_df.merge(
            df[['Global_Time', 'Vehicle_ID', 'Polar_Y_dot']],
            on=['Global_Time', 'Vehicle_ID'],
            how='left'
        )
        if 'v_Accel' not in pfd_df:
            pfd_df = pfd_df.merge(
                df[['Global_Time', 'Vehicle_ID', 'v_Vel', 'v_Accel']],
                on=['Global_Time', 'Vehicle_ID'],
                how='left'
            )
        
        if pfd_df_all is None:
            pfd_df_all = pfd_df.copy()
        else:
            pfd_df_all = pd.concat((pfd_df_all, pfd_df))
        
        del pfd_df
        counter += 1
        print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
gc.collect()

# #############################################################################
# MAIN: Plot Expectation of v_Accel and Polar_Y_dot per Density_Bin
# #############################################################################
df = pfd_df_all.copy()
df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]
df = df[~df['Tracking_Error']]

ATOL = 0.01
df['Accel_State'] = 'Stable'
df.loc[(df['v_Accel'] > ATOL), 'Accel_State'] = 'Accelerating'
df.loc[(df['v_Accel'] < -ATOL), 'Accel_State'] = 'Decelerating'


# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE  = 13   # subplot titles
FS_LABEL  = 12   # axis labels
FS_ANNOT  = 12   # annotations
FS_TICK   = 10   # axis tick labels
FS_LEGEND = 11   # legend entries

MAX_DENSITY = 350

# ── per-column y-limits (each column is a different quantity) ──────────────────
YLIM_AX  = (-2.5, 2.5)    # acceleration  [m/s^2]
YLIM_VY  = (-1.5, 1.5)    # lateral velocity [m/s]
YLIM_FD  = (0, 2800)      # flow [bic/h/m]; lower bound 0, upper auto
 
state_styles = {
    'Accelerating': {'color': '#1f77b4', 'marker': '^', 'zorder': 3},
    'Decelerating': {'color': '#d62728', 'marker': 'v', 'zorder': 1},
}
 
lanes = list(LANE_CONFIGS.keys())          # expect 2 lanes, e.g. ['... 2.5 m', '... 3.75 m']
 
fig, axes = plt.subplots(2, 3, figsize=(4*3, 4*2), sharex=True)
 
for r, lane in enumerate(lanes):
    df_lane = df[df['Lane_Config'] == lane].copy()
 
    # ── col 0: longitudinal acceleration ───────────────────────────────────────
    ax = axes[r, 0]
    s = binned_stats(df_lane, MAX_DENSITY, DELTA, 'v_Accel', MIN_OBS_AGG)
    ax.scatter(s['Density_Bin'], s['mean'], s=8, color='tab:blue', label='Mean')
    ax.fill_between(s['Density_Bin'], s['mean'] - s['std'], s['mean'] + s['std'],
                    color='tab:blue', alpha=0.2, label=r'$\pm$ std')
    ax.axhline(0, color='gray', ls='--', lw=0.8)
    ax.axhline(s['q25'].mean(), color='red', ls=':', lw=0.8, label='IQR')
    ax.axhline(s['q75'].mean(), color='red', ls=':', lw=0.8)
    ax.set_ylim(*YLIM_AX)
    if r == 0:
        ax.set_title(r'(a) Acceleration:  $\mathbb{E}[ a \mid \kappa ]$', fontsize=FS_TITLE, fontweight='bold')
    print(lane)
    print(f'Mean count of observation for density less than 200: {s.loc[s["Density_Bin"] <+ 200, "count"].mean()}')
    print(f'Mean count of observation for density more than 200: {s.loc[s["Density_Bin"] > 200, "count"].mean()}')
    print('\n')
    
    # ── col 1: lateral velocity ────────────────────────────────────────────────
    ax = axes[r, 1]
    s = binned_stats(df_lane, MAX_DENSITY, DELTA, 'Polar_Y_dot', MIN_OBS_AGG)
    ax.scatter(s['Density_Bin'], s['mean'], s=8, color='tab:blue', label='Mean')
    ax.fill_between(s['Density_Bin'], s['mean'] - s['std'], s['mean'] + s['std'],
                    color='tab:blue', alpha=0.2, label=r'$\pm$ std')
    ax.axhline(0, color='gray', ls='--', lw=0.8)
    ax.axhline(s['q25'].mean(), color='red', ls=':', lw=0.8, label='IQR')
    ax.axhline(s['q75'].mean(), color='red', ls=':', lw=0.8)
    ax.set_ylim(*YLIM_VY)
    if r == 0:
        ax.set_title(r'(b) Lateral velocity:  $\mathbb{E}[ \dot{y}^P \mid \kappa ]$', fontsize=FS_TITLE, fontweight='bold')
 
    # ── col 2: FD stratified by acceleration state ─────────────────────────────
    ax = axes[r, 2]
    for state, st in state_styles.items():
        sub = aggregate_fd(df_lane[df_lane['Accel_State'] == state],
                           MAX_DENSITY, 6*DELTA, 0.5*MIN_OBS_AGG)
        ax.scatter(sub['Density_Bin'], sub['Flow_mean'],
                   c=st['color'], marker=st['marker'], s=10, alpha=0.8,
                   zorder=st['zorder'], label=state)
    ax.set_xlim(0, MAX_DENSITY)
    ax.set_ylim(bottom=0)
    ax.grid(True, lw=0.4, alpha=0.5)
    ax.set_ylim(*YLIM_FD)
    if r == 0:
        ax.set_title('(c) $q$-$\\kappa$ FD by acceleration state', fontsize=FS_TITLE, fontweight='bold')
 
    # row label (lane) on the left-most axis
    axes[r, 0].annotate(lane,
                        xy=(-0.28, 0.5), xycoords='axes fraction',
                        rotation=90, fontsize=FS_TITLE, fontweight='bold',
                        ha='center', va='center')
    axes[r, 0].set_ylabel(r'Acceleration [m/s$^2$]', fontsize=FS_LABEL)
    axes[r, 1].set_ylabel(r'$\dot{y}^P$ (lateral) [m/s]', fontsize=FS_LABEL)
    axes[r, 2].set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
    
    # Legend
    if r == 0:
        axes[r, 0].legend(fontsize=FS_LEGEND, frameon=True, loc='best')
        axes[r, 1].legend(fontsize=FS_LEGEND, frameon=True, loc='best')
        axes[r, 2].legend(fontsize=FS_LEGEND, frameon=True, loc='best')
 
# x labels only on bottom row
for c in range(3):
    axes[1, c].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
 
# ticks
for ax in axes.flat:
    ax.tick_params(labelsize=FS_TICK)
 
fig.tight_layout()
# fig.savefig(f'../figures/accel_decel_symmetry_appendix_Kmax{K_max}.png', dpi=300, bbox_inches='tight')
# fig.savefig(f'../figures/accel_decel_symmetry_appendix_Kmax{K_max}.pdf', dpi=300, bbox_inches='tight')
plt.show()
