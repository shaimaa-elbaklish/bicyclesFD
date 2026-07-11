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

from outliers import smirnov_grubbs as grubbs
from matplotlib.lines import Line2D

from _logger import Logger
from _constants import CRB_Config
from tools_data import compute_lane_coordinates
from tools_data import determine_leader, determine_leader_Hoogendoorn
from tools_bfd import compute_bfd_pseudo_states
from tools_bfd import aggregate_fd
from tools_fd_calibration import calibrate_fd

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

# Leader-Follower Pair Parameters:
polarY_threshold          = 0.5                      # Half width in lateral direction  (m)
visibility_threshold_list = [30, 60, 90, 120, 360]   # Visibility range in longitudinal direction (deg)

# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
MAX_DENSITY   = 400

# Logger
log = None #Logger("16-05-2026", "CRB_FD_K1_VisibilitySensitivity")

# #############################################################################
# METHODS
# #############################################################################
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None
    

# #############################################################################
# MAIN: Compute Pseudo-States for Leader-Follower Pair
# #############################################################################
override_save = False
pfd_df_dict = {}
for polarX_max_threshold_deg in visibility_threshold_list:
    print(f'NOW PROCESSING FOR VISIBILITY THRESHOLD DELTA_X_MAX = {polarX_max_threshold_deg}')
    if log is not None:
        log.section(f'=== NEIGHBORHOOD SIZE VISIBILITY THRESHOLD DELTA_X_MAX = {polarX_max_threshold_deg} ===')
    pfd_df_Kmax = None
    for video in CRB_Config.videos:
        print(f"... Processing video {video}.")
        counter = 0
        for part in CRB_Config.video_parts_X[video]:
            if log is not None:
                log.section(f'=== VIDEO/PART = {video}_{part} ===')
            traj_filename = f"../data/crb_traj/{video}_{part}_LF_VisThreshold{polarX_max_threshold_deg}.txt"
            if override_save or not os.path.exists(traj_filename):
                df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
                df = compute_lane_coordinates(df)
                
                # ── NEW: compute and clip acceleration ────────────────────────────
                grouped_vel = df.groupby(by='Vehicle_ID')
                df['v_Accel'] = (grouped_vel['v_Vel']
                                 .diff(1)
                                 .shift(-1)
                                 .fillna(0) * CRB_Config.sampling_freq)
                # Clip using Grubbs-derived bounds
                outlier_idx = []
                for bike_id in df['Vehicle_ID'].unique():
                    subdf_tmp = df[df['Vehicle_ID'] == bike_id].copy()
                    outs = grubbs.two_sided_test_outliers(
                        subdf_tmp['v_Accel'].to_numpy(), alpha=0.05)
                    for out in outs:
                        outlier_idx.append(
                            subdf_tmp[subdf_tmp['v_Accel'] == out].index.values[0])
                df_filtered_tmp = df.drop(index=outlier_idx)
                max_accel = df_filtered_tmp['v_Accel'].max()
                max_decel = df_filtered_tmp['v_Accel'].min()
                df['v_Accel'] = df['v_Accel'].clip(lower=max_decel, upper=max_accel)
                # ── END NEW ───────────────────────────────────────────────────────
                
                num_bikes = df['Vehicle_ID'].nunique()
                if polarX_max_threshold_deg == 360:
                    df = determine_leader_Hoogendoorn(
                        df, polarY_threshold=polarY_threshold
                    )
                else:
                    df = determine_leader(
                        df, polarX_max_threshold=polarX_max_threshold_deg*np.pi/180,
                        #polarX_max_threshold=max(polarX_max_threshold_deg, 1.5*360/(num_bikes-1))*np.pi/180,
                        polarY_threshold=polarY_threshold, 
                        max_lane_width=CRB_Config.video_lane_widths[video]
                    )
                
                df.to_csv(traj_filename, index=False)
            else:
                df = pd.read_csv(traj_filename)
            
            pfd_df = compute_bfd_pseudo_states(
                df, lane_width=CRB_Config.video_lane_widths[video], 
                config=CRB_Config, log=log, remove_neighborhood_change=False
            )
            pfd_df["Video"] = video
            pfd_df["Video_Part"] = part
            
            if pfd_df_Kmax is None:
                pfd_df_Kmax = pfd_df.copy()
            else:
                pfd_df_Kmax = pd.concat((pfd_df_Kmax, pfd_df))
            
            del pfd_df
            counter += 1
            print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
    pfd_df_dict[polarX_max_threshold_deg] = pfd_df_Kmax.copy()
    gc.collect() 

# sys.exit(1)
    
# #############################################################################
# MAIN: Aggregate and Plot FDs
# #############################################################################
# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE   = 13   # subplot titles
FS_LABEL   = 12   # axis labels
FS_ANNOT   = 12   # annotations
FS_TICK    = 10   # axis tick labels
FS_LEGEND  = 10   # legend entries

MAX_DENSITY = 350

fig, axes = plt.subplots(1, 4, figsize=(4*4, 4*1))

LANE_LABELS = list(LANE_CONFIGS.keys())  # e.g. ['Lane Width = 2.5 m', 'Lane Width = 3.75 m']
LANE_COLORS = ['tab:blue', 'tab:red']  # one color per lane for drop rate panel

for col, (label, cfg) in enumerate(LANE_CONFIGS.items()):
    ax_fd = axes[col]  # col 0 = 2.5m, col 1 = 3.75m

    # --- COL 0 & 1: FD sensitivity overlay ---
    for polarX_max_threshold_deg, df in pfd_df_dict.items():
        df['Lane_Config'] = df.apply(assign_lane, axis=1)
        df = df[df['Lane_Config'].notna()]
        df = df[~df['Tracking_Error']]
        df = df[~df['neighbours_changed']]
        df_lane = df[df['Lane_Config'] == label]
        agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
        ax_fd.scatter(agg['Density_Bin'], agg['Flow_mean'], s=10, alpha=0.5,
                      label=r'$\Delta x^P_{\max}$' + f' = {polarX_max_threshold_deg}$^\circ$')

    ax_fd.set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    ax_fd.set_xlim([0, MAX_DENSITY])
    ax_fd.set_ylim([0, 3500])
    ax_fd.tick_params(labelsize=FS_TICK)

    # y-label only on col 0
    if col == 0:
        ax_fd.set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
    else:
        ax_fd.set_yticklabels([])

    # titles with panel labels
    ax_fd.set_title(f'({chr(97+col)}) Lane Width = {cfg["width"]} m',
                    fontsize=FS_TITLE, fontweight='bold')

    # legend on col 1 (avoids clutter on col 0, both FD panels identical)
    if col == 0:
        ax_fd.legend(fontsize=FS_LEGEND, loc='upper left', ncols=2)


# --- Precompute drop rate dict from pfd_df_dict ---
# For K=1: use 'virtual_leader_changed' flag
# Structure: {lane_label: {threshold_deg: {'mean': ..., 'std': ...}}}

drop_rate_dict = {label: {} for label in LANE_CONFIGS.keys()}
fallback_rate_dict = {label: {} for label in LANE_CONFIGS.keys()}
for polarX_max_threshold_deg, df in pfd_df_dict.items():
    df['Lane_Config'] = df.apply(assign_lane, axis=1)
    df = df[df['Lane_Config'].notna()]
    df = df[~df['Tracking_Error']]

    for label in LANE_CONFIGS.keys():
        df_lane = df[df['Lane_Config'] == label]

        # Drop rate
        group_means_drop = (
            df_lane
            .groupby(['Video', 'Video_Part'])['virtual_leader_changed']
            .mean()
        )
        drop_rate_dict[label][polarX_max_threshold_deg] = {
            'mean': group_means_drop.mean(),
            'std':  group_means_drop.std()
        }

        # Fallback rate — same aggregation as drop rate
        group_means_fall = (
            df_lane
            .groupby(['Video', 'Video_Part'])
            .apply(lambda x: (x['leader_problem'] != 1).mean())
        )
        fallback_rate_dict[label][polarX_max_threshold_deg] = {
            'mean': group_means_fall.mean(),
            'std':  group_means_fall.std()
        }

# --- COL 2: Drop rate vs Delta x_max ---
ax_drop = axes[2]

for col, (label, cfg) in enumerate(LANE_CONFIGS.items()):
    # drop_rate_dict should be: {polarX_max_threshold_deg: mean_drop_rate}
    # for each lane — you'll need to supply this from your drop rate computation
    thresholds = sorted(drop_rate_dict[label].keys())
    means      = [drop_rate_dict[label][t]['mean'] for t in thresholds]
    stds       = [drop_rate_dict[label][t]['std']  for t in thresholds]

    ax_drop.plot(thresholds, means, marker='o', color=LANE_COLORS[col],
                 label=f'Lane Width = {cfg["width"]} m')
    ax_drop.fill_between(thresholds,
                         [m - s for m, s in zip(means, stds)],
                         [m + s for m, s in zip(means, stds)],
                         alpha=0.2, color=LANE_COLORS[col])

# mark nominal threshold
ax_drop.axvline(x=60, color='black', linestyle='--', linewidth=1.0, label=r'Nominal $\Delta x_{\max} = 60°$')

ax_drop.set_xlabel(r'$\Delta x^P_{\max}$ [°]', fontsize=FS_LABEL)
ax_drop.set_ylabel('Mean Leader Change Rate [-]', fontsize=FS_LABEL)
ax_drop.set_title('(c) Leader Identification Stability', fontsize=FS_TITLE, fontweight='bold')
ax_drop.tick_params(labelsize=FS_TICK)
ax_drop.legend(fontsize=FS_LEGEND)
ax_drop.set_xticks(sorted(drop_rate_dict[LANE_LABELS[0]].keys()))  # tick at each tested threshold
ax_drop.set_ylim(0, 0.05)


# --- Fallback rate: fraction of timesteps using leader problem 2 ---
# One number per (lane, threshold)
for polarX_max_threshold_deg, df in pfd_df_dict.items():
    df['Lane_Config'] = df.apply(assign_lane, axis=1)
    df = df[df['Lane_Config'].notna()]
    df = df[~df['Tracking_Error']]

    for label in LANE_CONFIGS.keys():
        df_lane = df[df['Lane_Config'] == label]
        fallback_rate = (df_lane['leader_problem'] != 1).mean()
        print(f"{label} | Δx_max = {polarX_max_threshold_deg}°: "
              f"fallback rate = {fallback_rate:.3f} ({fallback_rate*100:.1f}%)")
        
# --- COL 3: Fallback rate vs Delta x_max ---
ax_fall = axes[3]

for col, (label, cfg) in enumerate(LANE_CONFIGS.items()):
    thresholds = sorted(fallback_rate_dict[label].keys())
    means      = [fallback_rate_dict[label][t]['mean'] for t in thresholds]
    stds       = [fallback_rate_dict[label][t]['std']  for t in thresholds]

    ax_fall.plot(thresholds, means, marker='o', color=LANE_COLORS[col],
                 label=f'Lane Width = {cfg["width"]} m')
    ax_fall.fill_between(thresholds,
                         [m - s for m, s in zip(means, stds)],
                         [m + s for m, s in zip(means, stds)],
                         alpha=0.2, color=LANE_COLORS[col])

ax_fall.axvline(x=60, color='black', linestyle='--', linewidth=1.0,
                label=r'Nominal $\Delta x_{\max} = 60°$')
ax_fall.set_xlabel(r'$\Delta x^P_{\max}$ [°]', fontsize=FS_LABEL)
ax_fall.set_ylabel('Fallback Rate [-]', fontsize=FS_LABEL)
ax_fall.set_title('(d) Leader Problem Fallback Rate', fontsize=FS_TITLE, fontweight='bold')
ax_fall.tick_params(labelsize=FS_TICK)
ax_fall.legend(fontsize=FS_LEGEND)
ax_fall.set_xticks(thresholds)
ax_fall.set_ylim([0, 1])

fig.tight_layout()
fig.savefig("../figures/BFD_Visibility_WuFD_Kmax1.pdf", dpi=300, bbox_inches='tight')
fig.savefig("../figures/BFD_Visibility_WuFD_Kmax1.png", dpi=300, bbox_inches='tight')
plt.show()

sys.exit(1)

# #############################################################################
# MAIN: Time Headway Distribution for polarX_max_threshold_deg=60
# #############################################################################
df = pfd_df_dict[60].copy() # Use polarX_max_threshold_deg=60
df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]
df = df[~df['Tracking_Error']]

df['Space_Hdwy'] = df['dx_max']
df['Time_Hdwy']  = df['Space_Hdwy'] / df['v_Vel']
df = df[(df['Time_Hdwy'] >= 0) & (df['Time_Hdwy'] <= 50)]

lane_label = 'Lane Width = 2.5 m'
df = df[df['Lane_Config'] == lane_label]
th = df['Time_Hdwy'].to_numpy()
Tprime = 5.0

fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].hist(th, bins=1000, cumulative=-1, density=True, histtype='step')
axs[0].axvline(x=Tprime, ymin=1e-04, ymax=10, color='red', linestyle='dashed', linewidth=1.5)
axs[0].text(x=Tprime+0.5, y=5e-03, s='$T^{\\prime}$', fontweight='bold', color='red', fontsize=12)
axs[0].set_yscale('log')
axs[0].set_xlabel('Time Headway [s]')
axs[0].set_ylabel('1 - CDF (log scale)')
axs[0].set_xlim([0, 40])
axs[0].set_ylim([5e-03, 1.5])

axs[1].hist(th, bins=1000, density=True, histtype='step')
axs[1].set_xlabel('Time Headway [s]')
axs[1].set_ylabel('PDF')
axs[1].set_xlim([0, 20])
axs[1].set_ylim([0, 0.6])
axs[1].legend(loc='upper right')

fig.tight_layout()
fig.savefig('../figures/Time_Headway_Survival_Function_Main.pdf', dpi=300, bbox_inches='tight')
plt.show()

# #############################################################################
# MAIN: Time Headway Distribution for All Visibility Thresholds
# #############################################################################
from sklearn.neighbors import KernelDensity
from matplotlib.patches import Rectangle
from tools_data import solve_iterative_grid_adaptive

Tstar = 8.0
Hmax, dh = 50.0, 0.05
h = np.arange(0.0, Hmax+dh, dh)

figsame, axsame = plt.subplots(1, 2, figsize=(8, 4))
for polarX_max_threshold_deg, df in pfd_df_dict.items():
    if polarX_max_threshold_deg == 360:
        label = f'Full Visibility-{polarX_max_threshold_deg}$^\circ$'
    else:
        label = f'Limited Visibility-{polarX_max_threshold_deg}$^\circ$'
    df['Lane_Config'] = df.apply(assign_lane, axis=1)
    df = df[df['Lane_Config'].notna()]
    df = df[~df['Tracking_Error']]
    df['Space_Hdwy'] = df['dx_max']
    df['Time_Hdwy']  = df['Space_Hdwy'] / df['v_Vel']
    df = df[(df['Time_Hdwy'] >= 0) & (df['Time_Hdwy'] <= 50)]
    df = df[df['Lane_Config'] == lane_label]
    th = df['Time_Hdwy'].to_numpy()
    
    n, m = th.shape[0], th[th > Tstar].shape[0]
    lmbda_hat = 1.0 / np.mean(th[th > Tstar])
    Ahat = m*np.exp(lmbda_hat*Tstar)/n
    kde = KernelDensity(kernel='epanechnikov', bandwidth=0.4).fit(th.reshape(-1, 1)) # OR tophat OR epanechnikov kernels
    f_vals = np.exp(kde.score_samples(h.reshape(-1, 1)))
    phi, r1, history = solve_iterative_grid_adaptive(h, f_vals, Ahat, lmbda_hat,
                                                     phi0=0.9, tol=1e-06, max_iter=10, verbose=False)
    tol = 1e-06
    r1_final = np.where(r1 <= -tol, 0, r1)
    g1_final = np.where(f_vals - r1_final <= -tol, 0, f_vals - r1_final)
    phi_final = np.trapezoid(g1_final, h)
    r1_final = np.round(r1_final, decimals=5)
    g1_final = np.round(g1_final, decimals=5)
    
    print("Final phi =", phi_final)

    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].hist(th, bins=1000, cumulative=-1, density=True, histtype='step')
    axs[0].axvline(x=Tstar, ymin=1e-04, ymax=10, color='red', linestyle='dashed', linewidth=1.5)
    axs[0].text(x=Tstar+0.5, y=5e-03, s='$T^{\\star}$', fontweight='bold', color='red', fontsize=12)
    axs[0].set_yscale('log')
    axs[0].set_xlabel('Time Headway [s]')
    axs[0].set_ylabel('1 - CDF (log scale)')
    axs[0].set_xlim([0, 40])
    axs[0].set_ylim([5e-03, 1.5])

    axs[1].hist(th, bins=1000, density=True, histtype='step', label='Data')
    # axs[1].plot(h, f_vals, label='f(h)', linestyle='dashed', alpha=0.75)
    axs[1].plot(h, g1_final, label='$g_1(h)$, Constrained Headway', alpha=0.65, linestyle='dashed')
    axs[1].plot(h, r1_final, label='$r_1(h)$, Free Headway', alpha=0.65, linestyle='dashed')
    axs[1].set_xlabel('Time Headway [s]')
    axs[1].set_ylabel('PDF')
    axs[1].set_xlim([0, 40])
    axs[1].set_ylim([0, 0.6])
    axs[1].legend(loc='upper right')

    fig.tight_layout()
    
    # ZOOM IN
    pos = axs[1].get_position()
    inset_width = 0.4 * pos.width
    inset_height = 0.4 * pos.height
    inset_left = pos.x0 + 0.55*pos.width  # adjust fraction inside parent
    inset_bottom = pos.y0 + 0.25*pos.height
    ax_inset = fig.add_axes([inset_left, inset_bottom, inset_width, inset_height])
    ax_inset.hist(th, bins=1000, density=True, histtype='step', label='Data')
    ax_inset.plot(h, g1_final, label='$g_1(h)$, Constrained Headway', alpha=0.65, linestyle='dashed')
    ax_inset.plot(h, r1_final, label='$r_1(h)$, Free Headway', alpha=0.65, linestyle='dashed')
    x1, x2 = 0, 40
    y1, y2 = 0, 0.004
    if polarX_max_threshold_deg == 60:
        y1, y2 = 0, 0.004
    elif polarX_max_threshold_deg == 360:
        y1, y2 = 0, 0.012
    ax_inset.set_xlim([x1, x2])
    ax_inset.set_ylim([y1, y2])
    y2 += 0.01
    rect = Rectangle((x1, y1), x2-x1, y2-y1, linewidth=1, edgecolor='black', facecolor='none', linestyle='--')
    axs[1].add_patch(rect)

    rect_corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    # inset axis corners in figure coords
    inset_corners = [
        (inset_left, inset_bottom),
        (inset_left+inset_width, inset_bottom),
        (inset_left, inset_bottom+inset_height),
        (inset_left+inset_width, inset_bottom+inset_height)
    ]

    # transform rect corners from data coords -> figure coords
    trans = axs[1].transData.transform
    rect_fig = fig.transFigure.inverted().transform(trans(rect_corners))

    # pick which corners to connect (e.g. bottom-left, top-right)
    pairs = [(2,0), (3,1)]  # (rect_corner_index, inset_corner_index)

    for rc, ic in pairs:
        line = Line2D([rect_fig[rc,0], inset_corners[ic][0]],
                      [rect_fig[rc,1], inset_corners[ic][1]],
                      transform=fig.transFigure, color="black", linestyle="--", linewidth=1)
        fig.add_artist(line)

    theta_vals = g1_final / f_vals # Eq. (13)
    ub_idx = np.argmax(theta_vals <= 0) + 1 # np.argmax(h >= 20)
    p = np.polyfit(h[:ub_idx], theta_vals[:ub_idx], 2)
    theta_poly = np.polyval(p, h[:ub_idx])
    axs[2].plot(h[:ub_idx], theta_vals[:ub_idx], label='Data', linestyle='dashed')
    axs[2].plot(h[:ub_idx], theta_poly, label='Quadratic Fit')
    axs[2].set_xlabel('Time Headway [s]')
    axs[2].set_ylabel('Conditional Probability of Following')
    axs[2].legend(loc='upper right')
    
    save_name = f'Time_Headway_Survival_Function_{polarX_max_threshold_deg}deg'
    fig.savefig(f'../figures/{save_name}.pdf', dpi=300, bbox_inches='tight')


    EX = np.sum(h * g1_final/phi_final * dh)
    VarX = np.sum((h - EX)**2 * g1_final/phi_final * dh)
    capacity = 3600 / EX
    print(f"{label}: expected following time headway = {EX:.2f} seconds")
    print(f"{label}: STD following time headway = {np.sqrt(VarX):.2f} seconds")
    print(f"{label}: Capacity = {capacity:.2f} bic/h")

    axsame[0].plot(h, g1_final/phi_final, label=f'{label}', alpha=0.6)
    axsame[1].plot(h, r1_final/(1-phi_final), label=f'{label}', alpha=0.6)

axsame[0].legend(loc='upper right')
axsame[0].set_xlim([0, 12])
axsame[0].set_xlabel('Time Headway [s]')
axsame[0].set_ylabel('PDF $g(h)$')
axsame[1].set_xlabel('Time Headway [s]')
axsame[1].set_ylabel('PDF $r(h)$')
figsame.tight_layout()
figsame.savefig('../figures/Time_Headway_Distributions_Comparison.pdf', dpi=300, bbox_inches='tight')
plt.show()