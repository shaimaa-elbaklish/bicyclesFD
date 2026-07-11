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
K_max_list       = [2, 3, 4, 5]                # Maximum number of neighbors
R_y              = 1.0                         # Elliptical Radius in lateral direction  (m)
R_x_deg_min_list = [30, 60, 90, 120, 360]      # Elliptical Radius in longitudinal direction (deg)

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

# #############################################################################
# MAIN: Compute Pseudo-States for Neighborhood
# #############################################################################
override_save = False
pfd_df_dict = {}
for K_max in K_max_list:
    pfd_df_dict[K_max] = {}
    for R_x_deg_min in R_x_deg_min_list:
        print(f'NOW PROCESSING FOR NEIGHBORHOOD SIZE K_MAX = {K_max}, VISIBILITY R_X_DEG = {R_x_deg_min}')
        if log is not None:
            log.section(f'=== NEIGHBORHOOD SIZE K_MAX = {K_max}, VISIBILITY R_X_DEG = {R_x_deg_min} ===')
        pfd_df_Kmax = None
        for video in CRB_Config.videos:
            print(f"... Processing video {video}.")
            counter = 0
            for part in CRB_Config.video_parts_X[video]:
                if log is not None:
                    log.section(f'=== VIDEO/PART = {video}_{part} ===')
                if R_x_deg_min == 60:
                    traj_filename = f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}.txt"
                else:
                    traj_filename = f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}_Rx{R_x_deg_min}.txt"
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
                    df = define_neighbourhood(
                        df, R_x_rad=max(R_x_deg_min, 1.5*360/(num_bikes-1))*np.pi/180, 
                        R_y=R_y, K_max=K_max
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
        pfd_df_dict[K_max][R_x_deg_min] = pfd_df_Kmax.copy()
        gc.collect() 

sys.exit(1)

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

fig, axes = plt.subplots(3, 4, figsize=(4*4, 4*3))

K_max_list    = [2, 3, 4, 5]
R_x_deg_list  = [30, 60, 90, 120, 360]
LANE_LABELS   = list(LANE_CONFIGS.keys())
LANE_COLORS   = ['tab:blue', 'tab:red']

# --- Precompute drop rate dict ---
# Structure: {K_max: {R_x: {lane_label: {'mean': ..., 'std': ...}}}}
drop_rate_dict_K = {K: {R: {} for R in R_x_deg_list} for K in K_max_list}

for K in K_max_list:
    for R in R_x_deg_list:
        df = pfd_df_dict[K][R].copy()
        df['Lane_Config'] = df.apply(assign_lane, axis=1)
        df = df[df['Lane_Config'].notna()]
        df = df[~df['Tracking_Error']]

        for label in LANE_CONFIGS.keys():
            df_lane = df[df['Lane_Config'] == label]
            group_means = (
                df_lane
                .groupby(['Video', 'Video_Part'])['neighbours_changed']
                .mean()
            )
            drop_rate_dict_K[K][R][label] = {
                'mean': group_means.mean(),
                'std':  group_means.std()
            }

# --- Rows 0 & 1: FD sensitivity overlay, per K ---
for col, K in enumerate(K_max_list):
    for row, (label, cfg) in enumerate(LANE_CONFIGS.items()):
        ax = axes[row, col]

        for R in R_x_deg_list:
            df = pfd_df_dict[K][R].copy()
            df['Lane_Config'] = df.apply(assign_lane, axis=1)
            df = df[df['Lane_Config'].notna()]
            df = df[~df['Tracking_Error']]
            df = df[~df['neighbours_changed']]
            df_lane = df[df['Lane_Config'] == label]
            agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
            ax.scatter(agg['Density_Bin'], agg['Flow_mean'], s=10, alpha=0.5,
                       label=r'$R_x$' + f' = {R}$^\circ$')

        ax.set_xlim([0, MAX_DENSITY])
        ax.set_ylim([0, 3500])
        ax.tick_params(labelsize=FS_TICK)

        # x-label on bottom FD row only
        if row == 1:
            ax.set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)

        # y-label on leftmost column only
        if col == 0:
            ax.set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
            ax.annotate(f'Lane Width = {cfg["width"]} m',
                        xy=(-0.35, 0.5), xycoords='axes fraction',
                        rotation=90, fontsize=FS_TITLE, fontweight='bold',
                        ha='center', va='center')
        else:
            ax.set_yticklabels([])

        # column titles on top row only
        if row == 0:
            ax.set_title(f'({chr(97+col)}) K = {K}',
                         fontsize=FS_TITLE, fontweight='bold')

        # legend on top-right panel only
        if row == 0 and col == 0:
            ax.legend(fontsize=FS_LEGEND, loc='upper left',
                      ncols=2, markerscale=2)

# --- Row 2: Drop rate vs R_x, per K ---
for col, K in enumerate(K_max_list):
    ax = axes[2, col]

    for lane_col, (label, cfg) in enumerate(LANE_CONFIGS.items()):
        thresholds = R_x_deg_list
        means = [drop_rate_dict_K[K][R][label]['mean'] for R in thresholds]
        stds  = [drop_rate_dict_K[K][R][label]['std']  for R in thresholds]

        ax.plot(thresholds, means, marker='o', color=LANE_COLORS[lane_col],
                label=f'Lane Width = {cfg["width"]} m')
        ax.fill_between(thresholds,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        alpha=0.2, color=LANE_COLORS[lane_col])

    ax.axvline(x=60, color='black', linestyle='--', linewidth=1.0,
               label=r'Nominal $R_x = 60°$')
    ax.set_xlabel(r'$R_x$ [°]', fontsize=FS_LABEL)
    ax.set_xlim([25, 370])
    ax.set_xticks(R_x_deg_list)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_ylim(0, 0.1)

    if col == 0:
        ax.set_ylabel('Mean Change Rate [-]', fontsize=FS_LABEL)
        ax.annotate('Neighbourhood Change Rate',
                    xy=(-0.35, 0.5), xycoords='axes fraction',
                    rotation=90, fontsize=FS_TITLE, fontweight='bold',
                    ha='center', va='center')
    else:
        ax.set_yticklabels([])

    # legend on rightmost drop rate panel only
    if col == 0:
        ax.legend(fontsize=FS_LEGEND, loc='upper left')

fig.tight_layout()
fig.savefig("../figures/BFD_Visibility_WuFD_Kmax2345.pdf", dpi=300, bbox_inches='tight')
fig.savefig("../figures/BFD_Visibility_WuFD_Kmax2345.png", dpi=300, bbox_inches='tight')
plt.show()