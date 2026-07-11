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
from tools_ssd import compute_ssd_pseudo_states
from tools_voronoi import compute_voronoi_frame_states
from tools_voronoi import compute_voronoi_line_frame_states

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
K_max                    = 1
polarY_threshold         = 0.5    # Half width in lateral direction  (m)
polarX_max_threshold_deg = 60     # Visibility range in longitudinal direction (deg)

# SSD method Parameters:
delta_time    = 4.0   # Temporal discretization (s)
num_sectors   = 10    # Spatial discretization (m)
min_bikes     = 2     # minimum number of bikes in a space-time cell

# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
MAX_DENSITY   = 400

# Logger
log = None #Logger("18-05-2026", "CRB_FD_AllNeighborhoodSizes")

# #############################################################################
# METHODS
# #############################################################################
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None


def plot_calibrated_fd(res, ax_q, ax_v, dk_cg, dk_ff):
    params = res.params
    v_f   = float(params['v_f'].value)
    delta = float(params['delta'].value)
    k_cr  = float(params['k_cr'].value)
    v_cr  = float(params['v_cr'].value)
    w_    = float(params['w'].value)
    k_j   = float(params['k_j'].value)
    # Analytic peak of the free-flow Wu curve
    if (v_f - v_cr) < 1e-3:
        k_peak = k_cr
        q_peak     = k_cr * v_cr
    else:
        k_peak = k_cr * (v_f / ((v_f - v_cr) * (1 + delta))) ** (1.0 / delta)
        q_peak = k_peak * (v_f - (v_f - v_cr) * (k_peak / k_cr) ** delta)
    kappa = np.linspace(0.01, k_j, 400)
    v_ff = v_f - (v_f - v_cr) * (kappa / k_cr)**delta
    q_ff = np.maximum(0, kappa *  v_ff)
    
    q_cg = np.maximum(0, -w_ * (kappa - k_j))
    v_cg = q_cg / kappa
    
    cg_mask = (kappa >= max(k_cr, k_peak)-dk_cg)
    ax_q.plot(kappa[cg_mask], q_cg[cg_mask], 'r--', lw=1.6, label='Congested FD')
    ax_v.plot(kappa[cg_mask], v_cg[cg_mask], 'r--', lw=1.6, label='Congested FD')
    
    cg_mask = (kappa >= max(k_cr, k_peak)+dk_ff)
    ax_q.plot(kappa[~cg_mask], q_ff[~cg_mask], 'b--', lw=1.6, label='Free-flow FD')
    ax_v.plot(kappa[~cg_mask], v_ff[~cg_mask], 'b--', lw=1.6, label='Free-flow FD')
    return ax_q, ax_v


# #############################################################################
# MAIN: Compute Pseudo-States for Leader-Follower Pair
# #############################################################################
override_save = False
print(f'NOW PROCESSING FOR NEIGHBORHOOD SIZE K_MAX = {K_max}')
if log is not None:
    log.section(f'=== NEIGHBORHOOD SIZE K_MAX = {K_max} ===')
pfd_df_all = None
ts_df_all = None
vor_df_all = None
for video in CRB_Config.videos:
    # video = 'DJI_20240906104511_0007_D.MP4'
    # video = 'DJI_20240906110027_0011_D.MP4'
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
            df = determine_leader(
                df, polarX_max_threshold=polarX_max_threshold_deg*np.pi/180,
                #polarX_max_threshold=max(polarX_max_threshold_deg, 1.5*360/(num_bikes-1))*np.pi/180,
                polarY_threshold=polarY_threshold, 
                max_lane_width=CRB_Config.video_lane_widths[video]
            )
            
            df.to_csv(traj_filename, index=False)
        else:
            df = pd.read_csv(traj_filename)
        
        # BFD
        pfd_df = compute_bfd_pseudo_states(
            df, lane_width=CRB_Config.video_lane_widths[video], 
            config=CRB_Config, log=log
        )
        pfd_df["Video"] = video
        pfd_df["Video_Part"] = part
        if pfd_df_all is None:
            pfd_df_all = pfd_df.copy()
        else:
            pfd_df_all = pd.concat((pfd_df_all, pfd_df))
        del pfd_df
        
        # SSD
        ts_df = compute_ssd_pseudo_states(
            df, num_sectors=num_sectors, dt=delta_time,
            lane_width=CRB_Config.video_lane_widths[video],
            config=CRB_Config, TTD_USE_POLAR=True,
        )
        ts_df["Video"] = video
        ts_df["Video_Part"] = part
        if ts_df_all is None:
            ts_df_all = ts_df.copy()
        else:
            ts_df_all = pd.concat((ts_df_all, ts_df))
        del ts_df
        
        # Voronoi
        # vor_df = compute_voronoi_pseudo_states(
        #     df, num_sectors=num_sectors, dt=4*0.04, config=CRB_Config,
        #     lane_width=CRB_Config.video_lane_widths[video],
        #     fps=CRB_Config.sampling_freq, frame_step=5,
        # )
        vor_df = compute_voronoi_line_frame_states(
            df, num_sectors=num_sectors, config=CRB_Config,
            lane_width=CRB_Config.video_lane_widths[video],
            fps=CRB_Config.sampling_freq, frame_step=5,
        )
        vor_df["Video"] = video
        vor_df["Video_Part"] = part
        if vor_df_all is None:
            vor_df_all = vor_df.copy()
        else:
            vor_df_all = pd.concat((vor_df_all, vor_df))
        del vor_df
        
        counter += 1
        print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
gc.collect() 

# #############################################################################
# MAIN: Aggregate and Plot FDs
# #############################################################################
# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE   = 13   # subplot titles
FS_LABEL   = 12   # axis labels
FS_ANNOT   = 12   # annotations
FS_TICK    = 11   # axis tick labels
FS_LEGEND  = 11   # legend entries

df = pfd_df_all.copy()
df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]
# Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
df = df[~df['Tracking_Error']]

df_ssd = ts_df_all.copy()
df_ssd['Lane_Config'] = df_ssd.apply(assign_lane, axis=1)
df_ssd = df_ssd[df_ssd['Lane_Config'].notna()]
df_ssd = df_ssd[~df_ssd['Flagged']]
df_ssd = df_ssd[df_ssd['Num_Bicycles'] >= min_bikes]

df_voronoi = vor_df_all.copy()
df_voronoi['Lane_Config'] = df_voronoi.apply(assign_lane, axis=1)
df_voronoi = df_voronoi[df_voronoi['Lane_Config'].notna()]

fig, axes = plt.subplots(2, 2, figsize=(4*2, 4*2), sharex=True)
row = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]
    agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
    
    df_lane_ssd = df_ssd[df_ssd['Lane_Config'] == label]
    agg_ssd = aggregate_fd(df_lane_ssd, MAX_DENSITY, 2*DELTA, 0.5*MIN_OBS_AGG)
    
    df_lane_vor = df_voronoi[df_voronoi['Lane_Config'] == label]
    agg_vor = aggregate_fd(df_lane_vor, MAX_DENSITY, DELTA, MIN_OBS_AGG)
    
    print(label)
    print(f'Median n_obs: '
          f'BFD = {agg["Flow_count"].median()}, '
          f'SSD = {agg_ssd["Flow_count"].median()}, '
          f'Voronoi = {agg_vor["Flow_count"].median()}')
    print('\n')
    
    axes[row, 0].scatter(agg['Density_Bin'], agg['Flow_mean'],
                    s=10, alpha=0.5, label=f'BFD, $K$ = {K_max}')
    axes[row, 0].scatter(agg_vor['Density_Bin'], agg_vor['Flow_mean'],
                    s=10, alpha=0.5, label='Voronoi')
    axes[row, 0].scatter(agg_ssd['Density_Bin'], agg_ssd['Flow_mean'],
                    s=25, alpha=0.8, marker='^', label='SSD')

    # if row == 0:
    #     axes[row, 0].legend(fontsize=FS_LEGEND)
    if row == 1:
        axes[row, 0].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    axes[row, 0].set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
    axes[row, 0].set_xlim([0, MAX_DENSITY])
    axes[row, 0].set_ylim([0, 3000])
    axes[row, 0].annotate(label,
                          xy=(-0.28, 0.5), xycoords='axes fraction',
                          rotation=90, fontsize=FS_TITLE, fontweight='bold',
                          ha='center', va='center')
    
    axes[row, 1].scatter(agg['Density_Bin'], agg['Speed_mean'],
                         s=10, alpha=0.5, label='$K$ = 1')
    axes[row, 1].scatter(agg_vor['Density_Bin'], agg_vor['Speed_mean'],
                    s=10, alpha=0.5, label='Voronoi')
    axes[row, 1].scatter(agg_ssd['Density_Bin'], agg_ssd['Speed_mean'],
                    s=25, alpha=0.8, marker='^', label='SSD')
    
    if row == 1:
        axes[row, 1].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    axes[row, 1].set_ylabel('Speed [km/h]', fontsize=FS_LABEL)
    axes[row, 1].set_xlim([0, MAX_DENSITY])
    axes[row, 1].set_ylim([0, 15])
    
    row += 1

h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, bbox_to_anchor=(0.5, -0.05), loc='lower center', ncol=3, 
           bbox_transform=fig.transFigure, fontsize=FS_LEGEND)
fig.tight_layout()
# fig.savefig("../figures/BFD_Voronoi_SSD_Comparison_All.pdf", dpi=300, bbox_inches='tight')
# fig.savefig("../figures/BFD_Voronoi_SSD_Comparison_All.png", dpi=300, bbox_inches='tight')
plt.show()
