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
from tools_bfd import compute_bfd_pseudo_states
from tools_bfd import aggregate_fd
from tools_fd_calibration import calibrate_fd, compute_gof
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

# Leader-Follower Pair Parameters:
polarY_threshold         = 0.5    # Half width in lateral direction  (m)
polarX_max_threshold_deg = 60     # Visibility range in longitudinal direction (deg)

# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
MAX_DENSITY   = 400

bin_width_grid = [
    0.3, 0.5, 1, 1.5,
    2, 2.5, 3, 4
]

min_obs_grid = [
    25, 40, 50,
    80, 100, 120,
]

# Logger
log = Logger("26-12-2026", "CRB_FD_AggregationSensitivity")

# #############################################################################
# METHODS
# #############################################################################
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None


def plot_calibrated_fd(res, ax_q, color, dk_cg, dk_ff):
    params = res.params
    v_f   = float(params['v_f'].value)
    delta = float(params['delta'].value)
    k_cr  = float(params['k_cr'].value)
    v_cr  = float(params['v_cr'].value)
    w_    = float(params['w'].value)
    k_j   = float(params['k_j'].value)
    k_split = _branch_split_kappa(res)
    
    kappa = np.linspace(0.01, k_j, 400)
    v_ff = v_f - (v_f - v_cr) * (kappa / k_cr)**delta
    q_ff = np.maximum(0, kappa *  v_ff)
    
    q_cg = np.maximum(0, -w_ * (kappa - k_j))
    v_cg = q_cg / kappa
    
    cg_mask = (kappa >= k_split) #-dk_cg)
    ax_q.plot(kappa[cg_mask], q_cg[cg_mask], '--', color=color, lw=1.6, zorder=5)
    
    ff_mask = (kappa <= k_split) #+dk_ff)
    ax_q.plot(kappa[ff_mask], q_ff[ff_mask], '--', color=color, lw=1.6, zorder=5)
    
    # # Analytic peak of the free-flow Wu curve
    # if (v_f - v_cr) < 1e-3:
    #     k_peak = k_cr
    #     q_peak     = k_cr * v_cr
    # else:
    #     k_peak = k_cr * (v_f / ((v_f - v_cr) * (1 + delta))) ** (1.0 / delta)
    #     q_peak = k_peak * (v_f - (v_f - v_cr) * (k_peak / k_cr) ** delta)
    # kappa = np.linspace(0.01, k_j, 400)
    # v_ff = v_f - (v_f - v_cr) * (kappa / k_cr)**delta
    # q_ff = np.maximum(0, kappa *  v_ff)
    
    # q_cg = np.maximum(0, -w_ * (kappa - k_j))
    # v_cg = q_cg / kappa
    
    # cg_mask = (kappa >= min(k_cr, k_peak)) #-dk_cg)
    # ax_q.plot(kappa[cg_mask], q_cg[cg_mask], '--', color=color, lw=1.6, zorder=5)
    
    # cg_mask = (kappa >= max(k_cr, k_peak)) #+dk_ff)
    # ax_q.plot(kappa[~cg_mask], q_ff[~cg_mask], '--', color=color, lw=1.6, zorder=5)
    return ax_q
    

# #############################################################################
# MAIN: Compute Pseudo-States for Leader-Follower Pair
# #############################################################################
override_save = False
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
            config=CRB_Config, log=log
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
gc.collect() 

# sys.exit(1)
    
# #############################################################################
# MAIN: Aggregate and Plot FDs
# #############################################################################
# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE   = 13   # subplot titles
FS_LABEL   = 12   # axis labels
FS_ANNOT   = 12   # annotations
FS_TICK    = 11   # axis tick labels
FS_LEGEND  = 10   # legend entries

colors = {'Lane Width = 2.5 m': '#1f77b4', 'Lane Width = 3.75 m': '#d62728'}


num_cols, num_rows = 3, 2
fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols*3, num_rows*3), sharex=True, sharey=True)
figrow = 0
figcol = 0
for min_obs in min_obs_grid:
    df = pfd_df_Kmax.copy()
    df['Lane_Config'] = df.apply(assign_lane, axis=1)
    df = df[df['Lane_Config'].notna()]
    # Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
    df = df[~df['Tracking_Error']]
    
    for lane_label, cfg in LANE_CONFIGS.items():
        random.seed(seed_value)
        np.random.seed(seed_value)
        
        df_lane = df[df['Lane_Config'] == lane_label]
        agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, min_obs)
        axes[figrow, figcol].scatter(agg['Density_Bin'], agg['Flow_mean'],s=10, alpha=0.5, 
                                     label=f"$lw$ = {LANE_CONFIGS[lane_label]['width']}", 
                                     color=colors[lane_label])
        if '2.5' in lane_label:
            res = calibrate_fd(agg, model='wu_cont', fixed={'k_j': 313.7},
                               init={'k_cr': 198.2, 'v_f': 11.1, 'delta': 5, 'v_cr': 9.6, 'w': 16.6})
                               # init={'k_cr': 196.5, 'v_f': 11.2, 'delta': 5, 'v_cr': 9.6, 'w': 16.2})
            # res = calibrate_fd(agg, model='wu_cont', init={'k_cr': 90}, 
            #                    fixed={'k_j': 313.7})
        else:
            res = calibrate_fd(agg, model='wu_cont', fixed={'k_j': 317.5},
                               init={'k_cr': 300, 'v_f': 11.5, 'delta': 2, 'v_cr': 6.6, 'w': 28.2})
                               # init={'k_cr': 293, 'v_f': 11.5, 'delta': 2.2, 'v_cr': 6.4, 'w': 30.9})
            # res = calibrate_fd(agg, model='wu_cont', init={'k_cr': 250}, 
            #                    fixed={'k_j': 317.5})
        
        axes[figrow, figcol] = plot_calibrated_fd(res, axes[figrow, figcol], 
                                                  color=colors[lane_label],
                                                  dk_cg=20 if '2.5' in lane_label else 30,
                                                  dk_ff=20 if '2.5' in lane_label else 0)
        if log is not None:
            log.section(f'=== MIN_OBSERVATIONS = {min_obs}, DELTA = {DELTA}, LANE WIDTH {LANE_CONFIGS[lane_label]["width"]} ===')
            log.debug(lm.fit_report(res.params))
            k_split = _branch_split_kappa(res)
            log.info(f'k_split = {k_split} bic/km/m')
        else:
            print(f'=== MIN_OBSERVATIONS = {min_obs}, DELTA = {DELTA}, LANE WIDTH {LANE_CONFIGS[lane_label]["width"]} ===')
            print(res.params.pretty_print())
            
    axes[figrow, figcol].set_xlim([0, MAX_DENSITY])
    axes[figrow, figcol].set_ylim([0, 3000])
    axes[figrow, figcol].set_title(r'$\delta_{\kappa}$ = '+f'{DELTA}, '+r'$N_{o,min}$ = '+f'{min_obs}',
                                   fontsize=FS_TITLE)
    if figrow == 1:
        axes[figrow, figcol].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    if figcol == 0:
        axes[figrow, figcol].set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
    figcol += 1
    if figcol >= num_cols:
        figcol = 0
        figrow += 1
axes[-1, -1].legend(fontsize=FS_LEGEND, loc='upper left')
fig.tight_layout()
fig.savefig('../figures/BFD_Min_Observations_Sensitivity_Analysis.pdf', dpi=300, bbox_inches='tight')
fig.savefig('../figures/BFD_Min_Observations_Sensitivity_Analysis.png', dpi=300, bbox_inches='tight')
plt.show()


num_cols, num_rows = 4, 2
fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols*3, num_rows*3), sharex=True, sharey=True)
figrow = 0
figcol = 0
for delta in bin_width_grid:   
    df = pfd_df_Kmax.copy()
    df['Lane_Config'] = df.apply(assign_lane, axis=1)
    df = df[df['Lane_Config'].notna()]
    # Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
    df = df[~df['Tracking_Error']]
    
    for lane_label, cfg in LANE_CONFIGS.items():
        random.seed(seed_value)
        np.random.seed(seed_value)
        
        df_lane = df[df['Lane_Config'] == lane_label]
        agg = aggregate_fd(df_lane, MAX_DENSITY, delta, MIN_OBS_AGG)
        axes[figrow, figcol].scatter(agg['Density_Bin'], agg['Flow_mean'],s=10, alpha=0.5, 
                                     label=f"$lw$ = {LANE_CONFIGS[lane_label]['width']}", 
                                     color=colors[lane_label])
        if '2.5' in lane_label:
            res = calibrate_fd(agg, model='wu_cont', fixed={'k_j': 313.7},
                               init={'k_cr': 198.2, 'v_f': 11.1, 'delta': 5, 'v_cr': 9.6, 'w': 16.6})
                               # init={'k_cr': 196.5, 'v_f': 11.2, 'delta': 5, 'v_cr': 9.6, 'w': 16.2})
            # res = calibrate_fd(agg, model='wu_cont', init={'k_cr': 90}, 
            #                    fixed={'k_j': 313.7})
        else:
            res = calibrate_fd(agg, model='wu_cont', fixed={'k_j': 317.5},
                               init={'k_cr': 300, 'v_f': 11.5, 'delta': 2, 'v_cr': 6.6, 'w': 28.2})
                               # init={'k_cr': 293, 'v_f': 11.5, 'delta': 2.2, 'v_cr': 6.4, 'w': 30.9})
            # res = calibrate_fd(agg, model='wu_cont', init={'k_cr': 250}, 
            #                    fixed={'k_j': 317.5})
        
        axes[figrow, figcol] = plot_calibrated_fd(res, axes[figrow, figcol], 
                                                  color=colors[lane_label],
                                                  dk_cg=20 if '2.5' in lane_label else 30,
                                                  dk_ff=20 if '2.5' in lane_label else 0)
        if log is not None:
            log.section(f'=== MIN_OBSERVATIONS = {MIN_OBS_AGG}, DELTA = {delta}, LANE WIDTH {LANE_CONFIGS[lane_label]["width"]} ===')
            log.info(lm.fit_report(res.params))
            k_split = _branch_split_kappa(res)
            log.info(f'k_split = {k_split} bic/km/m')
        else:
            print(f'=== MIN_OBSERVATIONS = {MIN_OBS_AGG}, DELTA = {delta}, LANE WIDTH {LANE_CONFIGS[lane_label]["width"]} ===')
            print(res.params.pretty_print())
            
    axes[figrow, figcol].set_xlim([0, MAX_DENSITY])
    axes[figrow, figcol].set_ylim([0, 3000])
    axes[figrow, figcol].set_title(r'$\delta_{\kappa}$ = '+f'{delta}, '+r'$N_{o,min}$ = '+f'{MIN_OBS_AGG}',
                                   fontsize=FS_TITLE)
    if figrow == 1:
        axes[figrow, figcol].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    if figcol == 0:
        axes[figrow, figcol].set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
    figcol += 1
    if figcol >= num_cols:
        figcol = 0
        figrow += 1
axes[-1, -1].legend(fontsize=FS_LEGEND, loc='upper left')
fig.tight_layout()
fig.savefig('../figures/BFD_Delta_Sensitivity_Analysis.pdf', dpi=300, bbox_inches='tight')
fig.savefig('../figures/BFD_Delta_Sensitivity_Analysis.png', dpi=300, bbox_inches='tight')
plt.show()

