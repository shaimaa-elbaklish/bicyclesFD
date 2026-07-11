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
K_max       = 1
R_y         = 1.0               # Elliptical Radius in lateral direction  (m)
R_x_deg_min = 60                # Elliptical Radius in longitudinal direction (deg)

# Leader-Follower Pair Parameters:
polarY_threshold         = 0.5    # Half width in lateral direction  (m)
polarX_max_threshold_deg = 60     # Visibility range in longitudinal direction (deg)

# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
MAX_DENSITY   = 400

# Logger
log = Logger("18-05-2026", "CRB_FD_CompareK1")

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
    

def filter_by_leader_gap(traj_df: pd.DataFrame,
                          pfd_df: pd.DataFrame,
                          threshold: float,
                          time_col: str = 'Global_Time') -> pd.DataFrame:
    # Lookup table: leader's own Polar_Y at each (Vehicle_ID, time) pair
    leader_lookup = (
        traj_df[['Vehicle_ID', time_col, 'Polar_Y']]
        .rename(columns={'Vehicle_ID': 'virtual_leader', 'Polar_Y': 'Polar_Y_leader'})
        .drop_duplicates(subset=['virtual_leader', time_col])
    )

    merged = pfd_df.merge(
        leader_lookup,
        on=['virtual_leader', time_col],
        how='left'
    )

    denom = 0.5 * (merged['Polar_Y_leader'] + merged['Polar_Y'])

    # Avoid divide-by-zero -> NaN gap (will be excluded unless leader_problem == 1)
    merged['polar_x_gap'] = np.where(denom != 0, merged['dx_max'] / denom, np.nan)

    # Keep rows where leader_problem == 1 OR gap is within threshold
    keep_mask = (merged['leader_problem'] == 1) | (merged['polar_x_gap'] <= threshold)

    result = merged.loc[keep_mask, pfd_df.columns.tolist()].copy()

    return result


# #############################################################################
# MAIN: Compute Pseudo-States for Leader-Follower Pair
# #############################################################################
override_save = False
pfd_df_dict = {}
print(f'NOW PROCESSING FOR NEIGHBORHOOD SIZE K_MAX = {K_max} WITH LEADER-FOLLOWER PAIR ID')
if log is not None:
    log.section(f'=== NEIGHBORHOOD SIZE K_MAX = {K_max} WITH LEADER-FOLLOWER PAIR ID ===')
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
        
        # num_bikes = df['Vehicle_ID'].nunique()
        # sub_pfd_df = filter_by_leader_gap(
        #     df, pfd_df, threshold=max(polarX_max_threshold_deg, 1.5*360/(num_bikes-1))*np.pi/180
        # )
        
        if pfd_df_Kmax is None:
            pfd_df_Kmax = pfd_df.copy()
        else:
            pfd_df_Kmax = pd.concat((pfd_df_Kmax, pfd_df))
        
        del pfd_df
        counter += 1
        print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
pfd_df_dict['Leader-Follower'] = pfd_df_Kmax.copy()
gc.collect() 

# sys.exit(1)

# #############################################################################
# MAIN: Compute Pseudo-States for Neighborhood
# #############################################################################
override_save = False
print(f'NOW PROCESSING FOR NEIGHBORHOOD SIZE K_MAX = {K_max}')
if log is not None:
    log.section(f'=== NEIGHBORHOOD SIZE K_MAX = {K_max} ===')
pfd_df_Kmax = None
for video in CRB_Config.videos:
    print(f"... Processing video {video}.")
    counter = 0
    for part in CRB_Config.video_parts_X[video]:
        if log is not None:
            log.section(f'=== VIDEO/PART = {video}_{part} ===')
        traj_filename = f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}.txt"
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
pfd_df_dict['Elliptical-Neighborhood'] = pfd_df_Kmax.copy()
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
FS_LEGEND  = 11   # legend entries


fig, axes = plt.subplots(2, 2, figsize=(4*2, 4*2))
row = 0
for label, cfg in LANE_CONFIGS.items():
    # --- COL=0 Senstivity on different neighborhood methods ---
    for K_method, df in pfd_df_dict.items():
        df['Lane_Config'] = df.apply(assign_lane, axis=1)
        df = df[df['Lane_Config'].notna()]
        # Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
        df = df[~df['Tracking_Error']]
        df_lane = df[df['Lane_Config'] == label]
        agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
        axes[row, 0].scatter(agg['Density_Bin'], agg['Flow_mean'],
                             s=10, alpha=0.5, label=f'$K$ = 1 with {K_method}')
        axes[row, 1].scatter(agg['Density_Bin'], agg['Speed_mean'],
                             s=10, alpha=0.5, label=f'$K$ = 1 with {K_method}')

    if row == 1: 
        axes[row, 0].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
        axes[row, 1].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    axes[row, 0].set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
    axes[row, 0].set_xlim([0, MAX_DENSITY])
    axes[row, 0].set_ylim([0, 3000])
    axes[row, 0].annotate(label,
                          xy=(-0.28, 0.5), xycoords='axes fraction',
                          rotation=90, fontsize=FS_TITLE, fontweight='bold',
                          ha='center', va='center')
    
    axes[row, 1].set_ylabel('Speed [km/h]', fontsize=FS_LABEL)
    axes[row, 1].set_xlim([0, MAX_DENSITY])
    axes[row, 1].set_ylim([0, 20])
    
    # if row == 0:
    #     axes[row, 0].set_title('Different Methods', fontsize=FS_TITLE, fontweight='bold')

    if row == 1:
        # axes[row, 0].legend(fontsize=FS_LEGEND)
        axes[row, 1].legend(fontsize=FS_LEGEND, loc='upper left')
    
    row += 1
fig.tight_layout()
plt.show()
sys.exit(1)


fig, axes = plt.subplots(2, 3, figsize=(4*3, 4*2))
row = 0
for label, cfg in LANE_CONFIGS.items():
    # --- COL=0 Senstivity on different neighborhood methods ---
    for K_method, df in pfd_df_dict.items():
        df['Lane_Config'] = df.apply(assign_lane, axis=1)
        df = df[df['Lane_Config'].notna()]
        # Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
        df = df[~df['Tracking_Error']]
        df_lane = df[df['Lane_Config'] == label]
        agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
        axes[row, 0].scatter(agg['Density_Bin'], agg['Flow_mean'],
                             s=10, alpha=0.5, label=f'$K$ = 1 with {K_method}')

    if row == 1: 
        axes[row, 0].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    axes[row, 0].set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
    axes[row, 0].set_xlim([0, MAX_DENSITY])
    axes[row, 0].set_ylim([0, 3000])
    axes[row, 0].annotate(label,
                          xy=(-0.28, 0.5), xycoords='axes fraction',
                          rotation=90, fontsize=FS_TITLE, fontweight='bold',
                          ha='center', va='center')
    if row == 0:
        axes[row, 0].set_title('Different Methods', fontsize=FS_TITLE, fontweight='bold')
    
    # --- COL=1 q-k FD + calibrated functional form for K=1 ---
    df = pfd_df_dict['Elliptical-Neighborhood'] # Use K_max=1
    df['Lane_Config'] = df.apply(assign_lane, axis=1)
    df = df[df['Lane_Config'].notna()]
    df = df[~df['Tracking_Error']]
    df_lane = df[df['Lane_Config'] == label]
    agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)    
    
    axes[row, 1].scatter(agg['Density_Bin'], agg['Flow_mean'],
                         s=10, alpha=0.5, label='$K$ = 1')
    if row == 1: 
        axes[row, 1].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    axes[row, 1].set_ylabel('Flow [bic/h/m]', fontsize=FS_LABEL)
    axes[row, 1].set_xlim([0, MAX_DENSITY])
    axes[row, 1].set_ylim([0, 3000])
    if row == 0:
        axes[row, 1].set_title('$q$-$\\kappa$ FD', fontsize=FS_TITLE, fontweight='bold')
    
    # --- COL=2 v-k FD + calibrated functional form for K=1 ---
    axes[row, 2].scatter(agg['Density_Bin'], agg['Speed_mean'],
                         s=10, alpha=0.5, label='$K$ = 1')
    if row == 1:
        axes[row, 2].set_xlabel('Density [bic/km/m]', fontsize=FS_LABEL)
    axes[row, 2].set_ylabel('Speed [km/h]', fontsize=FS_LABEL)
    axes[row, 2].set_xlim([0, MAX_DENSITY])
    axes[row, 2].set_ylim([0, 15])
    if row == 0:
        axes[row, 2].set_title('$v$-$\\kappa$ FD', fontsize=FS_TITLE, fontweight='bold')
    
    if row == 0:
        tmp = agg[agg['Speed_mean'] <= 0.1].copy()
        res = calibrate_fd(agg, model='wu_2pass', init={'k_cr': 90},
                           fixed={'k_j': tmp['Density_Bin'].mean()})
    else:
        tmp = agg[agg['Speed_mean'] <= 0.5].copy()
        res = calibrate_fd(agg, model='wu_2pass', init={'k_cr': 250},
                           fixed={'k_j': tmp['Density_Bin'].mean()})

    if log is not None:
        log.section(f'=== K=1, LANE WIDTH = {LANE_CONFIGS[label]["width"]} ===')
        log.info('Least Squares Result \n' + lm.fit_report(res.params))
        k_split = _branch_split_kappa(res)
        log.info(f'k_split = {k_split} bic/km/m')
    axes[row, 1], axes[row, 2] = plot_calibrated_fd(res, axes[row, 1], axes[row, 2], 
                                                    dk_cg=50 if row==0 else 10,
                                                    dk_ff=-10 if row==0 else 20)
    
    if row == 1:
        axes[row, 0].legend(fontsize=FS_LEGEND)
        # axes[row, 1].legend(fontsize=FS_LEGEND)
        axes[row, 2].legend(fontsize=FS_LEGEND)
    
    row += 1
fig.tight_layout()
# fig.savefig("../figures/BFD_Neighborhood_WuFD_All.pdf", dpi=300, bbox_inches='tight')
# fig.savefig("../figures/BFD_Neighborhood_WuFD_All.png", dpi=300, bbox_inches='tight')
plt.show()

# #############################################################################
# MAIN: Calibration Statistics
# #############################################################################
from tools_fd_calibration import compare_models, bootstrap_fd_bins
from tools_fd_calibration import compute_gof, plot_fit_and_residuals


df = pfd_df_dict['Elliptical-Neighborhood'] # Use K_max=1
df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]
df = df[~df['Tracking_Error']]  

for lane_label, df_lane in df.groupby('Lane_Config'):
    agg  = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
    
    if '2.5' in lane_label:
        init = {'k_cr': 90}
        tmp = agg[agg['Speed_mean'] <= 0.1].copy()
        fixed = {'k_j': tmp['Density_Bin'].mean()}
    else:
        init = {'k_cr': 250}
        tmp = agg[agg['Speed_mean'] <= 0.5].copy()
        fixed = {'k_j': tmp['Density_Bin'].mean()}

    # ---- Item 1: model comparison ----
    summary, fits = compare_models(agg, init=init, fixed=fixed)
    # Pick the winning model: smallest AIC
    best_model = summary['aic'].idxmin()
    if log is not None:
        log.section(f'=== K=1, LANE WIDTH = {LANE_CONFIGS[lane_label]["width"]}, FD FUNCTIONAL FORMS COMPARISON ===')
        log.info(summary[['n_params','aic','delta_aic','bic','delta_bic',
                       'nrmse_q','r2_q','nrmse_v','r2_v']].round(4).to_string())
        log.info(f"AIC winner: {best_model}")
    else:
        print(f"\n{lane_label}")
        print(summary[['n_params','aic','delta_aic','bic','delta_bic',
                       'nrmse_q','r2_q','nrmse_v','r2_v']].round(4))
        print(f"AIC winner: {best_model}")

    # ---- Item 2: bootstrap CIs ----
    # Use Wu's k_cr as the stratification boundary for ALL models in this lane,
    # so bootstrap distributions are directly comparable across models.
    strat = fits['wu_2pass'].params['k_cr'].value

    boot, boot_summary, boot_info = bootstrap_fd_bins(
        agg,
        model='wu_2pass',                # change to best_model if you prefer
        n_boot=1000,
        init=init,
        fixed=fixed,
        strat_kappa=strat, #if '2.5' in lane_label else strat-20,
        seed=seed_value,
        progress=True,
    )
    if log is not None:
        log.section(f'=== K=1, LANE WIDTH = {LANE_CONFIGS[lane_label]["width"]}, CIs WU_2PASS ===')
        log.info(boot_summary.round(4).to_string())
        log.info(f"strat_kappa={boot_info['strat_kappa']:.2f}, "
                 f"n_ff={boot_info['n_ff']}, n_cg={boot_info['n_cg']}, "
                 f"failures={boot_info['n_fail']}/{1000}")
    else:
        print(f"\nBootstrap CIs ({lane_label}, Wu):")
        print(boot_summary.round(4))
        print(f"strat_kappa={boot_info['strat_kappa']:.2f}, "
              f"n_ff={boot_info['n_ff']}, n_cg={boot_info['n_cg']}, "
              f"failures={boot_info['n_fail']}/{1000}")
        
    # --- Goodness of Fit Measures ---
    gof = compute_gof(fits['wu_2pass'])
    if log is not None:
        log.section(f'=== K=1, LANE WIDTH = {LANE_CONFIGS[lane_label]["width"]}, GoF WU_2PASS ===')
        log.info(gof.round(4).to_string())
    else:
        print(f"\nGoodness of Fit ({lane_label}, Wu):")
        print(gof.round(4))

    # ---- Diagnostic plot for Wu ----
    plot_fit_and_residuals(fits['triangular'], title=f"{lane_label} — TFD fit")
    # sys.exit(1)



