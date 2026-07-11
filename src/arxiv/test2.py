"""
The Bicycle Fundamental Diagram: Empirical Insights into Bicycle Flow for Sustainable Urban Mobility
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
import pandas as pd
import matplotlib.pyplot as plt

from outliers import smirnov_grubbs as grubbs

# CONSTANT for BFD
from _log_config import create_log_file
create_log_file(logfile = "../logs/TEST2_CRB_FD_Analysis.log")
from _log_config import logger, enable_logging_overwrite
enable_logging_overwrite()

from _constants import CRB_Config
from tools_data import compute_lane_coordinates
from tools_data import determine_leader_V3
from tools_bfd import compute_pseudo_states_pfd_N2
# from tools_bfd import aggregate_fd

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()
COMPUTE_PSEUDO_STATES = False

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# for voronoi
NUM_SECTORS = 20

# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 25    # for aggregated mean
MAX_DENSITY   = 400

# to classify acceleration state
ATOL = 0.1  # m/s^2, consistent with Analysis 2

# lane configurations
LANE_CONFIGS  = {
    'Inner Lane (2.5 m)':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Outer Lane (3.75 m)': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None


def aggregate_fd(df, max_density=MAX_DENSITY, delta=DELTA, min_obs=MIN_OBS_AGG):
    bins = np.arange(0, max_density + delta, delta)
    bin_centers = np.arange(0, max_density, delta) + delta / 2
    df = df.copy()
    df['Density_Bin'] = pd.cut(df['Density'], bins=bins, labels=bin_centers).astype(float)
    agg = (df.groupby(['Lane_Config', 'Density_Bin'])[['Flow', 'Speed']]
             .agg(['mean', 'count'])
             .reset_index())
    agg.columns = ['Lane_Config', 'Density_Bin', 
                   'Flow_mean', 'Flow_count', 
                   'Speed_mean', 'Speed_count']
    agg = agg[agg['Flow_count'] >= min_obs]
    return agg

# #############################################################################
# MAIN: Computing PFD Pseudo-States by Video
# #############################################################################
if COMPUTE_PSEUDO_STATES:
    pfd_df_all_X = None
    for video in CRB_Config.videos:
        print(f"... Processing video {video}.")
        counter = 0
        for part in CRB_Config.video_parts_X[video]:
            if not os.path.exists(f"../data/crb_traj/{video}_{part}_V3.txt"):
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
                
                df = determine_leader_V3(df, w_b=1.0)
                df.to_csv(f"../data/crb_traj/{video}_{part}_V3.txt", index=False)
            else:
                df = pd.read_csv(f"../data/crb_traj/{video}_{part}_V3.txt")
            
            # df['Effective_Width'] = 0.8 + 2*np.minimum(df['Delta_Y_Inner'], df['Delta_Y_Outer'])
            
            pfd_df = compute_pseudo_states_pfd_N2(df, CRB_Config.video_lane_widths[video], config=CRB_Config)
            pfd_df["Video"] = video
            pfd_df["Video_Part"] = part
            
            pfd_df['Accel_State'] = 'neutral'
            pfd_df.loc[pfd_df['v_Accel'] >  ATOL, 'Accel_State'] = 'accel'
            pfd_df.loc[pfd_df['v_Accel'] < -ATOL, 'Accel_State'] = 'decel'
            
            if pfd_df_all_X is None:
                pfd_df_all_X = pfd_df.copy()
            else:
                pfd_df_all_X = pd.concat((pfd_df_all_X, pfd_df))
            
            del pfd_df
            counter += 1
            print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
    gc.collect()    
    
    pfd_df_all_X.to_csv("../data/CRB_PseudoTrafficStates_ALLVideos_V3.txt", index=False) 
else:
    pfd_df_all_X = pd.read_csv("../data/CRB_PseudoTrafficStates_ALLVideos_V3.txt") 
# sys.exit(1)

# #############################################################################
# MAIN: PFD Analysis by Videos with SAME lane width
# #############################################################################
df_voronoi = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}.txt")
df_voronoi['Lane_Config'] = df_voronoi.apply(assign_lane, axis=1)
df_voronoi = df_voronoi[df_voronoi['Lane_Config'].notna()]

df = pfd_df_all_X.copy()
# Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
df = df[df['TTD'] <= 0.001]
# df = df[df['Leader_Problem'] == 1]

df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]

norm_col = 'Polar_Y_Dist'

if norm_col == 'Polar_Y_Dist':
    # Normalization 1
    df['Density'] = df['Density'] / (df['Polar_Y_Dist'] + 0.8)
    df['Flow'] = df['Flow'] / (df['Polar_Y_Dist'] + 0.8)
elif norm_col == 'Effective_Width':
    # Normalization 2
    df['Effective_Width'] = df['Effective_Width'].clip(upper=1.8+1.5)
    df['Density'] = df['Density'] / df['Effective_Width']
    df['Flow'] = df['Flow'] / df['Effective_Width']


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
col = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]
    agg = aggregate_fd(df_lane)
    axes[col].scatter(agg['Density_Bin'], agg['Flow_mean'],
                   color='black', s=10, alpha=0.5,
                   label='BFD', zorder=4)
    
    df_lane = df_voronoi[df_voronoi['Lane_Config'] == label]
    agg = aggregate_fd(df_lane)
    axes[col].scatter(agg['Density_Bin'], agg['Flow_mean'],
                   color='red', s=10, alpha=0.5,
                   label='Voronoi', zorder=4)

    axes[col].set_xlabel('Density [bic/km/m]')
    axes[col].set_ylabel('Flow [bic/h/m]')
    axes[col].set_title(f'{label}', fontweight='bold')
    axes[col].legend(fontsize=8)
    axes[col].set_xlim([0, MAX_DENSITY])
    axes[col].set_ylim(bottom=0)
    
    col = col + 1

fig.suptitle(
    f'BFD with normalization via {norm_col}',
    fontweight='bold', fontsize=13
)
fig.tight_layout()


colors = {'Inner Lane (2.5 m)': '#1f77b4', 'Outer Lane (3.75 m)': '#d62728'}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]

    # Assign density bins
    bins = np.arange(0, MAX_DENSITY + DELTA, DELTA)
    bin_centers = np.arange(0, MAX_DENSITY, DELTA) + DELTA / 2
    df_lane['Density_Bin'] = pd.cut(
        df_lane['Density'], bins=bins,
        labels=bin_centers).astype(float)

    counts = df_lane.groupby('Density_Bin')[norm_col].count()
    valid = counts[counts >= MIN_OBS_AGG].index
    stats = (df_lane[df_lane['Density_Bin'].isin(valid)]
             .groupby('Density_Bin')[norm_col]
             .agg(mean='mean', std='std',
                  q25=lambda x: x.quantile(0.25),
                  q75=lambda x: x.quantile(0.75))
             .reset_index())
    stats['Lane_Config'] = label
    stats['mean'] = pd.to_numeric(stats['mean'], errors='coerce')
    
    c = colors[label]
    axes[0].plot(stats['Density_Bin'], stats['mean'], 'o-', 
                 markersize=4, color=c, label=label)
    axes[0].fill_between(stats['Density_Bin'], stats['mean'] - stats['std'],
                         stats['mean'] + stats['std'], alpha=0.2, color=c)
    # axes[0].axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Centerline')
    # axes[0].axhline(0.0, color='gray', linestyle=':', linewidth=0.5)
    # axes[0].axhline(1.0, color='gray', linestyle=':', linewidth=0.5)
    
    axes[1].plot(stats['Density_Bin'], stats['q75'] - stats['q25'],
                 'o-', markersize=4, color=c, label=label)

axes[0].set_xlabel('Density (bic/km/m)')
axes[0].set_ylabel(f'{norm_col} (m)')
axes[0].set_title('Mean ± std')
axes[0].legend(fontsize=9)

axes[1].axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Uniform IQR ref.')
axes[1].set_xlabel('Density (bic/km/m)')
axes[1].set_ylabel(f'IQR of {norm_col} (m)')
axes[1].set_title('Lateral spread (IQR) vs density')
axes[1].legend(fontsize=9)

fig.suptitle(
    f'{norm_col} distribution per Density Bin',
    fontweight='bold', fontsize=13
)
fig.tight_layout()

plt.show()





