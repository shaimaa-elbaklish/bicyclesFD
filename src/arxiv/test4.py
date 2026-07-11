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

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# for voronoi
NUM_SECTORS = 8

# for aggregation
NORM_COL      = "Polar_Y_Dist" # "Effective_Width" or "Polar_Y_Dist" or "Lane_Width"
LEADER1_ONLY  = False
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 15    # for aggregated mean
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


def compute_pseudo_states_pfd_N2(df: pd.DataFrame, lane_width: float, 
                                 norm_col:str = "Polar_Y_Dist", 
                                 config = CRB_Config) -> pd.DataFrame:
    subdf = df.copy()
    subdf = subdf.sort_values(by=['Vehicle_ID', 'Frame_ID'], ascending=True)
    subdf = subdf.reset_index().drop(columns='index')
    
    # Round to reduce numerical noise in pseudo-state computation 
    subdf['Polar_X_Int'] = subdf['Polar_X_Int'].round(4)   # radians
    subdf['Polar_Y']     = subdf['Polar_Y'].round(2)       # meters
    subdf['Space_Hdwy']  = pd.to_numeric(subdf['Space_Hdwy'], errors='coerce')
    subdf['Space_Hdwy']  = subdf['Space_Hdwy'].round(2)    # meters

    subdf[['Next_Polar_X_Int', 'Next_Polar_Y', 'Next_Lane_Y']] = subdf.groupby('Vehicle_ID')[['Polar_X_Int', 'Polar_Y', 'Lane_Y']].shift(-1)
    subdf[['Next_Space_Hdwy', 'Next_Cartesian_Space_Hdwy']] = subdf.groupby('Vehicle_ID')[['Space_Hdwy', 'Cartesian_Space_Hdwy']].shift(-1)
    subdf[['Next_Polar_Y_Dist', 'Next_Effective_Width']] = subdf.groupby('Vehicle_ID')[['Polar_Y_Dist', 'Effective_Width']].shift(-1)
    subdf['Next_Preceding'] = subdf.groupby('Vehicle_ID')['Preceding'].shift(-1)
    subdf = subdf.drop(subdf[subdf["Frame_ID"]==subdf["Frame_ID"].max()].index)
    subdf = subdf.dropna()
    subdf = subdf[subdf["Lane_X"] >= config.circle_outer_radius - lane_width]
    
    FPS = config.sampling_freq
    num_vehicles = 2
    avg_bike_length = 1.8 # m 
    grouped = subdf[["Global_Time", "Vehicle_ID", "Preceding", "Polar_X", "Time_Hdwy",
                     "Polar_X_Int", "Next_Polar_X_Int", "Polar_Y", "Next_Polar_Y", 
                     "Space_Hdwy", "Next_Space_Hdwy", "Lane_Y", "Next_Lane_Y",
                     "Cartesian_Space_Hdwy", "Next_Cartesian_Space_Hdwy",
                     "Polar_Y_Dist", "Next_Polar_Y_Dist", 
                     "Effective_Width", "Next_Effective_Width", 
                     "Lateral_Inner_ID", "Lateral_Outer_ID", "Delta_Y_Inner", "Delta_Y_Outer",
                     "Next_Preceding", "Leader_Problem", "v_Accel"]].copy()
    
    grouped["TTT"] =  (1/FPS) * (num_vehicles-1) / 3600.0 # hour
    grouped["x0"] = grouped["Polar_X_Int"] * 0.5*(grouped["Polar_Y"] + grouped["Next_Polar_Y"])
    grouped["xt"] = grouped["Next_Polar_X_Int"] * 0.5*(grouped["Polar_Y"] + grouped["Next_Polar_Y"])
    
    grouped["xL0"] = grouped["x0"] + grouped["Space_Hdwy"]
    grouped["xLt"] = grouped["xt"] + grouped["Next_Space_Hdwy"]
    
    grouped["TTD"] = abs(grouped["xt"]-grouped["x0"]) / 1000.0 # km
    grouped["Area"] = 0.5*(1/FPS/3600.0)*(grouped["xL0"]-grouped["x0"] + grouped["xLt"]-grouped["xt"] + 2*avg_bike_length)/1000.0 # km.h
    grouped["Area"] = grouped["Area"].astype(np.float64).clip(lower=0)
    grouped = grouped[grouped['Area'] > 0]
    grouped["Density"] = grouped["TTT"] / grouped["Area"]
    grouped["Flow"] = grouped["TTD"] / grouped["Area"]
    grouped["Speed"] = grouped["Flow"] / grouped["Density"]
    grouped["Vehicle_IDs"] = grouped[["Preceding", "Vehicle_ID"]].values.tolist()
    
    # Lateral space normalization
    if norm_col == "Polar_Y_Dist":
        avg_bike_width = 0.8 # 1.15 if lane_width == 2.5 else 1.65
        # norm_width = (avg_bike_width + 0.5*grouped["Polar_Y_Dist"] + 0.5*grouped["Next_Polar_Y_Dist"])
        norm_width = (avg_bike_width + grouped["Polar_Y_Dist"])
    elif norm_col == "Effective_Width":
        # norm_width = (0.5*grouped["Effective_Width"] + 0.5*grouped["Next_Effective_Width"])
        norm_width = grouped["Effective_Width"]
    else:
        norm_width = lane_width
    grouped["Density"] = grouped["Density"] / norm_width
    grouped["Flow"] = grouped["Flow"] / norm_width
    
    grouped = grouped[["Global_Time", "Vehicle_IDs", "Density", "Flow", "Speed", 
                       "Area", "TTT", "TTD", "Polar_Y", "Polar_X", "Time_Hdwy", 
                       "Space_Hdwy", "Cartesian_Space_Hdwy", 
                       "Polar_Y_Dist", "Effective_Width", 
                       "Lateral_Inner_ID", "Lateral_Outer_ID", "Delta_Y_Inner", "Delta_Y_Outer",
                       "Leader_Problem", "v_Accel"]]
    
    grouped = grouped.dropna()
    return grouped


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
pfd_df_all_X = None
for video in CRB_Config.videos:
    print(f"... Processing video {video}.")
    counter = 0
    for part in CRB_Config.video_parts_X[video]:
        if not os.path.exists(f"../data/crb_traj/{video}_{part}_V6.txt"):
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
            
            df = determine_leader_V3(df, w_b=0.8, max_lane_width=CRB_Config.video_lane_widths[video])
            df.to_csv(f"../data/crb_traj/{video}_{part}_V6.txt", index=False)
        else:
            df = pd.read_csv(f"../data/crb_traj/{video}_{part}_V6.txt")
        
        pfd_df = compute_pseudo_states_pfd_N2(df, CRB_Config.video_lane_widths[video], 
                                              norm_col=NORM_COL, config=CRB_Config)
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

# #############################################################################
# MAIN: PFD Analysis by Videos with SAME lane width
# #############################################################################
df_voronoi = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}.txt")
df_voronoi['Lane_Config'] = df_voronoi.apply(assign_lane, axis=1)
df_voronoi = df_voronoi[df_voronoi['Lane_Config'].notna()]

df = pfd_df_all_X.copy()
# Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
df = df[df['TTD'] < 0.001]
if LEADER1_ONLY:
    df = df[df['Leader_Problem'] == 1]

df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]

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
    f'BFD with normalization via {NORM_COL}',
    fontweight='bold', fontsize=13
)
fig.tight_layout()
plt.show()
# sys.exit(1)

if NORM_COL in ["Effective_Width", "Polar_Y_Dist"]:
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
    
        counts = df_lane.groupby('Density_Bin')[NORM_COL].count()
        valid = counts[counts >= MIN_OBS_AGG].index
        stats = (df_lane[df_lane['Density_Bin'].isin(valid)]
                 .groupby('Density_Bin')[NORM_COL]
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
    axes[0].set_ylabel(f'{NORM_COL} (m)')
    axes[0].set_title('Mean ± std')
    axes[0].legend(fontsize=9)
    
    axes[1].axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Uniform IQR ref.')
    axes[1].set_xlabel('Density (bic/km/m)')
    axes[1].set_ylabel(f'IQR of {NORM_COL} (m)')
    axes[1].set_title('Lateral spread (IQR) vs density')
    axes[1].legend(fontsize=9)
    
    fig.suptitle(
        f'{NORM_COL} distribution per Density Bin',
        fontweight='bold', fontsize=13
    )
    fig.tight_layout()


# Plot accel/Decel symmetry per density bin
colors = {'Inner Lane (2.5 m)': '#1f77b4', 'Outer Lane (3.75 m)': '#d62728'}
fig, axes = plt.subplots(2, 2, figsize=(16, 5))
col = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]
    agg_all = aggregate_fd(df_lane)
    
    # Compute mean flow per bin per state
    dfs = {}
    for state in ['accel', 'decel']:
        grp = df_lane[df_lane['Accel_State'] == state].copy()
        agg = aggregate_fd(grp) #, min_obs=max(int(0.5*MIN_OBS_AGG), 15))
        agg = (agg.drop(columns=['Speed_count'])
               .rename(
                   columns={'Flow_mean': f'q_{state}', 'Speed_mean': f'v_{state}', 'Flow_count': f'N_{state}'}
                ))
        dfs[state] = agg
    # Merge accel and decel for ratio computation
    merged = agg_all.merge(dfs['accel'], on=['Density_Bin', 'Lane_Config'], how='inner')
    merged = merged.merge(dfs['decel'], on=['Density_Bin', 'Lane_Config'], how='inner')
    
    # merged['q_accel'] = merged['q_accel'] * (2*merged['N_accel']/merged['Flow_count'])
    # merged['q_decel'] = merged['q_decel'] * (2*merged['N_decel']/merged['Flow_count'])
    # merged['q_mean'] = 0.5 * (merged['q_accel'] + merged['q_decel'])
    
    merged['ratio'] = merged['q_accel'] / merged['q_decel']
    merged['q_diff_accel'] = merged['q_accel'] - merged['Flow_mean']
    merged['q_diff_decel'] = merged['q_decel'] - merged['Flow_mean']
    
    axes[0, col].scatter(merged['Density_Bin'], merged['Flow_mean'],
                   color='black', s=10, alpha=0.5,
                   label='Aggregated', zorder=4)
    
    # axes[0, col].scatter(merged['Density_Bin'], merged['q_mean'],
    #                color='red', s=10, alpha=0.5,
    #                label='Mean', zorder=4)
    
    axes[0, col].scatter(merged['Density_Bin'], merged['q_accel'],
                   color='steelblue', marker='^', s=10, alpha=0.5,
                   label='Accelerating', zorder=2)
    axes[0, col].scatter(merged['Density_Bin'], merged['q_decel'],
                   color='coral', marker='v', s=10, alpha=0.5,
                   label='Decelerating', zorder=2)
    col = col + 1
    
    c = colors[label]
    axes[1, 0].axhline(1.0, color='black', linestyle='--',
                   linewidth=1.2, label='Perfect symmetry (ratio = 1)',
                   zorder=5)
    axes[1, 0].axhspan(0.9, 1.1, alpha=0.12, color='green',
                   label='±10% band')

    # Color points by distance from 1.0
    axes[1, 0].scatter(merged['Density_Bin'], merged['ratio'],
                   color=c, s=25, alpha=0.8, zorder=3)

    # Mean ratio annotation
    mean_ratio = merged['ratio'].mean()
    std_ratio  = merged['ratio'].std()
    axes[1, 0].axhline(mean_ratio, color=c, linestyle=':',
                   linewidth=1.5,
                   label=f'Mean: {mean_ratio:.3f} ± {std_ratio:.3f}')
    
    
    axes[1, 1].axhline(0.0, color='black', linestyle='--',
                   linewidth=1.2, label='Perfect symmetry (Difference = 0)',
                   zorder=5)
    axes[1, 1].scatter(merged['Density_Bin'], merged['q_diff_accel'],
                   color=c, marker='^', s=25, alpha=0.8, zorder=3)
    axes[1, 1].scatter(merged['Density_Bin'], merged['q_diff_decel'],
                   color=c, marker='v', s=25, alpha=0.8, zorder=3)

    # Mean ratio annotation
    mean_diff = merged['q_diff_accel'].mean()
    std_diff  = merged['q_diff_accel'].std()
    axes[1, 1].axhline(mean_diff, color=c, linestyle=':',
                   linewidth=1.5,
                   label=f'Mean: {mean_ratio:.3f} ± {std_ratio:.3f}')
    mean_diff = merged['q_diff_decel'].mean()
    std_diff  = merged['q_diff_decel'].std()
    axes[1, 1].axhline(mean_diff, color=c, linestyle=':',
                   linewidth=1.5,
                   label=f'Mean: {mean_ratio:.3f} ± {std_ratio:.3f}')

plt.show()





