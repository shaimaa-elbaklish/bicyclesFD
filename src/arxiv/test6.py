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

from shapely import wkt
from outliers import smirnov_grubbs as grubbs

# CONSTANT for BFD
from _log_config import create_log_file
create_log_file(logfile = "../logs/TEST6_CRB_FD_Analysis.log")
from _log_config import logger, enable_logging_overwrite
enable_logging_overwrite()

from _constants import CRB_Config
from tools_data import compute_lane_coordinates
from tools_data import determine_leader_V2

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# for voronoi
INDIVIDUAL = False
INCLUDE_CUTOFF = False
NUM_SECTORS = 20

# for aggregation
LEADER1_ONLY  = False
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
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
    subdf[['Next_Polar_Y_Dist', 'Next_Preceding']] = subdf.groupby('Vehicle_ID')[['Polar_Y_Dist', 'Preceding']].shift(-1)
    subdf = subdf.drop(subdf[subdf["Frame_ID"]==subdf["Frame_ID"].max()].index)
    subdf = subdf.dropna()
    subdf = subdf[subdf["Lane_X"] >= config.circle_outer_radius - lane_width]
    
    FPS = config.sampling_freq
    num_vehicles = 2
    avg_bike_length, avg_bike_width, lateral_tol = 1.8, 0.8, 0.2 # m 
    grouped = subdf[["Global_Time", "Vehicle_ID", "Preceding", "Polar_X", "Time_Hdwy",
                     "Polar_X_Int", "Next_Polar_X_Int", "Polar_Y", "Next_Polar_Y", 
                     "Space_Hdwy", "Next_Space_Hdwy", "Lane_Y", "Next_Lane_Y",
                     "Cartesian_Space_Hdwy", "Next_Cartesian_Space_Hdwy",
                     "Polar_Y_Dist", "Next_Polar_Y_Dist", 
                     "Next_Preceding", "Leader_Problem", "v_Accel"]].copy()
    
    grouped["TTT"] =  (1/FPS) * (num_vehicles-1) / 3600.0 # hour   
    grouped["TTD"] = abs(grouped["Next_Lane_Y"]-grouped["Lane_Y"]) / 1000.0 # km
    
    grouped["Space_Hdwy"] = grouped["Space_Hdwy"] + avg_bike_length
    grouped["Next_Space_Hdwy"] = grouped["Next_Space_Hdwy"] + avg_bike_length
    grouped["Polar_Y_Dist"] = grouped["Polar_Y_Dist"] + avg_bike_width + lateral_tol
    grouped["Next_Polar_Y_Dist"] = grouped["Next_Polar_Y_Dist"] + avg_bike_width + lateral_tol
    grouped["Mid_Space_Hdwy"] = (grouped["Space_Hdwy"] + grouped["Next_Space_Hdwy"]) / 2.0
    grouped["Mid_Polar_Y_Dist"] = (grouped["Polar_Y_Dist"] + grouped["Next_Polar_Y_Dist"]) / 2.0
    grouped["Volume"] = (1/FPS/3600.0) * (
        (grouped["Space_Hdwy"]/1000.0) * grouped["Polar_Y_Dist"] + 
        (grouped["Next_Space_Hdwy"]/1000.0) * grouped["Next_Polar_Y_Dist"] +
        4 * (grouped["Mid_Space_Hdwy"]/1000.0) * grouped["Mid_Polar_Y_Dist"]
    ) / 6.0
    grouped["Volume"] = grouped["Volume"].astype(np.float64).clip(lower=0)
    grouped = grouped[grouped['Volume'] > 0]
    
    grouped["Density"] = grouped["TTT"] / grouped["Volume"]
    grouped["Flow"] = grouped["TTD"] / grouped["Volume"]
    grouped["Speed"] = grouped["Flow"] / grouped["Density"]
    grouped["Vehicle_IDs"] = grouped[["Preceding", "Vehicle_ID"]].values.tolist()
        
    grouped = grouped[["Global_Time", "Vehicle_IDs", "Density", "Flow", "Speed", 
                       "Volume", "TTT", "TTD", "Polar_Y", "Polar_X", "Time_Hdwy", 
                       "Space_Hdwy", "Cartesian_Space_Hdwy", "Polar_Y_Dist", 
                       "Leader_Problem", "v_Accel"]]
    
    grouped = grouped.dropna()
    return grouped


def aggregate_fd(df, max_density=MAX_DENSITY, delta=DELTA, min_obs=MIN_OBS_AGG,
                 compute_prob_stats=False):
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
    
    if compute_prob_stats:
        # Problem participation per bin
        prob_counts = (df.groupby(['Lane_Config', 'Density_Bin', 'Leader_Problem'])
                         .size()
                         .unstack(fill_value=0)
                         .reset_index())
        prob_counts.columns.name = None
        # Rename so columns are always present even if a problem never occurs
        for p in [1, 21, 22]:
            if p not in prob_counts.columns:
                prob_counts[p] = 0
        prob_counts = prob_counts.rename(columns={1: 'n_P1', 21: 'n_P2a', 22: 'n_P2b'})

        total = prob_counts[['n_P1', 'n_P2a', 'n_P2b']].sum(axis=1)
        prob_counts['f_P1']  = prob_counts['n_P1']  / total   # participation fraction
        prob_counts['f_P2a'] = prob_counts['n_P2a'] / total
        prob_counts['f_P2b'] = prob_counts['n_P2b'] / total
        prob_counts['majority'] = (prob_counts[['n_P1', 'n_P2a', 'n_P2b']]
                                    .idxmax(axis=1)
                                    .map({'n_P1': 1, 'n_P2a': 21, 'n_P2b': 22}))

        agg = agg.merge(prob_counts, on=['Lane_Config', 'Density_Bin'], how='left')
    
    return agg

# #############################################################################
# MAIN: Computing PFD Pseudo-States by Video
# #############################################################################
pfd_df_all_X = None
for video in CRB_Config.videos:
    print(f"... Processing video {video}.")
    counter = 0
    for part in CRB_Config.video_parts_X[video]:
        if not os.path.exists(f"../data/crb_traj/{video}_{part}_V2b.txt"):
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
            
            df = determine_leader_V2(df, 
                                     polarX_max_threshold=max(60, 1.5*360/(df['Vehicle_ID'].nunique()-1))*np.pi/180,
                                     polarY_threshold=0.5, 
                                     max_lane_width=CRB_Config.video_lane_widths[video])
            df.to_csv(f"../data/crb_traj/{video}_{part}_V2b.txt", index=False)
        else:
            df = pd.read_csv(f"../data/crb_traj/{video}_{part}_V2b.txt")
        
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

# #############################################################################
# MAIN: PFD Analysis by Videos with SAME lane width
# #############################################################################
if INDIVIDUAL and not INCLUDE_CUTOFF:
    df_voronoi = None
    for video in CRB_Config.videos:
        for part in CRB_Config.video_parts_X[video]:
            tmp = pd.read_csv(f"../data/pedpy_traj/{video}_{part}_individual_voronoi.txt")
            tmp['polygon'] = tmp['polygon'].apply(wkt.loads)
            tmp['area'] = tmp['polygon'].apply(lambda p: p.area)
            tmp['area_clipped'] = tmp['area'].clip(lower=1.8)
            tmp['density_clipped'] = 1 / tmp['area_clipped']
            tmp['flow_clipped'] = tmp['density_clipped'] * tmp['speed']
            tmp = tmp.rename(columns={'speed': 'Speed', 'flow_clipped': 'Flow', 'density_clipped': 'Density'})
            tmp['Density'] = tmp['Density']*1000.0 # bic/km/m
            tmp['Flow'] = tmp['Flow']*3600.0 # bic/h/m
            tmp['Speed'] = tmp['Speed']*3.6 # km/h
            tmp['Video'] = video
            tmp['Video_Part'] = part
            if df_voronoi is None:
                df_voronoi = tmp.copy()
            else:
                df_voronoi = pd.concat((df_voronoi, tmp), ignore_index=True)
else:
    if INCLUDE_CUTOFF:
        df_voronoi = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}_cutoff.txt")
    else:
        df_voronoi = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}.txt")
df_voronoi['Lane_Config'] = df_voronoi.apply(assign_lane, axis=1)
df_voronoi = df_voronoi[df_voronoi['Lane_Config'].notna()]

df = pfd_df_all_X.copy()
# Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
df = df[df['TTD'] < 0.0004]
if LEADER1_ONLY:
    df = df[df['Leader_Problem'] == 1]

df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]

# fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# col = 0
# for label, cfg in LANE_CONFIGS.items():
#     df_lane = df[df['Lane_Config'] == label]
#     agg = aggregate_fd(df_lane)
#     axes[col].scatter(agg['Density_Bin'], agg['Flow_mean'],
#                    color='black', s=10, alpha=0.5,
#                    label='BFD', zorder=4)
    
#     df_lane = df_voronoi[df_voronoi['Lane_Config'] == label]
#     agg = aggregate_fd(df_lane)
#     axes[col].scatter(agg['Density_Bin'], agg['Flow_mean'],
#                    color='red', s=10, alpha=0.5,
#                    label='Voronoi', zorder=4)

#     axes[col].set_xlabel('Density [bic/km/m]')
#     axes[col].set_ylabel('Flow [bic/h/m]')
#     axes[col].set_title(f'{label}', fontweight='bold')
#     axes[col].legend(fontsize=8)
#     axes[col].set_xlim([0, MAX_DENSITY])
#     axes[col].set_ylim([0, 3000])
    
#     col = col + 1

# fig.suptitle('BFD', fontweight='bold', fontsize=13)
# fig.tight_layout()
# plt.show()

MAJORITY_COLOR = {1: '#2C6FAC', 21: '#E88C2A', 22: '#C0392B'}
MAJORITY_LABEL = {1: 'P1 majority', 21: 'P2a majority', 22: 'P2b majority'}

fig, axes = plt.subplots(2, 2, figsize=(7*2, 10), sharey='row')
col = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df_voronoi[df_voronoi['Lane_Config'] == label]
    vor = aggregate_fd(df_lane, compute_prob_stats=False)
    
    df_lane = df[df['Lane_Config'] == label]
    data = aggregate_fd(df_lane, compute_prob_stats=True)

    # --- Row 0: majority label ---
    ax = axes[0, col]
    ax.scatter(vor['Density_Bin'], vor['Flow_mean'],
               c='#aaa', s=25, alpha=0.4, zorder=0, label='Voronoi')
    for prob, color in MAJORITY_COLOR.items():
        sub = data[data['majority'] == prob]
        ax.scatter(sub['Density_Bin'], sub['Flow_mean'],
                   c=color, s=50, zorder=2, label=MAJORITY_LABEL[prob])
    ax.set_title(f'{label} — majority problem')
    ax.set_xlabel('Density [bic/km/m]')
    ax.set_xlim(0, MAX_DENSITY); ax.set_ylim(0)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    if col == 0:
        ax.set_ylabel('Flow [bic/h/m]')
        ax.legend(fontsize=9, frameon=False)

    # --- Row 1: P1 participation fraction (continuous) ---
    ax = axes[1, col]
    ax.scatter(vor['Density_Bin'], vor['Flow_mean'],
               c='#aaa', s=25, alpha=0.4, zorder=0)
    sc = ax.scatter(data['Density_Bin'], data['Flow_mean'],
                    c=data['f_P1'], cmap='RdYlGn',
                    vmin=0, vmax=1, s=50, zorder=2)
    ax.set_title(f'{label} — P1 participation fraction')
    ax.set_xlabel('Density [bic/km/m]')
    ax.set_xlim(0, MAX_DENSITY); ax.set_ylim(0)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    if col == 0:
        ax.set_ylabel('Flow [bic/h/m]')
    plt.colorbar(sc, ax=ax, label='fraction P1', pad=0.02)
    col = col + 1

plt.suptitle('BFD coloured by leader assignment composition', y=1.01)
plt.tight_layout()
plt.show()
# sys.exit(1)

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

    counts = df_lane.groupby('Density_Bin')['Polar_Y_Dist'].count()
    valid = counts[counts >= MIN_OBS_AGG].index
    stats = (df_lane[df_lane['Density_Bin'].isin(valid)]
             .groupby('Density_Bin')['Polar_Y_Dist']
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
axes[0].set_ylabel('Polar_Y_Dist (m)')
axes[0].set_title('Mean ± std')
axes[0].legend(fontsize=9)

axes[1].axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Uniform IQR ref.')
axes[1].set_xlabel('Density (bic/km/m)')
axes[1].set_ylabel('IQR of Polar_Y_Dist (m)')
axes[1].set_title('Lateral spread (IQR) vs density')
axes[1].legend(fontsize=9)

fig.suptitle(
    'Polar_Y_Dist distribution per Density Bin',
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





