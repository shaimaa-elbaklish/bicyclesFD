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
import pathlib
import warnings
warnings.simplefilter('ignore', RuntimeWarning) # Ignore all RuntimeWarnings
warnings.simplefilter('ignore', UserWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pedpy import load_trajectory

from _log_config import create_log_file
create_log_file(logfile = "../logs/TEST2_CRB_FD_Validation.log")
from _log_config import logger, enable_logging_overwrite, enable_logging_append
enable_logging_overwrite()

from _constants import CRB_Config
from tools_voronoi import prepare_data_pedpy, define_measurement_setup
from tools_voronoi import compute_voronoi_states
from tools_voronoi import INCLUDE_CUTOFF
# from tools_bfd import aggregate_fd

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()
COMPUTE_PSEUDO_STATES = True

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# for Voronoi method
NUM_SECTORS = 25

# for SSD method
MIN_BIKES = 2

# for aggregation
MIN_OBS = 50

# #############################################################################
# MAIN: Computing PFD Pseudo-States by Video
# #############################################################################
if COMPUTE_PSEUDO_STATES:    
    ts_df_all_X = None
    for video in CRB_Config.videos:
        print(f"... Processing video {video}.")
        walkable_area, measurement_areas = define_measurement_setup(NUM_SECTORS, CRB_Config.video_lane_widths[video])
        counter = 0
        for part in CRB_Config.video_parts_X[video]:
            filepath = f"../data/pedpy_traj/{video}_{part}.txt"
            if not os.path.exists(filepath):
                df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
                df = prepare_data_pedpy(df, CRB_Config.video_lane_widths[video], config=CRB_Config)
                df.to_csv(filepath, index=False, sep='\t', header=False)
            traj = load_trajectory(
                trajectory_file=pathlib.Path(filepath),
                default_frame_rate=25,
                default_unit='m'
            )
            ts_df, individual_joined = compute_voronoi_states(traj, walkable_area, measurement_areas)
            ts_df["Video"] = video
            ts_df["Video_Part"] = part
            if INCLUDE_CUTOFF:
                individual_joined.to_csv(f"../data/pedpy_traj/{video}_{part}_individual_voronoi_cutoff.txt", index=False)
            else:
                individual_joined.to_csv(f"../data/pedpy_traj/{video}_{part}_individual_voronoi.txt", index=False)
            
            if ts_df_all_X is None:
                ts_df_all_X = ts_df.copy()
            else:
                ts_df_all_X = pd.concat((ts_df_all_X, ts_df))
            
            del ts_df
            counter += 1
            print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
    gc.collect()    
    
    if INCLUDE_CUTOFF:
        ts_df_all_X.to_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}_cutoff.txt", index=False)
    else:
        ts_df_all_X.to_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}.txt", index=False)
    print("DONE!")
    sys.exit(1)
else:
    pass
    # ts_df_all_X = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}.txt")

# #############################################################################
# MAIN: sensitivity analysis to find where FD shape stabilizes
# #############################################################################
# NUM_SECTORS_LIST = [4, 5, 6, 7, 8, 10, 12, 15, 18, 20]
NUM_SECTORS_LIST = [5, 6, 7, 8]
DELTA = 1.0
MAX_DENSITY = 400
MIN_OBS = 50

lane_configs = [
    (CRB_Config.videos[:-3],  "Inner Lane (2.5 m)",  2.5),
    (CRB_Config.videos[-3:],  "Outer Lane (3.75 m)", 3.75),
]

def assign_lane_config(df):
    df = df.copy()
    df['Lane_Config'] = None
    df['Lane_Width'] = None
    for videos, label, width in lane_configs:
        mask = df['Video'].isin(videos)
        df.loc[mask, 'Lane_Config'] = label
        df.loc[mask, 'Lane_Width'] = width
    return df[df['Lane_Config'].notna()]


def aggregate_fd(df, max_density=MAX_DENSITY, delta=DELTA, min_obs=MIN_OBS):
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

# --- Load all datasets ---
all_data = {}
for ns in NUM_SECTORS_LIST:
    df = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{ns}.txt")
    df = assign_lane_config(df)
    all_data[ns] = df

# =============================================================================
# Plot 1: FD scatter for each NUM_SECTORS, both lanes
# =============================================================================
fig, axes = plt.subplots(len(NUM_SECTORS_LIST), 2, 
                          figsize=(12, 3 * len(NUM_SECTORS_LIST)),
                          sharex=True, sharey=True)

for row_idx, ns in enumerate(NUM_SECTORS_LIST):
    df = all_data[ns]
    agg = aggregate_fd(df)
    for col_idx, (_, label, width) in enumerate(lane_configs):
        ax = axes[row_idx, col_idx]
        sub = agg[agg['Lane_Config'] == label]
        ax.scatter(sub['Density_Bin'], sub['Flow_mean'], s=4, color='steelblue')
        ax.set_xlim(0, MAX_DENSITY)
        ax.set_ylim(0, 2500)
        if col_idx == 0:
            ax.set_ylabel(f'N={ns}\nFlow [bic/h/m]', fontsize=9)
        if row_idx == 0:
            ax.set_title(label)
        if row_idx == len(NUM_SECTORS_LIST) - 1:
            ax.set_xlabel('Density [bic/km/m]')

plt.suptitle('Voronoi FD sensitivity to NUM_SECTORS', y=1.01)
plt.tight_layout()
# plt.savefig('voronoi_fd_sensitivity_scatter.png', dpi=150)
plt.show()


# =============================================================================
# Plot 2: Aggregated FD curves overlaid — one panel per lane
# =============================================================================
# colors = plt.cm.viridis(np.linspace(0, 1, len(NUM_SECTORS_LIST)))
colors = [plt.cm.tab20(i) for i in range(len(NUM_SECTORS_LIST))]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for col_idx, (_, label, width) in enumerate(lane_configs):
    ax = axes[col_idx]
    for ns_idx, ns in enumerate(NUM_SECTORS_LIST):
        agg = aggregate_fd(all_data[ns])
        sub = agg[agg['Lane_Config'] == label]
        ax.scatter(sub['Density_Bin'], sub['Flow_mean'], 
                   color=colors[ns_idx], s=4, alpha=0.75,
                   label=f'N={ns}')
    ax.set_xlabel('Density [bic/km/m]')
    ax.set_ylabel('Flow [bic/h/m]')
    ax.set_title(f'Aggregated FD — {label}')
    ax.legend(fontsize=8)
    ax.set_xlim(0, MAX_DENSITY)
    ax.set_ylim(0, 2500)

plt.tight_layout()
# plt.savefig('voronoi_fd_sensitivity_aggregated.png', dpi=150)
plt.show()
# sys.exit(1)

# =============================================================================
# Plot 3: Summary statistics vs NUM_SECTORS — stability diagnostic
# =============================================================================
stats_records = []
for ns in NUM_SECTORS_LIST:
    df = all_data[ns]
    for _, label, width in lane_configs:
        sub = df[df['Lane_Config'] == label]
        stats_records.append({
            'NUM_SECTORS': ns,
            'Lane_Config': label,
            'mean_density': sub['Density'].mean(),
            'p99_density':  sub['Density'].quantile(0.99),
            'max_density':  sub['Density'].max(),
            'mean_flow':    sub['Flow'].mean(),
            'n_obs':        len(sub),
        })

stats_df = pd.DataFrame(stats_records)
print(stats_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
colors_lane = {'Inner Lane (2.5 m)': '#1f77b4', 'Outer Lane (3.75 m)': '#d62728'}

for _, label, _ in lane_configs:
    sub = stats_df[stats_df['Lane_Config'] == label]
    c = colors_lane[label]
    axes[0].plot(sub['NUM_SECTORS'], sub['mean_density'], 'o-', color=c, label=label)
    axes[1].plot(sub['NUM_SECTORS'], sub['p99_density'],  'o-', color=c, label=label)
    axes[2].plot(sub['NUM_SECTORS'], sub['n_obs'],        'o-', color=c, label=label)

axes[0].set_title('Mean density vs NUM_SECTORS')
axes[1].set_title('99th pct density vs NUM_SECTORS')
axes[2].set_title('Number of observations vs NUM_SECTORS')
for ax in axes:
    ax.set_xlabel('NUM_SECTORS')
    ax.legend(fontsize=8)
    ax.set_xticks(NUM_SECTORS_LIST)

plt.tight_layout()
# plt.savefig('voronoi_fd_sensitivity_stats.png', dpi=150)
plt.show()


# Find the maximum NUM_SECTORS satisfying mean cyclists per sector per frame >= MIN_BIKES
MIN_BIKES = 5

for ns in NUM_SECTORS_LIST:
    df = all_data[ns]
    # Count cyclists per frame per sector proxy:
    # total observations / (num_frames * num_sectors)
    for _, label, width in lane_configs:
        sub = df[df['Lane_Config'] == label]
        # Each row is one sector-frame observation
        # Voronoi density * sector area * (1/1000) gives approx cyclist count
        mean_radius = 15.0 - width / 2
        sector_arc = 2 * np.pi * mean_radius / ns
        sector_area = sector_arc * width  # approximate sector area in m²
        # density in bic/km/m = bic/1000m/m → bic/m² = density/1000
        sub = sub[sub['Density'] > 0].copy()
        sub['n_bikes_approx'] = sub['Density'] / 1000 * sector_area
        print(f"N={ns}, {label}: mean bikes/sector/frame ≈ {sub['n_bikes_approx'].mean():.2f}")

