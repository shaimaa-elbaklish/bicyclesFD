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
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from _constants import CRB_Config
CRB_Config = CRB_Config()

# #############################################################################
# MAIN R1: Pseudo-state distribution by lateral distribution
# #############################################################################
ATOL          = 0.1
DELTA         = 0.3   # density bin width, consistent with paper
MIN_OBS_AGG   = 50    # for aggregated mean — consistent with paper
MAX_DENSITY   = 160
OUTER_RADIUS  = 15.0
LANE_CONFIGS  = {
    'Inner Lane (2.5 m)':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Outer Lane (3.75 m)': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}

pfd_df_all_X = pd.read_csv("../data/CRB_PseudoTrafficStates_ALLVideos_V2.txt") 
# ── classify acceleration state ─────────────────────────────
pfd_df_all_X['Accel_State'] = 'neutral'
pfd_df_all_X.loc[pfd_df_all_X['v_Accel'] >  ATOL, 'Accel_State'] = 'accel'
pfd_df_all_X.loc[pfd_df_all_X['v_Accel'] < -ATOL, 'Accel_State'] = 'decel'
# Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
# pfd_df_all_X = pfd_df_all_X[pfd_df_all_X['Flow'] <= 3000]
pfd_df_all_X = pfd_df_all_X[pfd_df_all_X['TTD'] <= 0.001]
# ── END NEW ───────────────────────────────────────────────────────

df = pfd_df_all_X.copy()
df['Lateral_Offset'] = OUTER_RADIUS - df['Polar_Y'] # 0 = outer wall, positive = inward
# df = df[df['Lateral_Offset'] >= -0.5]  # trim extreme out-of-bounds

# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None

df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]

MAX_DENSITY   = 400
df['Density'] = df.apply(
    lambda r: r['Density'] * LANE_CONFIGS[r['Lane_Config']]['width'], axis=1
)
df['Flow'] = df.apply(
    lambda r: r['Flow'] * LANE_CONFIGS[r['Lane_Config']]['width'], axis=1
)
df['Density'] = df['Density'] / (df['Polar_Y_Dist'] + 0.8)
df['Flow'] = df['Flow'] / (df['Polar_Y_Dist'] + 0.8)



df['Lateral_Norm'] = df.apply(
    lambda r: r['Lateral_Offset'] / LANE_CONFIGS[r['Lane_Config']]['width'], axis=1
).clip(0, 1.2)  # allow slight overshoot but cap outliers

# Density bins
bins = np.arange(0, MAX_DENSITY + DELTA, DELTA)
bin_centers = np.arange(0, MAX_DENSITY, DELTA) + DELTA / 2
df['Density_Bin'] = pd.cut(df['Density'], bins=bins, labels=bin_centers).astype(float)

# Filter valid bins per lane config
records = []
for label, cfg in LANE_CONFIGS.items():
    sub = df[df['Lane_Config'] == label]
    counts = sub.groupby('Density_Bin')['Lateral_Norm'].count()
    valid = counts[counts >= MIN_OBS_AGG].index
    stats = (sub[sub['Density_Bin'].isin(valid)]
             .groupby('Density_Bin')['Lateral_Norm']
             .agg(mean='mean', std='std',
                  q25=lambda x: x.quantile(0.25),
                  q75=lambda x: x.quantile(0.75))
             .reset_index())
    stats['Lane_Config'] = label
    records.append(stats)

stats_all = pd.concat(records)

# --- Plot: normalized lateral offset vs density, both lanes ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = {'Inner Lane (2.5 m)': '#1f77b4', 'Outer Lane (3.75 m)': '#d62728'}

for label, grp in stats_all.groupby('Lane_Config'):
    c = colors[label]
    axes[0].plot(grp['Density_Bin'], grp['mean'], 'o-', 
                 markersize=4, color=c, label=label)
    axes[0].fill_between(grp['Density_Bin'], grp['mean'] - grp['std'],
                         grp['mean'] + grp['std'], alpha=0.2, color=c)

axes[0].axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Centerline')
axes[0].axhline(0.0, color='gray', linestyle=':', linewidth=0.5)
axes[0].axhline(1.0, color='gray', linestyle=':', linewidth=0.5)
axes[0].set_xlabel('Density (bic/km/m)')
axes[0].set_ylabel('Normalized lateral offset (0=outer, 1=inner)')
axes[0].set_title('Mean ± std normalized lateral position')
axes[0].legend(fontsize=9)

# IQR spread as proxy for utilization uniformity
for label, grp in stats_all.groupby('Lane_Config'):
    c = colors[label]
    axes[1].plot(grp['Density_Bin'], grp['q75'] - grp['q25'],
                 'o-', markersize=4, color=c, label=label)

axes[1].axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Uniform IQR ref.')
axes[1].set_xlabel('Density (bic/km/m)')
axes[1].set_ylabel('IQR of normalized lateral offset')
axes[1].set_title('Lateral spread (IQR) vs density')
axes[1].legend(fontsize=9)

plt.tight_layout()
# plt.savefig('lateral_utilization_by_lane.png', dpi=150)
plt.show()


stats_ydist = []
for label, cfg in LANE_CONFIGS.items():
    sub = df[df['Lane_Config'] == label]
    counts = sub.groupby('Density_Bin')['Polar_Y_Dist'].count()
    valid = counts[counts >= MIN_OBS_AGG].index
    s = (sub[sub['Density_Bin'].isin(valid)]
         .groupby('Density_Bin')['Polar_Y_Dist']
         .agg(mean='mean', std='std',
              q25=lambda x: x.quantile(0.25),
              median='median',
              q75=lambda x: x.quantile(0.75))
         .reset_index())
    s['Lane_Config'] = label
    stats_ydist.append(s)

stats_ydist = pd.concat(stats_ydist)


fig, axes = plt.subplots(2, 2, figsize=(14, 10))
colors = {'Inner Lane (2.5 m)': '#1f77b4', 'Outer Lane (3.75 m)': '#d62728'}

for col_idx, (label, cfg) in enumerate(LANE_CONFIGS.items()):
    sub = df[df['Lane_Config'] == label].copy()
    counts = sub.groupby('Density_Bin')['Polar_Y_Dist'].count()
    valid = counts[counts >= MIN_OBS_AGG].index
    sub_valid = sub[sub['Density_Bin'].isin(valid)]
    grp = stats_ydist[stats_ydist['Lane_Config'] == label]
    c = colors[label]

    # --- Row 0: mean ± std + IQR ---
    ax = axes[0, col_idx]
    ax.plot(grp['Density_Bin'], grp['mean'], 'o-', markersize=3, color=c, label='Mean')
    ax.fill_between(grp['Density_Bin'],
                    grp['mean'] - grp['std'], grp['mean'] + grp['std'],
                    alpha=0.2, color=c, label='±1 std')
    ax.fill_between(grp['Density_Bin'], grp['q25'], grp['q75'],
                    alpha=0.3, color=c, label='IQR')
    ax.plot(grp['Density_Bin'], grp['median'], '--', linewidth=1,
            color=c, alpha=0.7, label='Median')
    ax.axhline(0.4, color='gray', linestyle='--', linewidth=0.8,
               label='w_b/2 = 0.4m')
    ax.axhline(cfg['width'], color='gray', linestyle=':', linewidth=0.8,
               label=f"Lane width = {cfg['width']}m")
    ax.set_xlabel('Density (bic/km/m)')
    ax.set_ylabel('Polar_Y_Dist (m)')
    ax.set_title(f'{label} — mean ± std lateral pair distance')
    ax.legend(fontsize=8)

    # --- Row 1: 2D histogram (density bin vs Polar_Y_Dist) ---
    ax = axes[1, col_idx]
    # Bin Polar_Y_Dist into fixed bins
    ydist_bins = np.linspace(0, cfg['width'], 40)
    density_bins = np.arange(0, MAX_DENSITY + DELTA, DELTA * 3)  # coarser for readability

    h, xedges, yedges = np.histogram2d(
        sub_valid['Density_Bin'],
        sub_valid['Polar_Y_Dist'].clip(0, cfg['width']),
        bins=[density_bins, ydist_bins]
    )
    # Normalize each density column so colors show distribution shape, not counts
    h_norm = h / (h.sum(axis=1, keepdims=True) + 1e-9)

    im = ax.pcolormesh(xedges, yedges, h_norm.T, cmap='Blues' if col_idx == 0 else 'Reds')
    ax.axhline(0.4, color='white', linestyle='--', linewidth=1, label='w_b/2 = 0.4m')
    ax.set_xlabel('Density (bic/km/m)')
    ax.set_ylabel('Polar_Y_Dist (m)')
    ax.set_title(f'{label} — distribution of lateral pair distance')
    ax.legend(fontsize=8)
    plt.colorbar(im, ax=ax, label='Normalized frequency')

plt.tight_layout()
# plt.savefig('polar_y_dist_by_density.png', dpi=150)
plt.show()
sys.exit(1)

# #############################################################################
# MAIN R1: Pseudo-state normalized by Polar_Y_Dist
# #############################################################################
DELTA         = 1.0   # density bin width, consistent with paper
MIN_OBS_AGG   = 50    # for aggregated mean — consistent with paper
MAX_DENSITY   = 400

df = pfd_df_all_X.copy()
df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]
df['Density'] = df.apply(
    lambda r: r['Density'] * LANE_CONFIGS[r['Lane_Config']]['width'], axis=1
)
df['Flow'] = df.apply(
    lambda r: r['Flow'] * LANE_CONFIGS[r['Lane_Config']]['width'], axis=1
)
df['Density'] = df['Density'] / (df['Polar_Y_Dist'] + 0.8)
df['Flow'] = df['Flow'] / (df['Polar_Y_Dist'] + 0.8)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
col = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]

    # Assign density bins
    bins = np.arange(0, MAX_DENSITY + DELTA, DELTA)
    bin_centers = np.arange(0, MAX_DENSITY, DELTA) + DELTA / 2
    df_lane['Density_Bin'] = pd.cut(
        df_lane['Density'], bins=bins,
        labels=bin_centers).astype(float)

    # Aggregated mean — all states, consistent with paper
    agg = (df_lane.groupby('Density_Bin')['Flow']
           .agg(['mean', 'count'])
           .reset_index()
           .rename(columns={'mean': 'q_agg', 'count': 'n_agg'}))
    agg = agg[agg['n_agg'] >= MIN_OBS_AGG]

    # ── Top row: Flow-density scatter ─────────────────────────────────
    ax_top = axes[col]

    # Aggregated mean as reference line
    ax_top.scatter(agg['Density_Bin'], agg['q_agg'],
                   color='black', s=10, alpha=0.5,
                   label='Aggregated (true) state', zorder=4)

    ax_top.set_xlabel('Density [bic/km/m]')
    ax_top.set_ylabel('Flow [bic/h/m]')
    ax_top.set_title(f'{label}', fontweight='bold')
    ax_top.legend(fontsize=8)
    ax_top.set_xlim([0, MAX_DENSITY])
    ax_top.set_ylim(bottom=0)
    
    col = col + 1

fig.suptitle(
    'BFD with normalization via Polar_Y_Dist',
    fontweight='bold', fontsize=13
)
fig.tight_layout()
plt.show()
