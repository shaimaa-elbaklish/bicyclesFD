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
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.lines import Line2D

from _constants import CRB_Config

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# lane configurations
LANE_CONFIGS  = {
    'Inner Lane (2.5 m)':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Outer Lane (3.75 m)': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}

# #############################################################################
# METHODS
# #############################################################################
def find_most_interesting_cyclist(traj_df):
    """
    Find cyclist with highest mean N_i across all frames.
    Ties broken by most frames present.
    """
    stats = (traj_df[traj_df['N_i'] > 0]
             .groupby('Vehicle_ID')
             .agg(mean_N_i=('N_i', 'mean'),
                  n_frames=('Frame_ID', 'count'))
             .reset_index()
             .sort_values(['mean_N_i', 'n_frames'], ascending=False))
    
    ego_id = stats.iloc[0]['Vehicle_ID']
    print(f"Selected ego: {ego_id}")
    print(f"Mean N_i: {stats.iloc[0]['mean_N_i']:.2f}")
    print(f"Frames: {stats.iloc[0]['n_frames']}")
    return ego_id


def compute_ellipse_cartesian(ego_px, ego_py, R_x_rad, R_y, n_points=100):
    """
    Compute exact ellipse boundary in Cartesian coordinates.
    Y-axis points downward.
    """
    t = np.linspace(0, 2*np.pi, n_points)
    d_angular = R_x_rad * np.cos(t)
    d_lateral = R_y     * np.sin(t)
    
    px = ego_px + d_angular
    py = ego_py + d_lateral
    
    cx =  py * np.cos(px)
    cy = -py * np.sin(px)  # ← negative for y-down system
    return cx, cy


def animate_neighbourhood(traj_df,
                           ego_id,
                           R_x_rad,
                           R_y,
                           R_x_sel_m,
                           R_y_sel,
                           mean_track_radius,
                           r_min, r_max,
                           output_path='neighbourhood.mp4',
                           fps=25,
                           show_ranking_ellipse=True,
                           show_dx_dy=True):
    """
    Animate the neighbourhood of a single cyclist on the circular track.
    
    Parameters
    ----------
    traj_df : pd.DataFrame
        Trajectory dataframe with neighbourhood columns
    ego_id : str
        Vehicle_ID of the ego cyclist to follow
    R_x_rad : float
        Filter ellipse longitudinal half-axis (radians)
    R_y : float
        Filter ellipse lateral half-axis (metres)
    R_x_sel_m : float
        Safety ranking ellipse longitudinal half-axis (metres)
    R_y_sel : float
        Safety ranking ellipse lateral half-axis (metres)
    mean_track_radius : float
        Mean track radius for converting R_x_sel_m to radians
    output_path : str
        Output file path (.mp4)
    fps : int
        Frames per second
    show_ranking_ellipse : bool
        Whether to show safety ranking ellipse
    show_dx_dy : bool
        Whether to show dx_max and dy_max indicators
    """
    R_x_sel_rad = R_x_sel_m / mean_track_radius

    # Get all frames sorted
    frames = sorted(traj_df['Frame_ID'].unique())
    
    # Track boundary for background
    theta = np.linspace(0, 2*np.pi, 300)
    
    # --- Setup figure ---
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal')
    ax.set_facecolor('#f8f8f8')
    
    # Static: track boundaries
    ax.plot(r_min * np.cos(theta), -r_min * np.sin(theta),
            color='#888', linewidth=1.0, zorder=0)
    ax.plot(r_max * np.cos(theta), -r_max * np.sin(theta),
            color='#888', linewidth=1.0, zorder=0)
    
    # Axis styling
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    margin = r_max * 1.15
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.grid(True, linewidth=0.3, alpha=0.4)
    ax.invert_yaxis()

    # --- Dynamic artists (blitting) ---
    # Background cyclists
    scat_others = ax.scatter([], [], c='#aaaaaa', s=30, zorder=2,
                             alpha=0.6, label='Other cyclists')
    # Candidates in filter ellipse (not selected)
    scat_candidates = ax.scatter([], [], c='#F5A623', s=50, zorder=3,
                                 alpha=0.8, label='Candidates (filtered)')
    # Selected neighbours
    scat_neighbours = ax.scatter([], [], c='#1f77b4', s=80, zorder=4,
                                 label='Selected neighbours')
    # Virtual leader
    scat_vl = ax.scatter([], [], c='#d62728', s=100, zorder=5,
                         marker='*', label='Virtual leader')
    # Ego cyclist
    scat_ego = ax.scatter([], [], c='#2ca02c', s=120, zorder=6,
                          marker='D', label='Ego cyclist')

    # Filter ellipse
    line_filter, = ax.plot([], [], color='#1f77b4', linewidth=1.5,
                           linestyle='-', zorder=3, label='Filter ellipse')
    # Ranking ellipse
    line_ranking, = ax.plot([], [], color='#d62728', linewidth=1.0,
                            linestyle='--', zorder=3,
                            label='Safety ellipse') if show_ranking_ellipse else (None,)

    # Arrows: store as list, recreate each frame
    arrows = []

    # dx_max and dy_max lines
    line_dx, = ax.plot([], [], color='#9467bd', linewidth=1.5,
                       linestyle=':', zorder=3, label='dx_max') if show_dx_dy else (None,)
    line_dy, = ax.plot([], [], color='#8c564b', linewidth=1.5,
                       linestyle=':', zorder=3, label='dy_max') if show_dx_dy else (None,)

    # Time label
    time_text = ax.text(0.02, 0.97, '', transform=ax.transAxes,
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    # N_i label
    ni_text = ax.text(0.02, 0.91, '', transform=ax.transAxes,
                      fontsize=10, verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # Legend
    ax.legend(loc='center', fontsize=8, frameon=True, framealpha=0.8)
    video = traj_df['Video'].iloc[0]
    part  = traj_df['Part'].iloc[0]
    ax.set_title(f'Neighbourhood Visualisation\n'
                 f'{video} — {part} — {ego_id}', fontsize=11)

    # Collect all artists for blitting
    artists = [scat_others, scat_candidates, scat_neighbours,
                scat_vl, scat_ego, line_filter, time_text, ni_text]
    if show_ranking_ellipse:
        artists.append(line_ranking)
    if show_dx_dy:
        artists.extend([line_dx, line_dy])

    def init():
        scat_others.set_offsets(np.empty((0, 2)))
        scat_candidates.set_offsets(np.empty((0, 2)))
        scat_neighbours.set_offsets(np.empty((0, 2)))
        scat_vl.set_offsets(np.empty((0, 2)))
        scat_ego.set_offsets(np.empty((0, 2)))
        line_filter.set_data([], [])
        time_text.set_text('')
        ni_text.set_text('')
        if show_ranking_ellipse:
            line_ranking.set_data([], [])
        if show_dx_dy:
            line_dx.set_data([], [])
            line_dy.set_data([], [])
        return artists

    def update(frame_id):
        nonlocal arrows

        # Remove previous arrows
        for arr in arrows:
            arr.remove()
        arrows = []

        # Get current frame data
        frame_df = traj_df[traj_df['Frame_ID'] == frame_id]
        ego_row  = frame_df[frame_df['Vehicle_ID'] == ego_id]

        if ego_row.empty:
            # Ego not present — clear everything
            scat_others.set_offsets(np.empty((0, 2)))
            scat_candidates.set_offsets(np.empty((0, 2)))
            scat_neighbours.set_offsets(np.empty((0, 2)))
            scat_vl.set_offsets(np.empty((0, 2)))
            scat_ego.set_offsets(np.empty((0, 2)))
            line_filter.set_data([], [])
            time_text.set_text(f't = {frame_id}')
            ni_text.set_text('Ego not present')
            if show_ranking_ellipse:
                line_ranking.set_data([], [])
            if show_dx_dy:
                line_dx.set_data([], [])
                line_dy.set_data([], [])
            return artists

        ego = ego_row.iloc[0]
        ego_cx = ego['Cartesian_X']
        ego_cy = ego['Cartesian_Y']
        ego_px = ego['Polar_X']
        ego_py = ego['Polar_Y']

        # Parse neighbourhood
        vl_id = str(ego['virtual_leader']) if pd.notna(ego['virtual_leader']) else None
        neighbour_ids = (str(ego['neighbours']).split(',')
                         if pd.notna(ego['neighbours']) else [])
        neighbour_ids_clean = [n.strip() for n in neighbour_ids]

        # Classify all other cyclists
        others_df = frame_df[frame_df['Vehicle_ID'] != ego_id].copy()

        # Compute elliptical distance for each other cyclist
        def elliptical_dist(row):
            d_ang = row['Polar_X'] - ego_px
            if d_ang <= 0:
                d_ang += 2 * np.pi
            d_lat = abs(row['Polar_Y'] - ego_py)
            return (d_ang / R_x_rad)**2 + (d_lat / R_y)**2

        others_df['e_dist'] = others_df.apply(elliptical_dist, axis=1)

        # Categories
        in_filter  = others_df[others_df['e_dist'] <= 1.0]
        candidates = in_filter[~in_filter['Vehicle_ID'].isin(neighbour_ids_clean)]
        neighbours = in_filter[in_filter['Vehicle_ID'].isin(neighbour_ids_clean)
                               & (in_filter['Vehicle_ID'] != vl_id)]
        vl_df      = in_filter[in_filter['Vehicle_ID'] == vl_id]
        outside    = others_df[others_df['e_dist'] > 1.0]

        # Update scatter plots
        scat_others.set_offsets(
            outside[['Cartesian_X', 'Cartesian_Y']].values
            if len(outside) > 0 else np.empty((0, 2)))
        scat_candidates.set_offsets(
            candidates[['Cartesian_X', 'Cartesian_Y']].values
            if len(candidates) > 0 else np.empty((0, 2)))
        scat_neighbours.set_offsets(
            neighbours[['Cartesian_X', 'Cartesian_Y']].values
            if len(neighbours) > 0 else np.empty((0, 2)))
        scat_vl.set_offsets(
            vl_df[['Cartesian_X', 'Cartesian_Y']].values
            if len(vl_df) > 0 else np.empty((0, 2)))
        scat_ego.set_offsets([[ego_cx, ego_cy]])

        # Filter ellipse
        ex, ey = compute_ellipse_cartesian(ego_px, ego_py, R_x_rad, R_y)
        line_filter.set_data(ex, ey)

        # Safety ranking ellipse
        if show_ranking_ellipse:
            rx, ry = compute_ellipse_cartesian(ego_px, ego_py,
                                               R_x_sel_rad, R_y_sel)
            line_ranking.set_data(rx, ry)

        # Arrows: ego → each selected neighbour
        selected = pd.concat([neighbours, vl_df]) if len(vl_df) > 0 else neighbours
        for _, nb in selected.iterrows():
            arr = ax.annotate('',
                xy=(nb['Cartesian_X'], nb['Cartesian_Y']),
                xytext=(ego_cx, ego_cy),
                arrowprops=dict(arrowstyle='->', color='#1f77b4',
                                lw=1.5, mutation_scale=15),
                zorder=5)
            arrows.append(arr)

        # Virtual leader arrow (different colour)
        if len(vl_df) > 0:
            vl = vl_df.iloc[0]
            arr = ax.annotate('',
                xy=(vl['Cartesian_X'], vl['Cartesian_Y']),
                xytext=(ego_cx, ego_cy),
                arrowprops=dict(arrowstyle='->', color='#d62728',
                                lw=2.0, mutation_scale=18),
                zorder=6)
            arrows.append(arr)

        # dx_max and dy_max indicators
        if show_dx_dy and pd.notna(ego['dx_max']) and len(vl_df) > 0:
            vl = vl_df.iloc[0]
            # dx_max: line between ego and virtual leader
            line_dx.set_data([ego_cx, vl['Cartesian_X']],
                             [ego_cy, vl['Cartesian_Y']])
            # dy_max: line showing lateral extent
            # Draw as radial line at ego angular position
            dy_raw = ego['dy_max']
            dy_cx_start =  (ego_py - dy_raw/2) * np.cos(ego_px)
            dy_cy_start = -(ego_py - dy_raw/2) * np.sin(ego_px)  # ← negative
            dy_cx_end   =  (ego_py + dy_raw/2) * np.cos(ego_px)
            dy_cy_end   = -(ego_py + dy_raw/2) * np.sin(ego_px)  # ← negative
            line_dy.set_data([dy_cx_start, dy_cx_end],
                             [dy_cy_start, dy_cy_end])
        else:
            if show_dx_dy:
                line_dx.set_data([], [])
                line_dy.set_data([], [])

        # Text labels
        t_sec = ego['Global_Time']
        ni    = int(ego['N_i']) if pd.notna(ego['N_i']) else 0
        time_text.set_text(f't = {t_sec:.2f}s')
        ni_text.set_text(f'N_i = {ni} | v = {ego["v_Vel"]*3.6:.1f} km/h')

        return artists

    # Build animation
    anim = FuncAnimation(fig, update, frames=frames,
                         init_func=init, blit=True,
                         interval=1000/fps)

    # Save as MP4
    writer = FFMpegWriter(fps=fps, bitrate=2000,
                          metadata=dict(title='NBFD neighbourhood'))
    anim.save(output_path, writer=writer)
    plt.close(fig)
    print(f"Saved: {output_path}")
    return anim


# #############################################################################
# MAIN
# #############################################################################

# video  = 'DJI_20240906104511_0007_D.MP4'
# part   = 'PART_23X'

video  = 'DJI_20240906110027_0011_D.MP4'
part   = 'PART_2345X'

for label, cfg in LANE_CONFIGS.items():
    if video in cfg['videos']:
        lane_width = cfg['width']
        break


K_max  = 5
R_y    = 1.0
R_x_rad = np.pi / 3
R_x_sel_m = 1.0 + 0.8 * 12 / 3.6
R_y_sel   = 0.5 + 0.06 * 12 / 3.6

traj_path = f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}.txt"
traj_df   = pd.read_csv(traj_path)
traj_df['Video'] = video
traj_df['Part']  = part

# Find most interesting cyclist
ego_id = find_most_interesting_cyclist(traj_df)

# Estimate mean track radius
mean_track_radius = traj_df['Polar_Y'].mean()
print(f"Mean track radius: {mean_track_radius:.2f}m")

# Adaptive R_x_rad per frame
N_on_track = traj_df.groupby('Frame_ID')['Vehicle_ID'].transform('count')
R_x_rad_adaptive = np.maximum(np.pi/3, 1.5 * 2*np.pi / (N_on_track - 1))
# Use mean adaptive R_x_rad for ellipse visualisation
R_x_rad_viz = R_x_rad_adaptive.mean()

animate_neighbourhood(
    traj_df          = traj_df,
    ego_id           = ego_id,
    R_x_rad          = R_x_rad_viz,
    R_y              = R_y,
    R_x_sel_m        = R_x_sel_m,
    R_y_sel          = R_y_sel,
    mean_track_radius = mean_track_radius,
    r_min            = 15.0 - lane_width,
    r_max            = 15.0,
    output_path      = os.path.join(CRB_Config.video_path, video.split('.')[0]+"_"+part+f"_N_Kmax{K_max}_Ry{R_y}.mp4"),
    fps              = 25,
    show_ranking_ellipse = True,
    show_dx_dy           = False
)

