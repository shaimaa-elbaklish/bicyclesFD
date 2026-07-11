"""
Quantifying Bicycle Flow Efficiency: Inference of the Fundamental Diagram from Experimental Observations
-------------------------------------------
Authors:        Shaimaa K. El-Baklish, Ying-Chuan Ni, Kevin Riehl, Anastasios Kouvelas, Michail A. Makridis
Organization:   ETH Zürich, Switzerland, IVT - Institute for Transportation Planning and Systems
Development:    2025
Submitted to:   JOURNAL
-------------------------------------------
Variant: 2x2 grid animation comparing neighbourhood selection for K_max = 2, 3, 4, 5
for the SAME ego cyclist, on the SAME video/part.
-------------------------------------------
"""

# #############################################################################
# IMPORTS
# #############################################################################
import os
import warnings
warnings.simplefilter('ignore', RuntimeWarning)
warnings.simplefilter('ignore', UserWarning)
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec

from _constants import CRB_Config

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
np.random.seed(seed_value)

LANE_CONFIGS = {
    'Inner Lane (2.5 m)':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Outer Lane (3.75 m)': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}

# The four K_max values to compare, one per panel of the 2x2 grid.
K_MAX_LIST = [2, 3, 4, 5]

# Shared colors - centralised so the legend, the panel artists, and the
# raster panel can't drift out of sync with each other.
COLOR_EGO = '#2ca02c'
COLOR_LEADER = '#9467bd'       # purple
COLOR_NEIGHBOUR = '#1f77b4'    # blue (also used for the filter ellipse)
COLOR_CANDIDATE = '#F5A623'    # orange
COLOR_OTHER = '#aaaaaa'        # gray
COLOR_SAFETY = '#C1440E'       # burnt orange - distinct from candidates' orange
COLOR_RASTER = '#d62728'       # red - freed up once the leader moved to purple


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
    t = np.linspace(0, 2 * np.pi, n_points)
    d_angular = R_x_rad * np.cos(t)
    d_lateral = R_y * np.sin(t)

    px = ego_px + d_angular
    py = ego_py + d_lateral

    cx = py * np.cos(px)
    cy = -py * np.sin(px)  # negative for y-down system
    return cx, cy


def elliptical_dist(row, ego_px, ego_py, R_x_rad, R_y):
    d_ang = row['Polar_X'] - ego_px
    if d_ang <= 0:
        d_ang += 2 * np.pi
    d_lat = abs(row['Polar_Y'] - ego_py)
    return (d_ang / R_x_rad) ** 2 + (d_lat / R_y) ** 2


def compute_ego_change_times(df, ego_id):
    """
    For a single K_max dataset, find the timestamps at which the ego
    cyclist's neighbour set changed from one frame to the next.

    Only `neighbours` is checked (not `virtual_leader`), per design choice:
    the raster panel shows one combined "the neighbourhood changed" signal.

    Returns
    -------
    np.ndarray of Global_Time values where a change occurred, sorted.
    """
    df = df.sort_values(['Vehicle_ID', 'Frame_ID']).copy()
    df['Next_neighbours'] = df.groupby('Vehicle_ID')['neighbours'].shift(-1)

    def changed(row):
        if pd.isna(row['neighbours']) or pd.isna(row['Next_neighbours']):
            return True
        nb_t0 = set(str(row['neighbours']).split(','))
        nb_t1 = set(str(row['Next_neighbours']).split(','))
        return nb_t0 != nb_t1

    ego_rows = df[df['Vehicle_ID'] == ego_id].copy()
    ego_rows['neighbours_changed'] = ego_rows.apply(changed, axis=1)
    change_times = np.sort(
        ego_rows.loc[ego_rows['neighbours_changed'], 'Global_Time'].to_numpy())
    return change_times


class PanelState:
    """Holds the matplotlib artists that belong to one K_max subplot."""

    def __init__(self, ax, k_max):
        self.ax = ax
        self.k_max = k_max
        self.scat_others = ax.scatter([], [], c=COLOR_OTHER, s=20, zorder=2, alpha=0.6)
        self.scat_candidates = ax.scatter([], [], c=COLOR_CANDIDATE, s=35, zorder=3, alpha=0.8)
        self.scat_neighbours = ax.scatter([], [], c=COLOR_NEIGHBOUR, s=55, zorder=4)
        self.scat_vl = ax.scatter([], [], c=COLOR_LEADER, s=70, zorder=5, marker='*')
        self.scat_ego = ax.scatter([], [], c=COLOR_EGO, s=90, zorder=6, marker='D')
        self.line_filter, = ax.plot([], [], color=COLOR_NEIGHBOUR, linewidth=1.2, zorder=3)
        self.line_ranking, = ax.plot([], [], color=COLOR_SAFETY, linewidth=0.8,
                                      linestyle='--', zorder=3)
        self.ni_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=9,
                                verticalalignment='top',
                                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        self.arrows = []
        ax.set_title(f'K = {k_max}', fontsize=11, fontweight='bold')

    def artists(self):
        return [self.scat_others, self.scat_candidates, self.scat_neighbours,
                self.scat_vl, self.scat_ego, self.line_filter, self.line_ranking,
                self.ni_text]

    def clear_arrows(self):
        for a in self.arrows:
            a.remove()
        self.arrows = []


def animate_neighbourhood_grid(traj_dfs,
                                ego_id,
                                R_x_rad,
                                R_y,
                                R_x_sel_m,
                                R_y_sel,
                                mean_track_radius,
                                r_min, r_max,
                                change_times=None,
                                show_neighbour_arrows=True,
                                show_leader_arrow=True,
                                output_path='neighbourhood_grid.mp4',
                                fps=25):
    """
    Animate the neighbourhood of a single ego cyclist for several K_max values
    simultaneously, arranged in a 2x2 grid (one panel per K_max), with a
    legend and a "neighbourhood changed" raster panel in a sidebar.

    Parameters
    ----------
    traj_dfs : dict[int, pd.DataFrame]
        Mapping K_max -> trajectory dataframe (with neighbourhood columns
        already computed for that K_max). All dataframes must correspond to
        the same underlying video/part (same physical trajectories); only
        the neighbourhood-selection columns (N_i, neighbours, virtual_leader,
        dx_max, dy_max) differ between them.
    ego_id : str
        Vehicle_ID of the ego cyclist to follow (must be present in all
        four dataframes).
    R_x_rad, R_y : float
        Filter ellipse half-axes (radians, metres) - shared across panels
        since the filter ellipse itself does not depend on K_max.
    R_x_sel_m, R_y_sel : float
        Safety ranking ellipse half-axes (metres).
    mean_track_radius : float
        Mean track radius, for converting R_x_sel_m to radians.
    r_min, r_max : float
        Inner/outer track radius (metres), for the background circles.
    change_times : dict[int, np.ndarray] or None
        Mapping K_max -> sorted array of Global_Time values at which the
        ego cyclist's neighbourhood changed (see compute_ego_change_times).
        If None, the raster panel is omitted entirely.
    show_neighbour_arrows : bool
        Whether to draw the arrows from ego to each selected neighbour.
        The virtual-leader arrow is unaffected by this flag.
    show_leader_arrow : bool
        Whether to draw the arrow from ego to its virtual leader.
    output_path : str
        Output file path (.mp4)
    fps : int
        Frames per second
    """
    R_x_sel_rad = R_x_sel_m / mean_track_radius
    k_maxs = sorted(traj_dfs.keys())

    # Frames where the ego cyclist is present in every K_max dataset
    frame_sets = [set(traj_dfs[k].loc[traj_dfs[k]['Vehicle_ID'] == ego_id, 'Frame_ID'])
                  for k in k_maxs]
    frames = sorted(set.intersection(*frame_sets))
    if not frames:
        raise ValueError("Ego cyclist has no frames common to all K_max datasets.")

    theta = np.linspace(0, 2 * np.pi, 300)

    # constrained_layout automatically solves spacing (titles, tick labels,
    # legend) instead of hand-tuned subplots_adjust fractions, which don't
    # adapt to content and were leaving a large dead strip on the right.
    # Putting the legend in its own GridSpec column (rather than a
    # fig.legend() anchored by guesswork) lets the layout engine treat it
    # as real content it needs to make room for, packing everything to
    # ~95-99% of the canvas at 16:9.
    # constrained_layout automatically solves spacing (titles, tick labels,
    # legend) instead of hand-tuned subplots_adjust fractions. width_ratios=
    # [1,1,1] gives the 2x2 grid (columns 0-1) two-thirds of the width and
    # the sidebar (column 2) one-third: (1+1)/(1+1+1) = 2/3. Tightened
    # w_pad/h_pad/wspace/hspace remove the leftover gutters between panels
    # that the default constrained_layout padding was leaving.
    fig = plt.figure(figsize=(16, 9), dpi=120, layout='constrained')
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.03)
    gs = GridSpec(2, 5, figure=fig, width_ratios=[0.03, 0.8, 0.8, 1, 0.03])
    axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
            fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]

    # Sidebar column split: legend on top, "neighbourhood changed" raster
    # panel below it, with the raster getting most of the height since the
    # legend's content is short and fixed.
    show_raster = change_times is not None
    if show_raster:
        legend_gs = gs[:, 3].subgridspec(2, 1, height_ratios=[0.3, 0.7])
        ax_legend = fig.add_subplot(legend_gs[0])
        ax_raster = fig.add_subplot(legend_gs[1])
    else:
        ax_legend = fig.add_subplot(gs[:, 2])
        ax_raster = None
    ax_legend.axis('off')
    panels = {}

    video = traj_dfs[k_maxs[0]]['Video'].iloc[0]
    part = traj_dfs[k_maxs[0]]['Part'].iloc[0]
    title_header = f'Neighbourhood Selection vs. K — {video} — {part} — {ego_id}'
    suptitle = fig.suptitle(f'{title_header}\nt = —', fontsize=13)

    for ax, k in zip(axes, k_maxs):
        ax.set_aspect('equal')
        ax.set_facecolor('#f8f8f8')
        ax.plot(r_min * np.cos(theta), -r_min * np.sin(theta),
                color='#888', linewidth=1.0, zorder=0)
        ax.plot(r_max * np.cos(theta), -r_max * np.sin(theta),
                color='#888', linewidth=1.0, zorder=0)
        margin = r_max * 1.15
        ax.set_xlim(-margin, margin)
        ax.set_ylim(-margin, margin)
        ax.grid(True, linewidth=0.3, alpha=0.4)
        ax.invert_yaxis()
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        panels[k] = PanelState(ax, k)

    legend_elems = [
        Line2D([0], [0], marker='D', color='w', markerfacecolor=COLOR_EGO,
               markersize=9, label='Ego cyclist'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor=COLOR_LEADER,
               markersize=11, label='Virtual leader'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_NEIGHBOUR,
               markersize=8, label='Selected neighbours'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_CANDIDATE,
               markersize=8, label='Candidates (filtered out)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_OTHER,
               markersize=8, label='Other cyclists'),
        Line2D([0], [0], color=COLOR_NEIGHBOUR, linewidth=1.2, label='Filter ellipse'),
        Line2D([0], [0], color=COLOR_SAFETY, linewidth=0.8, linestyle='--',
               label='Safety ellipse'),
    ]
    # Full labels kept (not abbreviated); ncol=2 wraps into 4 rows, which
    # fits the sidebar width comfortably without needing to shorten text.
    ax_legend.legend(handles=legend_elems, loc='center', fontsize=10, frameon=True,
                      ncol=2, columnspacing=1.2, handletextpad=0.5)

    # --- Raster panel setup (static axis + moving playhead) ---
    raster_offsets = {5: 4, 4: 3, 3: 2, 2: 1}
    playhead = None
    if show_raster:
        ego_times_full = traj_dfs[k_maxs[0]].loc[
            (traj_dfs[k_maxs[0]]['Vehicle_ID'] == ego_id)
            & (traj_dfs[k_maxs[0]]['Frame_ID'].isin(frames)), 'Global_Time']
        t_min, t_max = ego_times_full.min(), ego_times_full.max()

        ax_raster.set_xlim(t_min, t_max)
        ax_raster.set_ylim(0.3, 4.7)
        ax_raster.set_yticks([1, 2, 3, 4])
        ax_raster.set_yticklabels([f'K={k}' for k in [2, 3, 4, 5]], fontsize=10)
        ax_raster.set_xlabel('Time [s]', fontsize=10)
        ax_raster.set_title('Neighbourhood Changes vs. Time', fontsize=11,
                             fontweight='bold')
        ax_raster.tick_params(axis='x', labelsize=9)
        ax_raster.grid(True, axis='x', linewidth=0.3, alpha=0.4)
        # Playhead starts at t_min; moved via set_xdata() each frame rather
        # than recreated, since it's the only genuinely animated part of
        # this panel.
        playhead = ax_raster.axvline(t_min, color='black', linewidth=1.2, alpha=0.8,
                                      zorder=5)

    raster_artists = []  # LineCollections from eventplot, recreated each frame

    def init():
        arts = [suptitle]
        for k in k_maxs:
            arts.extend(panels[k].artists())
        if show_raster:
            arts.append(playhead)
        return arts

    def update(frame_id):
        all_artists = [suptitle]
        t_sec = None

        for k in k_maxs:
            df = traj_dfs[k]
            panel = panels[k]
            panel.clear_arrows()

            frame_df = df[df['Frame_ID'] == frame_id]
            ego_row = frame_df[frame_df['Vehicle_ID'] == ego_id]

            if ego_row.empty:
                panel.scat_others.set_offsets(np.empty((0, 2)))
                panel.scat_candidates.set_offsets(np.empty((0, 2)))
                panel.scat_neighbours.set_offsets(np.empty((0, 2)))
                panel.scat_vl.set_offsets(np.empty((0, 2)))
                panel.scat_ego.set_offsets(np.empty((0, 2)))
                panel.line_filter.set_data([], [])
                panel.line_ranking.set_data([], [])
                panel.ni_text.set_text('Ego not present')
                all_artists.extend(panel.artists())
                continue

            ego = ego_row.iloc[0]
            ego_cx, ego_cy = ego['Cartesian_X'], ego['Cartesian_Y']
            ego_px, ego_py = ego['Polar_X'], ego['Polar_Y']
            t_sec = ego['Global_Time']

            vl_id = str(ego['virtual_leader']) if pd.notna(ego['virtual_leader']) else None
            neighbour_ids = ([n.strip() for n in str(ego['neighbours']).split(',')]
                              if pd.notna(ego['neighbours']) else [])

            others_df = frame_df[frame_df['Vehicle_ID'] != ego_id].copy()
            others_df['e_dist'] = others_df.apply(
                lambda row: elliptical_dist(row, ego_px, ego_py, R_x_rad, R_y), axis=1)

            in_filter = others_df[others_df['e_dist'] <= 1.0]
            candidates = in_filter[~in_filter['Vehicle_ID'].isin(neighbour_ids)]
            neighbours = in_filter[in_filter['Vehicle_ID'].isin(neighbour_ids)
                                    & (in_filter['Vehicle_ID'] != vl_id)]
            vl_df = in_filter[in_filter['Vehicle_ID'] == vl_id]
            outside = others_df[others_df['e_dist'] > 1.0]

            panel.scat_others.set_offsets(
                outside[['Cartesian_X', 'Cartesian_Y']].values if len(outside) else np.empty((0, 2)))
            panel.scat_candidates.set_offsets(
                candidates[['Cartesian_X', 'Cartesian_Y']].values if len(candidates) else np.empty((0, 2)))
            panel.scat_neighbours.set_offsets(
                neighbours[['Cartesian_X', 'Cartesian_Y']].values if len(neighbours) else np.empty((0, 2)))
            panel.scat_vl.set_offsets(
                vl_df[['Cartesian_X', 'Cartesian_Y']].values if len(vl_df) else np.empty((0, 2)))
            panel.scat_ego.set_offsets([[ego_cx, ego_cy]])

            ex, ey = compute_ellipse_cartesian(ego_px, ego_py, R_x_rad, R_y)
            panel.line_filter.set_data(ex, ey)
            rx, ry = compute_ellipse_cartesian(ego_px, ego_py, R_x_sel_rad, R_y_sel)
            panel.line_ranking.set_data(rx, ry)

            selected = pd.concat([neighbours, vl_df]) if len(vl_df) else neighbours
            if show_neighbour_arrows:
                for _, nb in selected.iterrows():
                    arr = panel.ax.annotate(
                        '', xy=(nb['Cartesian_X'], nb['Cartesian_Y']),
                        xytext=(ego_cx, ego_cy),
                        arrowprops=dict(arrowstyle='->', color=COLOR_NEIGHBOUR,
                                         lw=1.2, mutation_scale=12),
                        zorder=5)
                    panel.arrows.append(arr)

            if len(vl_df) and show_leader_arrow:
                vl = vl_df.iloc[0]
                arr = panel.ax.annotate(
                    '', xy=(vl['Cartesian_X'], vl['Cartesian_Y']),
                    xytext=(ego_cx, ego_cy),
                    arrowprops=dict(arrowstyle='->', color=COLOR_LEADER,
                                     lw=1.6, mutation_scale=14),
                    zorder=6)
                panel.arrows.append(arr)

            ni = int(ego['N_i']) if pd.notna(ego['N_i']) else 0
            panel.ni_text.set_text(f'N_i = {ni} | v = {ego["v_Vel"] * 3.6:.1f} km/h')

            all_artists.extend(panel.artists())
            all_artists.extend(panel.arrows)

        if t_sec is not None:
            suptitle.set_text(f'{title_header}\nt = {t_sec:.2f}s')

            if show_raster:
                # Clear last frame's event ticks and redraw only events up
                # to "now" - real-time reveal, no peeking at future changes.
                for a in raster_artists:
                    a.remove()
                raster_artists.clear()

                for k in k_maxs:
                    events_so_far = change_times[k][change_times[k] <= t_sec]
                    coll = ax_raster.eventplot(
                        events_so_far, lineoffsets=raster_offsets[k],
                        linelengths=0.7, colors=COLOR_RASTER, linewidths=1.8)
                    raster_artists.extend(coll)

                playhead.set_xdata([t_sec, t_sec])
                all_artists.append(playhead)
                all_artists.extend(raster_artists)

        return all_artists

    # NOTE: blit=False here (unlike the single-panel version). Blitting across
    # several subplots while also adding/removing annotate() arrows each frame
    # is unreliable in matplotlib, so we trade a bit of rendering speed for
    # correctness. For long videos this will be slower to render than the
    # single-panel blitted version.
    anim = FuncAnimation(fig, update, frames=frames,
                          init_func=init, blit=False, interval=1000 / fps)

    # Bitrate bumped up from the previous square-ish export (~1440x1560) to
    # match the larger 1920x1080 pixel count at the same visual quality.
    writer = FFMpegWriter(fps=fps, bitrate=6000,
                           metadata=dict(title='NBFD neighbourhood grid'))
    anim.save(output_path, writer=writer)
    plt.close(fig)
    print(f"Saved: {output_path}")
    return anim


# #############################################################################
# MAIN
# #############################################################################

# video  = 'DJI_20240906104511_0007_D.MP4'
# part   = 'PART_23X'

video = 'DJI_20240906110027_0011_D.MP4'
part = 'PART_2345X'

for label, cfg in LANE_CONFIGS.items():
    if video in cfg['videos']:
        lane_width = cfg['width']
        break

R_y = 1.0
R_x_sel_m = 1.0 + 0.8 * 12 / 3.6
R_y_sel = 0.5 + 0.06 * 12 / 3.6

# Load one trajectory dataframe per K_max. Each file already contains the
# neighbourhood columns (N_i, neighbours, virtual_leader, ...) computed for
# that specific K_max, on the same underlying video/part.
traj_dfs = {}
for k in K_MAX_LIST:
    path = f"../data/crb_traj/{video}_{part}_N2_Kmax{k}_Ry{R_y}.txt"
    df = pd.read_csv(path)
    df['Video'] = video
    df['Part'] = part
    # df = df[df['Frame_ID'] <= df['Frame_ID'].min()+500]
    traj_dfs[k] = df

# Pick the ego cyclist using the largest K_max dataset (most complete
# neighbourhood picture), then make sure it's present in every dataset -
# it should be, since the underlying physical trajectories are identical
# and only the neighbour-selection logic differs across K_max.
ego_id = find_most_interesting_cyclist(traj_dfs[max(K_MAX_LIST)])
for k in K_MAX_LIST:
    if ego_id not in traj_dfs[k]['Vehicle_ID'].unique():
        raise ValueError(f"Ego {ego_id} not found in K_max={k} dataset — "
                          f"pick a different ego or check the input files.")

# Track radius / adaptive filter ellipse size: computed from the physical
# trajectories, which are identical across K_max datasets, so it's fine to
# derive these from any one of them.
ref_df = traj_dfs[K_MAX_LIST[0]]
mean_track_radius = ref_df['Polar_Y'].mean()
print(f"Mean track radius: {mean_track_radius:.2f}m")

N_on_track = ref_df.groupby('Frame_ID')['Vehicle_ID'].transform('count')
R_x_rad_adaptive = np.maximum(np.pi / 3, 1.5 * 2 * np.pi / (N_on_track - 1))
R_x_rad_viz = R_x_rad_adaptive.mean()

# Precompute, per K_max, the timestamps at which the ego cyclist's
# neighbourhood changed - this feeds the raster panel and is entirely
# static (known ahead of time), unlike the per-frame animation state.
change_times = {k: compute_ego_change_times(traj_dfs[k], ego_id) for k in K_MAX_LIST}

animate_neighbourhood_grid(
    traj_dfs=traj_dfs,
    ego_id=ego_id,
    R_x_rad=R_x_rad_viz,
    R_y=R_y,
    R_x_sel_m=R_x_sel_m,
    R_y_sel=R_y_sel,
    mean_track_radius=mean_track_radius,
    r_min=15.0 - lane_width,
    r_max=15.0,
    change_times=change_times,
    show_neighbour_arrows=False,  # set False to hide ego-to-neighbour arrows
    show_leader_arrow=False,      # set False to hide the ego-to-leader arrow
    output_path=os.path.join(
        CRB_Config.video_path,
        video.split('.')[0] + "_" + part + f"_NGRID_Kmax2345_Ry{R_y}.mp4"),
    fps=25,
)
