"""
visualize_leaders.py
--------------------
Generates an animated GIF of bicycle leader / lateral-partner interactions
on a circular track.

Each frame = one Global_Time snapshot.
  • Cyclists         : white filled dots with Vehicle_ID labels
  • Longitudinal arc : RED   solid (Problem 1) / dashed (Problem 2)
  • Lateral inner    : BLUE  solid (cyclist found) / dashed (wall fallback)
  • Lateral outer    : GREEN solid (cyclist found) / dashed (wall fallback)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from matplotlib.animation import FuncAnimation, PillowWriter

from _constants import CRB_Config
CRB_Config = CRB_Config()

# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def arc_between(ax, x1, y1, x2, y2, color, linestyle, lw=1.4, alpha=0.75):
    from matplotlib.path import Path

    r1 = np.sqrt(x1**2 + y1**2)
    r2 = np.sqrt(x2**2 + y2**2)
    r_m = (r1 + r2) / 2

    a1 = np.arctan2(y1, x1)
    a2 = np.arctan2(y2, x2)

    # CCW forward arc from ego to leader
    # With inverted y-axis, CCW in data = CCW on screen
    da = (a2 - a1) % (2 * np.pi)

    # A valid leader should be within polarX_max_threshold (~60 deg)
    # so da >> pi indicates a degenerate pairing — take short arc as fallback
    if da > np.pi:
        da = da - 2 * np.pi

    a_m = a1 + da / 2

    # Push control point outward so arc bows along track, not through centre
    r_ctrl = r_m * 1.15
    xm = r_ctrl * np.cos(a_m)
    ym = r_ctrl * np.sin(a_m)

    verts = [(x1, y1), (xm, ym), (x2, y2)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
    path  = Path(verts, codes)

    patch = mpatches.FancyArrowPatch(
        path=path,
        arrowstyle=mpatches.ArrowStyle.Simple(
            head_length=4, head_width=3, tail_width=0.8),
        color=color,
        linestyle=linestyle,
        linewidth=lw,
        alpha=alpha,
        zorder=3,
    )
    ax.add_patch(patch)


def straight_arrow(ax, x1, y1, x2, y2, color, linestyle, lw=1.2, alpha=0.75):
    """Straight arrow from ego to lateral partner / wall point."""
    return ax.annotate(                          # OPT 3: return the artist
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            linestyle=linestyle,
            mutation_scale=10,
            alpha=alpha,
        ),
        zorder=3,
    )


# ---------------------------------------------------------------------------
# Main animation builder
# ---------------------------------------------------------------------------

def build_gif(
    df: pd.DataFrame,
    out_path: str       = "cyclist_leaders.mp4",
    outer_radius: float = 15.0,
    lane_width:   float = 3.75,
    fps: int            = 6,
    dpi: int            = 130,
):
    inner_radius = outer_radius - lane_width

    # OPT 5: pre-parse string IDs once, before rendering loop
    for col in ["Vehicle_ID", "Preceding", "Lateral_Inner_ID", "Lateral_Outer_ID"]:
        int_col = col + "_int"
        df[int_col] = (
            df[col]
            .str.split("_").str[1]
            .astype(float)          # float first to handle NA safely
            .astype("Int64")        # nullable integer
        )

    # OPT 4: pre-group by time for O(1) frame lookup
    frames_by_time = {t: grp for t, grp in df.groupby("Global_Time")}
    times = sorted(frames_by_time.keys())

    fig, ax = plt.subplots(figsize=(7, 7), facecolor="#0d0d0d")
    ax.set_facecolor("#0d0d0d")
    ax.set_aspect("equal")
    pad = 1.5
    ax.set_xlim(-outer_radius - pad, outer_radius + pad)
    ax.set_ylim(-outer_radius - pad, outer_radius + pad)
    ax.axis("off")

    for r in [outer_radius, inner_radius]:
        circ = plt.Circle((0, 0), r, fill=False,
                           edgecolor="#444444", linewidth=1.5, zorder=1)
        ax.add_patch(circ)

    legend_elements = [
        mpatches.Patch(color="#ff4444", label="Longitudinal leader (P1 solid / P2 dashed)"),
        mpatches.Patch(color="#4488ff", label="Lateral inner (solid=cyclist / dashed=wall)"),
        mpatches.Patch(color="#44cc66", label="Lateral outer (solid=cyclist / dashed=wall)"),
    ]
    ax.legend(handles=legend_elements,
              loc="center", fontsize=6.5,
              facecolor="#1a1a1a", edgecolor="#444",
              labelcolor="white", framealpha=0.85,
              bbox_to_anchor=(0.5, -0.04))

    title = ax.set_title("", color="white", fontsize=9, pad=6)

    dynamic_artists = []

    def draw_frame(t):
        # OPT 3: remove only tracked artists, no ax.get_children() scan
        for a in dynamic_artists:
            try:
                a.remove()
            except Exception:
                pass
        dynamic_artists.clear()

        frame = frames_by_time[t]              # OPT 4: O(1) lookup
        title.set_text(f"t = {t:.2f} s   |   {len(frame)} cyclists")

        pos = {int(r["VID_int"]): r for _, r in frame.iterrows()}

        for _, row in frame.iterrows():
            vid    = int(row["VID_int"])
            cx, cy = row["Cartesian_X"], row["Cartesian_Y"]

            dot, = ax.plot(cx, cy, "o", color="white", markersize=6,
                           markeredgecolor="#888", zorder=5)
            dynamic_artists.append(dot)

            lbl = ax.text(cx + 0.4, cy + 0.4, str(vid),
                          color="white", fontsize=6.5,
                          zorder=6, ha="left", va="bottom")
            dynamic_artists.append(lbl)

            # --- longitudinal leader arc ---
            prec = row["Preceding_int"]
            if pd.notna(prec) and int(prec) in pos:
                pr = pos[int(prec)]
                ls = "-" if row["Leader_Problem"] == 1 else "--"
                arc_between(ax, cx, cy,
                            pr["Cartesian_X"], pr["Cartesian_Y"],
                            color="#ff4444", linestyle=ls)
                # OPT 3: arc_between adds a patch directly — track it
                dynamic_artists.append(ax.patches[-1])

            # --- lateral inner ---
            inn = row["Lateral_Inner_ID_int"]
            if pd.notna(inn) and int(inn) in pos:
                p   = pos[int(inn)]
                arr = straight_arrow(ax, cx, cy,
                                     p["Cartesian_X"], p["Cartesian_Y"],
                                     color="#4488ff", linestyle="-")
            else:
                angle  = row["Polar_X"]
                wx, wy = inner_radius * np.cos(angle), inner_radius * np.sin(angle)
                arr    = straight_arrow(ax, cx, cy, wx, -wy,
                                        color="#4488ff", linestyle="--")
            dynamic_artists.append(arr)

            # --- lateral outer ---
            out = row["Lateral_Outer_ID_int"]
            if pd.notna(out) and int(out) in pos:
                p   = pos[int(out)]
                arr = straight_arrow(ax, cx, cy,
                                     p["Cartesian_X"], p["Cartesian_Y"],
                                     color="#44cc66", linestyle="-")
            else:
                angle  = row["Polar_X"]
                wx, wy = outer_radius * np.cos(angle), outer_radius * np.sin(angle)
                arr    = straight_arrow(ax, cx, cy, wx, -wy,
                                        color="#44cc66", linestyle="--")
            dynamic_artists.append(arr)

    anim = FuncAnimation(
        fig, draw_frame, frames=times,
        interval=1000 // fps, repeat=True,
    )

    # writer = PillowWriter(fps=fps)
    # anim.save(out_path, writer=writer, dpi=dpi)
    
    from matplotlib.animation import FFMpegWriter
    writer = FFMpegWriter(fps=fps, codec="h264", bitrate=1800)
    anim.save(out_path, writer=writer, dpi=dpi)
    
    plt.close(fig)
    print(f"Saved → {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    video = 'DJI_20240906103036_0003_D.MP4'
    part = "PART_2X"
    
    df = pd.read_csv(f"../data/crb_traj/{video}_{part}_V6.txt")
    # df = df[df['Frame_ID'] <= 2600]
    df["VID_int"] = df["Vehicle_ID"].str.split("_").str[1].astype(int)
    for col in ["Preceding", "Lateral_Inner_ID", "Lateral_Outer_ID"]:
        int_col = col + "_int"
        df[int_col] = (
            df[col]
            .str.split("_").str[1]    # extract 'X' from 'BICYCLE_X'
            .astype(float)            # float first to handle NA safely
            .astype("Int64")          # nullable integer
        )
    
    outfilename = os.path.join(CRB_Config.video_path, video.split('.')[0]+"_"+part+"_leaders.mp4")
    print("Rendering GIF …")
    build_gif(df, fps=12.5, out_path=outfilename)