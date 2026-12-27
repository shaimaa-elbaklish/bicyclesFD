"""
Top-view cyclist illustration (orange rider, blue bicycle).
Saves a transparent SVG, PDF and PNG for use in Figs. 1 and 2.
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch

ORANGE, ORANGE_DARK, ORANGE_LIGHT = '#F28C28', '#B85C0A', '#FFBE73'
BLUE, BLUE_DARK = '#2F6FB5', '#1D4877'
TIRE            = '#2B2B2B'
OUT_DIR         = '../figures'


def draw_cyclist_topview(ax, body=ORANGE, body_edge=ORANGE_DARK, helmet=ORANGE_LIGHT,
                         bike=BLUE, bike_edge=BLUE_DARK):
    """Cyclist seen from above, riding to the right. Units: meters."""
    line = dict(solid_capstyle='round', solid_joinstyle='round')

    def outlined(x, y, color, edge, lw, z):
        """Thick line with a darker outline."""
        ax.plot(x, y, color=edge, lw=lw, zorder=z, **line)
        ax.plot(x, y, color=color, lw=lw - 5, zorder=z + 0.1, **line)

    # --- bicycle (blue) ---
    for x in (-0.55, 0.55):
        ax.add_patch(FancyBboxPatch(
            (x - 0.33, -0.022), 0.66, 0.044,
            boxstyle='round,pad=0,rounding_size=0.022',
            facecolor=TIRE, edgecolor='none', zorder=1))
    outlined([-0.60, 0.52], [0, 0], bike, bike_edge, 14, 2)
    outlined([0.36, 0.43, 0.43, 0.36], [-0.28, -0.20, 0.20, 0.28],
             bike, bike_edge, 11, 3)

    # --- rider (orange) ---
    for s in (-1, 1):
        # arms: shoulder, elbow, hand
        outlined([0.04, 0.22, 0.37], [s*0.19, s*0.29, s*0.26],
                 body, body_edge, 15, 5)
    # torso and head
    ax.add_patch(Ellipse((-0.05, 0), 0.40, 0.48, facecolor=body,
                         edgecolor=body_edge, lw=2.5, zorder=6))
    ax.add_patch(Circle((0.10, 0), 0.12, facecolor=helmet,
                        edgecolor=body_edge, lw=2.5, zorder=7))


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    fig = plt.figure(figsize=(5, 2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.4, 0.4)
    ax.set_aspect('equal')
    ax.axis('off')
    draw_cyclist_topview(ax)
    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(f'{OUT_DIR}/cyclist_topview.{ext}', dpi=600, transparent=True)
    plt.close(fig)