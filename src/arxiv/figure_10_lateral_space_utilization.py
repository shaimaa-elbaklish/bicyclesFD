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
import gc
import sys
import cv2

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib import gridspec
from scipy.ndimage import gaussian_filter

from _constants import CRB_Config
from tools_video import loadHomography, getFrameHomography
from tools_video import transformPointFrom_CARTESIAN_2_PIX
from tools_video import getNumberOfFramesFromVideo
from tools_video import extractFrameFromVideo

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()
CIRCLE_OUTER_RADIUS = CRB_Config.circle_outer_radius
OUTER_CIRCUMFERENCE = 2*np.pi*CRB_Config.circle_outer_radius
FPS = CRB_Config.sampling_freq

dt = 1.0                        # temporal resolution, seconds
dx = 5*np.pi/180                # angular resolution, radians
dy = 0.1                        # radial resolution, meters
dv = 0.1                        # speed resolution, m/s

lateral_tol = 0.5               # meters

bike_width = 0.8                # meters
# sigma_y = (bike_width / 6) / dy  # 3σ ≈ half width → covers ±0.4 m (99%)
sigma_y = (bike_width / 4) / dy  # 2σ ≈ half width → covers ±0.4 m (95%)

gap_sec = 10                    # artificial gap between videos
v_min, v_max = 0, None          # speed bins bounds

fs_ticks, fs_labels = 12, 14    # fontsize settings

# #############################################################################
# METHODS
# #############################################################################
def make_faded_circular_crop_frame(frame, center_cart, radius_cart, frame_homography, 
                                   fade_alpha=0.5, blur_radius=5, 
                                   background_color=(255, 255, 255)):
    # pixel coordinates of center of track
    x_pix, y_pix, r_pix = frame_homography
    center_pix = (x_pix, y_pix)

    # edge in cartesian coordinates
    tol = 1.0
    edge_cart = [center_cart[0] + radius_cart + tol, center_cart[0]]
    edge_pix = transformPointFrom_CARTESIAN_2_PIX(edge_cart, frame_homography)
    radius_pix = np.hypot(edge_pix[0]-center_pix[0], edge_pix[1]-center_pix[1])

    # original frame size
    h, w = frame.shape[:2]

    # Convert to RGB and fade toward white (inside visible region)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    faded_rgb = frame_rgb * fade_alpha + (1 - fade_alpha) * 1.0  # fade to white
    faded_rgb = np.clip(faded_rgb, 0, 1)

    # Build circular mask
    mask = np.zeros((h, w), dtype=np.uint8)
    center_int = (int(round(center_pix[0])), int(round(center_pix[1])))
    radius_int = int(round(radius_pix))
    cv2.circle(mask, center_int, radius_int, 255, -1, cv2.LINE_AA)

    # Optional blur for soft edge
    if blur_radius > 0:
        k = int(blur_radius) * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), blur_radius)

    # Crop bounding box around circle
    x0 = max(0, center_int[0] - radius_int)
    y0 = max(0, center_int[1] - radius_int)
    x1 = min(w, center_int[0] + radius_int)
    y1 = min(h, center_int[1] + radius_int)
    crop_rgb = (faded_rgb[y0:y1, x0:x1] * 255).astype(np.uint8)
    crop_mask = mask[y0:y1, x0:x1]

    # Make RGBA (alpha = mask)
    rgba = np.dstack([crop_rgb, crop_mask])

    return rgba, (x0, y0, x1 - x0, y1 - y0)


def draw_spatiotemporal_bins_on_frame(
    rgba_frame, frame_pdf_values, frame_homography, bbox, r_bins, theta_bins,
    alpha=0.3, cmap_name='RdYlGn_r', vmax=None
):
    """
    Draws radial-angular bins for a given time slice.
    """
    # --- setup ---
    h, w = rgba_frame.shape[:2]
    x0, y0, _, _ = bbox
    cmap = plt.get_cmap(cmap_name)
    vmax = np.amax(frame_pdf_values) if vmax is None else vmax
    norm = plt.Normalize(0, vmax)

    # --- draw bins ---
    overlay_rgb = np.ones((h, w, 3), dtype=np.uint8) * 255  # white background
    for i, r in enumerate(r_bins[:-1]):
        for j, th in enumerate(theta_bins[:-1]):
            r1, r2 = r, r_bins[i+1]
            theta1, theta2 = th, theta_bins[j+1]
            val = frame_pdf_values[i, j]
            rgb = (np.array(cmap(norm(val))[:3]) * 255).astype(np.uint8).tolist()
            
            # Sector polygon
            n = 30
            angles = np.linspace(theta1, theta2, n)
            outer_pts_cart = np.c_[r2*np.cos(angles), -r2*np.sin(angles)]
            inner_pts_cart = np.c_[r1*np.cos(angles[::-1]), -r1*np.sin(angles[::-1])]
            pts_cart = np.vstack([outer_pts_cart, inner_pts_cart])
            pts_pix = np.array([transformPointFrom_CARTESIAN_2_PIX(p, frame_homography) for p in pts_cart])
            pts_pix = pts_pix.astype(np.int32)
            pts_pix[:, 0] -= x0
            pts_pix[:, 1] -= y0

            cv2.fillPoly(overlay_rgb, [pts_pix], rgb)
    
    blended = cv2.addWeighted(overlay_rgb, alpha, cv2.cvtColor(rgba_frame, cv2.COLOR_RGBA2RGB), 1 - alpha, 0)
    blended_rgba = cv2.cvtColor(blended, cv2.COLOR_RGB2RGBA)
    blended_rgba[:, :, 3] = rgba_frame[:, :, 3]
    return blended_rgba


def add_colorbar_right(rgba_frame, cmap_name='RdYlGn_r', vmin=0, vmax=15, alpha=0.5,
                       label='Speed [m/s]', n_ticks=5, tick_format=".0f", 
                       width=60, padding=100, font_scale=2.5, font_thickness=2,
                       tick_color=(0,0,0), tick_length=25, tick_thickness=4,
                       tick_label_offset=10, bar_margin_ratio=0.05):
    norm = plt.Normalize(vmin, vmax)
    cmap = plt.get_cmap(cmap_name)

    h, w = rgba_frame.shape[:2]
    has_alpha = (rgba_frame.shape[2] == 4)

    # New extended frame (same height, wider)
    new_w = w + width + 5*padding
    extended = np.ones((h, new_w, rgba_frame.shape[-1]), dtype=np.uint8) * 255  # white background

    # Place the original frame on the left
    extended[:, :w] = rgba_frame

    # Compute reduced colorbar height
    bar_top = int(h * bar_margin_ratio)
    bar_bottom = int(h * (1 - bar_margin_ratio))
    bar_h = bar_bottom - bar_top

    # Prepare colormap vertical gradient: shape (h, 3) in RGB
    gradient = np.linspace(vmax, vmin, bar_h)[:, None]  # top -> bottom
    colors_rgb = (cmap(norm(gradient))[:, 0, :3] * 255).astype(np.uint8)  # (h,3)
    colorbar_rgb = np.repeat(colors_rgb[:, None, :], width, axis=1)
    # colorbar_bgr = colorbar_rgb[:, :, ::-1].copy()  # (h, width, 3)
    # If frame has alpha, make BGRA colorbar and set alpha=255
    if has_alpha:
        alpha_channel = np.full((bar_h, width, 1), 255*alpha, dtype=np.uint8)
        colorbar_img = np.concatenate([colorbar_rgb, alpha_channel], axis=2)  # (h,width,4)
    else:
        colorbar_img = colorbar_rgb  # (h,width,3)

    # Paste colorbar in the new region
    x0 = w + padding
    x1 = x0 + width
    extended[bar_top:bar_bottom, x0:x1] = colorbar_img

    # Add tick labels to the right of the colorbar
    for i, v in enumerate(np.linspace(vmin, vmax, n_ticks)):
        y = int(bar_bottom - i * (bar_h / (n_ticks - 1)))  # fit ticks to the shorter bar
        text = format(v, tick_format)
        if v == vmax:
            text = "> " + text
        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        text_w, text_h = text_size
        
        # --- Draw tick line (filled rectangle instead of cv2.line) ---
        tick_start_x = x1 - 10
        tick_end_x = tick_start_x + tick_length
        tick_half = tick_thickness // 2
        
        y1_tick = max(0, y - tick_half)
        y2_tick = min(extended.shape[0], y + tick_half)
        x1_tick = tick_start_x
        x2_tick = tick_end_x

        if has_alpha:
            # Handle RGBA case
            tick_color_rgba = (*tick_color, int(255 * alpha))  # e.g., (0,0,0,128)
            extended[y1_tick:y2_tick, x1_tick:x2_tick] = tick_color_rgba
        else:
            # Handle RGB case
            extended[y1_tick:y2_tick, x1_tick:x2_tick] = tick_color  
        
        
        # --- Draw filled tick label using mask ---
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
        text_x = tick_end_x + 15
        text_y = y + text_h // 2

        # create a small mask for the text
        mask = np.zeros((text_h + 10, text_w + 10), dtype=np.uint8)
        cv2.putText(mask, text, (5, text_h + 5), font, font_scale, 255, font_thickness, cv2.LINE_AA)

        # define ROI on extended image
        y1 = max(0, text_y - text_h)
        y2 = min(extended.shape[0], text_y + 10)
        x1m = max(0, text_x)
        x2m = min(extended.shape[1], text_x + text_w + 10)

        # align mask within ROI
        mask_h, mask_w = mask.shape
        roi = extended[y1:y1 + mask_h, x1m:x1m + mask_w]

        if has_alpha:
            roi[mask > 0] = (*tick_color, 255)
        else:
            roi[mask > 0] = tick_color

        extended[y1:y1 + mask_h, x1m:x1m + mask_w] = roi

    # Prepare vertical (rotated) label using a tight image
    (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale*1.25, font_thickness)
    pad = 50
    txt_w = label_w + 2 * pad
    txt_h = label_h + 2 * pad

    # If frame has alpha channel, keep 4 channels; otherwise 3 channels
    channels = rgba_frame.shape[2]
    bg_color = 255
    label_img = np.full((txt_h, txt_w, channels), bg_color, dtype=np.uint8)

    # Put text into the small label image. baseline correction: putText uses baseline at y coordinate.
    mask = np.zeros((txt_h, txt_w), dtype=np.uint8)
    text_org = (pad, pad + label_h)
    cv2.putText(mask, label, text_org, cv2.FONT_HERSHEY_SIMPLEX, font_scale*1.25, 255, font_thickness, cv2.LINE_AA)
    if has_alpha:
        label_img[mask > 0] = (*tick_color, 255)  # solid color with full alpha
    else:
        label_img[mask > 0] = tick_color  # solid BGR fill

    # Rotate 90 degrees CCW (so text reads vertically, bottom->top like Matplotlib)
    rotated_label = cv2.rotate(label_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    rh, rw = rotated_label.shape[:2]

    # Compute paste position: to the right of tick labels, vertically centered
    paste_x = x1 + tick_length + text_w + tick_label_offset
    paste_y = max(0, (h - rh) // 2)

    # Bounds check (shrink if necessary)
    if paste_x + rw > extended.shape[1]:
        # clamp paste_x so it fits
        paste_x = extended.shape[1] - rw - 1
    if paste_y + rh > extended.shape[0]:
        paste_y = extended.shape[0] - rh - 1

    # Create mask where rotated_label is not white (assuming background is white)
    if has_alpha:
        # check all channels against 255
        mask = ~(np.all(rotated_label[:, :, :3] == 255, axis=2))
    else:
        mask = ~(np.all(rotated_label == 255, axis=2))

    # Paste with mask
    roi = extended[paste_y:paste_y + rh, paste_x:paste_x + rw]
    roi[mask] = rotated_label[mask]
    extended[paste_y:paste_y + rh, paste_x:paste_x + rw] = roi
    # extended now contains the rotated vertical label centered beside the colorbar
    return extended


# #############################################################################
# MAIN: Figure 1
# #############################################################################
fig, axs = plt.subplots(1, 2, figsize=(6*2, 6))

LANE_WIDTH = 2.5
videos_set = CRB_Config.videos[:-3]
x_bins = np.arange(0, 2*np.pi+dx, dx)
y_bins = np.arange(CIRCLE_OUTER_RADIUS - LANE_WIDTH - lateral_tol, 
                   CIRCLE_OUTER_RADIUS + lateral_tol + dy, dy)

global_start_time, hist_accum, time_bins_global = None, None, None
for video in videos_set:
    for part in CRB_Config.video_parts_X[video]:
        df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
        if v_max is None:
            v_max = df['v_Vel'].max()
        v_max = max(v_max, df['v_Vel'].max())
        if global_start_time is None:
            global_start_time = df['Global_Time'].min()
        # Shift time into the global timeline
        df['t_shifted'] = df['Global_Time'] - df['Global_Time'].min() + global_start_time
        # Make time bins for this video only
        t_min = df['t_shifted'].min()
        t_max = df['t_shifted'].max()
        time_bins_video = np.arange(t_min, t_max + dt, dt)
        # Compute raw counts (NOT density)
        hist_3d, edges = np.histogramdd(
            df[['t_shifted', 'Polar_X', 'Polar_Y']].values,
            bins=[time_bins_video, x_bins, y_bins],
            density=False
        )
        # Initialize global histogram
        if hist_accum is None:
            hist_accum = np.copy(hist_3d)
            time_bins_global = np.copy(time_bins_video)
        else:
            # Expand global histogram to cover new time range
            if time_bins_video[-1] > time_bins_global[-1]:
                # How many new time bins are needed?
                new_edges = np.arange(time_bins_global[-1], time_bins_video[-1] + dt, dt)
                new_edges = new_edges[1:] # remove the duplicate first value which equals time_bins_global[-1]
                n_new = len(new_edges)
                # extend the 3D histogram in time with zeros
                extra = np.zeros((n_new, hist_accum.shape[1], hist_accum.shape[2]), dtype=hist_accum.dtype)
                hist_accum = np.vstack([hist_accum, extra])
        
                # extend the global time bin edges
                time_bins_global = np.concatenate([time_bins_global, new_edges])
            # Now compute where this video's first time bin sits inside the global histogram
            start_idx = int(round((time_bins_video[0] - time_bins_global[0]) / dt))
            end_idx = start_idx + hist_3d.shape[0]
            # Add (accumulate) the video's raw counts into the correct slice
            hist_accum[start_idx:end_idx, :, :] += hist_3d
        # Update global starting time for next video
        global_start_time = time_bins_global[-1] + gap_sec

# Convert to Global PDF
pdf_3d_global = hist_accum / np.sum(hist_accum)
pdf_3d_global = gaussian_filter(pdf_3d_global, sigma=(0.1, 0.1, sigma_y))

# Time-averaged
pdf_x_y = pdf_3d_global.sum(axis=0)
norm = np.trapezoid(pdf_x_y, y_bins[:-1], axis=1)
pdf_x_y /= norm[:, None]

# VIDEO
RELEVANT_VIDEO = 'DJI_20240906103036_0003_D.MP4'
video_file_path = CRB_Config.video_path + RELEVANT_VIDEO
num_frames =  getNumberOfFramesFromVideo(video_file_path)
# HOMOGRAPHY
df_homography = loadHomography(CRB_Config.homography_root+RELEVANT_VIDEO+"_homography3.txt")
RELEVANT_FRAME = 2600
success, frame = extractFrameFromVideo(video_file_path, RELEVANT_FRAME)
frame_homography = getFrameHomography(df_homography, RELEVANT_FRAME)

rgba_crop, bbox = make_faded_circular_crop_frame(
    frame, [0, 0], CIRCLE_OUTER_RADIUS, frame_homography, fade_alpha=0.75, blur_radius=5
)
overlay = draw_spatiotemporal_bins_on_frame(
    rgba_crop, pdf_x_y.T, frame_homography, bbox, y_bins, x_bins,
    alpha=0.4, cmap_name='RdYlGn_r',
)

axs[0].imshow(overlay)
axs[0].axis('off')
axs[0].set_title(f'Lane Width = {LANE_WIDTH} m', fontsize=fs_ticks, fontweight='bold')



LANE_WIDTH = 3.75
videos_set = CRB_Config.videos[-3:]
x_bins = np.arange(0, 2*np.pi+dx, dx)
y_bins = np.arange(CIRCLE_OUTER_RADIUS - LANE_WIDTH - lateral_tol, 
                   CIRCLE_OUTER_RADIUS + lateral_tol + dy, dy)

global_start_time, hist_accum, time_bins_global = None, None, None
for video in videos_set:
    for part in CRB_Config.video_parts_X[video]:
        df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
        v_max = max(v_max, df['v_Vel'].max())
        if global_start_time is None:
            global_start_time = df['Global_Time'].min()
        # Shift time into the global timeline
        df['t_shifted'] = df['Global_Time'] - df['Global_Time'].min() + global_start_time
        # Make time bins for this video only
        t_min = df['t_shifted'].min()
        t_max = df['t_shifted'].max()
        time_bins_video = np.arange(t_min, t_max + dt, dt)
        # Compute raw counts (NOT density)
        hist_3d, edges = np.histogramdd(
            df[['t_shifted', 'Polar_X', 'Polar_Y']].values,
            bins=[time_bins_video, x_bins, y_bins],
            density=False
        )
        # Initialize global histogram
        if hist_accum is None:
            hist_accum = np.copy(hist_3d)
            time_bins_global = np.copy(time_bins_video)
        else:
            # Expand global histogram to cover new time range
            if time_bins_video[-1] > time_bins_global[-1]:
                # How many new time bins are needed?
                new_edges = np.arange(time_bins_global[-1], time_bins_video[-1] + dt, dt)
                new_edges = new_edges[1:] # remove the duplicate first value which equals time_bins_global[-1]
                n_new = len(new_edges)
                # extend the 3D histogram in time with zeros
                extra = np.zeros((n_new, hist_accum.shape[1], hist_accum.shape[2]), dtype=hist_accum.dtype)
                hist_accum = np.vstack([hist_accum, extra])
        
                # extend the global time bin edges
                time_bins_global = np.concatenate([time_bins_global, new_edges])
            # Now compute where this video's first time bin sits inside the global histogram
            start_idx = int(round((time_bins_video[0] - time_bins_global[0]) / dt))
            end_idx = start_idx + hist_3d.shape[0]
            # Add (accumulate) the video's raw counts into the correct slice
            hist_accum[start_idx:end_idx, :, :] += hist_3d
        # Update global starting time for next video
        global_start_time = time_bins_global[-1] + gap_sec

# Convert to Global PDF
pdf_3d_global = hist_accum / np.sum(hist_accum)
pdf_3d_global = gaussian_filter(pdf_3d_global, sigma=(0.1, 0.1, sigma_y))

# Time-averaged
pdf_x_y = pdf_3d_global.sum(axis=0)
norm = np.trapezoid(pdf_x_y, y_bins[:-1], axis=1)
pdf_x_y /= norm[:, None]

# VIDEO
RELEVANT_VIDEO = 'DJI_20240906103036_0003_D.MP4'
# RELEVANT_VIDEO = 'DJI_20240906110027_0011_D.MP4'
video_file_path = CRB_Config.video_path + RELEVANT_VIDEO
num_frames =  getNumberOfFramesFromVideo(video_file_path)
# HOMOGRAPHY
df_homography = loadHomography(CRB_Config.homography_root+RELEVANT_VIDEO+"_homography3.txt")
RELEVANT_FRAME = 2600
success, frame = extractFrameFromVideo(video_file_path, RELEVANT_FRAME)
frame_homography = getFrameHomography(df_homography, RELEVANT_FRAME)

rgba_crop, bbox = make_faded_circular_crop_frame(
    frame, [0, 0], CIRCLE_OUTER_RADIUS, frame_homography, fade_alpha=0.75, blur_radius=5
)
overlay = draw_spatiotemporal_bins_on_frame(
    rgba_crop, pdf_x_y.T, frame_homography, bbox, y_bins, x_bins,
    alpha=0.4, cmap_name='RdYlGn_r',
)

axs[1].imshow(overlay)
axs[1].axis('off')
axs[1].set_title(f'Lane Width = {LANE_WIDTH} m', fontsize=fs_ticks, fontweight='bold')

fig.tight_layout()
fig.savefig(f"../figures/map_lateral_spatial_distrbution.png", dpi=300, bbox_inches='tight')

del df, pdf_3d_global, pdf_x_y, hist_accum, time_bins_global, hist_3d
gc.collect()

# #############################################################################
# MAIN: Figure 2
# #############################################################################
fig, axs = plt.subplots(1, 2, figsize=(6*2, 6))


LANE_WIDTH = 2.5
videos_set = CRB_Config.videos[:-3]
x_bins = np.arange(0, 2*np.pi+dx, dx)
y_bins = np.arange(CIRCLE_OUTER_RADIUS - LANE_WIDTH - lateral_tol, 
                   CIRCLE_OUTER_RADIUS + lateral_tol + dy, dy)
v_bins = np.arange(v_min, v_max + dv, dv)

global_start_time, hist4d_accum, time_bins_global = None, None, None
for video in videos_set:
    for part in CRB_Config.video_parts_X[video]:
        df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
        if global_start_time is None:
            global_start_time = df['Global_Time'].min()
        # Shift time into the global timeline
        df['t_shifted'] = df['Global_Time'] - df['Global_Time'].min() + global_start_time
        # Make time bins for this video only
        t_min = df['t_shifted'].min()
        t_max = df['t_shifted'].max()
        time_bins_video = np.arange(t_min, t_max + dt, dt)
        
        # --- 4D histogram for this video ---
        hist4d_video, edges = np.histogramdd(
            df[['t_shifted', 'Polar_X', 'Polar_Y', 'v_Vel']].values,
            bins=[time_bins_video, x_bins, y_bins, v_bins],
            density=False
        )
    
        # --- First video: initialize global histogram ---
        if hist4d_accum is None:
            hist4d_accum = hist4d_video.copy()
            time_bins_global = time_bins_video.copy()
        else:
            # If video extends beyond current global time range → extend global axis
            if time_bins_video[-1] > time_bins_global[-1]:
                # generate missing time edges
                new_edges = np.arange(time_bins_global[-1],
                                      time_bins_video[-1] + dt, dt)
                new_edges = new_edges[1:]        # remove duplicate
                n_new = len(new_edges)
                # extend histogram along time axis
                extra = np.zeros((
                    n_new,                    # time extension
                    hist4d_accum.shape[1],    # x
                    hist4d_accum.shape[2],    # y
                    hist4d_accum.shape[3]     # velocity
                ))
                hist4d_accum = np.concatenate([hist4d_accum, extra], axis=0)
                # extend global time bin edges
                time_bins_global = np.concatenate([time_bins_global, new_edges])
            # Compute where to insert this video's time histogram inside global
            start_idx = int(round((time_bins_video[0] - time_bins_global[0]) / dt))
            end_idx   = start_idx + hist4d_video.shape[0]
            # Accumulate counts into global 4D histogram
            hist4d_accum[start_idx:end_idx, :, :, :] += hist4d_video
        # prepare global start time for next video
        global_start_time = time_bins_global[-1] + gap_sec

# Convert to Global PDF
pdf_4d_global = hist4d_accum / np.sum(hist4d_accum)
pdf_4d_global = gaussian_filter(pdf_4d_global, sigma=(0.1, 0.1, sigma_y, 0.1))

# Get stationary expected value E[v | x, y]
pdf_vxy = np.trapezoid(pdf_4d_global, time_bins_global[:-1], axis=0)  # integrate over time
norm = np.trapezoid(pdf_vxy, v_bins[:-1], axis=2)
pdf_vxy /= norm[:, :, None]
pdf_vxy = np.nan_to_num(pdf_vxy, nan=0.0)

v_centers = 0.5 * (v_bins[:-1] + v_bins[1:])
E_v_xy = np.trapezoid(pdf_vxy * v_centers[None, None, :], v_bins[:-1], axis=2)
E_v_xy = gaussian_filter(E_v_xy, sigma=(0.25, 0.25))


rgba_crop, bbox = make_faded_circular_crop_frame(
    frame, [0, 0], CIRCLE_OUTER_RADIUS, frame_homography, fade_alpha=0.85, blur_radius=5
)
overlay = draw_spatiotemporal_bins_on_frame(
    rgba_crop, E_v_xy.T, frame_homography, bbox, y_bins, x_bins,
    alpha=0.4, cmap_name='rainbow_r', vmax=5
)
overlay = add_colorbar_right(
    overlay, cmap_name='rainbow_r', vmin=np.nanmin(E_v_xy), vmax=5, #np.nanmax(E_v_xy), 
    alpha=0.5, label='Speed [m/s]', n_ticks=5, tick_format=".0f"
)

axs[0].imshow(overlay)
axs[0].axis('off')
axs[0].set_title(f'Lane Width = {LANE_WIDTH} m', fontsize=fs_ticks, fontweight='bold')


LANE_WIDTH = 3.75
videos_set = CRB_Config.videos[-3:]
x_bins = np.arange(0, 2*np.pi+dx, dx)
y_bins = np.arange(CIRCLE_OUTER_RADIUS - LANE_WIDTH - lateral_tol, 
                   CIRCLE_OUTER_RADIUS + lateral_tol + dy, dy)
v_bins = np.arange(v_min, v_max + dv, dv)

global_start_time, hist4d_accum, time_bins_global = None, None, None
for video in videos_set:
    for part in CRB_Config.video_parts_X[video]:
        df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
        if global_start_time is None:
            global_start_time = df['Global_Time'].min()
        # Shift time into the global timeline
        df['t_shifted'] = df['Global_Time'] - df['Global_Time'].min() + global_start_time
        # Make time bins for this video only
        t_min = df['t_shifted'].min()
        t_max = df['t_shifted'].max()
        time_bins_video = np.arange(t_min, t_max + dt, dt)
        
        # --- 4D histogram for this video ---
        hist4d_video, edges = np.histogramdd(
            df[['t_shifted', 'Polar_X', 'Polar_Y', 'v_Vel']].values,
            bins=[time_bins_video, x_bins, y_bins, v_bins],
            density=False
        )
    
        # --- First video: initialize global histogram ---
        if hist4d_accum is None:
            hist4d_accum = hist4d_video.copy()
            time_bins_global = time_bins_video.copy()
        else:
            # If video extends beyond current global time range → extend global axis
            if time_bins_video[-1] > time_bins_global[-1]:
                # generate missing time edges
                new_edges = np.arange(time_bins_global[-1],
                                      time_bins_video[-1] + dt, dt)
                new_edges = new_edges[1:]        # remove duplicate
                n_new = len(new_edges)
                # extend histogram along time axis
                extra = np.zeros((
                    n_new,                    # time extension
                    hist4d_accum.shape[1],    # x
                    hist4d_accum.shape[2],    # y
                    hist4d_accum.shape[3]     # velocity
                ))
                hist4d_accum = np.concatenate([hist4d_accum, extra], axis=0)
                # extend global time bin edges
                time_bins_global = np.concatenate([time_bins_global, new_edges])
            # Compute where to insert this video's time histogram inside global
            start_idx = int(round((time_bins_video[0] - time_bins_global[0]) / dt))
            end_idx   = start_idx + hist4d_video.shape[0]
            # Accumulate counts into global 4D histogram
            hist4d_accum[start_idx:end_idx, :, :, :] += hist4d_video
        # prepare global start time for next video
        global_start_time = time_bins_global[-1] + gap_sec

# Convert to Global PDF
pdf_4d_global = hist4d_accum / np.sum(hist4d_accum)
pdf_4d_global = gaussian_filter(pdf_4d_global, sigma=(0.1, 0.1, sigma_y, 0.1))

# Get stationary expected value E[v | x, y]
pdf_vxy = np.trapezoid(pdf_4d_global, time_bins_global[:-1], axis=0)  # integrate over time
norm = np.trapezoid(pdf_vxy, v_bins[:-1], axis=2)
pdf_vxy /= norm[:, :, None]
pdf_vxy = np.nan_to_num(pdf_vxy, nan=0.0)

v_centers = 0.5 * (v_bins[:-1] + v_bins[1:])
E_v_xy = np.trapezoid(pdf_vxy * v_centers[None, None, :], v_bins[:-1], axis=2)
E_v_xy = gaussian_filter(E_v_xy, sigma=(0.25, 0.25))


rgba_crop, bbox = make_faded_circular_crop_frame(
    frame, [0, 0], CIRCLE_OUTER_RADIUS, frame_homography, fade_alpha=0.85, blur_radius=5
)
overlay = draw_spatiotemporal_bins_on_frame(
    rgba_crop, E_v_xy.T, frame_homography, bbox, y_bins, x_bins,
    alpha=0.4, cmap_name='rainbow_r', vmax=5
)
overlay = add_colorbar_right(
    overlay, cmap_name='rainbow_r', vmin=np.nanmin(E_v_xy), vmax=5, #np.nanmax(E_v_xy), 
    alpha=0.5, label='Speed [m/s]', n_ticks=5, tick_format=".0f"
)

axs[1].imshow(overlay)
axs[1].axis('off')
axs[1].set_title(f'Lane Width = {LANE_WIDTH} m', fontsize=fs_ticks, fontweight='bold')

fig.tight_layout()
fig.savefig(f"../figures/map_lateral_spatial_expected_speed.png", dpi=300, bbox_inches='tight')

plt.show()