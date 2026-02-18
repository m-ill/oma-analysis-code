"""
Regenerate ALL manuscript figures (Fig 1-10) with:
  - NO figure titles (captions are in LaTeX)
  - Large fonts readable on A4 print (14pt labels, 12pt ticks)
  - Consistent, publication-quality style

Output: ../manuscript/Fig*.png  (overwrites existing)
Usage:  python regenerate_figures.py
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.dates as mdates
from scipy import signal as sig
from pathlib import Path

from common import (
    load_inventory, get_best_window, get_representative_file,
    read_txt_file, demean, lowpass_filter, bandpass_filter,
    psd_welch, fdd_first_sv, pick_peak,
    stationarity_score, rms_bandlimited,
    OUTPUT_DIR, DATA_ROOT, MODE_FREQS, F1_X_REF, F1_Y_REF
)

# ============================================================
# Global matplotlib settings for publication
# ============================================================
MANUSCRIPT_DIR = Path(__file__).resolve().parent.parent / "manuscript"

plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 14,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 16,
    'lines.linewidth': 1.5,
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'none',
})


def save_fig(fig, name):
    """Save figure to manuscript directory."""
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    path = MANUSCRIPT_DIR / name
    fig.savefig(path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  ✓ Saved {name} ({path.stat().st_size/1024:.0f} KB)")


# ============================================================
# Fig 1: Pipeline Workflow (Final Polish - No Overflow)
# ============================================================
# ============================================================
# Fig 1: Pipeline Workflow (SVG Master Revision V2)
# ============================================================
def fig01_pipeline():
    print("Fig01: Pipeline (SVG V2)...")

    # SVG Canvas Constants
    SVG_W = 1400
    SVG_H = 650

    # Colors
    c_p1_bg = '#E3F2FD'; c_p1_strk = '#64B5F6'; c_p1_head = '#2196F3'
    c_p2_bg = '#FFF3E0'; c_p2_strk = '#FFB74D'; c_p2_head = '#FF9800'
    c_p3_bg = '#E8F5E9'; c_p3_strk = '#81C784'; c_p3_head = '#4CAF50'; c_p3_text = '#2E7D32'
    c_fusion = '#37474F'
    c_blue_deep = '#0D47A1'
    c_blue_box = '#1565C0'
    c_orange_deep = '#E65100'
    c_green_deep = '#1B5E20'

    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.set_xlim(0, SVG_W)
    ax.set_ylim(0, SVG_H)
    ax.axis('off')

    def to_mpl(x, y):
        # Matplotlib uses bottom-left as origin, SVG uses top-left.
        return x, SVG_H - y

    def draw_rounded_rect(x, y, w, h, rx=0, fc='none', ec='none', lw=1, ls='-', shadow=False):
        mpl_x, mpl_y_top = to_mpl(x, y)
        mpl_y = mpl_y_top - h
        
        if shadow:
            s_off = 5
            sh = FancyBboxPatch((mpl_x + s_off, mpl_y - s_off), w, h,
                                boxstyle=f"round,pad=0,rounding_size={rx}",
                                facecolor='black', alpha=0.1, zorder=1)
            ax.add_patch(sh)

        box = FancyBboxPatch((mpl_x, mpl_y), w, h,
                             boxstyle=f"round,pad=0,rounding_size={rx}",
                             facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2)
        ax.add_patch(box)
        return box

    def draw_text(x, y, text, size=12, color='black', weight='normal', anchor='middle'):
        mpl_x, mpl_y = to_mpl(x, y)
        ha = 'center' if anchor == 'middle' else 'left'
        ax.text(mpl_x, mpl_y, text, ha=ha, va='center', fontsize=size, color=color, fontweight=weight, zorder=10)

    def draw_line(x1, y1, x2, y2, color='black', lw=1, ls='-', arrow=None):
        mx1, my1 = to_mpl(x1, y1)
        mx2, my2 = to_mpl(x2, y2)
        if arrow:
            # Color specific markers
            head_w = 0.5 if lw > 3 else 0.4
            ax.annotate('', xy=(mx2, my2), xytext=(mx1, my1),
                        arrowprops=dict(arrowstyle='->,head_width=' + str(head_w) + ',head_length=0.8', 
                                        color=color, lw=lw, linestyle=ls),
                        zorder=5)
        else:
            ax.plot([mx1, mx2], [my1, my2], color=color, lw=lw, linestyle=ls, zorder=4)

    # --- PHASE 1 ---
    # Outer
    draw_rounded_rect(40, 60, 320, 550, rx=8, fc=c_p1_bg, ec=c_p1_strk, lw=3)
    # Header
    draw_rounded_rect(40, 60, 320, 50, rx=8, fc=c_p1_head, ec='none')
    draw_text(200, 85, "PHASE 1: CURATION", 20, '#FFFFFF', 'bold')

    # Raw Data
    draw_rounded_rect(70, 140, 260, 80, rx=6, fc='#FFFFFF', ec=c_blue_box, lw=3)
    draw_text(200, 175, "RAW DATA", 20, '#333333', 'bold')
    draw_text(200, 205, "(.txt / .mseed)", 16, '#555555', '500')
    draw_line(200, 220, 200, 260, color=c_blue_box, lw=4, arrow=True)

    # Axis Map
    draw_rounded_rect(60, 260, 280, 110, rx=6, fc='#BBDEFB', ec='#0D47A1', lw=4)
    draw_text(200, 295, "AXIS MAP & INV.", 20, '#0D47A1', '900')
    draw_line(80, 310, 320, 310, color='#1976D2', lw=2)
    draw_text(200, 340, "Check Axis Swap", 18, '#0D47A1', 'bold')
    draw_text(200, 360, "Time Align", 18, '#0D47A1', 'bold')
    draw_line(200, 370, 200, 410, color=c_blue_box, lw=4, arrow=True)

    # QC
    draw_rounded_rect(70, 410, 260, 80, rx=6, fc='#FFFFFF', ec=c_blue_box, lw=3)
    draw_text(200, 445, "QC PROCESS", 20, '#333333', 'bold')
    draw_text(200, 475, "Demean / BPF", 16, '#555555', '500')

    # Clean Tensor (Trapezoid)
    # Points relative to (90, 540)
    pts_svg = [(90+0, 540+30), (90+20, 540+0), (90+200, 540+0), (90+220, 540+30), (90+200, 540+60), (90+20, 540+60)]
    pts_mpl = [to_mpl(x, y) for x, y in pts_svg]
    poly = mpatches.Polygon(pts_mpl, facecolor=c_blue_box, edgecolor='none', zorder=5)
    ax.add_patch(poly)
    draw_text(200, 578, "CLEAN TENSOR", 18, '#FFFFFF', 'bold')


    # --- PHASE 2 ---
    draw_rounded_rect(400, 60, 500, 550, rx=8, fc=c_p2_bg, ec=c_p2_strk, lw=3)
    draw_rounded_rect(400, 60, 500, 50, rx=8, fc=c_p2_head, ec='none')
    draw_text(650, 85, "PHASE 2: PROPOSED STRATEGY", 20, '#FFFFFF', 'bold')

    # Input link
    draw_line(310, 570, 440, 570, color='#555555', lw=3, ls=(0, (8, 4)))
    draw_line(440, 570, 440, 325, color='#555555', lw=3, ls=(0, (8, 4)))
    f_x, f_y = to_mpl(440, 325)
    ax.plot(f_x, f_y, 'o', color='#555555', markersize=8, zorder=6)

    # Branch A
    draw_line(440, 325, 440, 190, color=c_orange_deep, lw=4)
    draw_line(440, 190, 480, 190, color=c_orange_deep, lw=4, arrow=True)
    
    # Stationarity card
    draw_rounded_rect(480, 130, 340, 120, rx=6, fc='#FFFFFF', ec=c_orange_deep, lw=3, shadow=True)
    draw_text(480+170, 130+35, "STATIONARITY (CV)", 20, c_orange_deep, '900')
    draw_line(510, 180, 790, 180, color='#FFE0B2', lw=2)
    draw_text(480+170, 130+80, "Select Stable Segments", 18, '#333333', 'bold')
    draw_text(480+170, 130+105, "(Time Domain)", 16, '#555555')

    # Branch B
    draw_line(440, 325, 440, 460, color=c_orange_deep, lw=4)
    draw_line(440, 460, 480, 460, color=c_orange_deep, lw=4, arrow=True)

    # AI card
    draw_rounded_rect(480, 400, 340, 120, rx=6, fc='#FFFFFF', ec=c_orange_deep, lw=3, shadow=True)
    draw_text(480+170, 400+35, "PHYSICS-GUIDED AI", 20, c_orange_deep, '900')
    draw_line(510, 450, 790, 450, color='#FFE0B2', lw=2)
    draw_text(480+170, 400+80, "Modal Energy Loss", 18, '#333333', 'bold')
    draw_text(480+170, 400+105, "(Signal Domain)", 16, '#555555')

    # Merge
    draw_line(820, 190, 850, 190, color='#555555', lw=3)
    draw_line(850, 190, 850, 300, color='#555555', lw=3)
    draw_line(820, 460, 850, 460, color='#555555', lw=3)
    draw_line(850, 460, 850, 350, color='#555555', lw=3)

    # Fusion Circle
    f_x, f_y = to_mpl(880, 325) # center is translate(820,300) + circle(60,25) -> (880, 325)
    circle = mpatches.Circle((f_x, f_y), 50, facecolor=c_fusion, edgecolor='#333333', linewidth=3, zorder=5)
    ax.add_patch(circle)
    # Circle shadow
    sh = mpatches.Circle((f_x + 5, f_y - 5), 50, facecolor='black', alpha=0.1, zorder=1)
    ax.add_patch(sh)
    draw_text(880, 320, "FULL", 18, '#FFFFFF', 'bold')
    draw_text(880, 340, "FUSION", 14, '#FFFFFF')


    # --- PHASE 3 ---
    draw_rounded_rect(940, 60, 420, 550, rx=8, fc=c_p3_bg, ec=c_p3_strk, lw=3)
    draw_rounded_rect(940, 60, 420, 50, rx=8, fc=c_p3_head, ec='none')
    draw_text(1150, 85, "PHASE 3: TRIANGULATION", 20, '#FFFFFF', 'bold')

    draw_line(910, 325, 940, 325, color='#333333', lw=3, arrow=True)

    # OMA Boxes translate(980, 140)
    # FDD
    draw_rounded_rect(980, 140, 160, 60, rx=6, fc='#FFFFFF', ec=c_p3_text, lw=3)
    draw_text(980+80, 140+40, "FDD", 20, c_p3_text, 'bold')
    # SSI
    draw_rounded_rect(980, 280, 160, 60, rx=6, fc='#FFFFFF', ec=c_p3_text, lw=3)
    draw_text(980+80, 280+40, "SSI-COV", 20, c_p3_text, 'bold')
    # NExT
    draw_rounded_rect(980, 420, 160, 60, rx=6, fc='#FFFFFF', ec=c_p3_text, lw=3)
    draw_text(980+80, 420+40, "NExT-ERA", 20, c_p3_text, 'bold')

    # Links to OMA
    draw_line(940, 325, 960, 325, color=c_p3_head, lw=3)
    draw_line(960, 325, 960, 170, color=c_p3_head, lw=3)
    draw_line(960, 170, 980, 170, color=c_p3_head, lw=3, arrow=True)
    draw_line(960, 325, 980, 325, color=c_p3_head, lw=3, arrow=True)
    draw_line(960, 325, 960, 450, color=c_p3_head, lw=3)
    draw_line(960, 450, 980, 450, color=c_p3_head, lw=3, arrow=True)

    # Outcome merge
    draw_line(1140, 170, 1160, 170, color=c_p3_head, lw=3)
    draw_line(1160, 170, 1160, 250, color=c_p3_head, lw=3)
    draw_line(1140, 310, 1160, 310, color=c_p3_head, lw=3)
    draw_line(1160, 310, 1160, 290, color=c_p3_head, lw=3) # wait, the svg says gap
    draw_line(1140, 450, 1160, 450, color=c_p3_head, lw=3)
    draw_line(1160, 450, 1160, 330, color=c_p3_head, lw=3)

    # Robust Box translate(1180, 220)
    draw_rounded_rect(1180, 220, 160, 180, rx=8, fc=c_green_deep, ec='#000000', lw=3, shadow=True)
    draw_text(1180+80, 220+35, "ROBUST", 18, '#A5D6A7', 'bold')
    draw_text(1180+80, 220+60, "PARAMS", 18, '#A5D6A7', 'bold')
    draw_line(1200, 300, 1320, 300, color='#81C784', lw=2)
    draw_text(1180+80, 220+110, "Freq ($f_n$)", 22, '#FFFFFF', 'bold')
    draw_text(1180+80, 220+140, "Damp ($\\zeta$)", 22, '#FFFFFF', 'bold')
    
    draw_line(1160, 310, 1180, 310, color=c_p3_text, lw=4, arrow=True)

    save_fig(fig, "Fig01_pipeline.png")






# ============================================================
# Fig 2a: Event Scanner
# ============================================================
def fig02a_event_scanner():
    print("Fig02a: Event Scanner...")
    df = load_inventory()

    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex='col')
    colors = {"chaba": "red", "danas": "orange"}

    for col, (event, title) in enumerate(zip(
            ["chaba", "danas"],
            ["Typhoon Chaba (161004)", "Typhoon Danas (131017)"])):
        sub = df[df["event"] == event].sort_values("dt_start").reset_index(drop=True)
        if sub.empty:
            continue

        win = get_best_window(sub, n_files=12, maximize=True)
        win_start = win["dt_start"].min()
        win_end = win["dt_start"].max()

        times, rms_x_list, rms_y_list, stat_list = [], [], [], []
        for _, row in sub.iterrows():
            times.append(row["dt_start"])
            try:
                t, x, y, fs = read_txt_file(row["path"], max_rows=60000)
                x = demean(x); y = demean(y)
                rms_x_list.append(rms_bandlimited(x, fs, 0.05, 0.5))
                rms_y_list.append(rms_bandlimited(y, fs, 0.05, 0.5))
                stat_list.append(stationarity_score(x, fs))
            except:
                rms_x_list.append(np.nan); rms_y_list.append(np.nan); stat_list.append(np.nan)

        times = pd.to_datetime(times)
        rms_max = np.maximum(np.array(rms_x_list), np.array(rms_y_list))
        stat = np.array(stat_list)
        selected_times = win["dt_start"].values

        # (a) Response Intensity
        ax = axes[0, col]
        ax.semilogy(times, rms_max, 'o-', color=colors[event], markersize=4, linewidth=1)
        ax.axvspan(win_start, win_end + pd.Timedelta(minutes=10),
                   alpha=0.3, color='green', label="Selected 2h")
        ax.set_ylabel("RMS (0.05–0.5 Hz)")
        # ax.set_title(f"(a) {title}")
        ax.text(0.5, -0.25, f"(a) {title}", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3, which='both')
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        # (b) Stationarity
        ax = axes[1, col]
        ax.plot(times, stat, 'o-', color='gray', markersize=4, linewidth=1)
        selected_mask = np.isin(times, selected_times)
        ax.scatter(times[selected_mask], stat[selected_mask],
                   c='blue', s=60, marker='s', label="Selected", zorder=5)
        threshold = np.nanmedian(stat)
        ax.axhline(threshold, color='red', linestyle='--',
                   label=f"Threshold={threshold:.3f}")
        ax.set_ylabel("Stationarity Score")
        # ax.set_title("(b) Stationarity Scan")
        ax.text(0.5, -0.25, "(b) Stationarity Scan", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        # (c) Combined bar
        ax = axes[2, col]
        for i, (tt, rms, s) in enumerate(zip(times, rms_max, stat)):
            color = 'green' if tt in selected_times.astype('datetime64[ns]') else 'lightgray'
            ax.bar(mdates.date2num(tt), rms, width=0.005, color=color,
                   edgecolor='black', linewidth=0.3)
        ax.set_ylabel("RMS (0.05–0.5 Hz)")
        ax.set_xlabel("Time")
        # ax.set_title("(c) File-level Intensity (green = selected)")
        ax.text(0.5, -0.35, "(c) File-level Intensity (green = selected)", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    fig.tight_layout()
    fig.autofmt_xdate()
    save_fig(fig, "Fig02a_event_scanner.png")


# ============================================================
# Fig 2a-inventory: Per-event file continuity
# ============================================================
def fig02a_inventory():
    print("Fig02a: Inventory...")
    df = load_inventory()
    fig, axes = plt.subplots(3, 1, figsize=(12, 5), sharex=False)
    events = ["ambient", "chaba", "danas"]
    titles = ["Ambient (130831)", "Typhoon Chaba (161004)", "Typhoon Danas (131017)"]

    for ax, event, title in zip(axes, events, titles):
        sub = df[df["event"] == event].sort_values("dt_start")
        win = get_best_window(sub, n_files=12, maximize=(event != "ambient"))
        for _, row in win.iterrows():
            t0 = row["dt_start"]
            t1 = t0 + pd.Timedelta(minutes=10)
            ax.barh(0, (t1-t0).total_seconds()/3600, left=mdates.date2num(t0),
                    height=0.5, color='blue' if event == 'ambient' else 'red', alpha=0.7)
        # ax.set_title(f"{title} — 2h Window ({len(win)} files)")
        ax.text(0.5, -0.25, f"{title} — 2h Window ({len(win)} files)", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_yticks([])
        ax.set_xlim(mdates.date2num(win["dt_start"].min()),
                     mdates.date2num(win["dt_start"].max() + pd.Timedelta(minutes=15)))
    fig.tight_layout()
    save_fig(fig, "Fig02a_inventory.png")


# ============================================================
# Fig 2b: Axis Mapping Evidence
# ============================================================
def fig02b_axis_mapping():
    print("Fig02b: Axis Mapping...")
    df = load_inventory()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    events = ["ambient", "chaba", "danas"]
    titles = ["Ambient", "Typhoon Chaba", "Typhoon Danas"]

    for ax, event, title in zip(axes, events, titles):
        sub = df[df["event"] == event].sort_values("dt_start")
        if sub.empty:
            continue
        row = sub.iloc[len(sub)//2]
        t, x, y, fs = read_txt_file(row["path"])
        x = demean(x); y = demean(y)

        nperseg = min(len(x), 32768)
        f, Pxx = psd_welch(x, fs, nperseg=nperseg)
        _, Pyy = psd_welch(y, fs, nperseg=nperseg)

        # Normalize
        mask = (f >= 0.05) & (f <= 1.0)
        Pxx_norm = Pxx[mask] / np.max(Pxx[mask])
        Pyy_norm = Pyy[mask] / np.max(Pyy[mask])

        ax.plot(f[mask], Pxx_norm, 'b-', linewidth=1.5, label="Ch1")
        ax.plot(f[mask], Pyy_norm, 'r-', linewidth=1.5, label="Ch2")

        ax.axvline(F1_X_REF, color='blue', linestyle='--', alpha=0.5, label=f"f1_X={F1_X_REF}")
        ax.axvline(F1_Y_REF, color='red', linestyle='--', alpha=0.5, label=f"f1_Y={F1_Y_REF}")
        ax.set_xlabel("Frequency (Hz)")
        # ax.set_title(f"({chr(97+events.index(event))}) {title}")
        ax.text(0.5, -0.25, f"({chr(97+events.index(event))}) {title}", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(0, 1.2)
        ax.grid(True, alpha=0.3)

        if event == "ambient":
            ax.set_ylabel("Normalized PSD")
            ax.legend(loc='upper right')

    fig.tight_layout()
    save_fig(fig, "Fig02b_axis_mapping.png")


# ============================================================
# Fig 3: QC Effect
# ============================================================
def fig03_qc_effect():
    print("Fig03: QC Effect...")
    df = load_inventory()
    sub = df[df["event"] == "chaba"]
    row = get_representative_file(sub, maximize=True)
    t, x, y, fs = read_txt_file(row["path"])

    x_raw = demean(x)
    x_qc = bandpass_filter(x_raw, fs, 0.05, 2.0)

    mid = len(t) // 2
    L = int(60 * fs)
    start, end = mid - L//2, mid + L//2
    t_snip = t[start:end] - t[start]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    axes[0, 0].plot(t_snip, x_raw[start:end], 'b-', linewidth=0.3)
    axes[0, 0].set_ylabel("Acceleration (X)")
    # axes[0, 0].set_title("(a) Raw Signal (demeaned)")
    axes[0, 0].text(0.5, -0.2, "(a) Raw Signal (demeaned)", transform=axes[0, 0].transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t_snip, x_qc[start:end], 'r-', linewidth=0.3)
    axes[0, 1].set_ylabel("Acceleration (X)")
    axes[0, 1].set_xlabel("Time (s)")
    # axes[0, 1].set_title("(b) After QC (detrend + BP 0.05–2 Hz)")
    axes[0, 1].text(0.5, -0.3, "(b) After QC (detrend + BP 0.05–2 Hz)", transform=axes[0, 1].transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
    axes[0, 1].grid(True, alpha=0.3)

    ymax = max(np.abs(x_raw[start:end]).max(), np.abs(x_qc[start:end]).max()) * 1.1
    axes[0, 0].set_ylim(-ymax, ymax)
    axes[0, 1].set_ylim(-ymax, ymax)

    f_raw, P_raw = psd_welch(x_raw, fs, nperseg=16384)
    mask = f_raw <= 2.0
    axes[1, 0].semilogy(f_raw[mask], P_raw[mask], 'b-', linewidth=1)
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("PSD")
    # axes[1, 0].set_title("(c) PSD — Raw")
    axes[1, 0].text(0.5, -0.3, "(c) PSD — Raw", transform=axes[1, 0].transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
    axes[1, 0].grid(True, alpha=0.3, which='both')

    for fm in MODE_FREQS:
        axes[1, 0].axvline(fm, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
    axes[1, 0].legend([f"Mode {i+1}: {f} Hz" for i, f in enumerate(MODE_FREQS)],
                      loc='upper right')

    f_qc, P_qc = psd_welch(x_qc, fs, nperseg=16384)
    mask = f_qc <= 2.0
    axes[1, 1].semilogy(f_qc[mask], P_qc[mask], 'r-', linewidth=1)
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("PSD")
    # axes[1, 1].set_title("(d) PSD — After QC")
    axes[1, 1].text(0.5, -0.3, "(d) PSD — After QC", transform=axes[1, 1].transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
    axes[1, 1].grid(True, alpha=0.3, which='both')
    for fm in MODE_FREQS:
        axes[1, 1].axvline(fm, color='green', linestyle='--', alpha=0.5, linewidth=1.5)

    fig.tight_layout()
    save_fig(fig, "Fig03_qc_effect.png")


# ============================================================
# Fig 4: Stationarity Score & Selection
# ============================================================
def fig04_stationarity():
    print("Fig04: Stationarity...")
    df = load_inventory()

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex='col')
    events = ["chaba", "danas"]
    titles = ["Typhoon Chaba", "Typhoon Danas"]

    for col, (event, title) in enumerate(zip(events, titles)):
        sub = df[df["event"] == event]
        win = get_best_window(sub, n_files=12, maximize=True)

        times, scores, rms_list = [], [], []
        for _, row in win.iterrows():
            times.append(row["dt_start"])
            t, x, y, fs = read_txt_file(row["path"])
            x = demean(x)
            scores.append(stationarity_score(x, fs))
            rms_list.append(rms_bandlimited(x, fs, 0.05, 0.5))

        times = pd.to_datetime(times)
        scores = np.array(scores)
        rms = np.array(rms_list)
        threshold = np.median(scores)
        selected = scores <= threshold

        ax = axes[0, col]
        ax.bar(times[~selected], scores[~selected], width=0.006,
               color='gray', alpha=0.5, label="Non-selected")
        ax.bar(times[selected], scores[selected], width=0.006,
               color='blue', alpha=0.8, label="Selected")
        ax.axhline(threshold, color='red', linestyle='--', linewidth=2,
                   label=f"Threshold={threshold:.3f}")
        ax.set_ylabel("Stationarity Score\n(lower = better)")
        # ax.set_title(f"(a) {title}")
        ax.text(0.5, -0.25, f"(a) {title}", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        ax = axes[1, col]
        ax.bar(times, rms, width=0.006, color='orange', alpha=0.7)
        ax.bar(times[selected], rms[selected], width=0.006, color='blue', alpha=0.8)
        ax.set_ylabel("RMS (0.05–0.5 Hz)")
        ax.set_xlabel("Segment Start Time")
        # ax.set_title("(b) Response Intensity (blue = selected)")
        ax.text(0.5, -0.35, "(b) Response Intensity (blue = selected)", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    fig.tight_layout()
    fig.autofmt_xdate()
    save_fig(fig, "Fig04_stationarity.png")


# ============================================================
# Fig 5: Time History
# ============================================================
def fig05_time_history():
    print("Fig05: Time History...")
    df = load_inventory()
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    events = ["ambient", "chaba", "danas"]
    titles = ["(a) Ambient", "(b) Typhoon Chaba", "(c) Typhoon Danas"]
    colors = ["blue", "red", "orange"]

    for ax, event, title, color in zip(axes, events, titles, colors):
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        t, x, y, fs = read_txt_file(row["path"])
        x = demean(x)
        x = lowpass_filter(x, fs, 10.0)

        step = int(fs / 100)
        ax.plot(t[::step], x[::step], color=color, linewidth=0.3)
        ax.set_ylabel("Accel. (X)")
        # ax.set_title(title)
        ax.text(0.5, -0.25, title, transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    save_fig(fig, "Fig05_time_history.png")


# ============================================================
# Fig 6: Spectral Analysis
# ============================================================
def fdd_sv(x, y, fs, nperseg=16384):
    nperseg = min(len(x), nperseg)
    f, Sxx = sig.csd(x, x, fs, window='hann', nperseg=nperseg, detrend='constant')
    _, Syy = sig.csd(y, y, fs, window='hann', nperseg=nperseg, detrend='constant')
    _, Sxy = sig.csd(x, y, fs, window='hann', nperseg=nperseg, detrend='constant')

    sv1 = np.zeros(len(f))
    sv2 = np.zeros(len(f))
    for i in range(len(f)):
        S = np.array([[Sxx[i], Sxy[i]], [np.conj(Sxy[i]), Syy[i]]])
        s = np.linalg.svd(S, compute_uv=False)
        sv1[i] = np.real(s[0])
        sv2[i] = np.real(s[1]) if len(s) > 1 else 0
    return f, sv1, sv2


def fig06_spectral():
    print("Fig06: Spectral Analysis...")
    df = load_inventory()
    events = ["ambient", "chaba", "danas"]
    colors = {"ambient": "blue", "chaba": "red", "danas": "orange"}
    labels = {"ambient": "Ambient", "chaba": "Typhoon Chaba", "danas": "Typhoon Danas"}

    fig = plt.figure(figsize=(16, 10))

    # (a) PSD comparison
    ax1 = fig.add_subplot(2, 2, 1)
    for event in events:
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        t, x, y, fs = read_txt_file(row["path"])
        x = demean(x)
        f, Pxx = psd_welch(x, fs, nperseg=16384)
        mask = f <= 2.0
        ax1.semilogy(f[mask], Pxx[mask], color=colors[event], linewidth=1.5, label=labels[event])
    for fm in MODE_FREQS:
        ax1.axvline(fm, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("PSD (X-direction)")
    # ax1.set_title("(a) PSD Comparison")
    ax1.text(0.5, -0.3, "(a) PSD Comparison", transform=ax1.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3, which='both')
    ax1.set_xlim(0, 2)

    # (b) FDD SV1 + SV2
    ax2 = fig.add_subplot(2, 2, 2)
    for event in events:
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        t, x, y, fs = read_txt_file(row["path"])
        x, y = demean(x), demean(y)
        f, sv1, sv2 = fdd_sv(x, y, fs, nperseg=16384)
        mask = f <= 2.0
        ax2.semilogy(f[mask], sv1[mask], color=colors[event], linewidth=1.5, label=f"{labels[event]} SV1")
        ax2.semilogy(f[mask], sv2[mask], color=colors[event], linewidth=1, linestyle='--', alpha=0.5)
    for fm in MODE_FREQS:
        ax2.axvline(fm, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Singular Value (log)")
    # ax2.set_title("(b) FDD SV1 (solid) + SV2 (dashed)")
    ax2.text(0.5, -0.25, "(b) FDD (Singular Values)", transform=ax2.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3, which='both')
    ax2.set_xlim(0, 2)

    # (c)-(e) Mode zooms
    zoom_cfg = [
        ("(c) Mode 1 (0.15–0.25 Hz)", 0.15, 0.25, F1_X_REF),
        ("(d) Mode 2 (0.45–0.60 Hz)", 0.45, 0.60, 0.52),
        ("(e) Mode 3 (0.70–0.85 Hz)", 0.70, 0.85, 0.77),
    ]
    for i, (ztitle, flo, fhi, fref) in enumerate(zoom_cfg):
        ax = fig.add_subplot(2, 3, 4 + i)
        for event in events:
            sub = df[df["event"] == event]
            row = get_representative_file(sub, maximize=(event != "ambient"))
            t, x, y, fs = read_txt_file(row["path"])
            x, y = demean(x), demean(y)
            f, sv1, sv2 = fdd_sv(x, y, fs, nperseg=16384)
            mask = (f >= flo) & (f <= fhi)
            ax.plot(f[mask], sv1[mask], color=colors[event], linewidth=2)
        ax.axvline(fref, color='green', linestyle='--', alpha=0.5)
        ax.set_xlabel("Frequency (Hz)")
        if i == 0:
            ax.set_ylabel("SV1")
        # ax.set_title(ztitle)
        ax.text(0.5, -0.35, ztitle, transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.grid(True, alpha=0.3)

    plt.subplots_adjust(hspace=0.4, bottom=0.15)
    # fig.tight_layout() # tight_layout often overrides custom spacing, so we skip it or use h_pad
    save_fig(fig, "Fig06_spectral.png")


# ============================================================
# Fig 7: SSI-COV Stabilization
# ============================================================
def fig07_ssi():
    print("Fig07: SSI-COV...")
    from ssi_cov import stabilization_diagram_data

    df = load_inventory()
    sub = df[df["event"] == "chaba"]
    row = get_representative_file(sub, maximize=True)
    t, x, y, fs = read_txt_file(row["path"])

    x_raw = demean(x); y_raw = demean(y)
    x_prop = bandpass_filter(lowpass_filter(demean(x), fs, 10.0), fs, 0.05, 2.0)
    y_prop = bandpass_filter(lowpass_filter(demean(y), fs, 10.0), fs, 0.05, 2.0)

    factor = int(fs / 50)
    x_raw_ds = sig.decimate(x_raw, factor); y_raw_ds = sig.decimate(y_raw, factor)
    x_prop_ds = sig.decimate(x_prop, factor); y_prop_ds = sig.decimate(y_prop, factor)
    fs_ds = fs / factor

    Y_raw = np.vstack([x_raw_ds, y_raw_ds])
    Y_prop = np.vstack([x_prop_ds, y_prop_ds])

    orders = list(range(4, 60, 2))
    poles_raw = stabilization_diagram_data(Y_raw, fs_ds, orders)
    poles_prop = stabilization_diagram_data(Y_prop, fs_ds, orders)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, poles_data, label in zip(axes, [poles_raw, poles_prop],
                                     ["(a) Raw (demean only)", "(b) Proposed (QC + BP)"]):
        
        # Group poles by type
        p_stable_x, p_stable_y = [], []
        p_freq_x, p_freq_y = [], []
        p_unst_x, p_unst_y = [], []
        
        for pole in poles_data:
            if pole['freq'] > 2.0: continue
            
            if pole['stable']:
                p_stable_x.append(pole['freq']); p_stable_y.append(pole['order'])
            elif pole['stable_freq']:
                p_freq_x.append(pole['freq']); p_freq_y.append(pole['order'])
            else:
                p_unst_x.append(pole['freq']); p_unst_y.append(pole['order'])
        
        # Batch plot for legend
        ax.scatter(p_unst_x, p_unst_y, marker='x', c='red', s=10, alpha=0.5, label='Unstable')
        ax.scatter(p_freq_x, p_freq_y, marker='o', c='blue', s=12, alpha=0.6, label='Stable Freq.')
        ax.scatter(p_stable_x, p_stable_y, marker='s', c='green', s=20, alpha=0.8, label='Stable Pole')
        
        for fm in MODE_FREQS:
            ax.axvline(fm, color='green', linestyle='--', alpha=0.3, linewidth=1.5)
            
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Model Order")
        # ax.set_title(label)
        ax.text(0.5, -0.25, label, transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.set_xlim(0, 2)
        ax.grid(True, alpha=0.3)
        
        # Legend (only needing it once or both? Both is fine)
        ax.legend(loc='upper right', fontsize=10, markerscale=1.5)

    # Stats annotations
    for ax, poles_data in zip(axes, [poles_raw, poles_prop]):
        total = len(poles_data)
        stable = sum(1 for p in poles_data if p['stable'])
        ax.text(0.02, 0.98,
                f"Stable Ratio: {100*stable/max(1,total):.1f}% ({stable}/{total})",
                transform=ax.transAxes, fontsize=12, va='top', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    fig.tight_layout()
    save_fig(fig, "Fig07_ssi.png")


# ============================================================
# Fig 8: NExT-ERA
# ============================================================
def fig08_next_era():
    print("Fig08: NExT-ERA...")
    from next_era import next_era, compute_correlation

    df = load_inventory()
    sub = df[df["event"] == "chaba"]
    row = get_representative_file(sub, maximize=True)
    t, x, y, fs = read_txt_file(row["path"])

    x_raw = demean(x); y_raw = demean(y)
    x_prop = bandpass_filter(lowpass_filter(demean(x), fs, 10.0), fs, 0.05, 2.0)
    y_prop = bandpass_filter(lowpass_filter(demean(y), fs, 10.0), fs, 0.05, 2.0)

    factor = int(fs / 50)
    x_raw_ds = sig.decimate(x_raw, factor); y_raw_ds = sig.decimate(y_raw, factor)
    x_prop_ds = sig.decimate(x_prop, factor); y_prop_ds = sig.decimate(y_prop, factor)
    fs_ds = fs / factor

    Y_raw = np.vstack([x_raw_ds, y_raw_ds])
    Y_prop = np.vstack([x_prop_ds, y_prop_ds])

    max_lag = 2000
    R_raw = compute_correlation(Y_raw, max_lag)
    R_prop = compute_correlation(Y_prop, max_lag)

    results_raw, results_prop = [], []
    for order in [10, 20, 30, 40]:
        freqs, damps, _ = next_era(Y_raw, fs_ds, order, max_lag=max_lag)
        for f, d in zip(freqs, damps):
            if 0.1 < f < 1.0:
                results_raw.append({'order': order, 'freq': f})
        freqs, damps, _ = next_era(Y_prop, fs_ds, order, max_lag=max_lag)
        for f, d in zip(freqs, damps):
            if 0.1 < f < 1.0:
                results_prop.append({'order': order, 'freq': f})

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    t_lag = np.arange(max_lag + 1) / fs_ds

    # Row 1: Correlations
    corr_cfg = [
        ("(a) Auto-correlation X", R_raw[0, :]/R_raw[0,0], R_prop[0, :]/R_prop[0,0], "R_xx"),
        ("(b) Auto-correlation Y", R_raw[1, :]/R_raw[1,0], R_prop[1, :]/R_prop[1,0], "R_yy"),
    ]
    for i, (ctitle, raw_r, prop_r, ylabel_s) in enumerate(corr_cfg):
        ax = axes[0, i]
        ax.plot(t_lag, raw_r, 'b-', linewidth=0.5, alpha=0.5, label="Raw")
        ax.plot(t_lag, prop_r, 'r-', linewidth=0.5, label="Proposed")
        ax.set_xlabel("Lag (s)")
        ax.set_ylabel(f"Normalized {ylabel_s}")
        # ax.set_title(ctitle)
        ax.text(0.5, -0.35, ctitle, transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.set_xlim(0, 40)
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Cross-correlation
    ax = axes[0, 2]
    Rxy_raw = np.array([np.sum(x_raw_ds[lag:] * y_raw_ds[:-lag]) / (len(x_raw_ds) - lag) if lag > 0
                        else np.sum(x_raw_ds * y_raw_ds) / len(x_raw_ds) for lag in range(max_lag + 1)])
    Rxy_prop = np.array([np.sum(x_prop_ds[lag:] * y_prop_ds[:-lag]) / (len(x_prop_ds) - lag) if lag > 0
                         else np.sum(x_prop_ds * y_prop_ds) / len(x_prop_ds) for lag in range(max_lag + 1)])
    ax.plot(t_lag, Rxy_raw / (np.abs(Rxy_raw).max() + 1e-10), 'b-', linewidth=0.5, alpha=0.5, label="Raw")
    ax.plot(t_lag, Rxy_prop / (np.abs(Rxy_prop).max() + 1e-10), 'r-', linewidth=0.5, label="Proposed")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Normalized R_xy")
    # ax.set_title("(c) Cross-correlation")
    ax.text(0.5, -0.35, "(c) Cross-correlation", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
    ax.set_xlim(0, 40)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Row 2: ERA frequencies
    for i, (res, ctitle, c) in enumerate([
        (results_raw, "(d) ERA Frequencies — Raw", 'blue'),
        (results_prop, "(e) ERA Frequencies — Proposed", 'red')
    ]):
        ax = axes[1, i]
        if res:
            for r in res:
                ax.scatter(r['freq'], r['order'], c=c, s=40, alpha=0.6)
        for fm in MODE_FREQS:
            ax.axvline(fm, color='green', linestyle='--', alpha=0.5)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Model Order")
        # ax.set_title(ctitle)
        ax.text(0.5, -0.35, ctitle, transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
        ax.set_xlim(0.1, 1.0)
        ax.grid(True, alpha=0.3)

    # (f) Histogram
    ax = axes[1, 2]
    if results_raw:
        ax.hist([r['freq'] for r in results_raw], bins=20, alpha=0.5, label="Raw", color='blue')
    if results_prop:
        ax.hist([r['freq'] for r in results_prop], bins=20, alpha=0.5, label="Proposed", color='red')
    for fm in MODE_FREQS:
        ax.axvline(fm, color='green', linestyle='--', alpha=0.7, linewidth=2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Count")
    # ax.set_title("(f) Frequency Distribution")
    ax.text(0.5, -0.35, "(f) Frequency Distribution", transform=ax.transAxes, ha='center', va='top', fontweight='bold', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_fig(fig, "Fig08_next_era.png")


# ============================================================
# Fig 9: PSD Overlay (AI Denoising Effect)
# ============================================================
def fig09_psd_overlay():
    print("Fig09: PSD Overlay...")
    import torch
    from denoiser import StructuralDenoiser

    df = load_inventory()
    row = df[df["event"] == "chaba"].sort_values("wind_score", ascending=False).iloc[0]
    t, x, y, fs = read_txt_file(row["path"])
    x = demean(x)
    if fs > 25:
        q = int(round(fs / 20.0))
        x = sig.decimate(x, q, ftype='fir', zero_phase=True)
        fs = fs / q

    model_path = OUTPUT_DIR / "models" / "denoiser_chaba.pt"
    ckpt = torch.load(model_path, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    model = StructuralDenoiser(n_taps=cfg['n_taps'], fs=cfg['fs'], modal_freqs=cfg['modal_freqs'])
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    x_tensor = torch.from_numpy(np.stack([x, x])).float().unsqueeze(0)
    with torch.no_grad():
        x_filt_tensor, _ = model(x_tensor)
    x_filt = x_filt_tensor[0, 0].numpy()

    f_raw, psd_raw = psd_welch(x, fs, nperseg=2048)
    f_filt, psd_filt = psd_welch(x_filt, fs, nperseg=2048)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(f_raw, psd_raw, 'gray', alpha=0.5, label='Raw (Low-pass filtered)')
    ax.semilogy(f_filt, psd_filt, 'r-', linewidth=1.5, label='AI Denoised')
    for i, fmode in enumerate(MODE_FREQS):
        ax.axvline(fmode, color='b', linestyle='--', alpha=0.7)
        ax.text(fmode + 0.01, max(psd_raw)*0.5, f'Mode {i+1}\n{fmode} Hz',
                ha='left', va='bottom', color='b', fontsize=12)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(1e-8, 1e-1)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('PSD ((m/s²)/Hz)')
    ax.legend()
    ax.grid(True, which='both', linestyle=':', alpha=0.6)

    fig.tight_layout()
    save_fig(fig, "fig09_psd_overlay.png")


# ============================================================
# Fig 10: Repeatability Boxplots
# ============================================================
def fig10_repeatability():
    print("Fig10: Repeatability Boxplots...")
    csv_path = OUTPUT_DIR / "experiments" / "experiment_results.csv"
    if not csv_path.exists():
        # Try alternative path
        csv_path = Path(__file__).resolve().parent.parent / "results" / "experiment_results.csv"
    if not csv_path.exists():
        print("  ⚠ experiment_results.csv not found, skipping Fig10")
        return

    df = pd.read_csv(csv_path)
    df = df[(df['status'] == 'OK') & (df['event'] == 'chaba')]

    order_pre = ['raw', 'stat', 'denoise', 'full']
    order_oma = ['FDD', 'SSI-COV', 'NExT-ERA']
    labels, data = [], []
    for p in order_pre:
        for o in order_oma:
            vals = df[(df['preprocess'] == p) & (df['oma'] == o)]['f1'].dropna()
            if len(vals) > 0:
                data.append(vals)
                labels.append(f"{p}\n{o}")

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.boxplot(data, labels=labels, showmeans=True, patch_artist=True,
               boxprops=dict(facecolor='lightblue', alpha=0.7),
               medianprops=dict(color='red'),
               meanprops=dict(marker='D', markeredgecolor='black', markerfacecolor='green'))
    ax.axhline(0.200, color='r', linestyle='--', linewidth=1.5, label='Reference (0.200 Hz)')
    ax.set_ylabel('Identified Mode 1 Frequency (Hz)', fontsize=16, fontweight='bold')
    ax.legend(fontsize=14, loc='upper right')
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.xticks(rotation=45, fontsize=14)
    plt.yticks(fontsize=14)

    fig.tight_layout()
    save_fig(fig, "fig10_repeatability.png")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    t0 = time.time()
    print("=" * 60)
    print("REGENERATING ALL MANUSCRIPT FIGURES")
    print(f"Output: {MANUSCRIPT_DIR}")
    print("=" * 60)

    # Figures that don't require heavy computation
    fig01_pipeline()
    fig05_time_history()
    fig03_qc_effect()

    # Figures that require data scanning
    fig02a_inventory()
    fig02b_axis_mapping()

    # Figures that require heavy computation (SSI/ERA)
    fig04_stationarity()
    fig06_spectral()
    fig07_ssi()
    fig08_next_era()

    # Figures that require AI model
    fig09_psd_overlay()
    fig10_repeatability()

    # Event scanner is very slow (scans all files) - run last
    fig02a_event_scanner()

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"ALL FIGURES REGENERATED ({elapsed:.0f}s)")
    print(f"{'=' * 60}")
