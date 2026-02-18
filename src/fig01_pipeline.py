# src_v2/fig01_pipeline.py
"""
Fig.1: Pipeline Workflow (Revised per figure_plan5.md)
- Shows format heterogeneity (.txt/.mseed)
- Axis mapping/swap step
- Unit calibration
- Full OMA validation pipeline
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from src_v2.common import OUTPUT_DIR

def draw_box(ax, x, y, w, h, text, color='lightblue', fontsize=8):
    """Draw a rounded box with text."""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.02",
                         facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, 
            wrap=True, fontweight='bold')
    return box

def draw_arrow(ax, x1, y1, x2, y2):
    """Draw arrow between boxes."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

def main():
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Box dimensions
    w, h = 3.5, 0.9
    
    # Row positions (top to bottom)
    y_vals = [9, 7.8, 6.6, 5.4, 4.2, 3.0, 1.8, 0.6]
    
    # Colors
    c_data = '#E8F4FD'      # Light blue - data
    c_preproc = '#FFF3CD'   # Yellow - preprocessing
    c_analysis = '#D4EDDA'  # Green - analysis
    c_output = '#F8D7DA'    # Pink - output
    
    # 1. Raw Data
    draw_box(ax, 7, y_vals[0], 5, h, 
             "Raw Data Acquisition\n(.txt: 10-min segments / .mseed: continuous)", c_data)
    draw_arrow(ax, 7, y_vals[0]-h/2, 7, y_vals[1]+h/2)
    
    # 2. Format Harmonization (split for txt/mseed)
    draw_box(ax, 4, y_vals[1], 3.5, h,
             "Format Check\n(.txt → t, ax, ay)", c_data)
    draw_box(ax, 10, y_vals[1], 3.5, h,
             "Format Check\n(.mseed → HBX/HBY)", c_data)
    draw_arrow(ax, 4, y_vals[1]-h/2, 7, y_vals[2]+h/2)
    draw_arrow(ax, 10, y_vals[1]-h/2, 7, y_vals[2]+h/2)
    
    # 3. Axis Mapping & Unit Calibration (CRITICAL)
    draw_box(ax, 7, y_vals[2], 5.5, h*1.2,
             "⚠️ Axis Mapping & Unit Calibration\n(XY swap: Chaba 2016 vs 2013 / Scale to m/s²)", c_preproc)
    draw_arrow(ax, 7, y_vals[2]-h*0.6, 7, y_vals[3]+h/2)
    
    # 4. QC & Preprocessing
    draw_box(ax, 7, y_vals[3], 5, h*1.1,
             "QC & Preprocessing\n(detrend, outlier removal, anti-alias LPF, resample)", c_preproc)
    draw_arrow(ax, 7, y_vals[3]-h*0.55, 7, y_vals[4]+h/2)
    
    # 5. Stationarity Selection
    draw_box(ax, 7, y_vals[4], 4.5, h,
             "Stationarity-aware Segment Selection\n(2-hour window, stationary subset)", c_preproc)
    draw_arrow(ax, 7, y_vals[4]-h/2, 7, y_vals[5]+h/2)
    
    # 6. OMA Methods (3 parallel)
    draw_box(ax, 3, y_vals[5], 2.8, h,
             "FDD\n(Frequency Domain\nDecomposition)", c_analysis)
    draw_box(ax, 7, y_vals[5], 2.8, h,
             "SSI-COV\n(Stochastic Subspace\nIdentification)", c_analysis)
    draw_box(ax, 11, y_vals[5], 2.8, h,
             "NExT-ERA\n(Eigensystem\nRealization)", c_analysis)
    
    # Arrows from stationarity to OMA
    draw_arrow(ax, 5.5, y_vals[4]-h/2, 3, y_vals[5]+h/2)
    draw_arrow(ax, 7, y_vals[4]-h/2, 7, y_vals[5]+h/2)
    draw_arrow(ax, 8.5, y_vals[4]-h/2, 11, y_vals[5]+h/2)
    
    # Arrows to validation
    draw_arrow(ax, 3, y_vals[5]-h/2, 7, y_vals[6]+h/2)
    draw_arrow(ax, 7, y_vals[5]-h/2, 7, y_vals[6]+h/2)
    draw_arrow(ax, 11, y_vals[5]-h/2, 7, y_vals[6]+h/2)
    
    # 7. Validation Metrics
    draw_box(ax, 7, y_vals[6], 5.5, h*1.1,
             "Validation Metrics\n(Repeatability, Peak Sharpness, Stabilization Quality)", c_output)
    draw_arrow(ax, 7, y_vals[6]-h*0.55, 7, y_vals[7]+h/2)
    
    # 8. Output
    draw_box(ax, 7, y_vals[7], 4, h,
             "Modal Parameters\n(f₁, f₂, f₃, ζ, mode shapes)", c_output)
    
    # Legend
    legend_patches = [
        mpatches.Patch(color=c_data, label='Data Input'),
        mpatches.Patch(color=c_preproc, label='Preprocessing'),
        mpatches.Patch(color=c_analysis, label='OMA Methods'),
        mpatches.Patch(color=c_output, label='Output/Validation'),
    ]
    ax.legend(handles=legend_patches, loc='upper left', fontsize=9)
    
    # Title
    ax.set_title("Fig.1: Preprocessing and OMA Validation Pipeline\n"
                 "(Handling format heterogeneity: .txt / .mseed, axis mapping, unit calibration)",
                 fontsize=12, fontweight='bold', pad=20)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig01_pipeline.png", dpi=300, bbox_inches="tight", 
                facecolor='white', edgecolor='none')
    print("Saved Fig01_pipeline.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
