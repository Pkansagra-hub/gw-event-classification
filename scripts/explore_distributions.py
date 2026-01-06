#!/usr/bin/env python
"""
Parameter Distribution Visualization Module
============================================
Publication-quality visualizations for gravitational wave event parameters.
Designed for scientific presentations and trifold posters.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ============================================================================
# WORLD-CLASS STYLE CONFIGURATION
# ============================================================================

# Scientific color palette (colorblind-friendly)
COLORS = {
    "BBH": "#1E88E5",       # Blue
    "BNS": "#D81B60",       # Magenta/Pink
    "NSBH": "#8E24AA",      # Purple
    "NS-present": "#E53935", # Red
    "Real": "#2196F3",       # Light Blue
    "Synthetic": "#FF7043",  # Deep Orange
    "Noise": "#78909C",      # Blue Grey
    "accent": "#FFC107",     # Amber for highlights
}

# Professional matplotlib configuration
plt.rcParams.update({
    # Font settings
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.title_fontsize": 12,
    
    # Figure settings
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "figure.edgecolor": "none",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "savefig.pad_inches": 0.1,
    
    # Axes settings
    "axes.facecolor": "#FAFAFA",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.2,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    
    # Grid settings
    "grid.color": "#E0E0E0",
    "grid.linewidth": 0.8,
    "grid.alpha": 0.7,
    
    # Legend settings
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CCCCCC",
    "legend.fancybox": True,
})

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "exploration" / "distributions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NS_MAX_MASS = 3.0  # Maximum neutron star mass (solar masses)


def load_all_manifests() -> dict:
    """Load all manifest files."""
    manifests = {}
    manifests_dir = PROJECT_ROOT / "manifests"
    for name in ["event_manifest", "synthetic_manifest", "noise_manifest", "training_manifest"]:
        path = manifests_dir / f"{name}.parquet"
        if path.exists():
            manifests[name] = pd.read_parquet(path)
    return manifests


def add_watermark(fig, text="GW Event Classification"):
    """Add subtle watermark to figure."""
    fig.text(0.99, 0.01, text, fontsize=8, color='#CCCCCC', 
             ha='right', va='bottom', alpha=0.5, style='italic')


def save_figure(fig, output_path: Path):
    """Save figure in multiple formats."""
    fig.savefig(output_path, dpi=300, facecolor='white', edgecolor='none')
    fig.savefig(output_path.with_suffix(".jpg"), dpi=200, facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  ✓ Saved: {output_path.name}")


def plot_class_distribution(manifests: dict, output_path: Path) -> None:
    """Plot class distribution with modern styling."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('white')
    
    # 1. Real events
    if "event_manifest" in manifests:
        ax = axes[0]
        df = manifests["event_manifest"]
        counts = df["class_label"].value_counts()
        colors = [COLORS.get(c, COLORS["BBH"]) for c in counts.index]
        
        bars = ax.bar(counts.index, counts.values, color=colors, 
                      edgecolor='white', linewidth=2, alpha=0.9)
        
        # Add value labels with shadow effect
        for bar, count in zip(bars, counts.values):
            height = bar.get_height()
            ax.annotate(f'{count}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 8), textcoords="offset points",
                       ha='center', va='bottom', fontweight='bold', fontsize=14,
                       color='#333333')
        
        ax.set_title("Real Events (GWOSC)", pad=15)
        ax.set_xlabel("Event Class")
        ax.set_ylabel("Number of Events")
        ax.set_ylim(0, max(counts.values) * 1.2)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # 2. Synthetic events
    if "synthetic_manifest" in manifests:
        ax = axes[1]
        df = manifests["synthetic_manifest"]
        counts = df["class_label"].value_counts()
        colors = [COLORS.get(c, COLORS["BBH"]) for c in counts.index]
        
        bars = ax.bar(counts.index, counts.values, color=colors,
                      edgecolor='white', linewidth=2, alpha=0.9)
        
        for bar, count in zip(bars, counts.values):
            height = bar.get_height()
            ax.annotate(f'{count}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 8), textcoords="offset points",
                       ha='center', va='bottom', fontweight='bold', fontsize=14,
                       color='#333333')
        
        ax.set_title("Synthetic Events (PyCBC)", pad=15)
        ax.set_xlabel("Event Class")
        ax.set_ylabel("Number of Events")
        ax.set_ylim(0, max(counts.values) * 1.2)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # 3. Training dataset (binary)
    if "training_manifest" in manifests:
        ax = axes[2]
        df = manifests["training_manifest"]
        class_col = "label_binary" if "label_binary" in df.columns else "class_label"
        counts = df[class_col].value_counts()
        colors = [COLORS.get(c, COLORS["BBH"]) for c in counts.index]
        
        bars = ax.bar(counts.index, counts.values, color=colors,
                      edgecolor='white', linewidth=2, alpha=0.9)
        
        for bar, count in zip(bars, counts.values):
            height = bar.get_height()
            ax.annotate(f'{count}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 8), textcoords="offset points",
                       ha='center', va='bottom', fontweight='bold', fontsize=14,
                       color='#333333')
        
        imbalance = max(counts.values) / min(counts.values)
        ax.set_title("Training Dataset (Binary Classification)", pad=15)
        ax.set_xlabel("Event Class")
        ax.set_ylabel("Number of Events")
        ax.set_ylim(0, max(counts.values) * 1.25)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        
        # Add imbalance ratio annotation
        ax.annotate(f'Imbalance: {imbalance:.2f}:1',
                   xy=(0.5, 0.92), xycoords='axes fraction',
                   ha='center', fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.4', facecolor=COLORS['accent'], 
                            edgecolor='none', alpha=0.9))

    fig.suptitle("Class Distribution Across Datasets", fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_mass_distributions(manifests: dict, output_path: Path) -> None:
    """Plot mass parameter distributions with professional styling."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.patch.set_facecolor('white')

    # Prepare data
    dfs = []
    if "event_manifest" in manifests:
        df = manifests["event_manifest"].copy()
        df["source"] = "Real"
        df["mass1"] = df["mass_1_source"]
        df["mass2"] = df["mass_2_source"]
        df["chirp_mass"] = df["chirp_mass_source"]
        dfs.append(df)
    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"].copy()
        df["source"] = "Synthetic"
        df["mass1"] = df["mass_1_source"]
        df["mass2"] = df["mass_2_source"]
        df["chirp_mass"] = df["chirp_mass_source"]
        dfs.append(df)

    if not dfs:
        plt.close(fig)
        return

    combined = pd.concat(dfs, ignore_index=True)

    # Row 1: Mass distributions
    hist_kw = dict(bins=30, alpha=0.7, density=True, edgecolor='white', linewidth=1)
    
    # Primary Mass
    ax = axes[0, 0]
    for source, color in [("Real", COLORS["Real"]), ("Synthetic", COLORS["Synthetic"])]:
        data = combined[combined["source"] == source]["mass1"].dropna()
        if len(data) > 0:
            ax.hist(data, color=color, label=f'{source} (n={len(data)})', **hist_kw)
    ax.axvline(NS_MAX_MASS, color='#333333', linestyle='--', linewidth=2, label='NS limit (3 M☉)')
    ax.set_xlabel("Primary Mass m₁ (M☉)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Primary Mass Distribution", pad=10)
    ax.legend(loc='upper right', framealpha=0.95)

    # Secondary Mass
    ax = axes[0, 1]
    for source, color in [("Real", COLORS["Real"]), ("Synthetic", COLORS["Synthetic"])]:
        data = combined[combined["source"] == source]["mass2"].dropna()
        if len(data) > 0:
            ax.hist(data, color=color, label=f'{source} (n={len(data)})', **hist_kw)
    ax.axvline(NS_MAX_MASS, color='#333333', linestyle='--', linewidth=2, label='NS limit (3 M☉)')
    ax.set_xlabel("Secondary Mass m₂ (M☉)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Secondary Mass Distribution", pad=10)
    ax.legend(loc='upper right', framealpha=0.95)

    # Chirp Mass
    ax = axes[0, 2]
    for source, color in [("Real", COLORS["Real"]), ("Synthetic", COLORS["Synthetic"])]:
        data = combined[combined["source"] == source]["chirp_mass"].dropna()
        if len(data) > 0:
            ax.hist(data, color=color, label=f'{source} (n={len(data)})', **hist_kw)
    ax.set_xlabel("Chirp Mass ℳ (M☉)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Chirp Mass Distribution", pad=10)
    ax.legend(loc='upper right', framealpha=0.95)

    # Row 2: Scatter and detailed views
    
    # Mass Parameter Space (main highlight)
    ax = axes[1, 0]
    if "synthetic_manifest" in manifests:
        synth = manifests["synthetic_manifest"]
        mass1_col = "mass_1_source"
        mass2_col = "mass_2_source"
        
        for cl, color, marker, size in [
            ("BBH", COLORS["BBH"], "o", 80),
            ("BNS", COLORS["BNS"], "s", 100),
            ("NSBH", COLORS["NSBH"], "^", 100),
        ]:
            subset = synth[synth["class_label"] == cl]
            if len(subset) > 0:
                ax.scatter(subset[mass1_col], subset[mass2_col],
                          c=color, marker=marker, s=size, alpha=0.7,
                          label=f'{cl} (n={len(subset)})', edgecolors='white', linewidth=0.5)
    
    if "event_manifest" in manifests:
        real = manifests["event_manifest"]
        ax.scatter(real["mass_1_source"], real["mass_2_source"],
                  c='#333333', marker='*', s=200, alpha=0.9,
                  label=f'Real Events (n={len(real)})', edgecolors='white', linewidth=0.5,
                  zorder=10)
    
    # Reference lines and regions
    ax.plot([0, 100], [0, 100], 'k--', alpha=0.3, linewidth=1.5, label='m₁ = m₂')
    ax.axhline(NS_MAX_MASS, color=COLORS["BNS"], linestyle=':', alpha=0.6, linewidth=2)
    ax.axvline(NS_MAX_MASS, color=COLORS["BNS"], linestyle=':', alpha=0.6, linewidth=2)
    ax.fill_between([0, NS_MAX_MASS], 0, NS_MAX_MASS, color=COLORS["BNS"], alpha=0.15)
    ax.annotate('BNS\nRegion', xy=(1.5, 1.5), fontsize=10, color=COLORS["BNS"], 
                fontweight='bold', ha='center')
    
    ax.set_xlabel("Primary Mass m₁ (M☉)")
    ax.set_ylabel("Secondary Mass m₂ (M☉)")
    ax.set_title("Mass Parameter Space", pad=10)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 60)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.95)

    # Mass Ratio Distribution
    ax = axes[1, 1]
    combined["q"] = combined["mass2"] / combined["mass1"]
    for source, color in [("Real", COLORS["Real"]), ("Synthetic", COLORS["Synthetic"])]:
        data = combined[combined["source"] == source]["q"].dropna()
        data = data[(data > 0) & (data <= 1)]  # Physical constraint
        if len(data) > 0:
            ax.hist(data, bins=20, alpha=0.7, color=color, 
                   label=f'{source} (n={len(data)})', density=True, edgecolor='white')
    ax.axvline(1.0, color='#333333', linestyle='--', linewidth=2, alpha=0.5, label='Equal mass')
    ax.set_xlabel("Mass Ratio q = m₂/m₁")
    ax.set_ylabel("Probability Density")
    ax.set_title("Mass Ratio Distribution", pad=10)
    ax.set_xlim(0, 1.05)
    ax.legend(loc='upper left', framealpha=0.95)

    # Component Mass by Class (Violin plot)
    ax = axes[1, 2]
    if "synthetic_manifest" in manifests:
        synth = manifests["synthetic_manifest"]
        mass1_col = "mass_1_source"
        mass2_col = "mass_2_source"
        
        all_masses = []
        all_classes = []
        for _, row in synth.iterrows():
            for col in [mass1_col, mass2_col]:
                if pd.notna(row[col]):
                    all_masses.append(row[col])
                    all_classes.append(row["class_label"])
        
        plot_df = pd.DataFrame({"mass": all_masses, "class": all_classes})
        if len(plot_df) > 0:
            order = ["BBH", "NSBH", "BNS"]
            order = [c for c in order if c in plot_df["class"].unique()]
            palette = {k: COLORS[k] for k in order}
            
            sns.violinplot(data=plot_df, x="class", y="mass", order=order,
                          palette=palette, ax=ax, inner="box", linewidth=1.5)
            
    ax.axhline(NS_MAX_MASS, color='#333333', linestyle='--', linewidth=2, label='NS limit (3 M☉)')
    ax.set_xlabel("Event Class")
    ax.set_ylabel("Component Mass (M☉)")
    ax.set_title("Component Mass by Class", pad=10)
    ax.legend(loc='upper right', framealpha=0.95)

    fig.suptitle("Mass Parameter Analysis", fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_snr_distribution(manifests: dict, output_path: Path) -> None:
    """Plot SNR distributions with enhanced styling."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('white')
    
    hist_kw = dict(bins=25, alpha=0.7, density=True, edgecolor='white', linewidth=1)

    # Real events SNR
    ax = axes[0]
    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        snr_col = "network_snr" if "network_snr" in df.columns else "snr"
        if snr_col in df.columns:
            for cl, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
                subset = df[df["class_label"] == cl][snr_col].dropna()
                if len(subset) > 0:
                    ax.hist(subset, color=color, label=f'{cl} (n={len(subset)}, μ={subset.mean():.1f})', **hist_kw)
            
            ax.axvline(10, color='#333333', linestyle='--', linewidth=2.5, 
                      label='Detection Threshold (SNR=10)')
    
    ax.set_xlabel("Network SNR")
    ax.set_ylabel("Probability Density")
    ax.set_title("Real Event SNR Distribution", pad=10)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_xlim(left=0)

    # Synthetic SNR
    ax = axes[1]
    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        snr_col = None
        for col in ["target_snr", "snr_opt", "snr", "network_snr"]:
            if col in df.columns:
                snr_col = col
                break
        
        if snr_col:
            for cl, color in [("BBH", COLORS["BBH"]), ("BNS", COLORS["BNS"]), ("NSBH", COLORS["NSBH"])]:
                subset = df[df["class_label"] == cl][snr_col].dropna()
                if len(subset) > 0:
                    ax.hist(subset, color=color, label=f'{cl} (n={len(subset)}, μ={subset.mean():.1f})', **hist_kw)
            
            ax.axvline(10, color='#333333', linestyle='--', linewidth=2.5,
                      label='Detection Threshold (SNR=10)')
        else:
            ax.text(0.5, 0.5, "No SNR data available", transform=ax.transAxes,
                   ha='center', va='center', fontsize=14, color='#666666')
    
    ax.set_xlabel("Target SNR")
    ax.set_ylabel("Probability Density")
    ax.set_title("Synthetic Event SNR Distribution", pad=10)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_xlim(left=0)

    fig.suptitle("Signal-to-Noise Ratio (SNR) Analysis", fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_run_distribution(manifests: dict, output_path: Path) -> None:
    """Plot distribution by observing run."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('white')

    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        
        # Events by run
        ax = axes[0]
        run_order = ["O1", "O2", "O3a", "O3b", "O4a", "O4b"]
        run_counts = df.groupby(["run", "class_label"]).size().unstack(fill_value=0)
        run_counts = run_counts.reindex([r for r in run_order if r in run_counts.index])
        
        colors_list = [COLORS["BBH"], COLORS["NS-present"]]
        run_counts.plot(kind="bar", ax=ax, color=colors_list, edgecolor='white', 
                       width=0.75, linewidth=1.5)
        
        ax.set_xlabel("Observing Run")
        ax.set_ylabel("Number of Events")
        ax.set_title("Events by LIGO/Virgo Observing Run", pad=10)
        ax.legend(title="Class", loc='upper left', framealpha=0.95)
        ax.tick_params(axis='x', rotation=0)
        
        for container in ax.containers:
            ax.bar_label(container, label_type='edge', fontsize=9, fontweight='bold', padding=3)

        # Train/Test split
        ax = axes[1]
        split_counts = df.groupby(["split", "class_label"]).size().unstack(fill_value=0)
        split_counts.plot(kind="bar", ax=ax, color=colors_list, edgecolor='white',
                         width=0.6, linewidth=1.5)
        
        ax.set_xlabel("Dataset Split")
        ax.set_ylabel("Number of Events")
        ax.set_title("Train/Test Split Distribution", pad=10)
        ax.legend(title="Class", loc='upper left', framealpha=0.95)
        ax.tick_params(axis='x', rotation=0)
        
        for container in ax.containers:
            ax.bar_label(container, label_type='edge', fontsize=10, fontweight='bold', padding=3)

    fig.suptitle("Data Distribution by Observing Run", fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_correlation_matrix(manifests: dict, output_path: Path) -> None:
    """Plot parameter correlations with enhanced heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor('white')

    heatmap_kw = dict(annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
                     vmin=-1, vmax=1, linewidths=0.5, linecolor='white',
                     annot_kws={"size": 11, "weight": "bold"},
                     cbar_kws={"shrink": 0.8, "label": "Correlation"})

    # Real events
    ax = axes[0]
    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        cols = ["mass_1_source", "mass_2_source", "chirp_mass_source", "network_snr", "far", "p_astro"]
        cols = [c for c in cols if c in df.columns]
        
        if len(cols) >= 3:
            corr_df = df[cols].dropna()
            if len(corr_df) > 5:
                corr = corr_df.corr()
                labels = ["Mass 1", "Mass 2", "Chirp Mass", "SNR", "FAR", "p_astro"][:len(cols)]
                
                sns.heatmap(corr, ax=ax, xticklabels=labels, yticklabels=labels, **heatmap_kw)
                ax.set_title(f"Real Events (n={len(corr_df)})", pad=15)

    # Synthetic events
    ax = axes[1]
    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        cols = ["mass_1_source", "mass_2_source", "chirp_mass_source", "target_snr", "distance"]
        cols = [c for c in cols if c in df.columns]
        
        if len(cols) >= 3:
            corr_df = df[cols].dropna()
            if len(corr_df) > 5:
                corr = corr_df.corr()
                labels = ["Mass 1", "Mass 2", "Chirp Mass", "SNR", "Distance"][:len(cols)]
                
                sns.heatmap(corr, ax=ax, xticklabels=labels, yticklabels=labels, **heatmap_kw)
                ax.set_title(f"Synthetic Events (n={len(corr_df)})", pad=15)

    fig.suptitle("Parameter Correlation Analysis", fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_binary_class_balance(manifests: dict, output_path: Path) -> None:
    """Plot binary classification class balance."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('white')

    # Before/After comparison
    ax = axes[0]
    real_bbh, real_ns, synth_bbh, synth_ns = 0, 0, 0, 0
    
    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        real_bbh = len(df[df["label_binary"] == "BBH"])
        real_ns = len(df[df["label_binary"] == "NS-present"])
    
    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        synth_bbh = len(df[df["label_binary"] == "BBH"])
        synth_ns = len(df[df["label_binary"] == "NS-present"])

    x = np.arange(2)
    width = 0.35
    
    bars1 = ax.bar(x - width/2, [real_bbh, real_ns], width, 
                   label='Real Only', color=COLORS["Real"], edgecolor='white', linewidth=2)
    bars2 = ax.bar(x + width/2, [real_bbh + synth_bbh, real_ns + synth_ns], width,
                   label='Real + Synthetic', color=COLORS["Synthetic"], edgecolor='white', linewidth=2)
    
    ax.set_xticks(x)
    ax.set_xticklabels(['BBH', 'NS-present'])
    ax.set_ylabel("Number of Samples")
    ax.set_xlabel("Class")
    ax.set_title("Class Balance: Before vs After Augmentation", pad=10)
    ax.legend(loc='upper right', framealpha=0.95)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{int(height)}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 5), textcoords="offset points",
                       ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    ratio_before = real_bbh / max(real_ns, 1)
    ratio_after = (real_bbh + synth_bbh) / max(real_ns + synth_ns, 1)
    ax.annotate(f'Imbalance: {ratio_before:.1f}:1 → {ratio_after:.1f}:1',
               xy=(0.5, 0.92), xycoords='axes fraction', ha='center',
               fontsize=12, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.4', facecolor=COLORS['accent'], 
                        edgecolor='none', alpha=0.9))

    # Pie chart
    ax = axes[1]
    if "training_manifest" in manifests:
        df = manifests["training_manifest"]
        counts = df["label_binary"].value_counts()
        colors = [COLORS.get(c, COLORS["BBH"]) for c in counts.index]
        
        wedges, texts, autotexts = ax.pie(
            counts.values, labels=None, autopct='%1.1f%%',
            colors=colors, startangle=90, explode=[0.02]*len(counts),
            wedgeprops=dict(edgecolor='white', linewidth=2),
            pctdistance=0.6, textprops=dict(fontsize=12, fontweight='bold')
        )
        
        ax.legend(wedges, [f'{idx}: {val}' for idx, val in counts.items()],
                 title="Class", loc="center left", bbox_to_anchor=(1, 0.5),
                 fontsize=11, framealpha=0.95)
        
        ax.set_title("Training Dataset Composition", pad=15)
        total = counts.sum()
        ax.annotate(f'Total: {total} samples', xy=(0, -1.2), ha='center', fontsize=12)

    fig.suptitle("Binary Classification: Class Balance Analysis", fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_source_composition(manifests: dict, output_path: Path) -> None:
    """Plot data source composition."""
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor('white')

    categories = []
    values = []
    colors = []

    if "event_manifest" in manifests:
        real = manifests["event_manifest"]
        real_bbh = len(real[real["class_label"] == "BBH"])
        real_ns = len(real[real["class_label"] == "NS-present"])
        categories.extend(["Real BBH", "Real NS-present"])
        values.extend([real_bbh, real_ns])
        colors.extend([COLORS["BBH"], COLORS["NS-present"]])

    if "synthetic_manifest" in manifests:
        synth = manifests["synthetic_manifest"]
        for cl in ["BBH", "BNS", "NSBH"]:
            n = len(synth[synth["class_label"] == cl])
            if n > 0:
                categories.append(f"Synthetic {cl}")
                values.append(n)
                colors.append(COLORS[cl])

    if "noise_manifest" in manifests:
        categories.append("Noise")
        values.append(len(manifests["noise_manifest"]))
        colors.append(COLORS["Noise"])

    # Create donut chart
    wedges, texts, autotexts = ax.pie(
        values, labels=None, autopct=lambda p: f'{int(p*sum(values)/100)}',
        colors=colors, startangle=90,
        wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2),
        pctdistance=0.75, textprops=dict(fontsize=11, fontweight='bold', color='white')
    )

    # Add legend
    ax.legend(wedges, [f'{cat}: {val}' for cat, val in zip(categories, values)],
             title="Data Source", loc="center left", bbox_to_anchor=(1, 0.5),
             fontsize=11, framealpha=0.95)

    # Center text
    ax.text(0, 0, f'Total\n{sum(values)}', ha='center', va='center',
           fontsize=24, fontweight='bold', color='#333333')

    ax.set_title("Dataset Composition by Source", fontsize=18, fontweight='bold', pad=20)
    add_watermark(fig)
    save_figure(fig, output_path)


def main():
    """Generate all distribution visualizations."""
    print("=" * 70)
    print("PARAMETER DISTRIBUTION VISUALIZATION (World-Class Edition)")
    print("=" * 70)

    manifests = load_all_manifests()
    print(f"\nLoaded manifests: {list(manifests.keys())}")
    for name, df in manifests.items():
        print(f"  • {name}: {len(df)} rows")

    print("\n1. Class distribution...")
    plot_class_distribution(manifests, OUTPUT_DIR / "01_class_distribution.png")

    print("\n2. Mass distributions...")
    plot_mass_distributions(manifests, OUTPUT_DIR / "02_mass_distributions.png")

    print("\n3. SNR distributions...")
    plot_snr_distribution(manifests, OUTPUT_DIR / "03_snr_distribution.png")

    print("\n4. Run distribution...")
    plot_run_distribution(manifests, OUTPUT_DIR / "04_run_distribution.png")

    print("\n5. Correlation matrix...")
    plot_correlation_matrix(manifests, OUTPUT_DIR / "05_correlation_matrix.png")

    print("\n6. Binary class balance...")
    plot_binary_class_balance(manifests, OUTPUT_DIR / "06_binary_class_balance.png")

    print("\n7. Source composition...")
    plot_source_composition(manifests, OUTPUT_DIR / "07_source_composition.png")

    print(f"\n{'=' * 70}")
    print(f"✓ All distribution visualizations saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
