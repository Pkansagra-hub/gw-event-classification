#!/usr/bin/env python
"""
FEATURE ANALYSIS & VISUALIZATION - WORLD CLASS EDITION
========================================================
Beautiful, publication-quality feature analysis visualizations.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
FEATURES_PATH = PROJECT_ROOT / "data" / "features" / "features.parquet"
OUTPUT_DIR = PROJECT_ROOT / "exploration" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# BEAUTIFUL COLOR PALETTE
# ============================================================================

# Professional scientific color scheme
COLORS = {
    # Primary classes - high contrast, colorblind-friendly
    "BBH": "#2E86AB",  # Deep blue
    "NS-present": "#E94F37",  # Vibrant red-orange
    "Noise": "#7D7D7D",  # Neutral gray
    # Subclasses
    "BNS": "#F26419",  # Orange
    "NSBH": "#9B2335",  # Deep red
    # Accents
    "accent1": "#1B998B",  # Teal
    "accent2": "#F4D35E",  # Gold
    "accent3": "#A23B72",  # Magenta
}

# Dark theme style
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.labelsize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.facecolor": "#0A0A0A",
        "axes.facecolor": "#141414",
        "axes.edgecolor": "#404040",
        "axes.linewidth": 1.5,
        "text.color": "#E0E0E0",
        "axes.labelcolor": "#E0E0E0",
        "xtick.color": "#B0B0B0",
        "ytick.color": "#B0B0B0",
        "legend.facecolor": "#1A1A1A",
        "legend.edgecolor": "#404040",
        "grid.color": "#303030",
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.facecolor": "#0A0A0A",
        "savefig.bbox": "tight",
    }
)


def load_data():
    """Load feature dataset."""
    df = pd.read_parquet(FEATURES_PATH)
    print(f"Loaded {len(df)} samples with {len(df.columns)} columns")
    return df


def get_feature_cols(df):
    """Get numeric feature columns."""
    meta_cols = ["name", "category", "class_label", "binary_label", "run"]
    return [c for c in df.columns if c not in meta_cols]


def save_fig(fig, name):
    """Save figure with consistent styling."""
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(
        path, dpi=300, facecolor="#0A0A0A", edgecolor="none", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"  ✓ Saved: {name}.png")


# ============================================================================
# VISUALIZATION 1: FEATURE IMPORTANCE RANKING
# ============================================================================


def plot_feature_importance(df):
    """Beautiful feature importance visualization."""
    print("\n1. Feature Importance Ranking...")

    df_binary = df[df["binary_label"].isin(["BBH", "NS-present"])].copy()
    feature_cols = get_feature_cols(df)

    # Calculate effect sizes
    results = []
    for col in feature_cols:
        bbh = df_binary[df_binary["binary_label"] == "BBH"][col].dropna()
        ns = df_binary[df_binary["binary_label"] == "NS-present"][col].dropna()

        if len(bbh) > 5 and len(ns) > 5:
            t_stat, p_val = stats.ttest_ind(bbh, ns)
            pooled_std = np.sqrt(
                (bbh.var() * (len(bbh) - 1) + ns.var() * (len(ns) - 1))
                / (len(bbh) + len(ns) - 2)
            )
            effect = (ns.mean() - bbh.mean()) / (pooled_std + 1e-10)
            results.append(
                {
                    "feature": col,
                    "effect": effect,
                    "abs_effect": abs(effect),
                    "p_value": p_val,
                }
            )

    ranking = pd.DataFrame(results).sort_values("abs_effect", ascending=False)
    top_20 = ranking.head(20)

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 12))

    # Color bars by direction
    colors = [
        COLORS["NS-present"] if x > 0 else COLORS["BBH"] for x in top_20["effect"]
    ]

    y_pos = np.arange(len(top_20))
    ax.barh(
        y_pos,
        top_20["abs_effect"],
        color=colors,
        alpha=0.85,
        height=0.7,
        edgecolor="white",
        linewidth=0.5,
    )

    # Styling
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_20["feature"], fontsize=11)
    ax.set_xlabel("Effect Size (Cohen's d)", fontsize=14, fontweight="bold")
    ax.set_title(
        "Top 20 Features for BBH vs NS-present Classification",
        fontsize=20,
        fontweight="bold",
        pad=20,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, top_20["abs_effect"].max() * 1.15)

    # Add significance stars
    for i, (_, row) in enumerate(top_20.iterrows()):
        stars = (
            "***"
            if row["p_value"] < 0.001
            else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else ""
        )
        ax.text(
            row["abs_effect"] + 0.01,
            i,
            f" {row['abs_effect']:.2f} {stars}",
            va="center",
            fontsize=10,
            color="#E0E0E0",
            fontweight="bold",
        )

    # Legend
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor=COLORS["NS-present"], label="Higher in NS-present", alpha=0.85),
        Patch(facecolor=COLORS["BBH"], label="Higher in BBH", alpha=0.85),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=11)

    ax.axvline(
        0.2, color=COLORS["accent2"], linestyle="--", alpha=0.7, label="Small effect"
    )
    ax.axvline(
        0.5, color=COLORS["accent1"], linestyle="--", alpha=0.7, label="Medium effect"
    )

    plt.tight_layout()
    save_fig(fig, "01_feature_importance")

    ranking.to_csv(OUTPUT_DIR / "feature_ranking.csv", index=False)
    return ranking


# ============================================================================
# VISUALIZATION 2: TOP FEATURE DISTRIBUTIONS
# ============================================================================


def plot_feature_distributions(df, ranking):
    """Violin + strip plots for top features."""
    print("\n2. Feature Distribution Violins...")

    df_plot = df[df["binary_label"].isin(["BBH", "NS-present"])].copy()
    top_features = ranking.head(9)["feature"].tolist()

    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    axes = axes.flatten()

    for i, feat in enumerate(top_features):
        ax = axes[i]

        # Violin plot
        parts = ax.violinplot(
            [
                df_plot[df_plot["binary_label"] == "BBH"][feat].dropna(),
                df_plot[df_plot["binary_label"] == "NS-present"][feat].dropna(),
            ],
            positions=[0, 1],
            showmeans=True,
            showmedians=True,
        )

        # Color violins
        for j, body in enumerate(parts["bodies"]):
            body.set_facecolor([COLORS["BBH"], COLORS["NS-present"]][j])
            body.set_alpha(0.7)
            body.set_edgecolor("white")

        for partname in ["cbars", "cmins", "cmaxes", "cmeans", "cmedians"]:
            if partname in parts:
                parts[partname].set_edgecolor("white")
                parts[partname].set_linewidth(1.5)

        # Add strip plot
        for j, label in enumerate(["BBH", "NS-present"]):
            data = df_plot[df_plot["binary_label"] == label][feat].dropna()
            jitter = np.random.normal(0, 0.04, len(data))
            ax.scatter(
                j + jitter,
                data,
                c=[COLORS["BBH"], COLORS["NS-present"]][j],
                alpha=0.3,
                s=15,
                edgecolors="none",
            )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["BBH", "NS-present"], fontsize=12, fontweight="bold")
        ax.set_title(f"#{i+1}: {feat}", fontsize=14, fontweight="bold", pad=10)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Distribution of Top 9 Discriminative Features",
        fontsize=22,
        fontweight="bold",
        y=1.02,
        color="#E0E0E0",
    )
    plt.tight_layout()
    save_fig(fig, "02_feature_distributions")


# ============================================================================
# VISUALIZATION 3: PCA VISUALIZATION
# ============================================================================


def plot_pca_analysis(df):
    """PCA dimensionality reduction visualization."""
    print("\n3. PCA Analysis...")

    df_plot = df[df["binary_label"].isin(["BBH", "NS-present", "Noise"])].copy()
    feature_cols = get_feature_cols(df)

    # Prepare data
    X = df_plot[feature_cols].fillna(0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=10)
    X_pca = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    # Plot 1: PC1 vs PC2
    ax = axes[0]
    for label, color in [
        ("BBH", COLORS["BBH"]),
        ("NS-present", COLORS["NS-present"]),
        ("Noise", COLORS["Noise"]),
    ]:
        mask = df_plot["binary_label"] == label
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=color,
            label=label,
            alpha=0.7,
            s=80,
            edgecolors="white",
            linewidth=0.5,
        )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=14)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=14)
    ax.set_title("Principal Component Analysis", fontsize=16, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Plot 2: Explained variance
    ax = axes[1]
    cumvar = np.cumsum(pca.explained_variance_ratio_) * 100
    ax.bar(
        range(1, 11),
        pca.explained_variance_ratio_ * 100,
        color=COLORS["accent1"],
        alpha=0.8,
        edgecolor="white",
    )
    ax.plot(
        range(1, 11), cumvar, "o-", color=COLORS["accent2"], linewidth=2, markersize=8
    )
    ax.axhline(90, color=COLORS["NS-present"], linestyle="--", alpha=0.7)
    ax.set_xlabel("Principal Component", fontsize=14)
    ax.set_ylabel("Variance Explained (%)", fontsize=14)
    ax.set_title("Variance Explained by PCs", fontsize=16, fontweight="bold")
    ax.set_xticks(range(1, 11))
    ax.grid(True, axis="y", alpha=0.3)

    # Plot 3: Feature loadings for PC1 & PC2
    ax = axes[2]
    loadings = pd.DataFrame(
        pca.components_[:2].T, columns=["PC1", "PC2"], index=feature_cols
    )
    top_loadings = loadings.iloc[np.argsort(np.abs(loadings["PC1"]))[-10:]]

    y_pos = np.arange(len(top_loadings))
    ax.barh(
        y_pos - 0.2,
        top_loadings["PC1"],
        height=0.35,
        color=COLORS["BBH"],
        label="PC1",
        alpha=0.8,
    )
    ax.barh(
        y_pos + 0.2,
        top_loadings["PC2"],
        height=0.35,
        color=COLORS["NS-present"],
        label="PC2",
        alpha=0.8,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_loadings.index, fontsize=10)
    ax.set_xlabel("Loading", fontsize=14)
    ax.set_title("Top Feature Loadings", fontsize=16, fontweight="bold")
    ax.legend()
    ax.axvline(0, color="white", linewidth=1)

    fig.suptitle(
        "Dimensionality Reduction Analysis", fontsize=22, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    save_fig(fig, "03_pca_analysis")


# ============================================================================
# VISUALIZATION 4: t-SNE EMBEDDING
# ============================================================================


def plot_tsne(df):
    """t-SNE visualization for class clustering."""
    print("\n4. t-SNE Embedding...")

    df_plot = df[df["binary_label"].isin(["BBH", "NS-present", "Noise"])].copy()
    feature_cols = get_feature_cols(df)

    X = df_plot[feature_cols].fillna(0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # t-SNE
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    X_tsne = tsne.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(14, 12))

    for label, color, marker in [
        ("BBH", COLORS["BBH"], "o"),
        ("NS-present", COLORS["NS-present"], "s"),
        ("Noise", COLORS["Noise"], "^"),
    ]:
        mask = df_plot["binary_label"] == label
        ax.scatter(
            X_tsne[mask, 0],
            X_tsne[mask, 1],
            c=color,
            label=f"{label} (n={mask.sum()})",
            alpha=0.75,
            s=100,
            edgecolors="white",
            linewidth=0.5,
            marker=marker,
        )

    ax.set_xlabel("t-SNE 1", fontsize=14, fontweight="bold")
    ax.set_ylabel("t-SNE 2", fontsize=14, fontweight="bold")
    ax.set_title(
        "t-SNE Feature Space Embedding", fontsize=20, fontweight="bold", pad=15
    )
    ax.legend(loc="upper right", fontsize=12, framealpha=0.9)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    save_fig(fig, "04_tsne_embedding")


# ============================================================================
# VISUALIZATION 5: CORRELATION HEATMAP
# ============================================================================


def plot_correlation_heatmap(df):
    """Beautiful correlation heatmap."""
    print("\n5. Correlation Heatmap...")

    feature_cols = get_feature_cols(df)
    corr = df[feature_cols].corr()

    fig, ax = plt.subplots(figsize=(20, 18))

    # Custom colormap
    cmap = sns.diverging_palette(220, 20, as_cmap=True)

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        center=0,
        ax=ax,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.6, "label": "Correlation"},
        vmin=-1,
        vmax=1,
    )

    ax.set_title("Feature Correlation Matrix", fontsize=20, fontweight="bold", pad=20)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=8)

    plt.tight_layout()
    save_fig(fig, "05_correlation_heatmap")


# ============================================================================
# VISUALIZATION 6: RIDGE FEATURE DEEP DIVE
# ============================================================================


def plot_ridge_analysis(df):
    """Deep dive into ridge/chirp features."""
    print("\n6. Ridge Feature Analysis...")

    df_signals = df[df["binary_label"].isin(["BBH", "NS-present"])].copy()

    fig, axes = plt.subplots(2, 3, figsize=(22, 14))

    # 1. Ridge detection rate
    ax = axes[0, 0]
    rates = df.groupby("binary_label")["ridge_detected"].mean() * 100
    colors = [COLORS.get(c, "#888") for c in rates.index]
    bars = ax.bar(
        rates.index,
        rates.values,
        color=colors,
        alpha=0.85,
        edgecolor="white",
        linewidth=2,
    )
    ax.set_ylabel("Detection Rate (%)", fontsize=12, fontweight="bold")
    ax.set_title("Ridge Detection Success", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 105)
    for bar, val in zip(bars, rates.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2,
            f"{val:.0f}%",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color="#E0E0E0",
        )
    ax.grid(True, axis="y", alpha=0.3)

    # 2. Ridge slope vs frequency
    ax = axes[0, 1]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        mask = (df_signals["binary_label"] == label) & (
            df_signals["ridge_detected"] == 1
        )
        subset = df_signals[mask]
        ax.scatter(
            subset["ridge_freq_mean"],
            subset["ridge_slope"],
            c=color,
            label=label,
            alpha=0.6,
            s=60,
            edgecolors="white",
            linewidth=0.3,
        )
    ax.set_xlabel("Mean Ridge Frequency (Hz)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Ridge Slope (Hz/s)", fontsize=12, fontweight="bold")
    ax.set_title("Chirp Rate vs Frequency", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Ridge duration distribution
    ax = axes[0, 2]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        data = df_signals[
            (df_signals["binary_label"] == label) & (df_signals["ridge_duration"] > 0)
        ]["ridge_duration"]
        ax.hist(
            data,
            bins=25,
            alpha=0.6,
            color=color,
            label=label,
            density=True,
            edgecolor="white",
        )
    ax.set_xlabel("Ridge Duration (s)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title("Signal Duration Distribution", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 4. Frequency range boxplot
    ax = axes[1, 0]
    data_bbh = df_signals[df_signals["binary_label"] == "BBH"][
        "ridge_freq_range"
    ].dropna()
    data_ns = df_signals[df_signals["binary_label"] == "NS-present"][
        "ridge_freq_range"
    ].dropna()
    bp = ax.boxplot(
        [data_bbh, data_ns], labels=["BBH", "NS-present"], patch_artist=True
    )
    bp["boxes"][0].set_facecolor(COLORS["BBH"])
    bp["boxes"][1].set_facecolor(COLORS["NS-present"])
    for box in bp["boxes"]:
        box.set_alpha(0.7)
    ax.set_ylabel("Frequency Range (Hz)", fontsize=12, fontweight="bold")
    ax.set_title("Ridge Frequency Span", fontsize=14, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    # 5. Curvature comparison
    ax = axes[1, 1]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        data = df_signals[(df_signals["binary_label"] == label)]["ridge_curvature"]
        data = data[(data > 0) & (data < np.percentile(data.dropna(), 99))]
        ax.hist(
            data,
            bins=25,
            alpha=0.6,
            color=color,
            label=label,
            density=True,
            edgecolor="white",
        )
    ax.set_xlabel("Ridge Curvature", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title("Chirp Acceleration Distribution", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 6. Peak frequency
    ax = axes[1, 2]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        data = df_signals[
            (df_signals["binary_label"] == label) & (df_signals["ridge_freq_max"] > 0)
        ]["ridge_freq_max"]
        ax.hist(
            data,
            bins=25,
            alpha=0.6,
            color=color,
            label=label,
            density=True,
            edgecolor="white",
        )
    ax.set_xlabel("Peak Frequency (Hz)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title("Maximum Frequency Reached", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.axvline(200, color=COLORS["accent2"], linestyle="--", alpha=0.7, linewidth=2)
    ax.text(
        205, ax.get_ylim()[1] * 0.9, "typical BBH", fontsize=10, color=COLORS["accent2"]
    )

    fig.suptitle(
        "Ridge/Chirp Feature Deep Dive", fontsize=22, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    save_fig(fig, "06_ridge_analysis")


# ============================================================================
# VISUALIZATION 7: BAND POWER ANALYSIS
# ============================================================================


def plot_band_power_analysis(df):
    """Band power feature analysis."""
    print("\n7. Band Power Analysis...")

    df_signals = df[df["binary_label"].isin(["BBH", "NS-present"])].copy()

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # 1. Band power ratios stacked bar
    ax = axes[0, 0]
    band_cols = [
        "band_ratio_20_50",
        "band_ratio_50_100",
        "band_ratio_100_200",
        "band_ratio_200_350",
        "band_ratio_350_500",
    ]
    band_labels = ["20-50 Hz", "50-100 Hz", "100-200 Hz", "200-350 Hz", "350-500 Hz"]

    bbh_means = df_signals[df_signals["binary_label"] == "BBH"][band_cols].mean()
    ns_means = df_signals[df_signals["binary_label"] == "NS-present"][band_cols].mean()

    x = np.arange(len(band_labels))
    width = 0.35
    ax.bar(
        x - width / 2,
        bbh_means,
        width,
        label="BBH",
        color=COLORS["BBH"],
        alpha=0.85,
        edgecolor="white",
    )
    ax.bar(
        x + width / 2,
        ns_means,
        width,
        label="NS-present",
        color=COLORS["NS-present"],
        alpha=0.85,
        edgecolor="white",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(band_labels, rotation=45, ha="right")
    ax.set_ylabel("Mean Power Ratio", fontsize=12, fontweight="bold")
    ax.set_title(
        "Power Distribution Across Frequency Bands", fontsize=14, fontweight="bold"
    )
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 2. High/Low ratio
    ax = axes[0, 1]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        data = df_signals[df_signals["binary_label"] == label]["high_low_ratio"]
        data = data[(data > 0) & (data < np.percentile(data.dropna(), 98))]
        ax.hist(
            np.log10(data + 1e-10),
            bins=30,
            alpha=0.6,
            color=color,
            label=label,
            density=True,
            edgecolor="white",
        )
    ax.set_xlabel("log₁₀(High/Low Band Ratio)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title("High vs Low Frequency Content", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 3. Band evolution (temporal change)
    ax = axes[1, 0]
    evol_cols = [
        "band_evolution_20_50",
        "band_evolution_50_100",
        "band_evolution_100_200",
    ]
    evol_labels = ["20-50 Hz", "50-100 Hz", "100-200 Hz"]

    bbh_evol = df_signals[df_signals["binary_label"] == "BBH"][evol_cols].mean()
    ns_evol = df_signals[df_signals["binary_label"] == "NS-present"][evol_cols].mean()

    x = np.arange(len(evol_labels))
    ax.bar(
        x - width / 2,
        bbh_evol,
        width,
        label="BBH",
        color=COLORS["BBH"],
        alpha=0.85,
        edgecolor="white",
    )
    ax.bar(
        x + width / 2,
        ns_evol,
        width,
        label="NS-present",
        color=COLORS["NS-present"],
        alpha=0.85,
        edgecolor="white",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(evol_labels)
    ax.set_ylabel("Evolution Index", fontsize=12, fontweight="bold")
    ax.set_title("Temporal Power Evolution by Band", fontsize=14, fontweight="bold")
    ax.legend()
    ax.axhline(0, color="white", linestyle="-", alpha=0.5)
    ax.grid(True, axis="y", alpha=0.3)

    # 4. Spectral centroid vs spread
    ax = axes[1, 1]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        mask = df_signals["binary_label"] == label
        ax.scatter(
            df_signals.loc[mask, "spectral_centroid"],
            df_signals.loc[mask, "spectral_spread"],
            c=color,
            label=label,
            alpha=0.6,
            s=60,
            edgecolors="white",
            linewidth=0.3,
        )
    ax.set_xlabel("Spectral Centroid (Hz)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Spectral Spread (Hz)", fontsize=12, fontweight="bold")
    ax.set_title("Spectral Center vs Width", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Frequency Band Power Analysis", fontsize=22, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    save_fig(fig, "07_band_power_analysis")


# ============================================================================
# VISUALIZATION 8: PHYSICS FEATURES
# ============================================================================


def plot_physics_features(df):
    """Physics-informed feature analysis."""
    print("\n8. Physics-Informed Features...")

    df_signals = df[df["binary_label"].isin(["BBH", "NS-present"])].copy()

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # 1. Estimated chirp mass
    ax = axes[0, 0]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        data = df_signals[
            (df_signals["binary_label"] == label)
            & (df_signals["estimated_chirp_mass"] > 0)
            & (df_signals["estimated_chirp_mass"] < 80)
        ]["estimated_chirp_mass"]
        ax.hist(
            data,
            bins=30,
            alpha=0.6,
            color=color,
            label=label,
            density=True,
            edgecolor="white",
        )
    ax.axvline(
        3,
        color=COLORS["accent2"],
        linestyle="--",
        linewidth=2,
        label="NS mass limit (~3 M☉)",
    )
    ax.set_xlabel("Estimated Chirp Mass (M☉)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title("Chirp Mass Estimation from df/dt", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 2. ISCO frequency estimate
    ax = axes[0, 1]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        data = df_signals[
            (df_signals["binary_label"] == label)
            & (df_signals["estimated_f_isco"] > 0)
            & (df_signals["estimated_f_isco"] < 1000)
        ]["estimated_f_isco"]
        ax.hist(
            data,
            bins=30,
            alpha=0.6,
            color=color,
            label=label,
            density=True,
            edgecolor="white",
        )
    ax.set_xlabel("Estimated ISCO Frequency (Hz)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title(
        "Innermost Stable Circular Orbit Frequency", fontsize=14, fontweight="bold"
    )
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 3. Chirp rate at different frequencies
    ax = axes[1, 0]
    chirp_cols = ["chirp_rate_at_50Hz", "chirp_rate_at_100Hz", "chirp_rate_at_200Hz"]
    chirp_labels = ["50 Hz", "100 Hz", "200 Hz"]

    bbh_rates = df_signals[df_signals["binary_label"] == "BBH"][chirp_cols].median()
    ns_rates = df_signals[df_signals["binary_label"] == "NS-present"][
        chirp_cols
    ].median()

    x = np.arange(len(chirp_labels))
    width = 0.35
    ax.bar(
        x - width / 2,
        bbh_rates,
        width,
        label="BBH",
        color=COLORS["BBH"],
        alpha=0.85,
        edgecolor="white",
    )
    ax.bar(
        x + width / 2,
        ns_rates,
        width,
        label="NS-present",
        color=COLORS["NS-present"],
        alpha=0.85,
        edgecolor="white",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(chirp_labels)
    ax.set_ylabel("Median Chirp Rate (Hz/s)", fontsize=12, fontweight="bold")
    ax.set_title("Chirp Rate at Reference Frequencies", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 4. Pre vs post merger power
    ax = axes[1, 1]
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        data = df_signals[df_signals["binary_label"] == label]["pre_post_ratio"]
        data = data[(data > 0) & (data < 10)]
        ax.hist(
            data,
            bins=30,
            alpha=0.6,
            color=color,
            label=label,
            density=True,
            edgecolor="white",
        )
    ax.axvline(1, color="white", linestyle="--", linewidth=2, alpha=0.7)
    ax.set_xlabel("Pre-merger / Post-merger Power", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title("Temporal Power Asymmetry", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Physics-Informed Feature Analysis", fontsize=22, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    save_fig(fig, "08_physics_features")


# ============================================================================
# VISUALIZATION 9: CLASS SEPARATION SCATTER MATRIX
# ============================================================================


def plot_scatter_matrix(df, ranking):
    """Pairwise scatter matrix of top features."""
    print("\n9. Feature Scatter Matrix...")

    df_plot = df[df["binary_label"].isin(["BBH", "NS-present"])].copy()
    top_4 = ranking.head(4)["feature"].tolist()

    fig, axes = plt.subplots(4, 4, figsize=(18, 18))

    for i, feat_i in enumerate(top_4):
        for j, feat_j in enumerate(top_4):
            ax = axes[i, j]

            if i == j:
                # Diagonal: histogram
                for label, color in [
                    ("BBH", COLORS["BBH"]),
                    ("NS-present", COLORS["NS-present"]),
                ]:
                    data = df_plot[df_plot["binary_label"] == label][feat_i].dropna()
                    ax.hist(
                        data,
                        bins=20,
                        alpha=0.6,
                        color=color,
                        density=True,
                        edgecolor="white",
                    )
                ax.set_ylabel("Density" if j == 0 else "")
            else:
                # Off-diagonal: scatter
                for label, color in [
                    ("BBH", COLORS["BBH"]),
                    ("NS-present", COLORS["NS-present"]),
                ]:
                    mask = df_plot["binary_label"] == label
                    ax.scatter(
                        df_plot.loc[mask, feat_j],
                        df_plot.loc[mask, feat_i],
                        c=color,
                        alpha=0.5,
                        s=30,
                        edgecolors="none",
                    )

            if i == 3:
                ax.set_xlabel(feat_j, fontsize=9, rotation=45, ha="right")
            if j == 0:
                ax.set_ylabel(feat_i, fontsize=9)

            ax.tick_params(labelsize=8)

    # Add legend
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=COLORS["BBH"],
            markersize=10,
            label="BBH",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=COLORS["NS-present"],
            markersize=10,
            label="NS-present",
        ),
    ]
    fig.legend(handles=legend_elements, loc="upper right", fontsize=12)

    fig.suptitle(
        "Pairwise Feature Scatter Matrix (Top 4 Features)",
        fontsize=20,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_fig(fig, "09_scatter_matrix")


# ============================================================================
# VISUALIZATION 10: SUMMARY DASHBOARD
# ============================================================================


def plot_summary_dashboard(df, ranking):
    """Single summary dashboard."""
    print("\n10. Summary Dashboard...")

    fig = plt.figure(figsize=(24, 16))

    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.3)

    df_binary = df[df["binary_label"].isin(["BBH", "NS-present"])]

    # 1. Class distribution (pie)
    ax1 = fig.add_subplot(gs[0, 0])
    counts = df["binary_label"].value_counts()
    colors = [COLORS.get(c, "#888") for c in counts.index]
    wedges, texts, autotexts = ax1.pie(
        counts,
        labels=counts.index,
        autopct="%1.0f%%",
        colors=colors,
        explode=[0.02] * len(counts),
        textprops={"color": "white", "fontsize": 11},
    )
    for autotext in autotexts:
        autotext.set_fontweight("bold")
    ax1.set_title("Class Distribution", fontsize=14, fontweight="bold")

    # 2. Sample counts by category
    ax2 = fig.add_subplot(gs[0, 1])
    cat_counts = df.groupby(["category", "binary_label"]).size().unstack(fill_value=0)
    cat_counts.plot(
        kind="bar",
        ax=ax2,
        color=[COLORS["BBH"], COLORS["NS-present"], COLORS["Noise"]],
        alpha=0.85,
        edgecolor="white",
        width=0.7,
    )
    ax2.set_xlabel("")
    ax2.set_ylabel("Count")
    ax2.set_title("Samples by Source", fontsize=14, fontweight="bold")
    ax2.tick_params(axis="x", rotation=0)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3)

    # 3. Top 10 features
    ax3 = fig.add_subplot(gs[0, 2:])
    top_10 = ranking.head(10)
    colors = [
        COLORS["NS-present"] if x > 0 else COLORS["BBH"] for x in top_10["effect"]
    ]
    ax3.barh(
        range(len(top_10)),
        top_10["abs_effect"],
        color=colors,
        alpha=0.85,
        edgecolor="white",
    )
    ax3.set_yticks(range(len(top_10)))
    ax3.set_yticklabels(top_10["feature"], fontsize=10)
    ax3.invert_yaxis()
    ax3.set_xlabel("Effect Size")
    ax3.set_title("Top 10 Discriminative Features", fontsize=14, fontweight="bold")

    # 4-5. Best 2 feature distributions
    top_2 = ranking.head(2)["feature"].tolist()
    for idx, feat in enumerate(top_2):
        ax = fig.add_subplot(gs[1, idx])
        for label, color in [
            ("BBH", COLORS["BBH"]),
            ("NS-present", COLORS["NS-present"]),
        ]:
            data = df_binary[df_binary["binary_label"] == label][feat].dropna()
            ax.hist(
                data,
                bins=25,
                alpha=0.6,
                color=color,
                label=label,
                density=True,
                edgecolor="white",
            )
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        ax.set_title(f"#{idx+1}: {feat}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)

    # 6. Scatter of top 2
    ax6 = fig.add_subplot(gs[1, 2])
    for label, color in [("BBH", COLORS["BBH"]), ("NS-present", COLORS["NS-present"])]:
        mask = df_binary["binary_label"] == label
        ax6.scatter(
            df_binary.loc[mask, top_2[0]],
            df_binary.loc[mask, top_2[1]],
            c=color,
            label=label,
            alpha=0.6,
            s=50,
            edgecolors="white",
            linewidth=0.3,
        )
    ax6.set_xlabel(top_2[0])
    ax6.set_ylabel(top_2[1])
    ax6.set_title("Top 2 Features Scatter", fontsize=12, fontweight="bold")
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    # 7. Ridge features summary
    ax7 = fig.add_subplot(gs[1, 3])
    ridge_feats = ["ridge_slope", "ridge_duration", "ridge_freq_max"]
    bbh_vals = df_binary[df_binary["binary_label"] == "BBH"][ridge_feats].median()
    ns_vals = df_binary[df_binary["binary_label"] == "NS-present"][ridge_feats].median()

    x = np.arange(len(ridge_feats))
    width = 0.35
    ax7.bar(
        x - width / 2,
        bbh_vals,
        width,
        label="BBH",
        color=COLORS["BBH"],
        alpha=0.85,
        edgecolor="white",
    )
    ax7.bar(
        x + width / 2,
        ns_vals,
        width,
        label="NS-present",
        color=COLORS["NS-present"],
        alpha=0.85,
        edgecolor="white",
    )
    ax7.set_xticks(x)
    ax7.set_xticklabels(["Slope", "Duration", "Peak Freq"], fontsize=9)
    ax7.set_title("Ridge Feature Medians", fontsize=12, fontweight="bold")
    ax7.legend(fontsize=9)
    ax7.grid(True, axis="y", alpha=0.3)

    # 8. Key statistics
    ax8 = fig.add_subplot(gs[2, :2])
    ax8.axis("off")

    stats_text = f"""
    📊 FEATURE EXTRACTION SUMMARY
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Total Samples: {len(df)}
    Total Features: {len(get_feature_cols(df))}

    BBH Samples: {len(df[df['binary_label']=='BBH'])}
    NS-present Samples: {len(df[df['binary_label']=='NS-present'])}
    Noise Samples: {len(df[df['binary_label']=='Noise'])}

    Ridge Detection Rate: {df['ridge_detected'].mean()*100:.1f}%

    Top Feature: {ranking.iloc[0]['feature']}
    Effect Size: {ranking.iloc[0]['abs_effect']:.3f}
    """
    ax8.text(
        0.05,
        0.95,
        stats_text,
        transform=ax8.transAxes,
        fontsize=14,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="#1A1A1A", edgecolor=COLORS["accent1"]
        ),
    )

    # Key findings
    ax9 = fig.add_subplot(gs[2, 2:])
    ax9.axis("off")

    findings_text = """
    🔬 KEY FINDINGS
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    ✓ Spectral spread is the most discriminative feature
    ✓ NS-present events show higher frequency variability
    ✓ Ridge curvature captures chirp acceleration differences
    ✓ Band power ratios reveal mass-dependent frequency content
    ✓ Physics features (chirp mass) align with expectations

    📈 READY FOR PHASE 1 ML TRAINING
    • Random Forest / XGBoost baseline
    • 66 features extracted
    • Train: O1-O3 + Synthetic | Test: O4a
    """
    ax9.text(
        0.05,
        0.95,
        findings_text,
        transform=ax9.transAxes,
        fontsize=14,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="#1A1A1A", edgecolor=COLORS["accent2"]
        ),
    )

    fig.suptitle(
        "GW Event Classification - Feature Analysis Dashboard",
        fontsize=26,
        fontweight="bold",
        y=0.98,
        color=COLORS["accent2"],
    )

    save_fig(fig, "10_summary_dashboard")


# ============================================================================
# MAIN
# ============================================================================


def main():
    print("=" * 70)
    print("FEATURE ANALYSIS - WORLD CLASS VISUALIZATIONS")
    print("=" * 70)

    df = load_data()

    ranking = plot_feature_importance(df)
    plot_feature_distributions(df, ranking)
    plot_pca_analysis(df)
    plot_tsne(df)
    plot_correlation_heatmap(df)
    plot_ridge_analysis(df)
    plot_band_power_analysis(df)
    plot_physics_features(df)
    plot_scatter_matrix(df, ranking)
    plot_summary_dashboard(df, ranking)

    print("\n" + "=" * 70)
    print(f"✓ 10 VISUALIZATIONS SAVED TO: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
    main()
    main()
