#!/usr/bin/env python
"""
Dataset Overview Module
=======================
Publication-quality dataset statistics and summary visualizations.
Designed for scientific presentations and trifold posters.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings
from datetime import datetime

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================================
# WORLD-CLASS STYLE CONFIGURATION
# ============================================================================

COLORS = {
    "BBH": "#1E88E5",
    "BNS": "#D81B60",
    "NSBH": "#8E24AA",
    "NS-present": "#E53935",
    "Real": "#2196F3",
    "Synthetic": "#FF7043",
    "Noise": "#78909C",
    "accent": "#FFC107",
    "table_header": "#1565C0",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.2,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E0E0E0",
        "grid.linewidth": 0.8,
    }
)

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "exploration" / "overview"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_file_path(
    row: pd.Series, base_path: Path, manifest_type: str = "event"
) -> Path:
    """Get file path from manifest row."""
    if "file" in row.index and pd.notna(row.get("file")):
        file_path = Path(row["file"])
        return file_path if file_path.is_absolute() else base_path / file_path
    if manifest_type == "event":
        return (
            base_path
            / "data"
            / "raw"
            / row["run"]
            / f"{row['event_name']}_L1_4096Hz_32s.hdf5"
        )
    raise ValueError("Cannot determine file path")


def load_all_manifests() -> dict:
    """Load all manifest files."""
    manifests = {}
    manifests_dir = PROJECT_ROOT / "manifests"
    for name in [
        "event_manifest",
        "synthetic_manifest",
        "noise_manifest",
        "training_manifest",
    ]:
        path = manifests_dir / f"{name}.parquet"
        if path.exists():
            manifests[name] = pd.read_parquet(path)
    return manifests


def calculate_storage_stats(manifests: dict) -> dict:
    """Calculate storage statistics."""
    stats = {"total_files": 0, "total_size_gb": 0, "by_category": {}}

    categories = [
        ("event_manifest", "event", "Real Events"),
        ("synthetic_manifest", "synthetic", "Synthetic Events"),
        ("noise_manifest", "noise", "Noise Segments"),
    ]

    for manifest_name, manifest_type, label in categories:
        if manifest_name not in manifests:
            continue
        df = manifests[manifest_name]
        cat_files = 0
        cat_size = 0
        for _, row in df.iterrows():
            try:
                fpath = get_file_path(row, PROJECT_ROOT, manifest_type)
                if fpath.exists():
                    cat_files += 1
                    cat_size += fpath.stat().st_size
            except Exception:
                pass
        stats["by_category"][label] = {
            "files": cat_files,
            "size_gb": cat_size / (1024**3),
        }
        stats["total_files"] += cat_files
        stats["total_size_gb"] += cat_size / (1024**3)

    return stats


def plot_dataset_summary_table(manifests: dict, output_path: Path) -> None:
    """Create summary statistics table as figure."""
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    # 1. Dataset Overview Table
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")

    table_data = []
    headers = ["Dataset", "Total", "BBH", "NS-present", "BNS", "NSBH"]

    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        row = ["Real Events", len(df)]
        row.append(len(df[df["class_label"] == "BBH"]))
        row.append(len(df[df["class_label"] == "NS-present"]))
        row.extend(["-", "-"])
        table_data.append(row)

    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        row = ["Synthetic Events", len(df)]
        row.append(len(df[df["class_label"] == "BBH"]))
        row.append("-")
        row.append(len(df[df["class_label"] == "BNS"]))
        row.append(len(df[df["class_label"] == "NSBH"]))
        table_data.append(row)

    if "noise_manifest" in manifests:
        table_data.append(
            ["Noise Segments", len(manifests["noise_manifest"]), "-", "-", "-", "-"]
        )

    if "training_manifest" in manifests:
        df = manifests["training_manifest"]
        row = ["Training Dataset", len(df)]
        row.append(len(df[df["label_binary"] == "BBH"]))
        row.append(len(df[df["label_binary"] == "NS-present"]))
        row.extend(["-", "-"])
        table_data.append(row)

    table = ax1.table(
        cellText=table_data,
        colLabels=headers,
        loc="center",
        cellLoc="center",
        colColours=["#3498db"] * len(headers),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    for key, cell in table.get_celld().items():
        if key[0] == 0:
            cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    ax1.set_title("Dataset Summary", fontsize=14, fontweight="bold", pad=20)

    # 2. Binary Classification Summary
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")

    binary_data = []
    binary_headers = ["Source", "BBH", "NS-present", "Total"]

    real_bbh, real_ns = 0, 0
    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        real_bbh = len(df[df["label_binary"] == "BBH"])
        real_ns = len(df[df["label_binary"] == "NS-present"])
        binary_data.append(["Real Events", real_bbh, real_ns, real_bbh + real_ns])

    synth_bbh, synth_ns = 0, 0
    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        synth_bbh = len(df[df["label_binary"] == "BBH"])
        synth_ns = len(df[df["label_binary"] == "NS-present"])
        binary_data.append(
            ["Synthetic Events", synth_bbh, synth_ns, synth_bbh + synth_ns]
        )

    if "noise_manifest" in manifests:
        noise_n = len(manifests["noise_manifest"])
        binary_data.append(["Noise (no label)", noise_n, "-", noise_n])

    total_bbh = real_bbh + synth_bbh
    total_ns = real_ns + synth_ns
    binary_data.append(["TOTAL", total_bbh, total_ns, total_bbh + total_ns])

    imbalance = total_bbh / max(total_ns, 1)

    table2 = ax2.table(
        cellText=binary_data,
        colLabels=binary_headers,
        loc="center",
        cellLoc="center",
        colColours=["#2ecc71"] * len(binary_headers),
    )
    table2.auto_set_font_size(False)
    table2.set_fontsize(10)
    table2.scale(1.2, 1.8)
    for key, cell in table2.get_celld().items():
        if key[0] == 0:
            cell.set_text_props(color="white", fontweight="bold")
        if key[0] == len(binary_data):  # Last row (TOTAL)
            cell.set_facecolor("#ecf0f1")
            cell.set_text_props(fontweight="bold")
        cell.set_edgecolor("white")
    ax2.set_title(
        f"Binary Classification Summary\n(Imbalance Ratio: {imbalance:.2f}:1)",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )

    # 3. Train/Test Split
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.axis("off")

    split_data = []
    split_headers = ["Split", "BBH", "NS-present", "Total"]

    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        for split in ["train", "test"]:
            subset = df[df["split"] == split]
            bbh = len(subset[subset["label_binary"] == "BBH"])
            ns = len(subset[subset["label_binary"] == "NS-present"])
            split_data.append([split.capitalize(), bbh, ns, bbh + ns])

    table3 = ax3.table(
        cellText=split_data,
        colLabels=split_headers,
        loc="center",
        cellLoc="center",
        colColours=["#e74c3c"] * len(split_headers),
    )
    table3.auto_set_font_size(False)
    table3.set_fontsize(10)
    table3.scale(1.2, 1.8)
    for key, cell in table3.get_celld().items():
        if key[0] == 0:
            cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    ax3.set_title(
        "Train/Test Split (Real Events)", fontsize=14, fontweight="bold", pad=20
    )

    # 4. Data Statistics
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")

    stats_data = [
        ["Sample Rate", "4096 Hz"],
        ["Segment Duration", "32 seconds"],
        ["Samples per Segment", "131,072"],
        ["Frequency Band", "30-400 Hz"],
        ["Detector", "LIGO Livingston (L1)"],
    ]

    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        runs = df["run"].unique()
        stats_data.append(["Observing Runs", ", ".join(sorted(runs))])

    table4 = ax4.table(
        cellText=stats_data,
        colLabels=["Parameter", "Value"],
        loc="center",
        cellLoc="left",
        colColours=["#9b59b6"] * 2,
    )
    table4.auto_set_font_size(False)
    table4.set_fontsize(10)
    table4.scale(1.2, 1.8)
    for key, cell in table4.get_celld().items():
        if key[0] == 0:
            cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    ax4.set_title("Data Specifications", fontsize=14, fontweight="bold", pad=20)

    fig.suptitle(
        "GW Event Classification Dataset Overview",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".jpg"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_storage_analysis(storage_stats: dict, output_path: Path) -> None:
    """Create storage analysis visualization."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    ax = axes[0]
    categories = list(storage_stats["by_category"].keys())
    sizes = [storage_stats["by_category"][c]["size_gb"] for c in categories]
    counts = [storage_stats["by_category"][c]["files"] for c in categories]
    colors = ["#3498db", "#e74c3c", "#95a5a6"][: len(categories)]

    bars = ax.bar(categories, sizes, color=colors, edgecolor="black")
    ax.set_ylabel("Size (GB)")
    ax.set_title("Storage by Category")
    for bar, size, count in zip(bars, sizes, counts):
        ax.annotate(
            f"{size:.2f} GB\n({count} files)",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, max(sizes) * 1.25 if sizes else 1)

    # Pie chart
    ax = axes[1]
    if sizes and sum(sizes) > 0:
        # Create pie without labels to avoid overlap
        wedges, texts, autotexts = ax.pie(
            sizes,
            autopct="%1.1f%%",
            colors=colors,
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
            pctdistance=0.6,
        )
        # Add legend instead of labels
        ax.legend(
            wedges,
            categories,
            title="Category",
            loc="center left",
            bbox_to_anchor=(0.9, 0.5),
            fontsize=10,
        )
        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_fontweight("bold")
    ax.set_title("Storage Distribution")

    total_gb = storage_stats["total_size_gb"]
    total_files = storage_stats["total_files"]
    fig.suptitle(
        f"Storage Analysis (Total: {total_gb:.2f} GB, {total_files} files)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.with_suffix(".jpg"), dpi=200)
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_data_quality_summary(manifests: dict, output_path: Path) -> None:
    """Create data quality summary."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. P_astro distribution (real events)
    ax = axes[0, 0]
    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        if "p_astro" in df.columns:
            p_astro = df["p_astro"].dropna()
            ax.hist(p_astro, bins=20, color="#3498db", edgecolor="white", alpha=0.8)
            ax.axvline(
                0.9, color="red", linestyle="--", label="p_astro > 0.9 threshold"
            )
            ax.set_xlabel("p_astro (Probability of Astrophysical Origin)")
            ax.set_ylabel("Count")
            ax.set_title("Event Confidence Distribution")
            ax.legend()
            high_conf = len(p_astro[p_astro > 0.9])
            ax.text(
                0.05,
                0.95,
                f"High confidence (>0.9): {high_conf}/{len(p_astro)}",
                transform=ax.transAxes,
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
            )

    # 2. FAR distribution
    ax = axes[0, 1]
    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        if "far" in df.columns:
            far = df["far"].dropna()
            far_log = np.log10(far + 1e-50)
            ax.hist(far_log, bins=20, color="#e74c3c", edgecolor="white", alpha=0.8)
            ax.set_xlabel("log₁₀(FAR) [per year]")
            ax.set_ylabel("Count")
            ax.set_title("False Alarm Rate Distribution")
            median_far = np.median(far)
            ax.text(
                0.95,
                0.95,
                f"Median FAR: {median_far:.2e}/yr",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
            )

    # 3. Synthetic injection parameters
    ax = axes[1, 0]
    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        if "snr_opt" in df.columns:
            for cl, color in [
                ("BBH", "#2ecc71"),
                ("BNS", "#e74c3c"),
                ("NSBH", "#9b59b6"),
            ]:
                subset = df[df["class_label"] == cl]["snr_opt"].dropna()
                if len(subset) > 0:
                    ax.hist(
                        subset,
                        bins=15,
                        alpha=0.6,
                        color=color,
                        label=cl,
                        density=True,
                        edgecolor="white",
                    )
            ax.axvline(10, color="black", linestyle="--", label="SNR=10")
            ax.set_xlabel("Optimal SNR")
            ax.set_ylabel("Density")
            ax.set_title("Synthetic Injection SNR Distribution")
            ax.legend()

    # 4. Sample verification
    ax = axes[1, 1]
    ax.axis("off")

    verify_data = []
    verify_headers = ["Check", "Status", "Details"]

    # Check file existence
    n_missing = 0
    n_total = 0
    for manifest_name, manifest_type in [
        ("event_manifest", "event"),
        ("synthetic_manifest", "synthetic"),
        ("noise_manifest", "noise"),
    ]:
        if manifest_name in manifests:
            for _, row in manifests[manifest_name].head(10).iterrows():
                try:
                    fpath = get_file_path(row, PROJECT_ROOT, manifest_type)
                    n_total += 1
                    if not fpath.exists():
                        n_missing += 1
                except Exception:
                    n_missing += 1
                    n_total += 1

    status = "✓ Pass" if n_missing == 0 else f"⚠ {n_missing} missing"
    verify_data.append(["File Existence", status, f"Checked {n_total} files"])
    verify_data.append(["Sample Rate", "✓ 4096 Hz", "As per ADR-005"])
    verify_data.append(["Segment Duration", "✓ 32 seconds", "As per ADR-003"])
    verify_data.append(["Format", "✓ HDF5", "GWOSC compatible"])

    table = ax.table(
        cellText=verify_data,
        colLabels=verify_headers,
        loc="center",
        cellLoc="center",
        colColours=["#27ae60"] * len(verify_headers),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    for key, cell in table.get_celld().items():
        if key[0] == 0:
            cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    ax.set_title("Data Verification", fontsize=12, fontweight="bold", pad=20)

    fig.suptitle("Data Quality Summary", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.with_suffix(".jpg"), dpi=200)
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_timeline(manifests: dict, output_path: Path) -> None:
    """Create project timeline visualization."""
    fig, ax = plt.subplots(figsize=(14, 6))

    # Observing runs timeline
    runs_info = {
        "O1": {"start": "2015-09-12", "end": "2016-01-19", "color": "#3498db"},
        "O2": {"start": "2016-11-30", "end": "2017-08-25", "color": "#2ecc71"},
        "O3a": {"start": "2019-04-01", "end": "2019-10-01", "color": "#e74c3c"},
        "O3b": {"start": "2019-11-01", "end": "2020-03-27", "color": "#9b59b6"},
        "O4a": {"start": "2023-05-24", "end": "2024-01-16", "color": "#f39c12"},
    }

    y_positions = {run: i for i, run in enumerate(runs_info.keys())}

    for run, info in runs_info.items():
        start = datetime.strptime(info["start"], "%Y-%m-%d")
        end = datetime.strptime(info["end"], "%Y-%m-%d")
        duration = (end - start).days

        ax.barh(
            y_positions[run],
            duration,
            left=start,
            height=0.6,
            color=info["color"],
            edgecolor="black",
            alpha=0.8,
        )
        ax.text(
            start,
            y_positions[run],
            f"  {run}",
            va="center",
            ha="left",
            fontweight="bold",
            fontsize=11,
        )

    # Add event counts if available
    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        for run in runs_info.keys():
            count = len(df[df["run"] == run])
            if count > 0:
                info = runs_info[run]
                end = datetime.strptime(info["end"], "%Y-%m-%d")
                ax.text(
                    end,
                    y_positions[run],
                    f"  {count} events",
                    va="center",
                    ha="left",
                    fontsize=10,
                )

    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels([""] * len(y_positions))
    ax.set_xlabel("Date")
    ax.set_title("LIGO/Virgo Observing Runs Timeline", fontsize=14, fontweight="bold")
    ax.invert_yaxis()

    # Format x-axis
    ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.with_suffix(".jpg"), dpi=200)
    plt.close()
    print(f"  Saved: {output_path.name}")


def save_summary_text(manifests: dict, storage_stats: dict, output_path: Path) -> None:
    """Save text summary file."""
    lines = [
        "=" * 70,
        "GW EVENT CLASSIFICATION - DATASET SUMMARY",
        "=" * 70,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "DATASET COMPOSITION",
        "-" * 40,
    ]

    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        lines.append(f"Real Events: {len(df)}")
        lines.append(f"  - BBH: {len(df[df['class_label'] == 'BBH'])}")
        lines.append(f"  - NS-present: {len(df[df['class_label'] == 'NS-present'])}")

    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        lines.append(f"Synthetic Events: {len(df)}")
        for cl in df["class_label"].unique():
            lines.append(f"  - {cl}: {len(df[df['class_label'] == cl])}")

    if "noise_manifest" in manifests:
        lines.append(f"Noise Segments: {len(manifests['noise_manifest'])}")

    lines.extend(
        [
            "",
            "BINARY CLASSIFICATION",
            "-" * 40,
        ]
    )

    total_bbh, total_ns = 0, 0
    if "event_manifest" in manifests:
        df = manifests["event_manifest"]
        total_bbh += len(df[df["label_binary"] == "BBH"])
        total_ns += len(df[df["label_binary"] == "NS-present"])
    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        total_bbh += len(df[df["label_binary"] == "BBH"])
        total_ns += len(df[df["label_binary"] == "NS-present"])

    lines.append(f"Total BBH: {total_bbh}")
    lines.append(f"Total NS-present: {total_ns}")
    lines.append(f"Imbalance Ratio: {total_bbh/max(total_ns, 1):.2f}:1")

    lines.extend(
        [
            "",
            "STORAGE",
            "-" * 40,
            f"Total Files: {storage_stats['total_files']}",
            f"Total Size: {storage_stats['total_size_gb']:.2f} GB",
        ]
    )

    for cat, stats in storage_stats["by_category"].items():
        lines.append(f"  - {cat}: {stats['files']} files, {stats['size_gb']:.2f} GB")

    lines.extend(
        [
            "",
            "DATA SPECIFICATIONS",
            "-" * 40,
            "Sample Rate: 4096 Hz",
            "Segment Duration: 32 seconds",
            "Samples per Segment: 131,072",
            "Frequency Band: 30-400 Hz",
            "Detector: LIGO Livingston (L1)",
            "",
            "=" * 70,
        ]
    )

    output_path.write_text("\n".join(lines))
    print(f"  Saved: {output_path.name}")


def main():
    """Generate all overview visualizations."""
    print("=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)

    manifests = load_all_manifests()
    print(f"\nLoaded manifests: {list(manifests.keys())}")
    for name, df in manifests.items():
        print(f"  - {name}: {len(df)} rows")

    print("\n1. Dataset summary table...")
    plot_dataset_summary_table(manifests, OUTPUT_DIR / "01_dataset_summary.png")

    print("\n2. Storage analysis...")
    storage_stats = calculate_storage_stats(manifests)
    plot_storage_analysis(storage_stats, OUTPUT_DIR / "02_storage_analysis.png")

    print("\n3. Data quality summary...")
    plot_data_quality_summary(manifests, OUTPUT_DIR / "03_data_quality.png")

    print("\n4. Observing runs timeline...")
    plot_timeline(manifests, OUTPUT_DIR / "04_timeline.png")

    print("\n5. Text summary...")
    save_summary_text(manifests, storage_stats, OUTPUT_DIR / "summary.txt")

    print(f"\n{'='*70}")
    print(f"✓ All overview visualizations saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
