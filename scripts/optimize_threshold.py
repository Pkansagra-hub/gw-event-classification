#!/usr/bin/env python3
"""
Threshold Optimization for Automated Classifier.

Find optimal threshold that balances precision and recall for automated alerts.
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_results(results_path: str) -> pd.DataFrame:
    """Load evaluation results."""
    return pd.read_csv(results_path)


def analyze_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze metrics at different thresholds."""
    y_true = df["true_label"].values
    y_prob = df["pred_prob"].values

    thresholds = np.arange(0.5, 1.0, 0.01)
    results = []

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)

        # Metrics
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )
        accuracy = (tp + tn) / len(y_true)

        results.append(
            {
                "threshold": thresh,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": accuracy,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "false_alarm_rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
            }
        )

    return pd.DataFrame(results)


def find_optimal_thresholds(metrics_df: pd.DataFrame) -> dict:
    """Find optimal thresholds for different criteria."""

    # 1. Best F1 score
    best_f1_idx = metrics_df["f1"].idxmax()
    best_f1 = metrics_df.loc[best_f1_idx]

    # 2. Best F1 with minimum recall constraint (>=75%)
    valid_recall = metrics_df[metrics_df["recall"] >= 0.75]
    if len(valid_recall) > 0:
        best_f1_75_idx = valid_recall["f1"].idxmax()
        best_f1_75 = metrics_df.loc[best_f1_75_idx]
    else:
        best_f1_75 = None

    # 3. Precision >= 50% (reduce false alarms)
    valid_precision = metrics_df[metrics_df["precision"] >= 0.50]
    if len(valid_precision) > 0:
        # Get highest recall while maintaining precision
        best_prec50_idx = valid_precision["recall"].idxmax()
        best_prec50 = metrics_df.loc[best_prec50_idx]
    else:
        best_prec50 = None

    # 4. Precision >= 75% (minimal false alarms)
    valid_precision_75 = metrics_df[metrics_df["precision"] >= 0.75]
    if len(valid_precision_75) > 0:
        best_prec75_idx = valid_precision_75["recall"].idxmax()
        best_prec75 = metrics_df.loc[best_prec75_idx]
    else:
        best_prec75 = None

    # 5. Best accuracy
    best_acc_idx = metrics_df["accuracy"].idxmax()
    best_acc = metrics_df.loc[best_acc_idx]

    return {
        "best_f1": best_f1,
        "best_f1_recall75": best_f1_75,
        "precision_50": best_prec50,
        "precision_75": best_prec75,
        "best_accuracy": best_acc,
    }


def plot_threshold_analysis(df: pd.DataFrame, metrics_df: pd.DataFrame, optimal: dict):
    """Create visualization of threshold analysis."""
    # Filter out NaN values
    df_clean = df.dropna(subset=["pred_prob", "true_label"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    y_true = df_clean["true_label"].values
    y_prob = df_clean["pred_prob"].values

    # 1. Precision-Recall vs Threshold
    ax1 = axes[0, 0]
    ax1.plot(
        metrics_df["threshold"],
        metrics_df["precision"],
        "b-",
        linewidth=2,
        label="Precision",
    )
    ax1.plot(
        metrics_df["threshold"], metrics_df["recall"], "r-", linewidth=2, label="Recall"
    )
    ax1.plot(
        metrics_df["threshold"], metrics_df["f1"], "g--", linewidth=2, label="F1 Score"
    )

    # Mark optimal points
    if optimal["best_f1"] is not None:
        ax1.axvline(
            optimal["best_f1"]["threshold"],
            color="g",
            linestyle=":",
            alpha=0.7,
            label=f'Best F1 (θ={optimal["best_f1"]["threshold"]:.2f})',
        )
    if optimal["precision_50"] is not None:
        ax1.axvline(
            optimal["precision_50"]["threshold"],
            color="orange",
            linestyle=":",
            alpha=0.7,
            label=f'P≥50% (θ={optimal["precision_50"]["threshold"]:.2f})',
        )

    ax1.set_xlabel("Threshold", fontsize=12)
    ax1.set_ylabel("Score", fontsize=12)
    ax1.set_title("Precision, Recall, F1 vs Threshold", fontsize=14)
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0.5, 1.0)

    # 2. ROC Curve
    ax2 = axes[0, 1]
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, "b-", linewidth=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax2.set_xlabel("False Positive Rate", fontsize=12)
    ax2.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax2.set_title("ROC Curve", fontsize=14)
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)

    # 3. Precision-Recall Curve
    ax3 = axes[1, 0]
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    ax3.plot(
        recall, precision, "b-", linewidth=2, label=f"PR Curve (AUC = {pr_auc:.3f})"
    )
    ax3.set_xlabel("Recall", fontsize=12)
    ax3.set_ylabel("Precision", fontsize=12)
    ax3.set_title("Precision-Recall Curve", fontsize=14)
    ax3.legend(loc="best")
    ax3.grid(True, alpha=0.3)

    # 4. Confusion at different thresholds
    ax4 = axes[1, 1]
    ax4.bar(
        range(len(metrics_df)),
        metrics_df["fp"],
        label="False Positives",
        alpha=0.7,
        color="red",
    )
    ax4.bar(
        range(len(metrics_df)),
        metrics_df["fn"],
        bottom=metrics_df["fp"],
        label="False Negatives",
        alpha=0.7,
        color="orange",
    )

    # X-axis labels (every 10th threshold)
    tick_positions = range(0, len(metrics_df), 5)
    tick_labels = [f"{metrics_df.iloc[i]['threshold']:.2f}" for i in tick_positions]
    ax4.set_xticks(tick_positions)
    ax4.set_xticklabels(tick_labels, rotation=45)
    ax4.set_xlabel("Threshold", fontsize=12)
    ax4.set_ylabel("Count", fontsize=12)
    ax4.set_title("Classification Errors vs Threshold", fontsize=14)
    ax4.legend(loc="best")
    ax4.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    # Save
    output_path = OUTPUT_DIR / "threshold_optimization.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved plot to {output_path}")
    plt.close()


def plot_probability_distribution(df: pd.DataFrame):
    """Plot probability distribution by class."""
    # Filter out NaN values
    df_clean = df.dropna(subset=["pred_prob", "true_class"])

    fig, ax = plt.subplots(figsize=(10, 6))

    bbh_probs = df_clean[df_clean["true_class"] == "BBH"]["pred_prob"]
    ns_probs = df_clean[df_clean["true_class"] == "NS-present"]["pred_prob"]

    bins = np.linspace(0, 1, 50)
    ax.hist(
        bbh_probs, bins=bins, alpha=0.6, label=f"BBH (n={len(bbh_probs)})", color="blue"
    )
    ax.hist(
        ns_probs,
        bins=bins,
        alpha=0.6,
        label=f"NS-present (n={len(ns_probs)})",
        color="red",
    )

    ax.axvline(0.5, color="gray", linestyle="--", label="Default threshold (0.5)")
    ax.axvline(
        0.95, color="green", linestyle="--", label="High precision threshold (0.95)"
    )
    ax.axvline(0.97, color="orange", linestyle="--", label="Very high precision (0.97)")

    ax.set_xlabel("P(NS-present)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Predicted Probability Distribution by True Class", fontsize=14)
    ax.legend(loc="upper center")
    ax.grid(True, alpha=0.3)

    output_path = OUTPUT_DIR / "probability_distribution.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved plot to {output_path}")
    plt.close()


def print_optimal_summary(optimal: dict, metrics_df: pd.DataFrame):
    """Print summary of optimal thresholds."""
    print("\n" + "=" * 80)
    print("THRESHOLD OPTIMIZATION FOR AUTOMATED CLASSIFIER")
    print("=" * 80)

    print("\n📊 OPERATING POINT OPTIONS:")
    print("-" * 80)

    options = [
        ("Best F1 Score", optimal["best_f1"]),
        ("Best F1 (Recall ≥ 75%)", optimal["best_f1_recall75"]),
        ("Precision ≥ 50%", optimal["precision_50"]),
        ("Precision ≥ 75%", optimal["precision_75"]),
        ("Best Accuracy", optimal["best_accuracy"]),
    ]

    print(
        f"{'Option':<25} {'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'FP':>5} {'FN':>5}"
    )
    print("-" * 80)

    for name, opt in options:
        if opt is not None:
            print(
                f"{name:<25} {opt['threshold']:>10.2f} {opt['precision']:>10.1%} {opt['recall']:>10.1%} {opt['f1']:>10.3f} {int(opt['fp']):>5} {int(opt['fn']):>5}"
            )
        else:
            print(f"{name:<25} {'N/A':>10}")

    print("\n" + "=" * 80)
    print("RECOMMENDED OPERATING POINTS:")
    print("=" * 80)

    # Recommendation based on use case
    if optimal["precision_75"] is not None:
        rec = optimal["precision_75"]
        print(
            f"""
🎯 AUTOMATED ALERT SYSTEM (Precision ≥ 75%):
   Threshold: {rec['threshold']:.2f}
   - Precision: {rec['precision']:.1%} (≤25% false alarm rate)
   - Recall: {rec['recall']:.1%}
   - F1 Score: {rec['f1']:.3f}
   - False Positives: {int(rec['fp'])} BBH misclassified as NS
   - False Negatives: {int(rec['fn'])} NS events missed
"""
        )

    if optimal["precision_50"] is not None:
        rec = optimal["precision_50"]
        print(
            f"""
⚖️  BALANCED CLASSIFIER (Precision ≥ 50%):
   Threshold: {rec['threshold']:.2f}
   - Precision: {rec['precision']:.1%} (≤50% false alarm rate)
   - Recall: {rec['recall']:.1%}
   - F1 Score: {rec['f1']:.3f}
   - False Positives: {int(rec['fp'])} BBH misclassified as NS
   - False Negatives: {int(rec['fn'])} NS events missed
"""
        )

    if optimal["best_f1"] is not None:
        rec = optimal["best_f1"]
        print(
            f"""
📈 BEST F1 SCORE:
   Threshold: {rec['threshold']:.2f}
   - Precision: {rec['precision']:.1%}
   - Recall: {rec['recall']:.1%}
   - F1 Score: {rec['f1']:.3f}
   - False Positives: {int(rec['fp'])}
   - False Negatives: {int(rec['fn'])}
"""
        )


def analyze_misclassifications(df: pd.DataFrame, threshold: float):
    """Analyze which events are affected at a given threshold."""
    print(f"\n{'=' * 80}")
    print(f"CLASSIFICATION AT THRESHOLD = {threshold:.2f}")
    print("=" * 80)

    y_pred = (df["pred_prob"] >= threshold).astype(int)

    # True NS events
    ns_events = df[df["true_class"] == "NS-present"].copy()
    ns_events["predicted"] = y_pred[ns_events.index]

    print(f"\n🔬 NS-PRESENT EVENTS ({len(ns_events)} total):")
    print("-" * 60)
    for _, row in ns_events.sort_values("pred_prob", ascending=False).iterrows():
        status = "✅ DETECTED" if row["pred_prob"] >= threshold else "❌ MISSED"
        print(
            f"  {status} {row['event_name']:20s} | M_chirp={row['chirp_mass']:5.2f} | P(NS)={row['pred_prob']:.3f}"
        )

    detected = (ns_events["pred_prob"] >= threshold).sum()
    missed = len(ns_events) - detected
    print(f"\n  Summary: {detected}/{len(ns_events)} detected, {missed} missed")

    # False alarms (BBH predicted as NS)
    bbh_events = df[df["true_class"] == "BBH"].copy()
    false_alarms = bbh_events[bbh_events["pred_prob"] >= threshold]

    print(f"\n⚠️  FALSE ALARMS (BBH → NS): {len(false_alarms)}")
    if len(false_alarms) > 0 and len(false_alarms) <= 10:
        print("-" * 60)
        for _, row in false_alarms.sort_values("pred_prob", ascending=False).iterrows():
            print(
                f"  {row['event_name']:20s} | M_chirp={row['chirp_mass']:5.2f} | P(NS)={row['pred_prob']:.3f}"
            )


def main(args):
    """Main analysis function."""
    # Load results
    results_path = Path(args.results_path)
    if not results_path.exists():
        logger.error(f"Results file not found: {results_path}")
        return

    df = load_results(results_path)
    logger.info(f"Loaded {len(df)} events from {results_path}")

    # Analyze thresholds
    metrics_df = analyze_thresholds(df)

    # Find optimal points
    optimal = find_optimal_thresholds(metrics_df)

    # Print summary
    print_optimal_summary(optimal, metrics_df)

    # Create plots
    plot_threshold_analysis(df, metrics_df, optimal)
    plot_probability_distribution(df)

    # Analyze specific thresholds
    if args.threshold:
        analyze_misclassifications(df, args.threshold)
    else:
        # Show analysis for recommended threshold
        if optimal["precision_75"] is not None:
            analyze_misclassifications(df, optimal["precision_75"]["threshold"])
        elif optimal["precision_50"] is not None:
            analyze_misclassifications(df, optimal["precision_50"]["threshold"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize classification threshold")
    parser.add_argument(
        "--results-path",
        type=str,
        default="outputs/phase2_hybrid_20260103_180051/real_event_results.csv",
        help="Path to evaluation results CSV",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Specific threshold to analyze",
    )
    args = parser.parse_args()
    main(args)
