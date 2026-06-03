"""
ROC Analysis on Wisconsin Breast Cancer (Real Data)
==============================================================
Applies the verified Stage 1 ROC + bootstrap CI tool to a real
clinical classification problem: the Wisconsin Diagnostic Breast
Cancer dataset (WDBC), and statistically compares two classifiers
on the same test set.

What it does:
  1. Loads the WDBC dataset (built into scikit-learn)
  2. Trains two classifiers (Logistic Regression, Random Forest)
  3. Computes ROC, AUC, and bootstrap CI for each
  4. Runs a paired bootstrap test to compare the two models
  5. Plots both ROC curves with their CI bands on one figure

The same functions used here can be applied to any classifier's
predictions: y_true (ground truth) and y_scores (probabilities).

Author: Usama Khan
"""

import argparse
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets         import load_breast_cancer
from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import roc_curve, roc_auc_score

# Reuse the verified Stage 1 functions
from roc_bootstrap import bootstrap_auc_ci

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1 — Load and split the Wisconsin Breast Cancer dataset
# ---------------------------------------------------------------------------

def load_wisconsin_data(test_size: float = 0.30, seed: int = 42):
    """
    Load the Wisconsin Diagnostic Breast Cancer (WDBC) dataset from
    scikit-learn and split into train / test sets.

    The dataset contains 569 samples and 30 features computed from
    digitized images of fine needle aspirate (FNA) of breast masses.
    Each sample is labelled malignant (0) or benign (1) by histology.

    For ROC analysis we treat the MALIGNANT class as positive, so
    labels are flipped: 1 = malignant, 0 = benign.
    """
    data = load_breast_cancer()
    X    = data.data
    y    = 1 - data.target          # flip so malignant = 1

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    logger.info(
        f"WDBC loaded: {len(y)} samples, {X.shape[1]} features. "
        f"Train: {len(y_tr)}, Test: {len(y_te)}. "
        f"Malignant in test: {int(y_te.sum())}/{len(y_te)}"
    )
    return X_tr, X_te, y_tr, y_te


# ---------------------------------------------------------------------------
# Step 2 — Train classifiers and get probabilities
# ---------------------------------------------------------------------------

def train_and_predict(X_tr, X_te, y_tr, seed: int = 42) -> dict:
    """
    Train two classifiers and return their predicted probabilities
    for the malignant class on the test set.

    Returns:
        {model_name: y_scores}
    """
    # Standardize features (helps Logistic Regression)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_te_s = scaler.transform(X_te)

    results = {}

    # Model 1: Logistic Regression
    lr = LogisticRegression(max_iter=2000, random_state=seed).fit(X_tr_s, y_tr)
    results["Logistic Regression"] = lr.predict_proba(X_te_s)[:, 1]
    logger.info("Trained Logistic Regression")

    # Model 2: Random Forest (no scaling needed)
    rf = RandomForestClassifier(
        n_estimators=200, random_state=seed, n_jobs=-1
    ).fit(X_tr, y_tr)
    results["Random Forest"] = rf.predict_proba(X_te)[:, 1]
    logger.info("Trained Random Forest")

    return results


# ---------------------------------------------------------------------------
# Step 3 — Paired bootstrap test for model comparison
# ---------------------------------------------------------------------------

def paired_bootstrap_test(y_true:    np.ndarray,
                          scores_a:  np.ndarray,
                          scores_b:  np.ndarray,
                          n_boot:    int   = 1000,
                          seed:      int   = 42) -> dict:
    """
    Compare two classifiers on the SAME test set using paired bootstrap.

    Why paired: both models see the same patients, so the resampling
    must use the SAME indices for both models in every iteration.
    This controls for patient-level variability and gives a much more
    powerful test than comparing independent resamples.

    For each bootstrap iteration we compute:
        d = AUC_A - AUC_B

    The 95% CI of d is the bootstrap distribution's 2.5th / 97.5th
    percentiles. If the CI excludes 0, the two models differ
    significantly at p < 0.05.

    Returns a dict with the observed difference, CI bounds, and the
    two-sided p-value.
    """
    rng       = np.random.default_rng(seed)
    n         = len(y_true)
    diffs     = []

    auc_a_obs = roc_auc_score(y_true, scores_a)
    auc_b_obs = roc_auc_score(y_true, scores_b)
    obs_diff  = auc_a_obs - auc_b_obs

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample_true = y_true[idx]
        if len(np.unique(sample_true)) < 2:
            continue
        a = roc_auc_score(sample_true, scores_a[idx])
        b = roc_auc_score(sample_true, scores_b[idx])
        diffs.append(a - b)

    diffs = np.array(diffs)

    lower = float(np.percentile(diffs,  2.5))
    upper = float(np.percentile(diffs, 97.5))

    # Two-sided p-value: fraction of bootstrap diffs on the wrong side of 0
    if obs_diff >= 0:
        p_value = 2.0 * np.mean(diffs <= 0)
    else:
        p_value = 2.0 * np.mean(diffs >= 0)
    p_value = float(min(p_value, 1.0))

    return {
        "obs_diff": float(obs_diff),
        "lower":    lower,
        "upper":    upper,
        "p_value":  p_value,
    }


# ---------------------------------------------------------------------------
# Step 4 — Plot two ROC curves with CI bands
# ---------------------------------------------------------------------------

def plot_two_rocs(y_true: np.ndarray,
                  predictions: dict,
                  aucs: dict,
                  cis: dict,
                  output_path: str,
                  n_boot_curves: int = 200,
                  seed: int = 42) -> None:
    """
    Plot two ROC curves with their bootstrap CI bands on the same figure.
    """
    rng       = np.random.default_rng(seed)
    n         = len(y_true)
    mean_fpr  = np.linspace(0, 1, 100)
    colors    = {"Logistic Regression": "#1f77b4", "Random Forest": "#d62728"}

    fig, ax = plt.subplots(figsize=(8, 8))

    for name, y_scores in predictions.items():
        # Bootstrap CI band for this model
        tpr_curves = []
        rng_local  = np.random.default_rng(seed)
        for _ in range(n_boot_curves):
            idx = rng_local.integers(0, n, size=n)
            if len(np.unique(y_true[idx])) < 2:
                continue
            fpr_b, tpr_b, _ = roc_curve(y_true[idx], y_scores[idx])
            interp_tpr      = np.interp(mean_fpr, fpr_b, tpr_b)
            interp_tpr[0]   = 0.0
            tpr_curves.append(interp_tpr)
        tpr_curves = np.array(tpr_curves)
        tpr_lower  = np.percentile(tpr_curves,  2.5, axis=0)
        tpr_upper  = np.percentile(tpr_curves, 97.5, axis=0)

        # Main ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        col         = colors.get(name, "gray")

        ax.plot(
            fpr, tpr, color=col, lw=2.5,
            label=(f"{name} (AUC = {aucs[name]:.3f}, "
                   f"95% CI [{cis[name]['lower']:.3f}, {cis[name]['upper']:.3f}])")
        )
        ax.fill_between(mean_fpr, tpr_lower, tpr_upper, color=col, alpha=0.15)

    # Diagonal reference
    ax.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--",
            label="Random (AUC = 0.500)")

    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)",       fontsize=11)
    ax.set_title("ROC Comparison on Wisconsin Breast Cancer (test set)",
                 fontsize=12)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Comparison plot saved -> {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="ROC + bootstrap CI + model comparison on Wisconsin Breast Cancer."
    )
    parser.add_argument("--test-size", type=float, default=0.30,
                        help="Fraction of data held out for testing")
    parser.add_argument("--n-boot",    type=int,   default=1000,
                        help="Number of bootstrap resamples")
    parser.add_argument("--output",    type=str,   default="./roc_wisconsin.png",
                        help="Output path for the ROC comparison plot")
    return parser.parse_args()


def main():
    args = parse_args()

    # Step 1: load and split
    X_tr, X_te, y_tr, y_te = load_wisconsin_data(test_size=args.test_size)

    # Step 2: train and predict
    predictions = train_and_predict(X_tr, X_te, y_tr)

    # Step 3: AUC + bootstrap CI per model
    aucs = {}
    cis  = {}
    for name, y_scores in predictions.items():
        aucs[name] = roc_auc_score(y_te, y_scores)
        cis[name]  = bootstrap_auc_ci(y_te, y_scores, n_boot=args.n_boot)
        logger.info(
            f"{name:<22} AUC = {aucs[name]:.4f} "
            f"[{cis[name]['lower']:.4f}, {cis[name]['upper']:.4f}]"
        )

    # Step 4: paired comparison
    names = list(predictions.keys())
    comp  = paired_bootstrap_test(
        y_te, predictions[names[0]], predictions[names[1]],
        n_boot=args.n_boot
    )

    # Step 5: plot
    plot_two_rocs(y_te, predictions, aucs, cis, args.output)

    # ---- Final summary ----
    print("\n" + "=" * 70)
    print("  ROC ANALYSIS — Wisconsin Breast Cancer (test set)")
    print("=" * 70)
    print(f"  Test set size      : {len(y_te)} patients "
          f"({int(y_te.sum())} malignant, {int((1-y_te).sum())} benign)")
    print()
    for name in names:
        print(f"  {name:<22} AUC = {aucs[name]:.4f}  "
              f"95% CI [{cis[name]['lower']:.4f}, {cis[name]['upper']:.4f}]")
    print()
    print("  PAIRED COMPARISON  (Logistic Regression vs Random Forest)")
    print("-" * 70)
    print(f"  Observed AUC diff  : {comp['obs_diff']:+.4f}")
    print(f"  95% CI of diff     : [{comp['lower']:+.4f}, {comp['upper']:+.4f}]")
    print(f"  Two-sided p-value  : {comp['p_value']:.4f}")
    verdict = "SIGNIFICANT" if comp['p_value'] < 0.05 else "NOT significant"
    print(f"  Verdict (p < 0.05) : {verdict}")
    print(f"  Plot saved         : {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()
