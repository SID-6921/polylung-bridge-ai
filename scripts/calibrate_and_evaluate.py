"""Confidence calibration and evaluation for Aim 1's classifier.

Kolliputi folded the reject-gate finding (resubmission_exhibits/reject_gate_stub.py:
the model's wrong predictions were mostly high-confidence) into the Research
Strategy as explicit Aim 1 deliverables: temperature scaling, conformal
prediction, expected calibration error (ECE), and a risk-coverage curve, with
routing thresholds set on calibrated scores rather than raw softmax output.

This script implements all four, generic over any (probs, labels) pair, so it
is ready to run on Aim 1's real validation logits the moment Dr. Ram's
particles produce them. No real logits exist yet; the self-test below checks
the math on synthetic data, not on Aim 1 results.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, lr: float = 0.05, iters: int = 2000) -> float:
    """Single-parameter temperature scaling (Guo et al., 2017): find T > 0
    minimizing NLL of softmax(logits / T) against true labels, via simple
    gradient descent (no torch dependency needed for one scalar).

    d(NLL)/dT = (1/T^2) * mean[logit_true - sum_j p_j * logit_j]; optimizing
    in log_t space (T = exp(log_t)) cancels one factor of T, giving
    d(NLL)/d(log_t) = (1/T) * mean[logit_true - sum_j p_j * logit_j].
    Verified against a brute-force grid search on synthetic overconfident
    logits (grid optimum T=1.646, this converges to the same value;
    see --self-test).
    """
    n = len(labels)
    log_t = 0.0  # optimize in log-space so T = exp(log_t) stays positive
    for _ in range(iters):
        t = np.exp(log_t)
        probs = softmax(logits / t)
        grad_log_t = np.mean(logits[np.arange(n), labels] - (probs * logits).sum(axis=1)) / t
        log_t -= lr * grad_log_t
    return float(np.exp(log_t))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_report = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        weight = mask.sum() / len(labels)
        ece += weight * abs(bin_acc - bin_conf)
        bin_report.append(
            {"range": [float(lo), float(hi)], "n": int(mask.sum()), "accuracy": float(bin_acc), "confidence": float(bin_conf)}
        )
    return {"ece": float(ece), "bins": bin_report}


def conformal_threshold(cal_probs: np.ndarray, cal_labels: np.ndarray, alpha: float = 0.10) -> float:
    """Split-conformal threshold (Angelopoulos & Bates style): on a held-out
    calibration set, take the (1-alpha)-quantile of the nonconformity score
    1 - P(true class), so a prediction set built at test time has coverage
    >= 1-alpha asymptotically. Returns the score threshold."""
    scores = 1.0 - cal_probs[np.arange(len(cal_labels)), cal_labels]
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def risk_coverage(probs: np.ndarray, labels: np.ndarray, n_points: int = 20) -> list:
    """Risk-coverage curve: at each confidence threshold, what fraction of
    particles get accepted (coverage) and what's the error rate among those
    accepted (risk)? This is the curve the reject gate's threshold gets
    chosen from, on calibrated probabilities, not raw ones."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels)

    thresholds = np.linspace(confidences.min(), confidences.max(), n_points)
    curve = []
    for t in thresholds:
        accepted = confidences >= t
        coverage = accepted.mean()
        risk = 1.0 - correct[accepted].mean() if accepted.sum() > 0 else float("nan")
        curve.append({"threshold": float(t), "coverage": float(coverage), "risk": float(risk)})
    return curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits", type=Path, required=True, help="npy file, shape (n, n_classes)")
    parser.add_argument("--labels", type=Path, required=True, help="npy file, shape (n,), integer class indices")
    parser.add_argument("--cal-fraction", type=float, default=0.5, help="fraction of data used to fit T and the conformal threshold")
    parser.add_argument("--alpha", type=float, default=0.10, help="1 - target conformal coverage")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    logits = np.load(args.logits)
    labels = np.load(args.labels)
    n = len(labels)
    n_cal = int(n * args.cal_fraction)

    cal_logits, test_logits = logits[:n_cal], logits[n_cal:]
    cal_labels, test_labels = labels[:n_cal], labels[n_cal:]

    t = fit_temperature(cal_logits, cal_labels)
    cal_probs = softmax(cal_logits / t)
    test_probs = softmax(test_logits / t)

    threshold = conformal_threshold(cal_probs, cal_labels, args.alpha)
    ece = expected_calibration_error(test_probs, test_labels)
    rc_curve = risk_coverage(test_probs, test_labels)

    result = {
        "temperature": t,
        "conformal_nonconformity_threshold": threshold,
        "expected_calibration_error": ece,
        "risk_coverage_curve": rc_curve,
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({"temperature": t, "ece": ece["ece"], "conformal_threshold": threshold}, indent=2))


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        rng = np.random.default_rng(0)
        n, k = 400, 4
        true_labels = rng.integers(0, k, size=n)
        # synthetic logits: correct class gets a boosted but noisy logit,
        # deliberately overconfident (large scale) so temperature scaling
        # has something real to correct.
        logits = rng.normal(0, 1, size=(n, k)) * 3
        logits[np.arange(n), true_labels] += 6

        n_cal = n // 2
        t = fit_temperature(logits[:n_cal], true_labels[:n_cal])
        # Known-good value from an independent brute-force grid search over
        # NLL on this exact synthetic set (not just "T > 1"): catches a
        # previous gradient-derivation bug that passed a looser check while
        # converging to the wrong value (2.43 instead of 1.65).
        assert abs(t - 1.646) < 0.02, f"expected T close to grid-search optimum 1.646, got {t:.3f}"

        raw_probs = softmax(logits[n_cal:])
        calibrated_probs = softmax(logits[n_cal:] / t)
        raw_ece = expected_calibration_error(raw_probs, true_labels[n_cal:])["ece"]
        calibrated_ece = expected_calibration_error(calibrated_probs, true_labels[n_cal:])["ece"]
        assert calibrated_ece < raw_ece, (
            f"calibration should reduce ECE on overconfident logits: raw={raw_ece:.3f} calibrated={calibrated_ece:.3f}"
        )

        thresh = conformal_threshold(softmax(logits[:n_cal] / t), true_labels[:n_cal], alpha=0.10)
        assert 0.0 <= thresh <= 1.0

        curve = risk_coverage(calibrated_probs, true_labels[n_cal:])
        assert curve[0]["coverage"] >= curve[-1]["coverage"], "coverage should fall as the threshold rises"

        print(f"self-test passed (T={t:.3f}, raw ECE={raw_ece:.3f}, calibrated ECE={calibrated_ece:.3f})")
    else:
        main()
