"""Out-of-panel rejection gate, stub for Aim 1.

Aim 1's classifier is scoped to four classes (PE, PP, PS, PVC). A four-way
classifier always outputs one of those four labels, even for a polymer outside
the panel. This stub adds a confidence-threshold check before the existing
low-confidence routing step (Figure 1 of the Research Strategy): a particle
gets routed to microFTIR confirmation if the classifier's top probability
falls below the threshold, on the idea that an unfamiliar polymer should
produce a less confident prediction than a familiar one.

Real calibration needs per-particle confidence scores from Aim 1's own
classifier on the n=120 paired benchmark, which does not exist yet. This file
stubs the mechanism and documents a known failure mode of the naive version,
checked against the one existing fine-tuned SEM model (UNICAMP n=14).
"""


def reject_gate(top_probability: float, threshold: float = 0.90) -> str:
    """Return 'ACCEPT' if the top class probability clears the threshold,
    else 'ROUTE_TO_FTIR'. threshold is a placeholder; real calibration needs
    Aim 1's own paired dataset, not a borrowed default.
    """
    return "ACCEPT" if top_probability >= threshold else "ROUTE_TO_FTIR"


# --- Known failure mode, demonstrated on existing data, not simulated ---
#
# Checked against every per-fold prediction from the UNICAMP n=14 fine-tuned
# Swin-T run (evidence/public/unicamp_classification/loocv_results.json):
# the model's WRONG predictions are mostly made with HIGH confidence
# (e.g. RC_MP_09: true PVC, predicted PE, confidence 0.9977), while its one
# CORRECT prediction has the LOWEST confidence in the set (RC_MP_60: 0.4446).
#
# A naive max-probability threshold, as implemented above, would accept
# nearly every wrong prediction here and potentially reject the one correct
# one. This does not mean the gate concept is wrong; it means a single
# softmax threshold, calibrated on this small and unrepresentative dataset,
# is not sufficient by itself. The real gate for Aim 1 needs calibration on
# the actual SEM/microFTIR benchmark (temperature scaling or an explicit
# out-of-panel calibration set), once that data exists.

if __name__ == "__main__":
    import json
    from pathlib import Path

    results_path = (
        Path(__file__).resolve().parents[1]
        / "unicamp_classification"
        / "loocv_results.json"
    )
    folds = json.loads(results_path.read_text())["loocv_full_n14"]["fold_results"]

    for threshold in (0.70, 0.90, 0.95):
        accepted_wrong = 0
        rejected_right = 0
        for r in folds:
            gate = reject_gate(r["confidence"], threshold)
            if gate == "ACCEPT" and not r["correct"]:
                accepted_wrong += 1
            if gate == "ROUTE_TO_FTIR" and r["correct"]:
                rejected_right += 1
        print(
            f"threshold={threshold:.2f}  "
            f"wrong predictions accepted={accepted_wrong}/13  "
            f"correct prediction rejected={rejected_right}/1"
        )
