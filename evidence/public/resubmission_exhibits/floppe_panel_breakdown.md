# Exhibit B: FLOPP-e panel-only breakdown

The spectral classifier's reported FLOPP-e macro F1 (0.44) averages over all 14
FLOPP classes. Ten of those classes are outside Aim 1's four-polymer panel, and
most have near-zero sample support in FLOPP-e. That drags the 14-class average
down. Restricted to the panel Aim 1 actually targets, the result looks different.

## Per-class result, PE / PP / PS / PVC only

| Polymer | Support (n) | Recall | Precision | F1 |
|---|---|---|---|---|
| PE | 49 | 0.612 | 1.000 | 0.759 |
| PP | 66 | 0.742 | 1.000 | 0.852 |
| PS | 12 | 0.833 | 0.526 | 0.645 |
| PVC | 9 | 0.333 | 1.000 | 0.500 |

**Panel macro F1: 0.69** (recomputed directly from the raw confusion matrix in
`evidence/public/spectral_polymer/spectral_classifier_metrics.json`, not from the
reported 14-class summary number).

Note for the grant text: the 14-class macro F1 of 0.44 is a near-empty-class
averaging artifact, not a measure of how well the model separates the four
polymers that matter for this project. The panel-restricted number, 0.69, is the
correct comparison to Aim 1's Technical Go threshold (macro F1 >= 0.70 on the
SEM/µFTIR benchmark). It is not itself that benchmark result; it is the
spectral-modality result on fresh vs. weathered samples, included here because it
motivates Aim 1's own source-stratified Go/No-Go evaluation.

## The real residual problem: PVC

PVC recall drops from near-complete identification on fresh spectra to 0.333 on
weathered spectra. Six of nine true PVC samples are misclassified once weathered.
This matters directly for Aim 1, since PVC is the one polymer in the panel that
SEM's own EDS detector can confirm independently (chlorine signal); if chlorine
detection also degrades with weathering, that needs testing, not assuming.

Proposed fix, to run once paired data exists: a dedicated chlorine-band feature
for PVC, checked against the EDS chlorine signal directly, rather than relying on
whole-spectrum pattern matching that weathering disrupts. See
`pvc_pe_weathering_mitigation.md` in this folder for the full plan.
