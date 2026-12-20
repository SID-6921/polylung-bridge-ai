# Exhibit D: PVC and PE weathering mitigation plan

From Exhibit B: PVC recall drops from near-complete to 0.333 under weathering
(6 of 9 true PVC samples misclassified). PE recall drops to 0.612, mostly
confused with oxidized or rubber-like spectra. This plan covers both. It is a
plan to run once Dr. Ram's data exists, not a result yet.

## PVC: chlorine-band feature, checked against EDS

PVC is the one polymer in the panel with an independent chemical signal SEM's
own EDS detector can confirm (chlorine). Proposed fix: add a dedicated
feature built from the chlorine-sensitive C-Cl spectral region, instead of
relying on whole-spectrum pattern matching, which weathering disrupts more
broadly. Validate this feature against the EDS chlorine reading on the same
particle, not against the spectral label alone, so the fix has an independent
check.

## PE: weathering-augmented training data

PE's recall drop is spread across several confusions (oxidized and
rubber-like spectra), not one dominant failure mode. Proposed fix:
augment PE training spectra with synthetic weathering effects (baseline
drift, carbonyl-band growth from oxidation) rather than relying only on
fresh laboratory spectra, so the model sees weathering-like variation during
training instead of only at test time.

## Sequencing

Both fixes need real paired data to validate. Plan and code can be written
now; running them is gated on Dr. Ram's particles, per the Dec 26/29 split
Kolliputi already set.
