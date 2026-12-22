# Exhibit A: UNICAMP n=14, five methods vs. baseline

Question tested: can SEM morphology identify plastic polymer chemistry? This is the
only dataset in the project with both SEM images and confirmed FTIR polymer labels.

Majority-class baseline (always predict PE): **42.9%** accuracy.

| Method | Accuracy | Macro F1 | Beats baseline? |
|---|---|---|---|
| SEM image, fine-tuned Swin-T | 7.1% | 0.057 | No |
| SEM image, frozen features + linear SVM | 0.0% | 0.000 | No |
| SEM image, frozen features + logistic regression | 7.1% | 0.027 | No |
| SEM image, classical GLCM texture + SVM | 28.6% | 0.227 | No |
| SEM image, classical GLCM texture + logistic regression | 28.6% | 0.094 | No |
| Fused SEM image + spectral PCA + SVM | 0.0% | 0.000 | No |
| Fused SEM image + spectral PCA + logistic regression | 7.1% | 0.027 | No |
| FLOPP spectral model, direct inference (chemistry, not SEM) | 0.0% | 0.000 | No |

All eight configurations, across five distinct method families (fine-tuned deep
network, frozen-feature linear classifier, classical texture features, fused
image+spectral features, and direct spectral transfer), score at or below the
majority-class baseline.

Source: `evidence/public/unicamp_classification/` (`loocv_results.json`,
`loocv_frozen_features_results.json`, `loocv_classical_features_results.json`,
`loocv_fused_features_results.json`, `flopp_model_on_unicamp_ftir_results.json`).

**Reading:** this is not proof that SEM morphology can never carry polymer-chemistry
signal. It is proof that n=14 cannot support that claim by any method tried so far.
This is the direct evidence for why Aim 1 needs a properly powered paired benchmark
(target raised to at least n=240, 60 per class, stretch n=320, after the reviewers
noted n=120 gives only a +/-0.18 CI on recall, too wide to confirm or reject the Go
threshold): the smaller dataset already fails, which motivates the larger one rather
than assuming feasibility without data.
