# Evidence Layout

Artifact separation policy for R21/STTR preliminary data:

- `evidence/public/` - reproducible, reviewer-safe outputs from open/published data
- `evidence/restricted/` - policy notices for non-shareable evidence (no protected data committed)

## Public artifacts

| Folder | PD | Description |
|--------|----|-------------|
| `pd1/` | PD-1 | LungHist700 pilot training evidence with class-level metrics |
| `pd2/` | PD-2 | PSPII derivation method evidence from Balkrishna 2025 Fig.5 extraction |
| `pd4/` | PD-4 | API-overhead benchmark on mock endpoint (100 calls) |
| `spectral_polymer/` | - | FLOPP (14-class) FTIR RandomForest classifier: 0.78 macro F1 internal, 0.44 on FLOPP-e weathered spectra (0.69 restricted to the PE/PP/PS/PVC panel, see `resubmission_exhibits/`) |
| `sem_shape/` | - | Original SEM shape classifier run. **Superseded** - diagnosed as session-level data leakage (100% accuracy was invalid), see `data_leakage_notes.md` |
| `sem_shape_grouped/` | - | Honest re-run of the SEM shape classifier with a session-grouped (leakage-free) split |
| `sem_shape_improved/` | - | Tuned Swin-T SEM shape classifier with external validation |
| `sem_shape_external_validation/` | - | Cross-institution external validation (CUNY biosolids, n=697) of the SEM shape classifiers |
| `unicamp_classification/` | - | The only paired SEM+FTIR polymer-identity dataset (n=14). Five independent methods tried, all at or below the majority-class baseline - direct evidence that n=14 cannot support a classification claim, motivating Aim 1's n=120 benchmark |
| `resubmission_exhibits/` | - | Dec 2026 NIH resubmission evidence: UNICAMP 5-method table, FLOPP-e panel breakdown, reject-gate stub, grouped-split readiness, PVC/PE weathering plan |

## Restricted artifacts

| Folder | PD | Description |
|--------|----|-------------|
| `hbil/` | PD-3 | HBIL clinical cohort - data unavailable; policy notice only |
