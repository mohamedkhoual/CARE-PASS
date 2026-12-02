# CARE-PASS — reproducibility package (SOIC revision)

Code and outputs for "CARE-PASS: A need-aware predict-then-optimize framework for
capacity-constrained student support allocation" (Statistics, Optimization & Information Computing).
This package regenerates every number, table and figure of the revised article.

## Data
`data.csv` (UCI "Predict Students' Dropout and Academic Success", DOI 10.24432/C5MC89,
semicolon-separated) is included unchanged under its CC BY 4.0 license; see `DATA_LICENSE.md`.

## Run
```bash
pip install -r requirements.txt
mkdir -p results figs
python analyses.py      # all analyses -> results/results.json (about 3 minutes)
python figs.py          # Figures 3-5 (need identification, mechanisms, capacity)
python fig_calib.py     # Figure 2 (reliability diagram) -> results/calibration.json
# (figure files keep their original names: fig2_need_identification = Figure 3, fig4_functional_forms = Figure 4, fig3_capacity_robustness = Figure 5) (PDF + 600 dpi PNG) and results/form_gains.json
python verify_int.py    # integrality check over 5,512 solves (max deviation must be 0)
python improve.py       # regret-heuristic gap over 900 scenarios
python extra2.py        # Wilcoxon/Holm and sign tests; cross-model check with a random forest (needs `pip install shap`)
# External replication (Section 4.7): download OULAD (https://analyse.kmi.open.ac.uk/open_dataset,
# CC BY 4.0; Kuzilek et al., Scientific Data 4:170171, 2017), unzip the CSV files into ./oulad/, then
python oulad_replication.py && python oulad_extra.py   # -> results/oulad.json
```

## Files
| File | Content |
|---|---|
| `core.py` | Data preparation, splits, XGBoost + isotonic calibration, TreeSHAP need profile (V1-V4 and alternative normalizations), effectiveness mechanisms, LP/ILP assignment, baseline policies |
| `analyses.py` | Every analysis of Sections 4.1-4.7 (main comparison, bootstrap, oracle, one-stage, mechanisms, splits, capacities, feature availability, leave-proxy-out, normalizations, stability, fairness, implementation sensitivity, scalability) |
| `figs.py` | Figures 2, 3 and 4 of the revised article |
| `verify_int.py` | Integrality verification and permutation check |
| `improve.py` | Regret-heuristic gap over 900 scenarios (and an exploratory record-based check of the normalization) -> results/improve.json |
| `data.csv` | Original UCI dataset (4,424 students, CC BY 4.0) |
| `oulad_replication.py`, `oulad_extra.py`, `oulad.json` | External replication on OULAD (Section 4.7, Table 13) |
| `extra2.py`, `extra2.json` | Formal tests and random-forest cross-model check (Section 4.5) |
| `results.json` | All numerical results reported in the article |
| `split_indices.json` | Row indices of train / validation / test for seed 42 and seeds 100-109 |
| `per_student_outputs_seed42_test.csv` | Per-student calibrated risk, need intensities, need profile, proxies, pool membership and service under each policy (main test partition) |
| `SHA256SUMS` | Hashes of all files |

## Main settings
Seed 42 (split and model); XGBoost: 200 trees, depth 3, learning rate 0.05, subsample 0.9,
colsample 0.8, min_child_weight 2, alpha 0.1, lambda 1, hist. Capacities 15/5/5 % of the test
cohort (133/44/44). Effectiveness e_is = delta_s + alpha_s q_is with (alpha, delta) =
(0.30, 0.03) tutoring, (0.40, 0.03) financial aid, (0.15, 0.08) advisor.

The benefits are simulated under assumed effectiveness; they are not observed effects of support services.
