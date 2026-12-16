# Multi-class Classification for Cloud Network Intrusion Detection on AWS Using CSE-CIC-IDS2018

CMP6202 Artificial Intelligence and Machine Learning, Birmingham City University, 2026–27.

## Data

The raw file is **not** stored in this repository (358 MB). Download `Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv`
from the CSE-CIC-IDS2018 bucket on the Registry of Open Data on AWS
(<https://registry.opendata.aws/cse-cic-ids2018>), or `02-14-2018.csv` from the Kaggle mirror
*IDS 2018 Intrusion CSVs (CSE-CIC-IDS2018)*, and place it at:

```
IDS 2018 Intrusion CSVs (CSE-CIC-IDS2018)/02-14-2018.csv
```

The unseen-day check in notebook 04 (Step 6 d) uses a second file of the same dataset,
`Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv` (Kaggle: `02-15-2018.csv`), placed in the same folder. It is only
needed to rebuild `data/processed/unseen_day_02-15_sample.parquet`, which is included.

### Licence and citation

- **Licence:** CC BY 4.0 (Attribution 4.0 International), <https://creativecommons.org/licenses/by/4.0/>, as listed
  for the Kaggle mirror *IDS 2018 Intrusion CSVs (CSE-CIC-IDS2018)* used in this project.
- **Citation required by the Canadian Institute for Cybersecurity (CIC):** “any use or redistribution of the data must
  include a citation to the CSE-CIC-IDS2018 dataset and a link to this page in AWS”
  (<https://www.unb.ca/cic/datasets/ids-2018.html>, section 5). In-text citation: (Sharafaldin, Lashkari and Ghorbani, 2018);
  AWS page: <https://registry.opendata.aws/cse-cic-ids2018>.
- **Changes made** (CC BY 4.0 requires indicating them): `data/processed/sample_75k_dedup.parquet` is derived from
  `02-14-2018.csv`. I removed rows with Infinity/NaN or impossible negative values, removed duplicate and
  contradictory flows, and drew a stratified sample of 75,000 rows (seed 42). The steps and counts are in
  `notebooks/01_data_preparation.ipynb` and `data/processed/manifest.json`.
  `data/processed/unseen_day_02-15_sample.parquet` is derived from `02-15-2018.csv` with the same cleaning and
  de-duplication, after removing flows whose features already occur in the 75,000-row sample, and a sample of 20,000
  benign and 5,000 flows of each attack (seed 42); stage counts are in `reports/tables/5_6_unseen_day_stages.csv`.

Reference (BCU Harvard):

> Sharafaldin, I., Lashkari, A.H. and Ghorbani, A.A. (2018) ‘Toward generating a new intrusion detection dataset and
> intrusion traffic characterization’, *Proceedings of the 4th International Conference on Information Systems Security
> and Privacy (ICISSP 2018)*. SciTePress, pp. 108–116. Available at: https://doi.org/10.5220/0006639801080116.

## Run on Google Colab

The notebooks are written for Google Colab: the first code cell of each notebook mounts Google Drive, opens the
project folder and installs the pinned libraries.

1. Upload the project folder to Google Drive so that it sits at `MyDrive/CMP6202_NIDS/Project/`. It needs `src/`,
   `notebooks/`, `data/`, `reports/`, `pyproject.toml` and `requirements-colab.txt`. Step 6 (d) of notebook 04 reads
   the stored 15 February sample in `data/processed/`, so the second raw file is not needed. Notebook 01 and Step 6 (a) of
   notebook 04 also need the raw CSV at `Project/IDS 2018 Intrusion CSVs (CSE-CIC-IDS2018)/02-14-2018.csv` (358 MB);
   notebooks 02–04 otherwise read only the processed sample in `data/processed/`. Uploading the `models/` folder (cached
   searches, including the seven re-tuned without the host fingerprint, ~70 MB) avoids several hours of retraining on
   Colab's two CPU cores.
2. Open a notebook from Drive with Google Colab. If the folder is elsewhere, change the path in the first cell.
3. Run the first cell. It mounts Drive (approve access), opens the project folder, installs the versions in
   `requirements-colab.txt` and adds `src/` to the import path. If Colab asks to restart the session after the install,
   restart it and run the first cell again, then run the remaining cells in order. pip may report that `google-colab`
   requires pandas 2.2.3: the notebooks need pandas 3.1.0, because the cached results in `models/` were saved with it,
   and they do not use the parts of `google-colab` that depend on pandas, so the message can be ignored.

Results were produced on the local machine described under *Local checks* below; library versions are pinned so that
Colab reproduces the same tables, but timings will differ.

## Local checks (Apple Silicon, Python 3.12 arm64)

The package and the tests also run on a local machine. Open the notebooks with Jupyter and skip their first cell, which
is the Colab setup.

```bash
uv sync                      # creates .venv from uv.lock
uv run pytest                # data, leakage, model and notebook checks
uv run jupyter notebook      # open the notebooks below and run them in order
uv run python -m nids.report_numbers   # after the four notebooks: the numbers the report quotes
```

| Notebook | Report sections | Runtime (M1 Max) |
|---|---|---|
| `01_data_preparation.ipynb` | 1.1, 3.3 – dataset identification, cleaning, de-duplication, 75,000-flow sample | ~15 s |
| `02_exploratory_analysis.ipynb` | 2.2–2.4 – stratified split, leakage check, summary statistics, distributions, correlation, EDA on the training set | ~25 s |
| `03_modelling.ipynb` | 3.2, 4.1, 4.2 – seven algorithms, KFold vs StratifiedKFold, scaling, baselines, randomised and grid search | ~35 min first run, ~1.5 min cached |
| `04_evaluation.ipynb` | 5 (template steps 1–7) – test set, L1 vs L2, ablations, learning curves, model choice | ~25 min first run, ~2 min cached |

Sections of the report that hold no code (for example the introduction, the research questions and the conclusions)
have no heading in the notebooks.

Searches are loaded from `models/` when present. To refit every model instead, set the environment variable
`NIDS_FORCE_RETRAIN=1` before running the notebooks (on Colab: `%env NIDS_FORCE_RETRAIN=1` in a new first cell).

All randomness is seeded (seed 42); a full refit reproduces every reported table exactly (only timings vary).

The notebooks save their results as tables in `reports/tables/`. `python -m nids.report_numbers` reads those tables and
writes `reports/numbers.json`, each number formatted as the report quotes it, so every number in the report can be
traced to a table.

## Predict new flows

The recommended model, the Decision Tree re-tuned without the attacking hosts' TCP settings (window sizes and
`Fwd Seg Size Min`), labels any CSV with the CICFlowMeter columns of CSE-CIC-IDS2018:

```bash
uv run python -m nids.predict "IDS 2018 Intrusion CSVs (CSE-CIC-IDS2018)/02-15-2018.csv" --out predictions.csv
```

It applies the same row-wise cleaning as notebook 01 (rows with Infinity, NaN or impossible negative values are dropped
and counted), then the fitted pipeline. Notebook 04 saves the model to `models/final_decision_tree_no_fingerprint.joblib`;
in a fresh clone the command rebuilds it from the search in about 20 seconds. The model only knows Benign, FTP-BruteForce and
SSH-Bruteforce, so every other attack is given one of these three labels.

## Main results

Seven classification algorithms share one pipeline, the same five stratified folds and the
same metrics. Hyper-parameters below are the ones selected by cross-validated macro F1; the test set has
15,000 flows, 9 of them FTP-BruteForce. Test errors range from 0 to 3 per
model, and every model finds all FTP test flows.

| Model | CV macro F1 | Test errors | Test FTP recall | Inference (ms / 1,000 flows) | CV macro F1 re-tuned without host fingerprint |
|---|---|---|---|---|---|
| Decision Tree (deployment criterion; served without the TCP columns) | 0.99534 ± 0.00890 | 1 | 9 / 9 | 0.38 | 0.99025 |
| Random Forest | 0.99549 ± 0.00892 | 1 | 9 / 9 | 2.31 | 0.99025 |
| Gaussian Naive Bayes | 0.99952 ± 0.00029 | 3 | 9 / 9 | 0.89 | 0.99503 |
| **k-Nearest Neighbours (selected by the pre-registered rule)** | 0.99998 ± 0.00004 | 1 | 9 / 9 | 29.47 | 0.97928 |
| Logistic Regression | 0.98368 ± 0.01551 | 2 | 9 / 9 | 1.05 | 0.97571 |
| Support Vector Machine | 0.99549 ± 0.00892 | 3 | 9 / 9 | 4.37 | 0.98362 |
| Gradient Boosting | 0.99551 ± 0.00893 | 0 | 9 / 9 | 7.44 | 0.99036 |

Exact figures are in `reports/tables/5_7_final_comparison.csv`; timings vary
between runs. The rule fixed before the test set was opened (highest CV macro F1, ties within one standard deviation
broken by speed) selects k-Nearest Neighbours. The Decision Tree meets the deployment criterion: it is 0.00464 macro F1 below the leader,
about 78 times faster at inference, readable as rules, and it loses only 0.0051 macro F1 when the TCP values fixed by the attacking machines are withheld. In the ablations no model gains more than one standard deviation from the destination port, which stays excluded as a label proxy;
SMOTE helped beyond one standard deviation for no model, class weights and Tomek links brought no
consistent benefit, and L1 regularisation keeps 19 of 69 features for Logistic Regression at
macro F1 0.9830 (L2: 0.9671).

Correlation-based feature selection keeps 16 of 66 numeric features at
|rho| ≥ 0.7, but 7 of 7 models then lose more than one standard deviation of macro F1; at 0.95
(39 features kept) all 7 hold. On a day the models never saw (15 February 2018,
`reports/tables/5_6_unseen_day.csv`) they raise 0–3 false alarms on
20,000 benign flows, but they were never trained on DoS: the Decision Tree flags only
46% of DoS-GoldenEye and 1% of DoS-Slowloris flows, and
98% of the flows it flags carry the attacking hosts' TCP fingerprint. Refitted
without those TCP columns, it flags 0% of GoldenEye and 0% of Slowloris
(`reports/tables/5_6_unseen_day_tree_without_fingerprint.csv`): its unseen-day alarms come from recognising the
attacking machines.

Five further checks show what these scores do and do not measure:

- **Near-duplicate flows** (notebook 04, Step 6 e). In the scaled feature space of k-Nearest Neighbours
  (69 features), 99.6% of SSH test flows lie within 0.001 of a training flow; the median
  test-to-train distance (0.000066) is as small as the distance between training flows (median 0.000069), while DoS flows of the unseen
  day lie about 5,883 times further away. With k = 1, the leader copies the label of an
  almost identical training flow.
- **What the FTP class is** (notebook 02). Every FTP flow has the same packet shape: one packet each way and no payload. The
  dataset's corrected documentation (Liu et al., no date,
  <https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html>) reports that port 21 was closed, so
  these are refused connections and no password was tried; the models recognise one packet pattern, not FTP password
  guessing.
- **Re-tuned without the host fingerprint** (notebook 04, Step 5 v). All seven searches were rerun without the
  attacking hosts' TCP columns; k-Nearest Neighbours and Support Vector Machine still lose 0.01 macro F1 or more, and the same pre-registered rule
  again selects the Decision Tree (CV 0.99025 ± 0.01901). Scored once on the test set it reaches macro F1
  0.9823 with 3 errors and FTP recall 1.00; on 15 February it
  raises 0 false alarms and flags 0% of GoldenEye and
  0% of Slowloris flows. This re-tuned tree is the model `nids.predict` serves.
- **Time-ordered split** (notebook 04, Step 6 f, `reports/tables/5_6_time_ordered_split.csv`). Holding out the latest
  20% of each class by time of day (the CIC clock has no AM/PM, so hours 1–5 are afternoon), the seven models miss at
  most 4 attacks but raise 0–88 false alarms on 12,714 benign
  flows; 99.5% of them fall while SSH was running, so some may be attack flows labelled benign. The
  Decision Tree re-tuned without the TCP columns raises 2.
- **Other fold seeds** (notebook 04, Step 6 g). Re-scoring the same settings on stratified folds shuffled with 5
  seeds (the original 42 and four more), the rule selects k-Nearest Neighbours 5 of 5 times; the
  Decision Tree stays within 0.01 macro F1 of the leader 5 of 5 times (CV 0.9914–0.9953),
  and the rule without the TCP columns selects the Decision Tree 4 of 5 times, otherwise the Gaussian Naive Bayes.

## Layout

| Path | Content |
|---|---|
| `src/nids/` | Reusable code: configuration, data preparation, features, models, evaluation, plotting, prediction, the numbers the report quotes |
| `notebooks/` | Four annotated notebooks (01 data preparation, 02 EDA, 03 modelling, 04 evaluation); headings follow the report template, so each report section's evidence is easy to find |
| `data/processed/` | Cleaned, de-duplicated 75,000-row sample (Parquet) and `manifest.json` (counts, seed, SHA-256) |
| `reports/` | Figures (PNG, 300 dpi), tables (CSV) and `numbers.json`, the values the report quotes (written by `python -m nids.report_numbers` from the tables) |
| `requirements-colab.txt` | Pinned library versions for Google Colab |
| `tests/` | Checks for data integrity, train/test leakage, models, EDA techniques, the unseen day, the predictor, the results table and the executed notebooks (`uv run pytest -q`) |
