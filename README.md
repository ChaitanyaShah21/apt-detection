# Reproducing and Auditing a Published APT Detector on Real APT Traffic

[![tests](https://github.com/ChaitanyaShah21/apt-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/ChaitanyaShah21/apt-detection/actions/workflows/tests.yml)

A from-scratch reimplementation of the hybrid Random Forest + XGBoost detector from
**Saini et al., _A hybrid ensemble machine learning model for detecting APT attacks based on
network behavior anomaly detection_, Concurrency and Computation: Practice and Experience
35(28):e7865, 2023** ([doi:10.1002/cpe.7865](https://doi.org/10.1002/cpe.7865)). It is evaluated on
**DAPT2020**, a dataset built around a real multi-stage APT campaign, instead of the generic
intrusion-detection datasets the paper used. The pipeline then fixes a data-leakage flaw in the
paper's protocol and measures how much of the published performance survives.

**Headline results** (DAPT2020, 81,443 flows, hybrid RF+XGB):

| | F1 | False positive rate |
|---|---|---|
| Paper's reported result (CSE-CIC-IDS2018) | 98.90% | 0.52% |
| Paper's protocol, reproduced on DAPT2020 | 97.11% | 5.33% |
| **Leakage-free protocol on DAPT2020** | **88.87%** | **6.76%** |

* **The paper's evaluation leaks.** It balances the data with SMOTETomek *before* the train/test
  split, so synthetic flows end up in the test set. Fixing the order drops F1 by 8.2 points:
  5.5 from the artificial 50/50 test set, 2.8 from leaked synthetic flows.
* **The "hybrid" is an OR rule.** Reading the source of the `combo` library the paper uses shows
  that its aggregator flags a flow if *either* model flags it. Over 5 seeds it does not beat
  Random Forest or XGBoost alone; a probability-averaging variant does, by about 0.2 F1 points.
* **On real APT traffic the false positive rate is ~13× what the paper reports**, even though AUC
  stays near 99%.
* **New experiment the paper could not run:** classifying each flow's APT *stage*.
  Reconnaissance, foothold and lateral movement reach 91–98% recall; exfiltration (15 flows in the
  whole dataset) does not.
* **Six internal inconsistencies in the paper's tables**, including deep-learning results that are
  copied verbatim across all four datasets (Section 6).

![Protocol comparison](results/figures/03_protocol_comparison.png)

---

## Contents

1. [Dataset choice](#1-dataset-why-dapt2020)
2. [Reimplementation](#2-reimplementation)
3. [The leakage problem and the fix](#3-the-leakage-problem-and-the-fix)
4. [Results](#4-results)
5. [Findings](#5-findings)
6. [Problems in the published paper](#6-problems-in-the-published-paper)
7. [Running it](#7-running-it)
8. [Project layout](#8-project-layout)

---

## 1. Dataset: why DAPT2020

The paper claims to detect *Advanced Persistent Threats* but evaluates on CSE-CIC-IDS2018,
CIC-IDS2017, NSL-KDD and UNSW-NB15. Those are generic intrusion datasets: mostly DoS/DDoS, brute
force, botnets and web attacks recorded as isolated events. None of them is organised around the
multi-stage, low-and-slow behaviour that defines an APT.

| | DAPT2020 |
|---|---|
| Reference | Myneni S. et al., *DAPT 2020 – Constructing a Benchmark Dataset for Advanced Persistent Threats*, MLHat 2020, Springer CCIS ([doi:10.1007/978-3-030-59621-7_8](https://doi.org/10.1007/978-3-030-59621-7_8)) |
| Source | [kaggle.com/datasets/sowmyamyneni/dapt2020](https://www.kaggle.com/datasets/sowmyamyneni/dapt2020) (published by the dataset's author) |
| Content | 5 days of traffic from a public web server and a private network while a red team runs a full APT campaign |
| Labels | Per flow: an **Activity** (Network Scan, SQL Injection, Backdoor, Privilege Escalation, …) and an **APT Stage** (Benign, Reconnaissance, Establish Foothold, Lateral Movement, Data Exfiltration) |
| Features | 76 CICFlowMeter features, the same family as CIC-IDS2017 / CSE-CIC-IDS2018, so the paper's pipeline applies unchanged |
| Size | 86,691 labelled flows (the 10 `*.pcap_Flow.csv` files, ~45 MB) |

Alternatives considered: SCVIC-APT-2021 (paywalled), Unraveled (2023, semi-synthetic) and
CICAPT-IIoT (2024, industrial IoT). DAPT2020 is the most widely used APT network benchmark and the
closest match to the paper's feature set.

### Data issues found and handled

* **A capture file has no header row.** `enp0s3-pvt-thursday.pcap_Flow.csv` starts directly with
  data. A plain `pd.read_csv` treats its first flow as the header and silently loses 2,314 of the
  2,451 Lateral Movement flows. `src/data_loader.py` detects this. With it fixed, the benign count
  is 63,712, which matches later work on DAPT2020
  ([DSRL-APT-2023, *ISeCure* 17(2), 2025](https://www.isecure-journal.com/article_214212_28d18c445b2b603021b857587fd98445.pdf)).
* **Float parsing affects the splits.** The CSVs are parsed with `float_precision="round_trip"`.
  pandas' default fast parser can differ in the last bit across versions, which changes which
  flows count as duplicates and therefore every split.
* Benign labels are spelled inconsistently (`BENIGN`, `Benign`, `Normal`) and are normalised.
* 12 constant columns and 5,248 duplicate flows are removed (paper, Section 3.2).
* **Possible label noise.** In the Tuesday reconnaissance capture, 4,967 benign-labelled flows
  involve the external attacker host. This is not proof of mislabelling: the attacker hosts also
  appear in 219 flows on Monday, when no attacks are labelled (see [4.5](#45-where-the-errors-come-from)).

## 2. Reimplementation

Every step follows the paper (Sections 3.2–3.3, Algorithm 1, Table 7):

| Step | Paper | Here |
|---|---|---|
| Drop identifiers | Timestamp, Flow ID, Src IP, Dst IP, Src Port | same |
| Cleaning | drop NaN/inf, constant features, duplicates; dummy variables | same (Protocol one-hot encoded) |
| Target | Normal = 0, every attack = 1 | Benign = 0, any APT stage = 1 |
| Balancing | SMOTETomek | `imblearn` SMOTETomek, default cleaning (Tomek links removed from both classes) |
| Split | 70:30 | 70:30, stratified |
| Feature selection | Pearson filter at 0.90, then mutual-information top 30 | same, fitted on training data only |
| Hybrid | `combo.SimpleClassifierAggregator([RF, XGB], method="average")` | `HybridRFXGB(vote="combo")`, an exact re-implementation |
| Hyperparameters | 100 trees, learning rate 1.0, max depth 4 | same; depth applied to XGBoost only (see below) |
| Baselines | KNN, DT, SVM, RF, XGBoost, GB, Kernel SVM, AdaBoost, NB, LR, CNN, ANN, MLP | all 13 |
| Metrics | Accuracy, Precision, Recall, F1, TNR, FPR, FNR, AUC | all 8 |

**What the paper's hybrid actually does.** In the `combo` library source,
`SimpleClassifierAggregator.predict()` averages the two models' *predicted labels* and predicts 1
when the average is `>= 0.5`. With two binary models, **a flow is flagged as APT if either Random
Forest or XGBoost flags it**: an OR rule that raises recall at the cost of more false alarms.
`HybridRFXGB(vote="combo")` reproduces this, and a unit test checks the OR equivalence. A soft-vote
variant (`vote="soft"`, average the probabilities, take the argmax) is reported alongside it because
the OR rule is undefined for the multi-class stage experiment.

### Ambiguities in the paper and how they were resolved

1. **Split ratio.** Algorithm 1 says 80:20, but the text says 70:30 twice (Sections 3.2 and 5.1),
   so 70:30 is used.
2. **Max depth 4 applies to XGBoost only.** Algorithm 1 lists "100 trees, learning rate 1.0, max
   depth 4" without saying which model gets which. Learning rate only exists in XGBoost, and Random
   Forest trees are normally grown fully. This choice matters: also capping Random Forest at depth 4
   lowers the hybrid's leakage-free F1 from 88.87% to 78.99%.
3. **Baseline hyperparameters** are not given, so library defaults are used. RF and XGBoost use the
   hybrid's settings, so the hybrid is compared against its own components.
4. **CNN / ANN / MLP architectures** are not described. Standard architectures are used
   (`src/deep_models.py`), trained for up to 200 epochs as in the paper, with early stopping on a
   validation split.
5. **AUC** is computed from predicted probabilities. The paper's ROC curves have a single corner,
   meaning they were drawn from hard 0/1 predictions; that "AUC" equals balanced accuracy.
6. **Kernel SVM** (RBF) trains on a stratified 20,000-row subsample, because RBF SVM training time
   grows quadratically with the number of rows.

## 3. The leakage problem and the fix

The paper applies SMOTETomek to the **whole dataset before splitting** (Section 3.2: "After
converting it into balanced dataset, the CSE-CIC-IDS2018 dataset has been divided into two parts:
training and testing"). This has two consequences:

* the test set contains **synthetic SMOTE flows**, interpolated from real flows that may sit in the
  training set, so information leaks from training to testing;
* the test set is artificially 50/50, which inflates precision and F1 compared with real traffic,
  where benign flows dominate.

Both protocols are run with everything else held identical:

```
Paper protocol:        clean → SMOTETomek on ALL data → 70:30 split → feature selection → train / test
Leakage-free protocol: clean → 70:30 split → SMOTETomek on TRAIN only → feature selection → train / test on real flows
```

## 4. Results

Full tables for all 15 models: [results/summary.md](results/summary.md). Figures:
[results/figures/](results/figures/). The test set is 30% of DAPT2020 throughout.

### 4.1 Binary detection (Benign vs APT)

| Hybrid RF+XGB (OR rule) | Accuracy | Precision | Recall | F1 | FPR | AUC |
|---|---|---|---|---|---|---|
| Paper, CSE-CIC-IDS2018 (Table 7) | 98.92 | 99.47 | 98.35 | 98.90 | 0.52 | 98.91* |
| DAPT2020, paper protocol | 97.05 | 94.91 | 99.42 | 97.11 | 5.33 | 99.60 |
| **DAPT2020, leakage-free** | 94.29 | 81.46 | 97.77 | 88.87 | 6.76 | 99.08 |

\* computed from hard predictions (Section 2, item 5).

Best models under the leakage-free protocol (seed 42; single-seed differences of a few tenths are
within run-to-run noise, see 4.3):

| Model | Accuracy | Precision | Recall | F1 | FPR | AUC |
|---|---|---|---|---|---|---|
| Hybrid RF+XGB (soft vote) | 94.61 | 83.34 | 96.08 | 89.26 | 5.84 | 99.08 |
| Random forest | 94.64 | 83.89 | 95.31 | 89.24 | 5.56 | 98.90 |
| **Hybrid RF+XGB (OR rule, as published)** | 94.29 | 81.46 | 97.77 | 88.87 | 6.76 | 99.08 |
| XGBoost | 94.43 | 83.14 | 95.43 | 88.86 | 5.88 | 99.01 |
| CNN | 93.31 | 78.23 | 98.77 | 87.31 | 8.35 | 98.87 |
| MLP | 93.13 | 77.83 | 98.60 | 86.99 | 8.53 | 98.82 |
| Naive Bayes (worst) | 75.15 | 48.38 | 99.12 | 65.02 | 32.14 | 88.05 |

### 4.2 Decomposing the inflation

`src/leakage_analysis.py` separates the two effects for the hybrid
([details](results/binary_paper_protocol/leakage_analysis.md)). Recall and FPR do not depend on the
class ratio, so the paper-protocol predictions can be re-scored exactly at the real 23% APT ratio.

| Setting | Precision | Recall | F1 |
|---|---|---|---|
| Paper protocol as reported (~50% APT, synthetic flows included) | 94.91 | 99.42 | 97.11 |
| Same predictions, re-scored at the real class ratio | 85.00 | 99.42 | 91.65 |
| Leakage-free protocol | 81.46 | 97.77 | 88.87 |

* **Class ratio: 5.5 of the 8.2 F1 points.** A 50/50 test set has far fewer benign flows to raise
  false alarms on, so the same predictions show 94.9% precision instead of 85.0%.
* **Leakage: the remaining 2.8 points.** 70% of the APT flows in the paper-protocol test set are
  synthetic. The model misses 0.34% of them, but 1.13% of the real APT flows in the same test set.

### 4.3 Does the hybrid beat its own components?

Leakage-free, mean ± std over 5 seeds; each seed changes the split, the resampling and the models
([details](results/binary_leakage_free/seed_robustness.md)):

| Model | F1 | Recall | FPR | AUC |
|---|---|---|---|---|
| Hybrid, OR rule (as published) | 88.84 ± 0.20 | 96.97 ± 0.34 | 6.48 ± 0.12 | 99.02 ± 0.04 |
| **Hybrid, soft vote** | **89.22 ± 0.23** | 95.08 ± 0.43 | 5.49 ± 0.13 | 99.02 ± 0.04 |
| Random forest | 89.02 ± 0.25 | 94.65 ± 0.24 | 5.47 ± 0.13 | 98.83 ± 0.01 |
| XGBoost | 89.01 ± 0.25 | 94.68 ± 0.51 | 5.49 ± 0.17 | 98.95 ± 0.06 |

The published OR hybrid does not beat its components. It has the highest recall, but also the
highest false positive rate, and its F1 is at or below theirs. The soft vote has the best mean F1:
it beats Random Forest, XGBoost and the OR hybrid on all 5 seeds, by a small margin (about 0.2
points over the components).

### 4.4 APT-stage classification (5 classes, leakage-free)

| Model | Accuracy | Macro F1 | Macro F1 excl. exfiltration | FPR | APT detected | Recon | Foothold | Lateral | Exfiltration |
|---|---|---|---|---|---|---|---|---|---|
| Hybrid RF+XGB (soft vote) | 93.89 | 79.03 | 86.29 | 7.00 | 97.51 | 97.3 | 98.3 | 90.7 | 2/5 |
| Random forest | 93.82 | 78.88 | 86.10 | 6.95 | 97.17 | 96.5 | 98.1 | 91.3 | 2/5 |
| XGBoost | 93.82 | 76.27 | 86.24 | 7.02 | 97.26 | 96.9 | 98.4 | 90.4 | 2/5 |
| CNN | 92.62 | 72.62 | – | 8.84 | 98.79 | 98.3 | 97.5 | 93.0 | 2/5 |
| Gradient boosting | 92.28 | 69.60 | – | 9.50 | 99.24 | 99.3 | 97.9 | 93.3 | 3/5 |

"APT detected" is the share of APT flows assigned to *any* APT stage; FPR is the share of benign
flows assigned to any APT stage; stage columns are recall in %. Macro F1 should not be used to rank
these models: Data Exfiltration has only 5 test flows, so a single flow moves it by several points.
Without that class, Random Forest, XGBoost and the soft vote are within 0.2 points of each other.

![Per-stage recall](results/figures/06_stage_recall_heatmap.png)

### 4.5 Where the errors come from

From [error_analysis.md](results/binary_leakage_free/error_analysis.md) (OR hybrid, leakage-free):

* 50.7% of false alarms are benign-labelled flows to or from the external attacker hosts. This
  *may* be label noise, but the attacker hosts also appear in normal Monday traffic.
* 42.2% of false alarms fall on Monday, when no flow is labelled as an attack. These are genuine
  false alarms on normal traffic.
* By count, most missed APT flows are Account Discovery (56 of 127). Rare, low-volume steps
  (CSRF, command injection, SQL injection, privilege escalation) have the highest miss *rates*.

## 5. Findings

1. **The method works on real APT traffic, but not at the level claimed.** AUC is about 99%, but
   the false positive rate is 6.76%, about 13× the 0.52% the paper reports. APT traffic is built to
   look like normal traffic.
2. **Balancing before splitting inflates the scores.** F1 falls from 97.11% to 88.87% on a
   leakage-free test set: 5.5 points from the unrealistic 50/50 test set, 2.8 from leaked synthetic
   flows.
3. **The published hybrid does not beat its own components.** Its OR rule trades false alarms for
   recall. Averaging probabilities instead gives the best mean F1 over 5 seeds, by a small margin.
4. **Deep models do not beat tree ensembles** on tabular flow features (CNN F1 87.31 vs Random
   Forest 89.24), consistent with the paper's own Table 7.
5. **APT stages can be told apart, except exfiltration.** Reconnaissance 97.3%, foothold 98.3%,
   lateral movement 90.7% recall; exfiltration 2 of 5, with only 15 flows in the whole dataset.
6. **The weak spots are identifiable.** Most misses are Account Discovery; rare steps are missed
   most often; many false alarms fall on normal Monday traffic.
7. **The most informative feature is Dst Port**, also the top feature in the paper's
   CSE-CIC-IDS2018 ranking.

### Limitations

* One dataset. DAPT2020 is small (81,443 clean flows) and has very few exfiltration flows.
* The split is random over flows, as in the paper. Flows from the same attack session can land in
  both train and test, so these results are still optimistic compared with detecting a new campaign.
* Some DAPT2020 labels may be wrong (Section 4.5); this affects every model's false positive rate.

### Next steps

* Time-based evaluation: train on earlier days, test on later ones.
* A second APT dataset (Unraveled 2023, or SCVIC-APT-2021 if access is available).
* Tune the soft-vote hybrid's model weights and decision threshold for a target false positive rate.
* SHAP explanations of the hybrid (the paper's Figures 25–26).

## 6. Problems in the published paper

Each of these can be checked directly against the paper's tables:

1. **The CNN, ANN and MLP rows are identical in all four results tables.** Tables 7–10
   (CSE-CIC-IDS2018, CIC-IDS2017, NSL-KDD, UNSW-NB15) all list CNN 98.22 / 98.25 / 98.21 / 98.22,
   ANN 97.73 / 97.79 / 97.72 / 97.73 and MLP 97.98 / 98.03 / 97.98 / 97.98. For CIC-IDS2017 the text
   itself gives different accuracies (CNN 99.71%, ANN 98.51%, MLP 99.29%).
2. **The CNN row is internally inconsistent.** With recall 98.21% and TNR 99.51% on a near-balanced
   test set, precision must be about 99.5% and accuracy about 98.9%, not 98.25% and 98.22%.
3. **XGBoost has a higher false positive rate than the hybrid** in Table 7 (0.56% vs 0.52%). Under the
   OR rule, the hybrid flags everything XGBoost flags, so this is impossible if the standalone
   XGBoost is the same model as the one inside the hybrid.
4. **"Highest among all models" is contradicted by the table.** For UNSW-NB15 the text calls the
   hybrid's 97.11% accuracy the highest, but Table 10 lists CNN (98.22%), MLP (97.98%) and ANN
   (97.73%) above it.
5. **An impossible F1.** Table 10's logistic regression has precision 93.84 and recall 99.66 but
   "F1 99.66"; F1 must lie between the two (it would be 96.66).
6. The split is 70:30 in the text and 80:20 in Algorithm 1, and the reported AUCs come from hard
   predictions (Section 2).

## 7. Running it

Requires Python 3.12. Everything runs on a laptop CPU; CNN/ANN/MLP use a GPU (CUDA or Apple MPS)
when one is available. The committed results come from a CPU-only run on an 8-core ARM64 laptop,
which took about 2 h 40 min; CNN/ANN/MLP were about 110 min of that, so `--no-deep` is the quick
option.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest                                   # unit tests, synthetic data, ~10 s

.venv/bin/python src/download_data.py              # DAPT2020 CSVs (~45 MB) into data/raw/DAPT2020/
.venv/bin/python src/run_experiments.py            # all 3 experiments (--no-deep skips CNN/ANN/MLP)
.venv/bin/python src/error_analysis.py
.venv/bin/python src/leakage_analysis.py
.venv/bin/python src/seed_robustness.py
.venv/bin/python src/report.py                     # figures + results/summary.md
```

**Reproducibility.** Every random step is seeded (`SEED = 42` in `src/config.py`), CSV parsing is
exact, and package versions are pinned. On a given platform, the classical models reproduce
bit-for-bit across runs. Across platforms, SMOTE's and Tomek's nearest-neighbour searches go
through the platform's BLAS library (OpenBLAS on Linux, Accelerate on macOS), so a borderline
neighbour can resolve differently and shift a resampled row. Expect differences in the second
decimal place, not in any conclusion. CNN/ANN/MLP can also vary slightly between runs on a GPU.

## 8. Project layout

```
.
├── src/
│   ├── config.py             paths, seed and the paper's hyperparameters
│   ├── download_data.py      fetches the DAPT2020 CSVs from Kaggle
│   ├── data_loader.py        loads, repairs and labels DAPT2020
│   ├── preprocessing.py      cleaning, SMOTETomek, Pearson + MI selection, both protocols
│   ├── models.py             10 classical baselines + HybridRFXGB (OR rule and soft vote)
│   ├── deep_models.py        CNN, ANN, MLP in PyTorch with an sklearn-style API
│   ├── metrics.py            the paper's 8 metrics + multi-class stage metrics
│   ├── run_experiments.py    runs the three experiments
│   ├── leakage_analysis.py   splits the paper protocol's gain into class-ratio and leakage effects
│   ├── seed_robustness.py    hybrid vs components over 5 seeds
│   ├── error_analysis.py     breaks down the hybrid's false positives and misses
│   └── report.py             figures + results/summary.md
├── tests/                    unit tests on synthetic flows (run in CI)
├── results/
│   ├── summary.md            all result tables
│   ├── run_log.txt           console output of the full run
│   ├── figures/
│   └── <experiment>/         metrics.csv, split_info.json, predictions.npz, analysis reports
└── data/                     DAPT2020 goes in data/raw/DAPT2020/ (downloaded, not committed)
```

## References

* N. Saini, V. Bhat Kasaragod, K. Prakasha, A. K. Das. *A hybrid ensemble machine learning model
  for detecting APT attacks based on network behavior anomaly detection.* Concurrency and
  Computation: Practice and Experience 35(28):e7865, 2023. doi:10.1002/cpe.7865
* S. Myneni, A. Chowdhary, A. Sabur, S. Sengupta, G. Agrawal, D. Huang, M. Kang. *DAPT 2020 –
  Constructing a Benchmark Dataset for Advanced Persistent Threats.* MLHat 2020, Springer CCIS.
  doi:10.1007/978-3-030-59621-7_8

## License

Code: [MIT](LICENSE). The DAPT2020 dataset is not redistributed here; see its Kaggle page for terms.
