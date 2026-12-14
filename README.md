# A Data Mining Approach to Credit Default Predictions

Relational financial history, unsupervised behavioural profiling, and algorithmic fairness auditing on the Home Credit Default Risk dataset.

**Course:** CSC 6740 Data Mining, Georgia State University
**Author:** Mohamed Taha
**Full design:** [`PROJECT_PLAN.md`](PROJECT_PLAN.md). **Implementation log with results and deviations:** [`walkthroughs/task_completion.md`](walkthroughs/task_completion.md)

## Research questions and headline results

All numbers are 5-fold stratified CV (seed 42) on 307,511 applicants (8.07% default rate). Models are deliberately untuned so the only variable is the feature set.

| # | Question | Answer |
|---|----------|--------|
| Q1 | Does two-stage relational history improve default detection? | **Yes.** PR-AUC: LogReg 0.2205 → 0.2438 (+0.023), LightGBM 0.2421 → 0.2768 (+0.035). ROC-AUC: 0.746 → 0.766 (LogReg), 0.757 → 0.784 (LightGBM). Pooled-OOF bootstrap CIs exclude 0. |
| Q2 | Which behavioural features matter, and where are the tipping points? | Relational features carry ≈38% of SHAP attribution, but `EXT_SOURCE_1/2/3` still lead. `BUREAU_DEBT_CREDIT_RATIO_MAX` is the top relational feature (#4). Tipping points: card utilisation ≈0.88, bureau debt ratio ≈0.91, ≈3.6 active loans, refusal ratio ≈0.21. |
| Q3 | Do behaviour-only clusters stratify default risk? | **Yes, weakly separated.** k = 3, default rates 10.4% / 7.8% / 7.0%, χ² = 150.8 (p ≈ 1e-33, significant in every fold). Silhouette is only ≈0.07–0.09, so these are risk strata of a continuum, not distinct typologies. |
| Q4 | Does relational history reduce or amplify disparities, and can post-processing fix them? | Relational history **reduces** every gender and age gap at a matched 20% flag rate. Withholding gender/age (unawareness) narrows gender gaps but **widens** age gaps through proxies. TPR-parity post-processing closes the equal-opportunity gap to ≈0.001 (gender) / ≈0.009 (age) at near-zero macro-F1 cost. |

Caveat on Q4: the mitigation uses group-specific thresholds, i.e. it uses a protected attribute at decision time, which is restricted in US consumer credit (ECOA / Reg B). It is a trade-off analysis, not a deployable policy.

## Model ablation

| Model | Estimator | Features |
|-------|-----------|----------|
| A | Logistic regression | Application only |
| B | Logistic regression | Application + relational |
| C | LightGBM | Application only |
| D | LightGBM | Application + relational |

Phase 5 adds the "unaware" variants C_U and D_U, which withhold `CODE_GENDER`, `DAYS_BIRTH` and `RATIO_EMPLOYED_TO_BIRTH`.

## Repository layout

```
credit_default_project/
├── data/
│   ├── raw/                 <- Kaggle CSVs (not tracked)
│   ├── processed/           <- feature matrices, OOF predictions, SHAP values (not tracked)
│   └── splits/              <- fixed 5-fold indices (not tracked)
├── models_cache/            <- saved LightGBM boosters (not tracked)
├── notebooks/               <- 01 EDA, 02 profiling, 03 ablation, 04 SHAP, 05 fairness
├── reports/
│   ├── figures/             <- PNG figures used in the paper
│   └── tables/              <- CSV / LaTeX result tables
├── src/
│   ├── config.py            <- paths and constants
│   ├── features/            <- relational aggregation, domain ratios, feature builder
│   ├── clustering/          <- preprocessing, K-Means, cluster profiling (Phase 2)
│   ├── models/              <- logistic, LightGBM, 5-fold trainer (Phase 3)
│   ├── explainability/      <- exact TreeSHAP, tipping points, subgroup SHAP (Phase 4)
│   ├── fairness/            <- audit, Fairlearn mitigation, Pareto sweep (Phase 5)
│   └── utils/               <- splitting, metrics and paired tests, memory helpers
├── walkthroughs/task_completion.md
├── PROJECT_PLAN.md
└── requirements.txt
```

## Setup

Developed on Python 3.14 (macOS, 10 cores, 16 GB RAM). Key versions: pandas 3, polars, scikit-learn 1.9, lightgbm 4.7, fairlearn 0.15, shap.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Download the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) files into `data/raw/` (`application_train.csv`, `bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `POS_CASH_balance.csv`, `credit_card_balance.csv`, `installments_payments.csv`). The notebooks additionally need `pip install jupyter`.

## Reproducing the pipeline

Run from the repository root. Every stage caches its output, so re-runs skip finished work (pass `--force` where offered).

```bash
# Phase 1: features and leak-free folds
python -m src.features.build_features        # train_baseline / train_relational parquet
python -m src.utils.splitting                # 5-fold StratifiedKFold indices (seed 42)

# Phase 2: unsupervised profiling (Q3)
python -m src.clustering.run_phase2 --feature-set relational --fold 0

# Phase 3: classification ablation (Q1)
python -m src.models.trainer train A B C D
python -m src.models.trainer evaluate

# Phase 4: SHAP explainability (Q2)
python -m src.explainability.run_phase4

# Phase 5: fairness (Q4)
python -m src.models.trainer train C_U D_U
python -m src.fairness.auditor
python -m src.fairness.mitigation
```

Outputs land in `reports/figures/` and `reports/tables/`. The notebooks in `notebooks/` read those artefacts and retrain nothing.

## Method notes

- **No leakage.** Folds are fixed before modelling. Scalers, imputers, PCA, K-Means and the fairness `ThresholdOptimizer` are fitted on training folds only; mitigation is cross-fitted.
- **Relational features.** Two-stage aggregation (e.g. monthly balance → loan → applicant) over bureau and previous-application tables, plus 18 domain ratios and two history flags (`BUREAU_HAS_HISTORY`, `PREV_HAS_HISTORY`) to separate "no history" from "zero".
- **Metrics.** PR-AUC is primary because of the 8% default rate. Significance is reported four ways: paired t, exact Wilcoxon (p floor 0.0625 at N = 5), Nadeau–Bengio corrected t, and a paired bootstrap on pooled OOF predictions.
- **SHAP.** Exact path-dependent TreeSHAP via LightGBM `pred_contrib=True`, verified identical to `shap.TreeExplainer` (max |diff| = 0).
- **Fairness.** Gender and age (<25, 25–34, 35–49, 50+) audited with Fairlearn `MetricFrame` at a matched top-20% flag rate. Cost of fairness is measured with macro-F1 and balanced accuracy, because PR-AUC of a randomised classifier is unreliable.

## Known limitations

- Models are untuned by design (fair ablation), so absolute scores are below tuned Kaggle solutions.
- Plan Task 1.4 listed `ACTIVE_TO_CLOSED_BUREAU_RATIO` and `DPD_VELOCITY_12M`; they were not engineered.
- Fairness analysis is single-attribute (no gender × age intersection), and the cluster structure is soft.
- Only `application_train` is used for evaluation; the Kaggle test set has no labels.
