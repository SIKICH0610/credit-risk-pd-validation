# Retail Credit PD Scorecard & Model Assessment

An SR 11-7 style probability-of-default model build and independent validation on
LendingClub public loan data (2007–2018Q4, ~1.3M resolved loans), plus a portfolio
credit-loss simulation driven by the model's own predictions.

## Results at a glance

| Component | Key numbers |
|---|---|
| **Champion scorecard** (WOE + logistic, 5 application-time features) | OOT AUC **0.694**, KS **0.279** |
| **XGBoost challenger** (same features / extended set) | OOT AUC 0.697 / **0.705** |
| **Stability & calibration** | Score PSI train→OOT **0.003**; systematic under-prediction in every decile driven by base-rate drift (17.0% → 20.2%) |
| **Reject inference** (score extrapolation, 3.05M scored rejects) | Inferred reject PD **1.23×** accepts; through-the-door bad rate **20.3%** vs 17.0% accepted-only |
| **Copula loss simulation** (10k obligors, 100k paths, ρ=0.15) | 99.9% VaR **0.587**, ES **0.633**, **+1.7%** vs Vasicek asymptotic benchmark |

## Repository contents

| File | Role |
|---|---|
| `tier0_data_foundation.py` | Data foundation: target definition (right-censoring exclusions), vintage labels, chronological train/OOT split, predictor screening |
| `tier1_scorecard_vs_challenger.ipynb` | Scorecard build (WOE/IV), XGBoost challenger, full validation suite (AUC/KS, calibration, PSI, vintage curves), validation verdict |
| `tier2_reject_inference.ipynb` | Approval-selection bias quantification against 27.6M rejected applications |
| `tier3_copula_var.py` | One-factor Gaussian copula Monte Carlo; VaR/ES vs Vasicek closed form |
| `oot_scorecard_pd.npy` | Scorecard PD predictions on the OOT window (input to the copula simulation) |

Notebooks are committed with executed outputs, so results are viewable on GitHub
without running anything.

## Design decisions worth noting

- **Chronological OOT, never random splits** — random splits leak future information
  and mix resolved with unresolved loan lifecycles.
- **Post-2015 vintages are excluded entirely**: with data ending 2018Q4 they are too
  young to resolve representatively (the vintage-curve chart makes the censoring
  artifact visible).
- **`int_rate` / `grade` are deliberately excluded** as features — they encode
  LendingClub's own risk assessment, and using them would make the model circular.
- **Missingness is treated as signal** (MNAR): WOE binning gives missing values their
  own bin instead of imputing them away.
- **No hyperparameter tuning** — the champion/challenger comparison is structural,
  and tuning would spend validation data without changing the conclusion.
- **Reject inference quantifies, it does not repair**: its identifying assumption
  (equal risk at equal characteristics) is untestable, so the finding enters as a
  documented limitation rather than an augmented retraining.

## Reproducing

1. Download the LendingClub dataset (Kaggle: *"Lending Club Loan Data"* /
   `accepted_2007_to_2018Q4.csv` and `rejected_2007_to_2018Q4.csv`) and place both
   CSVs in `data/` (gitignored; ~3.5 GB uncompressed).
2. `pip install -r requirements.txt`
3. Run the notebooks top to bottom (`tier1` ≈ 6 min, `tier2` ≈ 6 min on a laptop),
   then `python tier3_copula_var.py` (≈ 1 min).

Python 3.11, pandas 3.x.
