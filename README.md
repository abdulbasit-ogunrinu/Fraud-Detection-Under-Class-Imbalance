# Fraud Detection Under Class Imbalance

Cost-sensitive credit-card fraud detection on the European Credit Card Fraud Detection dataset (ULB/Kaggle). This README contains the full technical report.

## Executive summary

This project asks a practical question: **at what fraud probability should a transaction be blocked or sent for investigation, once both missed fraud and false alarms have a price?** Using 283,726 unique transactions from the European Credit Card Fraud Detection dataset, I trained and compared 20 model–resampling combinations, selected a model and threshold on a held-out validation set, and evaluated the frozen policy once on an untouched test set.

The headline findings are:

- **Imbalance is extreme but not the binding constraint.** Fraud is 0.167% of transactions (1 in 598) and 0.233% of transaction value. A "predict everything legitimate" model achieves 99.833% accuracy while detecting nothing, so the project evaluates precision, recall, F1 and PR-AUC instead.
- **The PR-AUC leader is LightGBM with Random oversampling** at **0.8864**, a practical dead heat with the best un-resampled run (XGBoost, 0.8863; gap +0.00002). The operating model is **XGBoost with No resampling**, chosen because it had the lowest validation cost among the PR-AUC finalists. Test PR-AUC is **0.8278** (95% bootstrap CI 0.748–0.901). Gradient boosting consistently outperformed logistic regression and random forest, and aggressive undersampling destroyed too much information.
- **Resampling is secondary to threshold choice.** The top two configurations differ by 0.00002 PR-AUC, none of the top five uses SMOTE, and three of the five use no resampling or only class weighting. Undersampling to 1:1 is clearly harmful. With 170k training rows, the extra signal from SMOTE or oversampling is small compared with the effect of where the decision threshold is placed.
- **Under the base cost assumption** ($25 per false-positive investigation, transaction amount as loss exposure), the cost-minimising threshold on validation is **0.068**. On test it catches **80.0% of fraud** at **87.4% precision**, with **11 false positives** and **19 missed frauds**, for an estimated **$4,062**. That is **72.5% below** the cost of investigating nothing ($14,766), but slightly **more expensive than the default 0.50 threshold** ($3,837).
- **The validation-optimal threshold did not replicate on test.** It lowered validation cost by 4.7% relative to 0.50, yet raised test cost by 5.8%. The difference is well inside the bootstrap uncertainty, and it is the most important caution in the project: with 94 validation frauds, the exact cost-minimising cutoff cannot be identified reliably. The default 0.50 remains a strong high-precision operating point; the broad cost-flat region, not a single decimal, is the deliverable.
- **Alert capacity is a separate decision from the probability threshold.** Reviewing only the top 10 highest-risk transactions catches 10 frauds (100.0% precision); the top 50 catches 49 (98.0%); the top 100 catches 77 (77.0%). The top 1% achieves 14.3% precision, concentrating fraud roughly 85× above the 0.167% base rate.
- **The operating threshold is sensitive to cost assumptions**: it falls when alerts are cheap and rises when they are expensive. The result is therefore a *policy recommendation conditional on costs*, not a universal 0.5 replacement.
- **Temporal validation is weaker than a random split.** Re-training on the first 60% of the timeline and testing on the final 20% lowers PR-AUC from 0.8278 to 0.8032 and recall from 80.0% to 68.9%. Estimated cost happens to be slightly lower ($3,731 vs $4,062), but the two test periods contain different frauds and amounts, so the cost figures are not directly comparable. With only two days of data this is a warning, not a long-term drift estimate.

The recommended operating policy is summarised in Section 10: use the selected gradient-boosted model to rank transactions, set the alert threshold from an explicit cost-per-alert assumption, review a capacity-constrained top-k queue, and recalibrate both probabilities and costs as evidence accumulates.

---

## 1. Introduction

### 1.1 Problem statement

Credit-card fraud is rare relative to legitimate activity. In this dataset only 473 of 283,726 unique transactions are fraudulent (0.167%). A classifier that labels every transaction legitimate would be 99.833% accurate and completely useless. The practical problem is therefore not accuracy but **which small set of transactions to interrupt**, given that:

- missing a fraudulent transaction usually costs the issuer the transaction value (and possibly fees and customer remediation);
- flagging a legitimate transaction costs investigation time, can delay a legitimate purchase, and may damage the customer relationship.

These two errors have different prices, and the prices change the best decision threshold. A model that outputs a fraud probability is only half of a fraud system; the other half is the policy that converts probabilities into alerts.

### 1.2 Aim and research questions

The aim is to develop and evaluate a fraud detection model that handles severe class imbalance, compares resampling strategies, and identifies a **cost-sensitive classification threshold** that balances fraud losses against false-positive investigation costs.

The analysis addresses the project's research questions directly:

| # | Question | Where it is answered |
|---|---|---|
| 1 | How severe is class imbalance? | Section 2.3, Figure 1 |
| 2 | Which features separate fraud from legitimacy? | Sections 2.4–2.6, Figure 5, Section 7 |
| 3 | How do resampling strategies affect performance? | Sections 3.2, 4.1–4.3 |
| 4 | Which model gives the strongest precision–recall trade-off? | Sections 4.1–4.2, Figure 6 |
| 5 | How does the threshold affect detection and false alarms? | Section 5, Figure 11 |
| 6 | Which threshold minimises estimated total cost? | Sections 5.1–5.4, Figures 10 and 13 |
| 7 | How well are the top 10/50/100 alerts prioritised? | Section 6, Figure 15 |
| 8 | How does performance change across periods? | Section 8, Figure 18 |

### 1.3 Contribution

The project contributes a reproducible end-to-end pipeline rather than a single model score:

1. a leakage-safe experimental design in which resampling, scaling and threshold selection never see validation or test data;
2. a 20-cell comparison of four model families and five imbalance strategies, with 5-fold cross-validation of the strongest configurations;
3. an exact, amount-weighted cost curve over every observed score cutoff, with explicit cost scenarios and bootstrap uncertainty;
4. a capacity-oriented top-k evaluation that translates model scores into an investigation queue;
5. calibration, day-by-day and chronological holdout checks that quantify how fragile a two-day fraud benchmark can be.

---

## 2. Data and exploratory analysis

### 2.1 Source and scope

The dataset is the **European Credit Card Fraud Detection** dataset from the ULB Machine Learning Group (September 2013), distributed through Kaggle and mirrored on Hugging Face for scripted access. It contains transactions made by European cardholders over **47.998 hours**. Features are:

- `Time`: seconds since the first transaction (0–172,792);
- `V1`–`V28`: 28 anonymised principal components from a PCA transformation of the original features;
- `Amount`: transaction amount;
- `Class`: 1 for fraud, 0 for legitimate.

The dataset is a benchmark, not a production sample. Two limitations shape every conclusion:

1. **Anonymised features.** The PCA components have no reliable business meaning. Importance can be measured, but not translated into rules such as "foreign merchant" or "new device".
2. **Two days only.** There is no weekly, monthly or seasonal coverage. A chronological holdout within 48 hours is a minimal drift check, not evidence of long-run stability.

### 2.2 Cleaning, duplicates and quality

The raw file contains 284,807 rows and 492 frauds. Quality checks found:

- **No missing cells** and no negative amounts;
- **1,081 exact duplicate rows**, of which **19 are fraudulent**;
- 1,825 zero-amount transactions, including **25 fraudulent** ones (card-testing-like behaviour);
- no impossible timestamps or class values.

Exact duplicates were removed **before splitting**, leaving **283,726 unique transactions and 473 frauds (0.1667%)**. Removing duplicates prevents identical rows from appearing in both training and test data, which would leak information and inflate apparent performance. The cleaned dataset is the basis for every result below. The cost analysis later treats zero-amount fraud as zero direct loss, a limitation discussed in Section 9.

| Split | Rows | Frauds | Legitimate | Prevalence | Imbalance |
|---|---|---|---|---|---|
| raw | 284,807 | 492 | 284,315 | 0.1727% | 1 : 577.9 |
| clean | 283,726 | 473 | 283,253 | 0.1667% | 1 : 598.8 |
| train | 170,235 | 284 | 169,951 | 0.1668% | 1 : 598.4 |
| valid | 56,745 | 94 | 56,651 | 0.1657% | 1 : 602.7 |
| test | 56,746 | 95 | 56,651 | 0.1674% | 1 : 596.3 |

The modelling split is a stratified 60/20/20 train/validation/test partition. Prevalence is preserved to within a few hundredths of a percentage point in every split, so validation and test remain realistically imbalanced. Resampling is applied only inside the training partition.

### 2.3 How severe is the imbalance?

![Figure 1 — Class imbalance: 473 frauds in 283,726 transactions](outputs/figures/fig01_class_imbalance.png)

*Figure 1 — Fraud is 0.167% of transactions and 0.233% of value. A trivial all-legitimate classifier would be 99.83% accurate.*

The imbalance ratio is **599 legitimate transactions for every fraudulent one**. Fraud accounts for **0.1667% of transactions** but **0.233% of transaction value**: fraudulent transactions are not only rare, they are also somewhat larger on average, though the median fraud is smaller (Section 2.4).

This has two consequences. First, accuracy and ROC-AUC can look reassuring while the model is operationally useless; the project therefore treats **PR-AUC as the primary ranking metric**. Second, a small number of false positives can dominate the customer experience even when precision looks acceptable in percentage terms: at a 0.1% precision, one million transactions generate a thousand false alerts.

### 2.4 Transaction amounts

| Class | Transactions | Mean | Median | 95th pct | Max | Total value | Share of value |
|---|---|---|---|---|---|---|---|
| Legitimate | 283,253 | 88.41 | 22.00 | 365.00 | 25,691.16 | 25,043,410 | 99.767 |
| Fraud | 473 | 123.87 | 9.82 | 655.82 | 2,125.87 | 58,591 | 0.233 |

Amounts are heavy-tailed. The mean legitimate amount is $88.41, but the median is $22.00; the 95th percentile is $365. Fraudulent amounts are bimodal: the median fraud is only **$9.82**, while the mean is **$123.87** and the 95th percentile is $655.82. Figure 2 shows both the many very small frauds and the heavier upper tail.

![Figure 2 — Amount distributions by class](outputs/figures/fig02_amount_distribution.png)

*Figure 2 — Amounts are heavy-tailed and fraud is bimodal: many tiny amounts and a heavier upper tail.*

This matters for cost-sensitive decisions. If the amount is used as the loss proxy, a missed $2 fraud and a missed $2,000 fraud should not carry the same penalty, and 25 zero-amount frauds contribute no direct loss under the chosen cost function. A production system would add a fixed chargeback/operational cost per fraud to avoid valuing those cases at zero.

### 2.5 Amount bands and fraud rate

| Amount band | Transactions | Frauds | Fraud rate |
|---|---|---|---|
| 0–1 | 30,331 | 171 | 0.564% |
| 1–10 | 69,490 | 67 | 0.096% |
| 10–50 | 90,327 | 55 | 0.061% |
| 50–100 | 37,179 | 55 | 0.148% |
| 100–500 | 47,290 | 91 | 0.192% |
| 500–1k | 6,174 | 25 | 0.405% |
| >1k | 2,935 | 9 | 0.307% |

Fraud rate is not monotonic in amount. It is highest in the **$0–1 band (0.564%)**, driven by small and zero-amount test transactions, dips to 0.061% in the $10–50 band, and rises again to 0.405% for $500–1,000 transactions. A simple "large amount = fraud" rule would miss the small-value clusters entirely.

### 2.6 Temporal patterns

![Figure 3 — Volume and fraud over the 48-hour window](outputs/figures/fig03_time_patterns.png)

*Figure 3 — Transactions follow an intraday cycle; fraud is concentrated in low-volume night hours.*

Transaction volume has a strong intraday cycle. Fraud is concentrated in low-volume hours: **02:00 has a 1.45% fraud rate**, 4.5–9 times the overall prevalence, and 04:00 has 1.04%. This is consistent with fraudsters exploiting quiet periods, but with only two days the pattern should be treated as descriptive, not causal.

### 2.7 Which features carry signal?

| Feature | Correlation with fraud | Direction |
|---|---|---|
| V17 | -0.313 | Higher values → less fraud |
| V14 | -0.293 | Higher values → less fraud |
| V12 | -0.251 | Higher values → less fraud |
| V10 | -0.207 | Higher values → less fraud |
| V16 | -0.187 | Higher values → less fraud |
| V3 | -0.182 | Higher values → less fraud |
| V7 | -0.172 | Higher values → less fraud |
| V11 | +0.149 | Higher values → more fraud |
| V4 | +0.129 | Higher values → more fraud |
| V18 | -0.105 | Higher values → less fraud |

![Figure 4 — Correlations among the most class-relevant features](outputs/figures/fig04_feature_correlation.png)

*Figure 4 — The strongest components are only moderately correlated with fraud and largely uncorrelated with each other; Amount and Time carry little linear signal.*

The strongest univariate signals are **V17 (r = −0.313), V14 (−0.293), V12 (−0.251), V10 (−0.207) and V16 (−0.187)**. These correlations are modest: no single component separates fraud cleanly, which is why a multivariate model is necessary. `Amount` has an almost negligible linear correlation with the label, and `Time` even less, but both can still contribute nonlinearly and in interaction with the PCA components.

![Figure 5 — Top PCA components by class](outputs/figures/fig05_top_feature_distributions.png)

*Figure 5 — The strongest components shift the fraud distribution, but overlap remains substantial.*

Because V1–V28 are principal components, the correct interpretation is statistical: these directions of variation are associated with fraud, but the underlying behaviours are unknown. Section 7 uses SHAP and permutation importance to show *which* components the selected model relies on, while repeating this limitation.

### 2.8 What the EDA implies for modelling

The EDA motivates four design choices:

1. **Do not use accuracy.** The all-legitimate classifier is 99.833% accurate.
2. **Do not oversample the test set.** The real prevalence is the evaluation target.
3. **Model non-linearity.** The PCA components interact; tree ensembles should outperform a linear baseline.
4. **Value-aware evaluation.** Amounts vary by three orders of magnitude, so cost analysis should weight errors by exposure rather than count them equally.

---

## 3. Methodology

### 3.1 Split and leakage control

The cleaned data is split once into **60% training, 20% validation and 20% test** using stratification on `Class` with seed 42. The roles are strict:

- **Training (170,235 rows, 284 frauds):** model fitting, resampling, scaling, class weights.
- **Validation (56,745 rows, 94 frauds):** model selection, threshold selection, calibration fitting, cost-scenario comparison.
- **Test (56,746 rows, 95 frauds):** one final evaluation of the frozen model and policy. No test label is used to choose a model, feature, hyperparameter or threshold.

Resampling is applied **inside the training partition only**. For logistic regression, the scaler is fitted on the training rows before resampling, so synthetic points do not influence the scaling statistics. For the 5-fold cross-validation of finalist configurations, resampling is applied separately inside each training fold, and the held-out fold keeps its natural prevalence.

### 3.2 Imbalance strategies

Five strategies are compared, all with fixed model hyperparameters so that the resampling effect is isolated:

| Strategy | What happens to the training data | Why it is included |
|---|---|---|
| No resampling | Original 1:598 distribution | Baseline; lets the model and threshold handle imbalance |
| Class weighting | No row changes; fraud class weight ≈ 598 in the loss | Tests whether re-weighting is enough |
| Random undersampling | Majority reduced to 1:1 with the minority | Tests the cost of discarding legitimate behaviour |
| Random oversampling | Fraud rows duplicated until they are 10% of majority | Tests duplication without synthetic geometry |
| SMOTE | Synthetic frauds generated until 10% of majority, k = 5 | Tests local interpolation of the minority class |

The oversampling and SMOTE intensities are deliberately **10% rather than 1:1**. At 1:1, the training set would contain roughly 170,000 synthetic or duplicated fraud rows, which heavily distorts predicted probabilities and adds substantial compute without necessarily improving ranking. Undersampling uses 1:1 because that is the standard interpretation of "random undersampling"; its information loss is part of what the experiment measures.

### 3.3 Models

Four model families are compared:

| Model | Role | Key settings |
|---|---|---|
| Logistic regression | Interpretable linear baseline | Standardised features, C = 1.0, L2, max_iter = 3,000 |
| Random forest | Non-linear bagged trees | 300 trees, depth 12, min_samples_leaf 2, sqrt features |
| XGBoost | Gradient-boosted trees | 500 rounds, depth 5, learning rate 0.05, hist, PR-AUC eval metric |
| LightGBM | Fast gradient boosting | 600 rounds, 31 leaves, learning rate 0.05, min_child_samples 20 |

Class weighting is implemented as `class_weight='balanced'` for logistic regression, `balanced_subsample` for random forest, and `scale_pos_weight = negatives/positives` for the two boosting libraries. Hyperparameters were fixed in advance rather than tuned on validation, because the goal is to compare imbalance strategies and thresholds, not to win a leaderboard. This keeps the experiment honest and reproducible.

### 3.4 Evaluation metrics

Because the positive class is rare, the project reports:

- **PR-AUC (average precision)** — the primary ranking metric; it rewards finding frauds at the top of the score distribution and ignores the enormous number of easy true negatives.
- **ROC-AUC** — discriminatory power across all thresholds, reported for comparability but not used for selection.
- **Precision, recall and F1 at a stated threshold** — operational behaviour.
- **Confusion matrix** — absolute counts of missed fraud and false alarms.
- **Brier score and calibration curves** — whether a score of 0.2 means a 20% fraud risk.
- **Precision@k, recall@k and lift** — performance under investigation-capacity constraints.
- **Bootstrap confidence intervals** — sampling uncertainty, which is material with only 95 test frauds.

### 3.5 Cost model

The cost of a threshold $t$ is defined as:

$$
\text{TotalCost}(t) = \sum_{i \in FN(t)} \text{Amount}_i \times \lambda + C_{FP} \times FP(t)
$$

where $FN(t)$ is the set of fraudulent transactions scored below $t$, $FP(t)$ is the number of legitimate transactions scored at or above $t$, $\lambda$ is a loss multiplier, and $C_{FP}$ is the assumed cost of investigating one false alert.

**Base assumptions.** $C_{FP} = \$25$ and $\lambda = 1.0$. The $25 figure is a planning assumption for a short manual review, including some customer-friction cost; it is not supplied by the dataset. The transaction amount is used as gross fraud exposure with **no recovery, no chargeback fee and no fixed case cost**.

**Scenarios.** To avoid hiding the assumption inside a single number, the analysis evaluates $C_{FP} \in \{\$5, \$15, \$25, \$50, \$100\}$ crossed with $\lambda \in \{0.5, 1.0\}$, and a finer sensitivity curve for $C_{FP}$ from $1 to $200 and $\lambda \in \{0.5, 1.0, 1.5, 2.0\}$.

The cost curve is computed **exactly at every unique predicted probability**, not only on a coarse grid. This matters because fraud scores are concentrated near zero: a grid step of 0.05 can miss the true minimum.

### 3.6 Threshold selection protocol

1. Fit the model on training data.
2. Score the validation set.
3. For each cost scenario, compute the exact total-cost curve on validation and choose the threshold with minimum cost (ties resolved toward fewer alerts).
4. Freeze the threshold and apply it unchanged to the test set.
5. Report test precision, recall, false positives, false negatives, alert rate and cost.
6. Compare against the default 0.50 threshold and the F1-optimal threshold, both also chosen on validation.
7. Bootstrap the validation set to show how uncertain the threshold itself is.

The test set is never used to move the threshold. This is the most important guard against an optimistic "optimal threshold" claim.

### 3.7 Top-k alert prioritisation

For an investigation team with fixed capacity, transactions are ranked by predicted fraud probability and the top $k$ are reviewed:

$$
\text{Precision@}k = \frac{\text{fraudulent transactions in the top }k}{k}
$$

The analysis reports Precision@10, @50 and @100, top 0.1% and top 1%, the share of all test frauds captured, the fraud value captured, lift over random review, and Wilson 95% confidence intervals. It also reports how many alerts are needed to capture 50%, 80% and 90% of fraud. Because the test split is a random 20% sample spanning both days, top-$k$ counts are also expressed as per-day equivalents.

### 3.8 Calibration and temporal robustness

**Calibration.** Resampling and class weights change the effective prior seen by the model, so a raw score of 0.8 may not mean an 80% fraud risk. Reliability curves and the Brier score are computed before and after isotonic calibration fitted on validation. The calibrated mapping is reported for the operating threshold; the threshold decision itself is rank-based, so a monotone calibration does not change which transactions are flagged if the threshold is transformed consistently.

**Temporal robustness.** Two checks are performed:

1. **Day-by-day:** the main model's test predictions are split into day 1 and day 2, and PR-AUC, recall and precision are recomputed.
2. **Chronological holdout:** the selected configuration is retrained on the first 60% of the timeline, thresholded on the next 20%, and tested on the final 20%. This removes the random split's ability to place near-duplicate, time-adjacent transactions in both training and test.

Neither check substitutes for a multi-month out-of-time validation; they simply make the limitation visible.

---

## 4. Results: models and imbalance strategies

### 4.1 Validation ranking

Table 4.1 ranks all 20 configurations by validation PR-AUC. The full comparison is repeated in Appendix B.

| # | Model | Strategy | Val PR-AUC | Val ROC-AUC | Val prec @0.5 | Val rec @0.5 | Test PR-AUC |
|---|---|---|---|---|---|---|---|
| 1 | LightGBM | Random oversampling | 0.8864 | 0.9776 | 0.909 | 0.851 | 0.8237 |
| 2 | XGBoost | No resampling | 0.8863 | 0.9765 | 0.975 | 0.830 | 0.8278 |
| 3 | LightGBM | No resampling | 0.8845 | 0.9767 | 0.975 | 0.840 | 0.8223 |
| 4 | XGBoost | Class weighting | 0.8844 | 0.9733 | 0.930 | 0.851 | 0.8267 |
| 5 | XGBoost | Random oversampling | 0.8842 | 0.9751 | 0.931 | 0.862 | 0.8179 |
| 6 | LightGBM | SMOTE | 0.8812 | 0.9739 | 0.900 | 0.862 | 0.8207 |
| 7 | Random Forest | Random oversampling | 0.8798 | 0.9689 | 0.899 | 0.851 | 0.8172 |
| 8 | XGBoost | SMOTE | 0.8794 | 0.9764 | 0.899 | 0.851 | 0.8223 |
| 9 | Random Forest | No resampling | 0.8769 | 0.9679 | 0.905 | 0.809 | 0.7930 |
| 10 | Random Forest | SMOTE | 0.8756 | 0.9718 | 0.863 | 0.872 | 0.8167 |
| 11 | Random Forest | Class weighting | 0.8635 | 0.9742 | 0.889 | 0.851 | 0.8021 |
| 12 | Random Forest | Random undersampling | 0.8058 | 0.9745 | 0.053 | 0.894 | 0.7115 |
| 13 | Logistic Regression | No resampling | 0.8026 | 0.9733 | 0.877 | 0.681 | 0.6951 |
| 14 | Logistic Regression | Random oversampling | 0.7885 | 0.9784 | 0.429 | 0.894 | 0.6657 |
| 15 | Logistic Regression | SMOTE | 0.7845 | 0.9774 | 0.426 | 0.894 | 0.6630 |
| 16 | Logistic Regression | Class weighting | 0.7654 | 0.9790 | 0.054 | 0.904 | 0.7217 |
| 17 | LightGBM | Random undersampling | 0.6497 | 0.9803 | 0.037 | 0.915 | 0.6348 |
| 18 | XGBoost | Random undersampling | 0.5622 | 0.9795 | 0.037 | 0.926 | 0.5880 |
| 19 | LightGBM | Class weighting | 0.5329 | 0.8788 | 0.685 | 0.787 | 0.4943 |
| 20 | Logistic Regression | Random undersampling | 0.4615 | 0.9742 | 0.028 | 0.915 | 0.3586 |

Several patterns stand out:

- **Gradient boosting leads.** The top six validation ranks are all gradient-boosted models, at 0.881–0.886 PR-AUC. Logistic regression peaks at 0.803; random forest peaks at 0.880 but trains roughly seven times slower.
- **The PR-AUC leader is LightGBM with Random oversampling** (0.8864), but the margin over the best un-resampled run is only **+0.00002** and the top two configurations are 0.00002 apart. This challenges the assumption that severe imbalance always requires synthetic minority data. With 170k training rows and 284 frauds, the boosted trees already learn a useful ranking from their own objective (and, when used, the class weight); resampling adds little and can hurt calibration.
- **The operating model is chosen on cost, not PR-AUC.** Because the leading configurations are practically indistinguishable (the top two differ by 0.00002 PR-AUC and their cross-validation intervals overlap heavily), the final model is selected by validation cost under the base scenario. That selects **XGBoost with No resampling** (validation cost $1,911), which happens to be an un-resampled model.
- **Undersampling is destructive.** Reducing the majority to 1:1 leaves roughly 568 training rows and drops PR-AUC sharply (logistic regression 0.462, XGBoost 0.562, LightGBM 0.650). The random forest degrades least because bagging is relatively robust to small samples, but it still trails its un-resampled counterpart.
- **Random forest is competitive but not best.** Its best validation PR-AUC (0.880) is close to the boosting models, but it is much slower to train (about 140 s versus 20 s for boosting on this machine).
- **LightGBM with class weighting is unstable.** Its validation PR-AUC falls to 0.533 despite the same weighting working well for XGBoost. This is a useful warning: "class weighting" is not a single, model-independent intervention. The interaction between `scale_pos_weight`, leaf constraints and the boosting schedule changes the fitted function.
- **The test column generally sits below validation** by a few points, consistent with a finite, harder test sample. The ranking at the top remains stable; that is the relevant check for model selection.

### 4.2 Precision–recall curves

![Figure 6 — Precision–recall curves](outputs/figures/fig06_pr_curves.png)

*Figure 6 — (a) Models under no resampling (the operating configuration); (b) strategies for XGBoost. Validation set.*

Figure 6(a) compares the four models under the no-resampling setting used by the operating model. The boosting curves stay above the alternatives through most of the recall range; at high recall all models converge toward the base rate, which is unavoidable when only 0.167% of transactions are fraudulent. Figure 6(b) shows that the strategy curves for XGBoost are close together at the top: the choice of threshold and the choice of model matter more than the choice of resampler.

![Figure 7 — ROC curves](outputs/figures/fig07_roc_curves.png)

*Figure 7 — ROC curves are high and visually close; PR curves are more discriminating for a rare positive class.*

ROC curves (Figure 7) look strong — around 0.97–0.98 ROC-AUC — but they compress the story because the false-positive rate remains tiny until very high recall. The PR view is the operationally relevant one. A model can have a near-perfect ROC-AUC and still produce an unmanageable number of false alerts at the precision required for manual review.

![Figure 8 — PR-AUC heatmap](outputs/figures/fig08_pr_auc_heatmap.png)

*Figure 8 — Validation PR-AUC for all 20 model × strategy combinations.*

The heatmap makes the interaction visible: undersampling is the only strategy that consistently damages every model, while class weighting ranges from helpful (XGBoost) to harmful (LightGBM). There is no single "best resampling method" independent of the model.

### 4.3 Cross-validation of finalist configurations

| Model | Strategy | CV PR-AUC (mean ± SD) | CV ROC-AUC (mean ± SD) |
|---|---|---|---|
| LightGBM | Random oversampling | 0.8445 ± 0.0844 | 0.9777 ± 0.0155 |
| XGBoost | No resampling | 0.8413 ± 0.0838 | 0.9822 ± 0.0115 |
| LightGBM | No resampling | 0.8344 ± 0.0773 | 0.9838 ± 0.0126 |

The three strongest validation configurations were re-fitted with 5-fold stratified cross-validation on the training partition, with resampling inside each fold. The cross-validated means (0.834–0.845) are 4–5 points below the single validation result and the fold-to-fold standard deviation is large (0.077–0.084) because each training fold contains only ~227 frauds across 136k rows and the held-out folds contain ~57. The *ranking* is preserved — LightGBM/oversampling, XGBoost/no resampling, LightGBM/no resampling — which is the relevant check, but the absolute single-split validation number is optimistic.

![Figure 9 — Score distributions on test](outputs/figures/fig09_score_distribution.png)

*Figure 9 — Legitimate scores pile up near zero; fraud scores are spread, so every threshold trades recall for false alerts.*

Figure 9 shows why threshold choice matters. Legitimate transactions produce a large mass near zero with a long tail; frauds are spread across the score range, with a substantial minority receiving low scores. Any threshold is therefore a compromise, and the cost trade-off is continuous rather than a clean separation.

---

## 5. Cost-sensitive threshold optimisation

### 5.1 The base case

![Figure 10 — Total cost versus threshold](outputs/figures/fig10_cost_vs_threshold.png)

*Figure 10 — Exact validation cost curves. Dots mark the minimum for each scenario.*

Under the base assumptions ($25 per false alert, loss = 1.0 × amount), the validation cost curve has an interior minimum at **0.068**. The minimum is not at 0.50 and not at the prevalence-like threshold of 0.0017; it sits where the marginal fraud risk of the next alert approximately equals the cost of reviewing it.

On validation, that threshold catches **86.2%** of fraud with **90.0%** precision, **9** false positives and a total cost of **$1,911** — about 4.7% below the default 0.50 threshold on the same data. On the untouched test set:

| Metric | Value |
|---|---|
| Threshold | 0.068 |
| Recall (fraud captured) | 80.0% |
| Precision | 87.4% |
| False positives | 11 |
| False negatives | 19 |
| Alert rate | 0.15% of transactions |
| Missed fraud exposure | see cost table |
| Total estimated cost | **$4,062** |

The threshold is not "optimal" in an abstract sense; it is optimal **for the stated cost ratio and this validation sample**. The next sections show how it moves when those assumptions change and how much sampling noise surrounds it.

### 5.2 Default versus F1-optimal versus cost-optimal

| Policy | Threshold | Recall | Precision | False positives | False negatives | Test cost |
|---|---|---|---|---|---|---|
| Do not investigate any transaction (no alerts) | — | 0.0% | — | 0 | 95 | $14,766 |
| Flag every transaction (maximum alerts) | 0.000 | 100.0% | 0.2% | 56,651 | 0 | $1,418,650 |
| Default threshold 0.50 | 0.500 | 74.7% | 98.6% | 1 | 24 | $3,837 |
| F1-optimal threshold (validation) | 0.275 | 76.8% | 96.1% | 3 | 22 | $3,868 |
| Cost-optimal threshold (validation) | 0.068 | 80.0% | 87.4% | 11 | 19 | $4,062 |

![Figure 11 — Precision, recall and alert rate versus threshold](outputs/figures/fig11_threshold_tradeoff.png)

*Figure 11 — Validation trade-off. Lowering the threshold buys recall at the price of precision and a rapidly growing alert queue; the cost optimum sits where the marginal benefit of the next alert equals its cost.*

The policy comparison is the most instructive result in the project, precisely because it contradicts the validation ranking. On validation the cost-optimal threshold is cheaper than 0.50 ($1,911 versus $2,005). On test the ordering reverses:

- Default 0.50: **$3,837**, 74.7% recall, 98.6% precision, 1 false positive.
- F1-optimal (validation): $3,868, 76.8% recall.
- Cost-optimal (validation): **$4,062**, 80.0% recall, 87.4% precision, 11 false positives.

The validation-selected threshold is 5.8% **more expensive on test** than simply keeping the default. This is not a bug in the cost function: it is threshold-selection variance. The validation set contains only 94 frauds, and the test frauds happen to carry different amounts. All three policies sit within a $225 band — about 5.9% of the cheapest policy's cost — and the 95% bootstrap interval for total cost at the selected threshold is $1,324–$7,698, so the data cannot reliably rank them. What the experiment *does* establish is the enormous cost of the two extremes: investigating nothing costs $14,766, and flagging everything costs $25 × 56,746 ≈ $1.42 million.

![Figure 12 — Test confusion matrices](outputs/figures/fig12_confusion_matrices.png)

*Figure 12 — Default 0.50 versus the base-case cost-optimal threshold on the untouched test set.*

The confusion matrices make the operational trade-off concrete. At 0.50 the model is extremely precise: 71 of 72 alerts are fraud, at the cost of 24 missed frauds. At the lower cost-optimal cutoff it catches five more frauds but adds ten false alerts, and the additional missed-fraud exposure saved does not cover those alerts on this particular test sample. This is the central finding of the project: **the threshold is a business decision inside a broad cost-flat region, not a precisely estimable property of the model**.

### 5.3 Cost scenarios

| C_FP | Loss factor | Threshold | Val recall | Val precision | Val cost | Test recall | Test precision | Test FP | Test cost |
|---|---|---|---|---|---|---|---|---|---|
| $5 | 0.5 | 0.068 | 86.2% | 90.0% | $888 | 80.0% | 87.4% | 11 | $1,948 |
| $5 | 1.0 | 0.068 | 86.2% | 90.0% | $1,731 | 80.0% | 87.4% | 11 | $3,842 |
| $15 | 0.5 | 0.068 | 86.2% | 90.0% | $978 | 80.0% | 87.4% | 11 | $2,058 |
| $15 | 1.0 | 0.068 | 86.2% | 90.0% | $1,821 | 80.0% | 87.4% | 11 | $3,952 |
| $25 | 0.5 | 0.591 | 83.0% | 97.5% | $1,027 | 74.7% | 98.6% | 1 | $1,931 |
| $25 | 1.0 | 0.068 | 86.2% | 90.0% | $1,911 | 80.0% | 87.4% | 11 | $4,062 |
| $50 | 0.5 | 0.591 | 83.0% | 97.5% | $1,077 | 74.7% | 98.6% | 1 | $1,956 |
| $50 | 1.0 | 0.591 | 83.0% | 97.5% | $2,055 | 74.7% | 98.6% | 1 | $3,862 |
| $100 | 0.5 | 0.591 | 83.0% | 97.5% | $1,177 | 74.7% | 98.6% | 1 | $2,006 |
| $100 | 1.0 | 0.591 | 83.0% | 97.5% | $2,155 | 74.7% | 98.6% | 1 | $3,912 |

Three patterns stand out across the ten scenarios:

1. **The optimum is a step function, not a smooth curve.** Because the score distribution is close to bimodal — most legitimate transactions score near zero and most frauds near one — the cost-minimising threshold takes only two values in the coarse scenario grid: about 0.07 and about 0.59. Higher false-alarm costs push the optimum to the conservative 0.59 step; cheaper alerts favour the permissive 0.07 step. The finer sensitivity grid in Figure 13 adds two lower steps at very cheap alert costs.
2. **Cheaper alerts buy recall.** At a false-alarm cost of $5 the optimum is 0.07; at $50 or more with full loss it is 0.59, and precision rises from 90.0% to 97.5% while recall falls from 86.2% to 83.0% on validation. The direction is as expected, but the magnitude is discrete.
3. **The test cost is higher than the validation cost at the same threshold.** This is mainly because the test frauds happen to carry different amounts and the model's test scores are slightly weaker; it is a reminder that the validation optimum is an estimate, not a guarantee.

![Figure 13 — Optimal threshold versus false-alarm cost](outputs/figures/fig13_threshold_sensitivity.png)

*Figure 13 — The cost-minimising threshold rises with the assumed cost per false alert and falls with the fraud-loss multiplier (validation set).*

### 5.4 How uncertain is the optimal threshold?

| Quantity | Estimate |
|---|---|
| Optimal threshold (median) | 0.068 |
| Optimal threshold (5th–95th pct) | 0.068 – 0.954 |
| Validation cost at optimum (median) | $1,797 |
| Recall at optimum (median) | 84.8% |
| Recall 5th–95th pct | 75.0% – 90.7% |

Bootstrapping the validation set 200 times gives a median optimal threshold of 0.068, but a 5th–95th percentile range of **0.068–0.954**. The bootstrap distribution is bimodal rather than concentrated: resamples either favour the permissive ~0.07 step or the conservative ~0.95 step, depending on which frauds and amounts are drawn. This is stronger evidence of threshold instability than a merely flat curve would be. The practical implication is the same: the exact cutoff should not be read to three decimal places, and a policy should be chosen from a broad neighbourhood rather than a single bootstrap-unstable point.

| Metric | Point estimate | 95% bootstrap CI |
|---|---|---|
| PR-AUC | 0.828 | 0.748 – 0.901 |
| ROC-AUC | 0.972 | 0.947 – 0.990 |
| Precision | 0.874 | 0.800 – 0.938 |
| Recall | 0.800 | 0.716 – 0.876 |
| F1 | 0.835 | 0.772 – 0.890 |
| False positives | 11 | 5 – 18 |
| False negatives | 19 | 11 – 28 |
| Total cost ($) | 4,062 | 1,324 – 7,698 |

The test metrics themselves carry substantial sampling uncertainty. With 95 test frauds, the PR-AUC 95% bootstrap interval is **0.748–0.901**, and recall at the chosen threshold ranges from 71.6% to 87.6%. The total-cost interval spans $1,324–$7,698. Any comparison of models or thresholds that ignores this uncertainty is overconfident. The project reports point estimates for readability, but the intervals are the honest summary.

### 5.5 What the cost analysis does and does not prove

The cost curve is exact given its assumptions, but the assumptions are doing a lot of work:

- **Amount is not loss.** A fraudulent transaction may be fully recovered, partially recovered, or cost more than its face value in chargebacks and remediation.
- **Zero-amount fraud is invisible to the cost function.** The 25 zero-amount frauds in the cleaned data contribute $0 to missed-fraud loss, even though they may be card-testing events preceding larger fraud.
- **False-alarm cost is a constant.** In reality it depends on alert volume, analyst seniority, queue congestion and customer tenure.
- **No capacity constraint.** The cost optimum may demand more alerts than the team can review; Section 6 addresses that separately.
- **No adversarial response.** Fraudsters adapt; a static threshold is not a strategy.

These are not reasons to avoid cost analysis. They are reasons to make the assumptions explicit, test their sensitivity, and revisit them with real operational data. The scenario table and sensitivity figure are designed for exactly that conversation.

### 5.6 Probability calibration

| Dataset | Scores | Brier score | ECE | Mean predicted | Observed rate |
|---|---|---|---|---|---|
| validation | raw | 0.00030 | 0.0002 | 0.0015 | 0.0017 |
| validation | isotonic | 0.00028 | 0.0001 | 0.0017 | 0.0017 |
| test | raw | 0.00042 | 0.0004 | 0.0013 | 0.0017 |
| test | isotonic | 0.00042 | 0.0002 | 0.0015 | 0.0017 |

Raw scores from the selected model are **close to calibrated in aggregate**, because XGBoost is fitted with a logistic loss on the natural (un-resampled) class distribution. On test, the mean predicted fraud probability is 0.00132 against an observed rate of 0.00167; among alerts at the operating threshold the mean raw score is 0.835 versus an observed precision of 0.874. The model is therefore slightly *under-confident*, not over-confident. The Brier score is 0.00042 and ECE is 0.0004. Isotonic calibration fitted on validation lowers ECE to 0.0002 and leaves the Brier score essentially unchanged (0.00042).

![Figure 14 — Calibration before and after isotonic regression](outputs/figures/fig14_calibration.png)

*Figure 14 — Reliability curves for raw scores and isotonic calibration. The selected no-resampling model is already close to the diagonal; the calibration correction is modest.*

This matters for the resampling comparison: the oversampled and SMOTE variants shift the effective fraud prior and generally need recalibration, whereas the un-resampled XGBoost model does not. Even so, a raw score of 0.5 should not be announced to investigators as exactly "a 50% chance of fraud" without checking the reliability curve. Calibration improves the number, but it does not change the ranking. For threshold selection, what matters is the ordering of transactions and the cost curve; for communication and case prioritisation, use the calibrated risk.

---

## 6. Top-k alert prioritisation

Cost-optimal thresholds assume the institution can handle the resulting alert volume. In practice, an investigation team may have capacity for only a few dozen cases per day. Top-k evaluation answers a different question: **if we review the k highest-risk transactions, how much fraud do we catch?**

| Alert group | Alerts reviewed | Frauds caught | Precision@k | 95% CI | Fraud captured | Lift vs random | Fraud value captured |
|---|---|---|---|---|---|---|---|
| Top 10 | 10 | 10 | 100.0% | 72.2%–100.0% | 10.5% | 597.3× | 4.4% |
| Top 50 | 50 | 49 | 98.0% | 89.5%–99.6% | 51.6% | 585.4× | 45.3% |
| Top 100 | 100 | 77 | 77.0% | 67.8%–84.2% | 81.1% | 459.9× | 77.4% |
| Top 0.1% | 57 | 56 | 98.2% | 90.7%–99.7% | 58.9% | 586.8× | 47.8% |
| Top 1% | 568 | 81 | 14.3% | 11.6%–17.4% | 85.3% | 85.2× | 77.5% |

On the test set (56,746 transactions, 95 frauds):

- Reviewing the **top 10** catches **10 frauds** (100.0% precision, 10.5% of all fraud).
- Reviewing the **top 50** catches **49** (98.0%, 51.6%).
- Reviewing the **top 100** catches **77** (77.0%, 81.1%).
- The **top 1%** (568 transactions) has 14.3% precision.

![Figure 15 — Top-k alert performance](outputs/figures/fig15_topk_alerts.png)

*Figure 15 — (a) Precision of the highest-risk alerts; (b) cumulative fraud capture versus share of transactions reviewed.*

Precision@k is far above the 0.167% base rate — the model concentrates fraud by roughly two orders of magnitude at the top of the queue. But precision declines as k grows, and the marginal cases become mostly legitimate. This is why a capacity-constrained team should not simply lower the threshold until the queue is full; it should rank by risk and stop at capacity.

| Recall target | Alerts needed | Share of transaction stream | Precision in alert set |
|---|---|---|---|
| 50% | 49 | 0.09% | 98.0% |
| 80% | 84 | 0.15% | 90.5% |
| 90% | 3,791 | 6.68% | 2.3% |

The capture table translates capacity into coverage. The first few hundred alerts capture a disproportionate share: **49 alerts capture 50% of fraud**, and **84 capture 80%**. Pushing from 80% to 90% is far more expensive — it needs **3,791 alerts**, or 6.68% of the entire transaction stream, at only 2.3% precision. The practical recommendation is a two-tier queue: a small high-precision tier for immediate blocking/manual review and a larger lower-precision tier for monitoring, with the 90% target treated as a monitoring goal rather than a manual-review workload.

Because the test split spans both days, per-day equivalents are roughly half the k values (top 100 over two days ≈ 50/day). A team that can review 50 transactions per day should expect performance close to the top-100 row, not the top-10 row.

---

## 7. Model interpretation

| # | Feature | Mean absolute SHAP |
|---|---|---|
| 1 | V14 | 1.4950 |
| 2 | V4 | 1.3913 |
| 3 | V10 | 0.8564 |
| 4 | V12 | 0.6502 |
| 5 | V3 | 0.4387 |
| 6 | V11 | 0.3794 |
| 7 | V8 | 0.3574 |
| 8 | V15 | 0.3237 |
| 9 | V19 | 0.2631 |
| 10 | V7 | 0.2623 |

![Figure 16 — Native and permutation importance](outputs/figures/fig16_feature_importance.png)

*Figure 16 — Model-native importance and the PR-AUC drop when each feature is shuffled on validation.*

![Figure 17 — SHAP summary](outputs/figures/fig17_shap_beeswarm.png)

*Figure 17 — SHAP values for the selected model on a 3,000-row test sample. Colour shows feature value; horizontal position shows effect on the fraud score.*

![Figure 17b — Mean absolute SHAP importance](outputs/figures/fig17b_shap_bar.png)

*Figure 17b — Mean absolute SHAP value per feature; a compact ranking of the same information.*

The selected model relies most heavily on **V14, V4, V10 and V12** in the SHAP ranking, with V3, V11 and V8 next. Permutation importance tells a related but not identical story: shuffling **V14** costs 0.068 PR-AUC, shuffling **`Amount`** costs 0.036, and **V4** and **V10** cost 0.015 and 0.011. Native split-gain importance instead puts **V17** first (50% of total gain), followed by V10 and V14. The disagreement is informative: V17 is used in many splits but its unique contribution is smaller once correlated components are shuffled, whereas `Amount` carries more unique information than its split count suggests.

`Time` is weaker than `Amount` in both permutation and native rankings. The direction of the SHAP values is consistent with the univariate correlations: high values of the negatively correlated components push risk down, while high values of positively correlated components push it up.

Two cautions apply:

1. **No business meaning.** V14 is not "merchant category" or "transaction velocity"; it is an orthogonal direction in an undisclosed feature space. The model can be audited statistically but not explained to a customer or regulator in business terms.
2. **Importance is not causality.** A feature can be important because it is correlated with an unobserved driver, or because the model uses it to compensate for another feature. Permutation importance measures reliance, not mechanism.

The interpretable features are useful but insufficient on their own. `Amount` is the second most important feature by permutation, which is encouraging for business plausibility, but `Time` is weak and neither can carry the detection task without the PCA components. This is a direct consequence of the dataset's anonymisation, and a production project should pair the model with interpretable transaction-level features.

---

## 8. Temporal robustness

| Evaluation design | Test transactions | Test frauds | PR-AUC | ROC-AUC | Recall | Precision | Estimated cost |
|---|---|---|---|---|---|---|---|
| stratified random 60/20/20 | 56,746 | 95 | 0.8278 | 0.9715 | 80.0% | 87.4% | $4,062 |
| chronological 60/20/20 | 56,746 | 74 | 0.8032 | 0.9813 | 68.9% | 96.2% | $3,731 |

![Figure 18 — Temporal robustness](outputs/figures/fig18_temporal_robustness.png)

*Figure 18 — Chronological split, PR curves for random versus out-of-time test data, and day-by-day performance.*

The random split produces a test PR-AUC of **0.8278**. The chronological holdout — trained only on the first 60% of the timeline and tested on the final 20% (74 frauds instead of 95) — produces **0.8032**, with recall at its own validation-optimal threshold of 68.9% versus 80.0% for the random split. Total estimated cost is $3,731 versus $4,062, slightly lower for the chronological model, but the two test periods contain different frauds with different amounts; per 1,000 transactions the two differ by less than 10% ($66 versus $72). The PR-AUC drop is consistent with the intuition that a random split lets the model interpolate between temporally adjacent transactions, while the chronological split forces it to extrapolate.

Day-by-day performance is also uneven:

| Period | Transactions | Frauds | PR-AUC | Recall @ t* | Precision @ t* | Estimated cost |
|---|---|---|---|---|---|---|
| Day 1 | 28,997 | 56 | 0.7960 | 78.6% | 89.8% | $1,630 |
| Day 2 | 27,749 | 39 | 0.8656 | 82.1% | 84.2% | $2,431 |

Day 1 has more frauds (56) but a lower PR-AUC (0.7960); day 2 has fewer frauds (39) yet a higher PR-AUC (0.8656) and higher recall. This is partly sampling noise, partly genuine changes in the transaction mix. With only two days, the analysis cannot separate the two.

The correct conclusion is **not** that the model fails out of time. It is that the random-split number is an upper bound, the chronological number is a lower bound from a very short window, and neither is a substitute for a multi-month backtest. A production deployment should monitor PR-AUC, recall at the operating threshold, alert volume and cost per week, and retrain when drift is detected.

---

## 9. Discussion and limitations

### 9.1 What the results mean

The project's central question was whether a fraud model can be operated at a threshold that minimises total cost. The answer is conditional, and the most important finding is a negative one:

- The model produces a useful ranking: PR-AUC is far above the base rate, and the top of the queue is enriched in fraud by 85–600×.
- A validation-optimal threshold can be computed, but it did not replicate on test. With 94 validation frauds, the exact cutoff is not identifiable; the bootstrap range spans almost the entire score distribution. The defensible statement is that a broad region from roughly 0.07 to 0.59 is cost-plausible under the tested assumptions, not that one decimal is optimal.
- The default 0.50 threshold is not "wrong" under the base assumptions. It is a high-precision operating point that happened to be slightly cheaper on test. The case for moving it must come from measured review costs and capacity, not from a single validation curve.
- Resampling is not the main lever. The PR-AUC leader used oversampling by a 0.00002 margin, and the operating model chosen on validation cost uses no resampling. The biggest differences come from the model family, the ranking objective and the decision threshold.
- The cost of doing nothing is large ($14,766 on test), and the cost of alerting on everything is prohibitive ($1.42 million). Any reasonable policy captures most of the available savings; the precise threshold matters much less than having one.

### 9.2 Limitations

1. **Anonymised features.** No business-level explanation or customer-facing reason code is possible from V1–V28 alone.
2. **Two-day window.** No weekly, monthly, seasonal or long-term drift. The chronological holdout is short and its validation set contains only 57 frauds.
3. **Single random split.** Test PR-AUC has a wide bootstrap interval (0.748–0.901). Cross-validation supports the model ranking but does not eliminate split uncertainty.
4. **Cost assumptions.** Investigation cost, recovery rate, chargeback fees, customer lifetime value and capacity are not in the data. The cost function uses amount as gross exposure and constant false-alarm cost.
5. **Zero-amount fraud.** 25 frauds have zero amount and therefore zero modelled loss, which understates the risk of card-testing and account-takeover behaviour.
6. **Duplicates.** 1,081 exact duplicates (19 fraudulent) were removed to prevent leakage. Keeping them would change the prevalence and could inflate scores through near-duplicate leakage.
7. **Calibration.** The selected model is close to calibrated, but the isotonic mapping is fitted on a validation set with only 94 frauds, so the correction itself is uncertain. Resampled models need more calibration attention than the selected one.
8. **No adversarial adaptation.** The benchmark is static. Fraudsters respond to controls, and a deployed model needs continuous monitoring and retraining.
9. **No hyperparameter tuning.** Fixed settings keep the comparison fair but may understate the best achievable performance, especially for random forest and logistic regression.
10. **Top-k assumes random test ordering.** The test set is a random sample across two days, not a deployment stream; per-day extrapolations are approximate.

### 9.3 Threats to validity

- **Selection on validation.** The operating model and threshold are chosen on the same validation set. This is standard, but it can produce an optimistic threshold. Bootstrap intervals and the untouched test evaluation are the safeguards — and here they show the validation optimum failing to beat 0.50 out of sample.
- **Threshold search.** The exact search over every unique score can exploit small bumps in the validation cost curve, and the selected minimum is unstable across bootstrap resamples. The test evaluation is the safeguard, and it shows the validation optimum failing to transfer — exactly the failure mode this threat describes.
- **Metric choice.** PR-AUC rewards ranking; a model with slightly lower PR-AUC could have a better cost curve at a specific operating point. The report shows both, and the cost-based model comparison in Appendix C provides a cross-check.
- **Class-weight scaling.** `scale_pos_weight` values are large (~598), which can destabilise some learners (as seen with LightGBM). This is an experimental finding, not a bug, but it means "class weighting" should be validated per model rather than assumed.

---

## 10. Recommendations

### 10.1 Operating policy

1. **Rank, don't classify, in production.** Use the calibrated score to rank transactions; use a cost-derived threshold to decide the alert tier, and a separate top-k capacity rule for the investigation queue.
2. **Do not hard-code 0.068 as "the" threshold.** It is the base-case validation optimum, but it did not beat 0.50 on test and its bootstrap interval spans 0.068–0.954. Pilot within that range, and set the production value from measured review cost and capacity. A conservative launch point is 0.50, which delivered 98.6% precision and the lowest test cost in this experiment; a recall-oriented launch point is the F1-optimal 0.275.
3. **Use two alert tiers.** A high-precision tier (top 10–50) for immediate action and a lower tier (top 1%) for monitoring. This preserves analyst capacity while keeping coverage broad. 84 alerts captured 80% of test fraud; the 90% target needed 3,791 alerts and is better treated as monitoring than manual review.
4. **Report calibrated risk, not raw scores.** The selected model is close to calibrated, but a raw score should still be mapped through the reliability curve before it is shown to investigators. Resampled or class-weighted alternatives need this step more urgently.
5. **Track cost, not just PR-AUC.** Monitor missed-fraud exposure, false alerts, alert-to-fraud ratio, cost per 1,000 transactions and review backlog weekly. Recalculate the threshold when costs or volumes change.

### 10.2 Modelling and data improvements

1. **Add interpretable features.** Merchant category, channel, device, geography, velocity and customer tenure would make the model explainable and likely more robust.
2. **Collect a longer history.** At least several months are needed to test weekly seasonality and drift; a year would support a proper out-of-time validation.
3. **Model loss explicitly.** Replace the amount proxy with expected loss = amount × probability of non-recovery + fixed case cost; treat zero-amount card-testing separately.
4. **Tune and calibrate within a nested loop.** Hyperparameters should be selected inside training folds, with calibration fitted out-of-fold, to avoid optimistic bias.
5. **Evaluate a cost-sensitive learner.** Direct cost-sensitive boosting (custom objective or focal loss) may improve the cost curve relative to thresholding a standard classifier.
6. **Test adversarial and temporal robustness.** Backtest on later months, simulate concept drift, and monitor score distributions for population stability.

### 10.3 What not to do

- Do not choose the threshold on the test set, even "just to see" — it invalidates the final evaluation.
- Do not resample the validation or test data; it changes the prevalence the business actually faces.
- Do not report accuracy as evidence of fraud performance.
- Do not treat the 0.50 default as neutral — it embeds an implicit cost ratio. Test it against the cost curve rather than assuming it is either optimal or wrong.
- Do not deploy a PCA-only model without a human-review and appeal process; the lack of business explanation is a governance risk.

---

## 11. Reproducibility

The pipeline is deterministic given the seed and library versions:

```bash
python -m pip install -r requirements.txt
python -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/datasets/megloughney/creditcardfraud/resolve/main/creditcard.csv', 'data/raw/creditcard.csv')"
python run_all.py
```

Key reproducibility properties:

- **Seed 42** for splitting, model fitting, resampling, bootstrap and permutation importance.
- **No test leakage:** scalers, samplers, thresholds and calibration are fitted on training/validation data only.
- **Every result is written to disk:** `outputs/tables/*.csv`, `outputs/figures/*.png`, `outputs/models/best_model.json`, prediction arrays for all 20 experiments.
- **The report is generated from those artefacts**; the Markdown template and HTML builder are in `scripts/09_build_report.py`.

Runtime is approximately 20–30 minutes on an 8-core CPU. Random forest dominates; the boosting experiments take about 25 seconds each.

**Software:** Python 3.14, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.54.1, Matplotlib 3.11.2, Seaborn 0.13.2.

---

## Appendix A — Data dictionary

| Column | Type | Description | Notes |
|---|---|---|---|
| Time | float | Seconds elapsed since the first transaction (0–172,792 s ≈ 48 h). | Numeric; not a wall-clock timestamp. |
| V1–V28 | float | Anonymised principal components from a PCA transformation of the original transaction features (exact source features undisclosed). | Numeric, roughly centred and scaled. |
| Amount | float | Transaction amount in the dataset's currency (assumed EUR). | Non-negative; heavy right tail. |
| Class | int | Ground-truth fraud label. | 1 = fraud, 0 = legitimate. |

## Appendix B — Full model comparison

The table below is the full ranking by validation PR-AUC, reproduced without truncation so that every experiment is auditable. The operating model was then chosen from the PR-AUC finalists by validation cost (Appendix C).

| # | Model | Strategy | Val PR-AUC | Val ROC-AUC | Val prec @0.5 | Val rec @0.5 | Test PR-AUC |
|---|---|---|---|---|---|---|---|
| 1 | LightGBM | Random oversampling | 0.8864 | 0.9776 | 0.909 | 0.851 | 0.8237 |
| 2 | XGBoost | No resampling | 0.8863 | 0.9765 | 0.975 | 0.830 | 0.8278 |
| 3 | LightGBM | No resampling | 0.8845 | 0.9767 | 0.975 | 0.840 | 0.8223 |
| 4 | XGBoost | Class weighting | 0.8844 | 0.9733 | 0.930 | 0.851 | 0.8267 |
| 5 | XGBoost | Random oversampling | 0.8842 | 0.9751 | 0.931 | 0.862 | 0.8179 |
| 6 | LightGBM | SMOTE | 0.8812 | 0.9739 | 0.900 | 0.862 | 0.8207 |
| 7 | Random Forest | Random oversampling | 0.8798 | 0.9689 | 0.899 | 0.851 | 0.8172 |
| 8 | XGBoost | SMOTE | 0.8794 | 0.9764 | 0.899 | 0.851 | 0.8223 |
| 9 | Random Forest | No resampling | 0.8769 | 0.9679 | 0.905 | 0.809 | 0.7930 |
| 10 | Random Forest | SMOTE | 0.8756 | 0.9718 | 0.863 | 0.872 | 0.8167 |
| 11 | Random Forest | Class weighting | 0.8635 | 0.9742 | 0.889 | 0.851 | 0.8021 |
| 12 | Random Forest | Random undersampling | 0.8058 | 0.9745 | 0.053 | 0.894 | 0.7115 |
| 13 | Logistic Regression | No resampling | 0.8026 | 0.9733 | 0.877 | 0.681 | 0.6951 |
| 14 | Logistic Regression | Random oversampling | 0.7885 | 0.9784 | 0.429 | 0.894 | 0.6657 |
| 15 | Logistic Regression | SMOTE | 0.7845 | 0.9774 | 0.426 | 0.894 | 0.6630 |
| 16 | Logistic Regression | Class weighting | 0.7654 | 0.9790 | 0.054 | 0.904 | 0.7217 |
| 17 | LightGBM | Random undersampling | 0.6497 | 0.9803 | 0.037 | 0.915 | 0.6348 |
| 18 | XGBoost | Random undersampling | 0.5622 | 0.9795 | 0.037 | 0.926 | 0.5880 |
| 19 | LightGBM | Class weighting | 0.5329 | 0.8788 | 0.685 | 0.787 | 0.4943 |
| 20 | Logistic Regression | Random undersampling | 0.4615 | 0.9742 | 0.028 | 0.915 | 0.3586 |

## Appendix C — Cost scenarios and model-level cost check

| C_FP | Loss factor | Threshold | Val recall | Val precision | Val cost | Test recall | Test precision | Test FP | Test cost |
|---|---|---|---|---|---|---|---|---|---|
| $5 | 0.5 | 0.068 | 86.2% | 90.0% | $888 | 80.0% | 87.4% | 11 | $1,948 |
| $5 | 1.0 | 0.068 | 86.2% | 90.0% | $1,731 | 80.0% | 87.4% | 11 | $3,842 |
| $15 | 0.5 | 0.068 | 86.2% | 90.0% | $978 | 80.0% | 87.4% | 11 | $2,058 |
| $15 | 1.0 | 0.068 | 86.2% | 90.0% | $1,821 | 80.0% | 87.4% | 11 | $3,952 |
| $25 | 0.5 | 0.591 | 83.0% | 97.5% | $1,027 | 74.7% | 98.6% | 1 | $1,931 |
| $25 | 1.0 | 0.068 | 86.2% | 90.0% | $1,911 | 80.0% | 87.4% | 11 | $4,062 |
| $50 | 0.5 | 0.591 | 83.0% | 97.5% | $1,077 | 74.7% | 98.6% | 1 | $1,956 |
| $50 | 1.0 | 0.591 | 83.0% | 97.5% | $2,055 | 74.7% | 98.6% | 1 | $3,862 |
| $100 | 0.5 | 0.591 | 83.0% | 97.5% | $1,177 | 74.7% | 98.6% | 1 | $2,006 |
| $100 | 1.0 | 0.591 | 83.0% | 97.5% | $2,155 | 74.7% | 98.6% | 1 | $3,912 |

A model that is not the PR-AUC winner can still be the cost winner at a particular threshold. The table below re-runs the base-case threshold search for every configuration, so the selection can be audited rather than trusted.

| # | Model | Strategy | Val PR-AUC | Val t* | Val cost | Test cost @ val t* | PR-AUC finalist |
|---|---|---|---|---|---|---|---|
| 1 | XGBoost | SMOTE | 0.8794 | 0.960 | $1,842 | $3,891 | No |
| 2 | LightGBM | SMOTE | 0.8812 | 0.925 | $1,866 | $3,843 | No |
| 3 | XGBoost | No resampling | 0.8863 | 0.068 | $1,911 | $4,062 | Yes |
| 4 | Random Forest | No resampling | 0.8769 | 0.188 | $1,960 | $4,068 | No |
| 5 | Random Forest | SMOTE | 0.8756 | 0.623 | $1,986 | $3,968 | No |
| 6 | XGBoost | Class weighting | 0.8844 | 0.751 | $2,023 | $3,858 | Yes |
| 7 | LightGBM | No resampling | 0.8845 | 0.357 | $2,028 | $4,695 | Yes |
| 8 | LightGBM | Random oversampling | 0.8864 | 0.659 | $2,073 | $3,887 | Yes |
| 9 | XGBoost | Random oversampling | 0.8842 | 0.778 | $2,073 | $4,127 | Yes |
| 10 | Random Forest | Random oversampling | 0.8798 | 0.466 | $2,148 | $5,962 | No |
| 11 | Random Forest | Class weighting | 0.8635 | 0.366 | $2,248 | $6,105 | No |
| 12 | Logistic Regression | Class weighting | 0.7654 | 1.000 | $2,300 | $4,018 | No |
| 13 | Random Forest | Random undersampling | 0.8058 | 0.921 | $2,522 | $6,445 | No |
| 14 | Logistic Regression | Random oversampling | 0.7885 | 0.955 | $2,548 | $4,234 | No |
| 15 | Logistic Regression | SMOTE | 0.7845 | 0.936 | $2,648 | $4,233 | No |
| 16 | Logistic Regression | No resampling | 0.8026 | 0.037 | $2,836 | $4,765 | No |
| 17 | LightGBM | Class weighting | 0.5329 | 0.907 | $5,026 | $8,961 | No |
| 18 | LightGBM | Random undersampling | 0.6497 | 0.999 | $5,027 | $7,511 | No |
| 19 | XGBoost | Random undersampling | 0.5622 | 0.997 | $5,055 | $7,186 | No |
| 20 | Logistic Regression | Random undersampling | 0.4615 | 0.998 | $6,223 | $9,536 | No |

The operating model was chosen from the PR-AUC finalists (validation PR-AUC within 0.005 of the leader) by validation cost under the base scenario. That rule selects **XGBoost / no resampling** ($1,911). Two configurations have a *lower* validation cost overall — XGBoost / SMOTE ($1,842) and LightGBM / SMOTE ($1,866) — but both fall outside the PR-AUC finalist band, so they were excluded before the cost comparison. This is a deliberate two-stage rule: first require competitive ranking quality, then optimise cost among near-ties. A practitioner who weights cost more heavily than PR-AUC would reasonably test the SMOTE variants; the full prediction arrays in `outputs/predictions/` make that comparison possible. Note also that on test the ordering changes again (LightGBM/SMOTE $3,843 and XGBoost/class-weighting $3,858 are the cheapest), which reinforces the report's central caution about selection variance.

---

*All monetary values are in the dataset's assumed currency (EUR/USD equivalent) and are scenario estimates, not realised losses. Figures are generated at 170 dpi for print and screen.*
