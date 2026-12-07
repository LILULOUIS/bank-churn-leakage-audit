# When Perfect Is Wrong: A Reproduction and Leakage Audit of a Bank Customer Churn Prediction Pipeline, with a Corrected Evaluation and a Multi-Agent Retention Extension

**Louis Lu**
Smith School of Business, Queen's University, Toronto, Canada
Technical Report — December 2026 (not peer-reviewed)

---

## Abstract

A widely used teaching case study in customer churn prediction reports a test-set accuracy of 1.0 and a cross-validated ROC AUC of 1.0 for a gradient boosting model trained on 17,241 bank customers. Perfect scores on a noisy behavioural prediction task are not a success but a symptom: they indicate that information from the evaluation data has leaked into model training. This report reproduces the case pipeline from its data artifacts, audits it for target leakage, quantifies the effect of each leakage channel in a controlled ablation, and re-estimates model performance under a leakage-free protocol. The reported perfect scores could not be reproduced from the provided processed dataset (test ROC AUC 0.854 under the original procedure). We verify that the case pipeline encodes categorical variables with target encoding computed on the full dataset before the train/test split, and imputes missing values using full-data statistics. In a controlled comparison holding the split, features, and model fixed, this leakage inflates test ROC AUC from 0.882 to 0.900 and PR AUC from 0.514 to 0.566. Under the corrected protocol, a gradient boosting model achieves ROC AUC 0.882, PR AUC 0.514–0.523, and a top-decile lift of 4.8×, with total asset balance and balance volatility as the dominant churn drivers. We close by describing how the corrected scoring pipeline serves as the prediction layer of a multi-agent customer retention system, and we specify the evaluation protocol that the agent layer still requires.

**Keywords:** customer churn prediction; data leakage; reproducibility; target encoding; model evaluation; multi-agent systems; retention analytics

---

## 1. Introduction

Customer churn prediction is a standard entry point into applied machine learning, and gradient boosting models trained on account and transaction features routinely appear in both industry systems and teaching materials. It is also a task with irreducible uncertainty: customers leave for reasons — a competitor's offer, a relocation, a life event — that are only partially visible in transaction records. Any evaluation reporting *perfect* prediction on such a task should therefore be read as evidence about the evaluation, not about the model.

This report began as a reproduction exercise. The author independently re-ran a bank churn case study (17,241 customers; churn rate 10.10%) whose published notebook reports a test accuracy of 1.0 and a GridSearchCV best score (ROC AUC) of 1.0. Rather than treating those numbers as a result to build on, we treat them as a claim to audit. The exercise matters beyond the classroom for two reasons. First, the same preprocessing pattern that produces the inflated scores — computing data statistics before splitting — is one of the most common evaluation errors in applied machine learning (Kaufman et al., 2012; Kapoor & Narayanan, 2023). Second, in the author's professional work on customer retention systems, churn scores are not an end product: they are inputs to downstream decision systems, including LLM-based multi-agent workflows that generate retention recommendations. A score whose quality is overstated does not merely mislead a report; it calibrates every downstream action to a confidence the model does not possess.

We ask three research questions:

- **RQ1.** Can the case pipeline's reported performance be reproduced from its own data artifacts?
- **RQ2.** Which preprocessing choices leak target information into training, and how much does each inflate measured performance?
- **RQ3.** What performance does a leakage-free pipeline achieve on the same data, and which customer signals drive its predictions?

Section 2 describes the data. Section 3 summarises the original pipeline and its reported results. Section 4 reports the reproduction attempt (RQ1). Section 5 presents the leakage audit and ablation (RQ2). Section 6 describes the corrected pipeline and its results (RQ3). Section 7 describes the multi-agent retention system that consumes the corrected scores and the evaluation it still requires. Sections 8–9 give limitations and conclusions.

## 2. Data

The case dataset describes 17,241 retail bank customers, of whom 1,741 (10.10%) churned (target variable `CHURN_CUST_IND`). Two source tables are joined on customer ID:

- **Internal bank data** (17,241 × 54): account tenure, age, gender code, contact-information completeness flags, balances and balance trends ("slopes") across current, savings, and fixed-term accounts in local and foreign currency, and transaction counts and amounts by channel (ATM, counter, POS, telephone banking).
- **External data** (17,241 × 74): telecom-style usage summaries (means and ranges of voice/data usage and revenue), handset and plan attributes, and demographic and household variables (marital status, dwelling type, property ownership, children by age band, car purchase). This table is sparse: 90,947 cells are missing.

The merged modelling table has 127 columns before feature engineering. Exploratory analysis in the original notebook establishes two descriptive findings that our corrected model later corroborates: customers with higher total savings balances churn less, and customers lacking a registered home address churn at a higher rate than those with one (category churn rates of 12.0% vs. 9.8%, recoverable from the encoded values in the processed file; see Section 5).

## 3. The Original Pipeline and Its Reported Results

The case notebook proceeds in five stages:

1. **Exploratory analysis.** Per-feature distribution plots; a custom routine (`NumVarPerf`) comparing each numeric feature's distribution between churned and retained customers, with 95th-percentile truncation for heavy-tailed balance variables; and a categorical analogue (`CharVarPerf`) plotting category frequency against category churn rate.
2. **Preprocessing.** Missing values in numeric columns are imputed with the column mean or a random observed value, after capping values beyond three standard deviations; categorical columns are encoded by an `Encoder` function that replaces each category with *that category's churn rate in the dataset*.
3. **Feature engineering.** Row-wise derived features: average amount per transaction, a maximum-balance-volatility feature across five slope variables, eight cross-account totals (balances, withdrawals, transactions by channel), and a set of balance-to-activity ratio features. One redundant column (`LOCAL_CUR_MON_AVG_BAL_PROP`, the complement of another feature) is dropped.
4. **Modelling.** The preprocessed table is saved to `modelData.csv` — described in the notebook as having undergone "further refined feature engineering" — reloaded, split 75/25 with `train_test_split(random_state=10)`, and modelled with `GradientBoostingClassifier`.
5. **Tuning.** `GridSearchCV` (5-fold, ROC AUC) over `n_estimators`, `max_depth`, and `min_samples_split`.

The notebook reports, for both the default and the tuned model, **a test accuracy of 1.0**, and a tuning best score of **1.0 ROC AUC**, with best parameters `max_depth=3, min_samples_split=100, n_estimators=60`.

Two details deserve emphasis. First, every statistic-dependent preprocessing step in stages 2–3 is executed on the full dataset, before the split in stage 4. Second, accuracy is a weak headline metric at a 10.10% base rate: a classifier that predicts "retained" for every customer already scores 0.899.

## 4. Reproduction Attempt (RQ1)

We re-ran the modelling stage exactly as documented, using the processed data file provided with the case materials (17,240 rows × 179 columns; 176 usable features after removing the index, customer ID, and target). The file differs slightly from the raw merge — one customer (ID 17241) is absent — consistent with it being an intermediate export of the preprocessing stage.

| Procedure (split: `random_state=10`, 75/25) | Test accuracy | Test ROC AUC |
|---|---|---|
| Notebook, as reported | 1.000 | 1.000 (CV best score) |
| Reproduction, default GBM | 0.909 | 0.854 |
| Reproduction, notebook's tuned GBM parameters | 0.907 | 0.853 |

The reported perfect scores are **not reproducible** from the provided artifacts. Diagnostics on the provided file rule out the simplest explanations: no single feature achieves a univariate AUC above 0.79 (the strongest is total asset balance, 0.789), and no feature correlates with the target above 0.9 in absolute value, so the provided file contains no direct copy or near-copy of the label. The notebook itself states that the `modelData.csv` used in its modelling run had undergone *further* feature engineering beyond what the notebook shows; that version of the file was not among the provided materials. The perfect scores were therefore most plausibly produced by a feature in that unavailable version — for example an additional target-derived aggregate — but this cannot be verified. What can be verified is that the pipeline as documented, applied to the data as provided, does not produce them.

## 5. Leakage Audit (RQ2)

Independently of the unreproducible 1.0, the documented pipeline contains three leakage channels, all instances of the same error: fitting preprocessing statistics on data that includes the evaluation set.

**(a) Target encoding on the full dataset.** The `Encoder` function maps each category to its churn rate computed over all 17,241 customers, before any split. Every test customer's encoding therefore contains information about test labels — including, for rare categories, substantially their own. This is directly verifiable in the provided processed file, where categorical columns no longer contain categories but churn rates (e.g., `GENDER_CD` ∈ {0.088, 0.114, 0.240}; `HASNT_HOME_ADDRESS_INF` ∈ {0.098, 0.120}; `marital` values are category churn rates). Target encoding is a legitimate technique (Micci-Barreca, 2001), but only when the encoding statistics are estimated on training data alone, ideally out-of-fold.

**(b) Imputation fitted on the full dataset.** Missing-value imputation uses full-column means, standard deviations (for 3σ outlier capping), and random draws from the full column distribution, all computed before the split. The leak per value is small, but with 90,947 missing cells in the external table it is not negligible in aggregate.

**(c) Pre-split feature screening.** Constant-column removal and redundancy decisions are likewise made on the full data. This channel is minor but belongs to the same class.

**Controlled ablation.** To quantify channels (a) and (b) jointly, we rebuilt the pipeline from the raw tables twice, holding the split (stratified 75/25, `random_state=10`), the row-wise feature engineering, and the model (default gradient boosting) fixed, varying only the scope of the statistics: *leaky* (imputation medians and smoothed target encodings estimated on train+test, mimicking the original design) versus *corrected* (Section 6). Leakage inflates test ROC AUC by +0.019 (0.900 vs. 0.882) and PR AUC by +0.052 (0.566 vs. 0.514), and recall at the default threshold from 0.294 to 0.345. The inflation is real but modest — consistent with the audit conclusion that the documented leakage channels alone do not explain a perfect score, and that the remaining gap sits in the unavailable processed file.

## 6. Corrected Pipeline and Results (RQ3)

### 6.1 Protocol

The corrected pipeline applies one rule throughout: **no statistic is estimated on data that includes the test set.**

1. Merge the two raw tables on customer ID (17,241 × 127); apply the notebook's row-wise feature engineering (per-transaction averages, volatility maximum, cross-account totals, ratio features), which is safe at any point because each derived value depends only on its own row; drop the redundant balance-proportion column.
2. Stratified split, 75/25 (`random_state=10`): 12,930 train / 4,311 test customers; test churn rate 10.09%.
3. Fit all preprocessing on the training set only: median imputation for numeric features; target encoding for the 18 categorical features using 5-fold out-of-fold encodings with additive smoothing (m = 10) for training rows, and the full-training-set mapping for test rows; drop columns constant in training (`TELEBANK_ALL_TX_NUM`). Final feature count: 140.
4. Models: gradient boosting (default; and tuned by 3-fold CV on the training set over a small grid), and class-weighted logistic regression as an interpretable baseline.

### 6.2 Results

| Model (corrected protocol) | ROC AUC | PR AUC | Accuracy | Bal. acc. | Precision | Recall | F1 | Lift @ top 10% |
|---|---|---|---|---|---|---|---|---|
| Gradient boosting (default) | 0.882 | 0.514 | 0.916 | 0.640 | 0.703 | 0.294 | 0.415 | 4.78 |
| Gradient boosting (tuned*) | 0.882 | 0.523 | 0.916 | 0.639 | 0.698 | 0.292 | 0.412 | 4.85 |
| Logistic regression (class-weighted) | 0.851 | 0.400 | 0.739 | 0.778 | 0.255 | 0.828 | 0.390 | 4.00 |

*Tuned parameters: `max_depth=3, min_samples_split=200, n_estimators=100`; training CV ROC AUC 0.854.

The tuned gradient boosting model's confusion matrix at the default 0.5 threshold is TN 3,821 / FP 55 / FN 308 / TP 127. Three readings matter for practice:

- **Ranking is the product.** The model's value for retention work is ordering: customers in the top risk decile churn at 4.8× the base rate (≈48% of the top decile are actual churners). A retention team with capacity to contact 10% of the base can work a list in which roughly every second customer is a true future churner.
- **The default threshold is a policy choice, not a model property.** At 0.5, gradient boosting is precise (0.70) but misses most churners (recall 0.29); the class-weighted logistic model reverses the trade (recall 0.83, precision 0.26). Which operating point is correct depends on contact cost and offer cost — a decision the evaluation should expose, not hide inside a single accuracy figure.
- **Corrected beats the case file.** The corrected pipeline's ROC AUC (0.882) exceeds the original procedure applied to the provided processed file (0.854), despite — more precisely, partly because of — removing the leaked information and rebuilding encodings out-of-fold.

### 6.3 What drives churn

Gradient boosting feature importances are dominated by wealth and balance dynamics: total current asset balance (`ASSET_CUR_ALL_BAL`, 0.40), average asset balance (0.073), savings balance slope (0.065), total account transaction amount (0.060), and the slope of >1-year fixed-term balances (0.051), followed by balance ratios, age, and fixed-term balances. The pattern is coherent with the exploratory analysis: customers whose balances are large and stable stay; customers whose balances are shrinking — whatever their level — are at risk. Balance *trajectory*, not only balance *level*, is a first-class churn signal, a point with direct design implications for monitoring systems (Section 7).

## 7. Extension: A Multi-Agent Retention System on Corrected Scores

In a separate 2026 project, the author built a prototype AI-powered customer retention system that generalises the prediction workflow of Sections 2–6 into an agentic architecture: SQL/Python ETL pipelines feed a supervised churn model (class-weighted logistic regression in the prototype, chosen for calibrated, explainable scores); a multi-agent workflow implemented with the Microsoft Agent Framework and locally served LLMs (Ollama) decomposes the analyst's task — profiling at-risk segments, identifying risk drivers, and drafting retention recommendations — across specialised agents; the system is served through FastAPI, with experiment tracking in MLflow, orchestration in Airflow, and containerised deployment in Docker, evaluated on synthetic customer data.

The audit in this report changes how such a system should be built in one specific way: **the agent layer inherits the credibility of the scoring layer.** Agents that explain "why this customer is at risk" and propose interventions will present leaked or overstated model confidence as fact, and their recommendations will be acted on by humans who cannot see the evaluation flaw. A leakage-free scoring pipeline with honestly reported ranking metrics (Section 6) is therefore a precondition for, not an optimisation of, the agentic layer.

The agent layer itself has not yet been evaluated, and this report makes no performance claims for it. The evaluation it requires, which we state here as a protocol for future work, has three parts: (i) *explanation faithfulness* — do the drivers cited by agents match the model's actual feature attributions for the same customers?; (ii) *recommendation quality* — blinded expert rating of generated retention actions against analyst-written actions for matched cases; and (iii) *business effect* — a controlled A/B or uplift evaluation of agent-assisted retention campaigns against the scoring-only workflow of Section 6, which is precisely the experimental design the corrected pipeline now makes meaningful.

## 8. Limitations

This study has several limitations. First, the dataset is a teaching case: its provenance, sampling frame, and label definition (the observation window over which "churn" is recorded) are undocumented, and results should not be extrapolated to any real bank's customers. Second, the unavailable "further engineered" version of `modelData.csv` means the exact mechanism behind the reported perfect scores could not be identified; our attribution is by elimination, not direct observation. Third, evaluation uses a single random split; churn is a temporal phenomenon, and a time-based split would give a more honest — likely lower — estimate, because random splits let future behaviour patterns inform past predictions. Fourth, the corrected pipeline retains target encoding (in out-of-fold form); with rare categories this remains a variance risk that one-hot or hashing encodings would trade off differently. Fifth, the feature set includes sensitive attributes (gender, ethnicity); we report no fairness analysis, and any production use of such a model would require one. Finally, the multi-agent extension of Section 7 is a prototype evaluated only on synthetic data; its evaluation protocol is proposed, not executed.

## 9. Conclusion

A perfect score was the most informative result in the original case study — not about churn, but about evaluation hygiene. Reproduced carefully, the case pipeline's true performance is a respectable ROC AUC of 0.88 with a top-decile lift of 4.8×: a model worth deploying and worth building on. The distance between 1.0 and 0.88 is exactly the distance between a number that ends inquiry and a number that can support decisions — by a retention team, or by the AI agents now being built on top of such scores. For applied machine learning education and practice alike, we suggest the case be taught with its flaw intact and labelled: finding the leak is the lesson.

---

## Provenance and Reproducibility Statement

The underlying dataset and original notebook are teaching case materials; the author reproduced the case independently and conducted the audit, corrected re-analysis, and system extension reported here. The original case is not the author's research data, and no claim of original data collection is made. All experiments in Sections 4–6 were run by the author for this report (Python, scikit-learn; stratified split `random_state=10` unless otherwise stated); analysis scripts and full metric outputs are available with this report. The multi-agent system described in Section 7 is the author's own 2026 project, built on synthetic customer data.

## References

- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21.
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations Newsletter*, 3(1), 27–32.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
