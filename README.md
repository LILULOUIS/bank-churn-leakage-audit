# When Perfect Is Wrong: A Reproduction and Leakage Audit of a Bank Customer Churn Prediction Pipeline

**Louis Lu** — Smith School of Business, Queen's University · Manager, Partnership Analytics, XR EdTech Inc., Toronto

📄 **Full report:** [`technical_report.pdf`](technical_report.pdf) (source: [`technical_report.md`](technical_report.md))
🔖 **DOI:** [10.5281/zenodo.24946543](https://doi.org/10.5281/zenodo.24946543) (v1.0.0, archived on Zenodo)

## What this is

A widely circulated teaching-case notebook on bank customer churn prediction (17,241 customers, 10.10% churn) reports a **perfect test accuracy of 1.0** and a cross-validated ROC AUC of 1.0. This project independently reproduced the pipeline, audited it for target leakage, and rebuilt it under a leakage-free protocol.

## Key findings

| Check | Result |
|---|---|
| Notebook's reported result | Accuracy 1.0, CV ROC AUC 1.0 |
| Reproduced on the notebook's own processed file | Accuracy 0.909, ROC AUC 0.854 — **1.0 not reproducible** |
| Strongest single feature (univariate AUC) | 0.79 — no "magic" leaked column |
| Verified leakage channels | Target encoding, imputation statistics, and feature screening computed on the **full dataset before splitting** |
| Leakage ablation (same split/features/model) | Leaky: ROC AUC 0.900, PR AUC 0.566 → Corrected: ROC AUC 0.882, PR AUC 0.514 |
| Corrected model (gradient boosting) | **ROC AUC 0.882, PR AUC 0.514, top-decile lift 4.78×** |
| Corrected class-weighted logistic regression | ROC AUC 0.851, recall 0.83 at default threshold |

Full metrics, confusion matrices, and feature importances: [`results.json`](results.json).

The report (Section 7) also describes a multi-agent retention-analytics extension — churn scoring (class-weighted logistic regression) with LLM agents generating retention recommendations over the scores — and an evaluation plan for it (explanation faithfulness, blinded recommendation-quality review, A/B / uplift testing). The agent layer is a prototype and is reported as unevaluated.

## Repository contents

- `technical_report.pdf` / `.md` — the full technical report
- `code/reproduction_check.py` — reruns the notebook's procedure on its processed file; scans single-feature AUCs
- `code/corrected_pipeline.py` — leakage-free pipeline (split-first protocol, out-of-fold smoothed target encoding) + the leaky-protocol ablation
- `results.json` — all reported metrics, machine-readable
- `data/` — **data not included** (see below)

## Data provenance

The dataset and original notebook are **teaching-case materials** and are **not redistributed** in this repository. The reproduction, leakage audit, corrected re-analysis, and the multi-agent extension are the author's own work. To rerun the code, place the case files in `data/` as `bankChurn.csv`, `ExternalData.csv`, and `modelData.csv` (the notebook's processed modelling export).

## Reproduce

```bash
pip install -r requirements.txt
python code/corrected_pipeline.py   # writes results.json
python code/reproduction_check.py
```

## Citation

Lu, L. (2026). *When Perfect Is Wrong: A Reproduction and Leakage Audit of a Bank Customer Churn Prediction Pipeline, with a Corrected Evaluation and a Multi-Agent Retention Extension.* Technical report. Zenodo. https://doi.org/10.5281/zenodo.24946543

## License

Code: MIT (see `LICENSE`). Report text and figures: CC BY 4.0.
