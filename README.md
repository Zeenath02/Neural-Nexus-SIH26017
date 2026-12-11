# Neural Nexus — SIH26017

**Predictive Analytics System for Early Detection of Land Acquisition Delays**

A Smart India Hackathon project concept focused on identifying potential land-acquisition bottlenecks early enough for teams to investigate and respond.

> **Prototype status:** this repository now contains a reproducible ML demonstration pipeline that runs on explicitly synthetic data. It is not connected to government systems, does not contain official land records, and is not validated for operational decisions.

## Problem context

Land acquisition workflows can involve title verification, ownership disputes, compensation, surveys, environmental clearances and resettlement. Delays across these stages can affect project timelines. The proposed system aims to organize relevant indicators and estimate delay risk to support human review.

## Implemented in this repository

- Reproducible synthetic tabular dataset generator.
- Scikit-learn preprocessing and Random Forest baseline pipeline.
- Stratified train/test split and classification metrics (precision, recall, F1, ROC-AUC, confusion matrix).
- Saved model artifact and JSON evaluation report.
- Pytest check for the synthetic data generator.
- GitHub Actions workflow for basic Python checks and demo training.

All generated rows and resulting metrics are synthetic. They demonstrate workflow mechanics only; they are not evidence of predictive performance on real land-acquisition cases.

## Proposed system direction

1. **Data ingestion:** authorized project-stage records and documented data sources.
2. **Data validation:** schema checks, missing-value handling, duplicate detection and audit trails.
3. **Feature engineering:** stage duration, pending documentation, dispute indicators, compensation status and clearance milestones.
4. **Risk modelling:** compare interpretable baselines with tree-based models using leakage-safe temporal or group-aware validation where appropriate.
5. **Explainability:** provide case-level contributing factors for review, not automated legal or administrative decisions.
6. **Dashboard/API:** expose reviewed risk summaries, stage status and follow-up actions after the model and data pipeline are validated.

The architecture above is a proposal, not a claim that these components are already implemented.

## Repository structure

```text
.
├── data/
│   └── README.md
├── models/                    # generated locally; not committed
├── reports/                   # generated locally; not committed
├── src/
│   ├── generate_demo_data.py
│   └── train_baseline.py
├── tests/
│   └── test_demo_data.py
├── .github/workflows/
│   └── python-ci.yml
└── requirements.txt
```

## Run the demonstration

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install pytest
python src/generate_demo_data.py
python src/train_baseline.py
pytest -q
```

The scripts create `data/synthetic_land_acquisition.csv`, `models/baseline_random_forest.joblib` and `reports/baseline_metrics.json` locally. These generated artifacts are excluded from version control.

## Data dictionary (synthetic demo)

| Feature | Meaning |
|---|---|
| `parcel_area_acres` | Illustrative parcel area |
| `ownership_disputes` | Simulated count of ownership disputes |
| `title_issue` | Simulated title issue indicator |
| `compensation_pending` | Simulated pending compensation indicator |
| `stakeholder_count` | Illustrative stakeholder count |
| `environmental_clearance_obtained` | Simulated clearance indicator |
| `survey_completion_ratio` | Simulated survey completion fraction |
| `resettlement_required` | Simulated resettlement indicator |
| `delay_risk_label` | Synthetic binary target (0/1) |

## Evaluation principles before real-world use

- Obtain documented authorization and provenance for every real dataset.
- Define the delay label and prediction horizon with domain stakeholders.
- Prevent target leakage and use time-aware or project-group-aware validation.
- Report class balance, precision, recall, F1, ROC-AUC, calibration and error analysis.
- Assess subgroup performance, missingness, drift and operational consequences.
- Keep a human decision-maker in the loop; a risk score is not a legal finding.

## Team and attribution

**Team:** Neural Nexus  
**SIH problem statement:** SIH26017  
**Category:** Software

This repository describes a team project. Individual responsibilities and contributions should be documented by the team rather than inferred from repository ownership.

## Limitations

The synthetic generator encodes an illustrative rule to create a learnable example. High scores on this data would not establish real-world generalization. No official dataset, production API, dashboard, SHAP explanation layer or deployment environment is included at this stage.
