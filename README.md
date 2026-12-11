# Neural Nexus — SIH26017

**Predictive Analytics System for Early Detection of Land Acquisition Delays**  
Smart India Hackathon 2026 · Problem Statement **SIH26017**  
Team: **Neural Nexus** · Team ID: **5035**

## Problem context

Land acquisition activities can involve multiple administrative and operational stages. Delays may arise from dependencies, pending actions, documentation gaps and other process constraints. Identifying projects that may be at risk early can help stakeholders prioritize review and intervention.

Neural Nexus is the team's proposed decision-support system for analysing project and milestone data and identifying potential delay risk.

> **Current repository status:** This repository currently contains the project README and Git ignore configuration only. The modelling pipeline, dataset, API and dashboard described below are proposed implementation components, not completed or validated deliverables. No predictive performance metrics are claimed.

## Proposed objectives

- Organize acquisition-project and milestone data into an auditable analytical dataset.
- Identify patterns associated with delayed milestones.
- Estimate delay risk using a supervised machine-learning approach when suitable labelled data is available.
- Explain model outputs with interpretable feature contributions.
- Present risk indicators and supporting information through a decision-support dashboard.

## Proposed technical architecture

| Layer | Planned technologies | Responsibility |
|---|---|---|
| Data preparation | Python, Pandas, NumPy | Validation, cleaning, feature engineering |
| Baseline modelling | scikit-learn | Baseline classifier and evaluation |
| Candidate models | Random Forest, XGBoost | Compare predictive approaches |
| Explainability | SHAP | Explain feature contributions |
| API | FastAPI | Serve validated predictions |
| Data storage | PostgreSQL | Store structured project and milestone data |
| Dashboard | Streamlit | Display risk indicators and explanations |
| Packaging | Docker | Reproducible deployment environment |

Technology choices may change after data availability, evaluation and deployment constraints are assessed.

## Proposed workflow

1. **Data acquisition:** Identify permitted, reliable data sources and document provenance.
2. **Data validation:** Inspect missing values, duplicates, inconsistent dates, class imbalance and leakage risks.
3. **Exploratory analysis:** Examine milestone durations, delay patterns and relationships between candidate predictors and outcomes.
4. **Feature engineering:** Build features using only information available at the prediction point.
5. **Baseline:** Establish a simple baseline before testing more complex models.
6. **Model comparison:** Evaluate suitable candidates using a leakage-aware validation strategy.
7. **Explainability:** Examine global and individual predictions; communicate limitations.
8. **Decision support:** Expose risk estimates with the factors and data quality indicators needed for human review.

## Evaluation plan

The evaluation protocol will be finalized only after the target label, dataset and prediction horizon are defined.

Candidate measures include:
- Precision, recall and F1-score
- ROC-AUC and PR-AUC where appropriate
- Confusion matrix and threshold analysis
- Calibration of predicted probabilities
- Temporal or group-based validation where project records have time or project-level dependencies

Accuracy alone will not be treated as sufficient, especially if delayed cases are uncommon. Any reported result will include the dataset split, baseline, evaluation method and relevant limitations.

## Repository structure (planned)

```text
Neural-Nexus-SIH26017/
├── data/
│   ├── raw/                 # Excluded from Git when restricted or sensitive
│   └── processed/
├── notebooks/               # EDA and experiments
├── src/
│   ├── data/                # Validation and preprocessing
│   ├── features/            # Feature engineering
│   ├── models/              # Training and evaluation
│   └── explainability/      # Model interpretation
├── api/                     # FastAPI application
├── dashboard/               # Streamlit interface
├── tests/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

This is a proposed structure; directories and implementation files will be added as the project is developed.

## Data, privacy and governance

- Use only authorized data and record its source, collection date and permitted use.
- Do not commit personal, confidential or government-restricted records.
- Keep credentials and environment-specific configuration out of version control.
- Treat model output as a prioritization aid for human review, not an automated administrative decision.
- Document missing-data handling, bias risks, model limitations and changes in the dataset.

## Getting involved

The project is in its documentation/planning stage. Contributions should be tied to reproducible code, documented data assumptions or tests. Please open an issue before proposing major architectural changes.

## License

No license is currently specified. All rights remain with the repository owner unless a license is added.
