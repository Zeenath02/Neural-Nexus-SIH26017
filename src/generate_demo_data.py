"""Generate a clearly synthetic land-acquisition delay dataset for demos.

This is NOT government data and must never be presented as observed field data.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "synthetic_land_acquisition.csv"


def main(n_rows: int = 1200, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    parcel_area = rng.lognormal(mean=1.4, sigma=0.65, size=n_rows).clip(0.2, 30)
    ownership_disputes = rng.poisson(0.7, n_rows).clip(0, 6)
    title_issue = rng.binomial(1, 0.22, n_rows)
    compensation_pending = rng.binomial(1, 0.35, n_rows)
    stakeholder_count = rng.integers(1, 18, n_rows)
    environmental_clearance = rng.binomial(1, 0.72, n_rows)
    survey_completion = rng.uniform(0.25, 1.0, n_rows)
    resettlement_required = rng.binomial(1, 0.18, n_rows)

    # Synthetic rule used only to create a learnable demonstration target.
    logit = (
        -2.0 + 0.52 * ownership_disputes + 1.05 * title_issue
        + 1.15 * compensation_pending + 0.055 * stakeholder_count
        - 1.1 * environmental_clearance - 1.4 * survey_completion
        + 0.85 * resettlement_required + 0.025 * parcel_area
    )
    probability = 1 / (1 + np.exp(-logit))
    delayed = rng.binomial(1, probability)

    frame = pd.DataFrame({
        "parcel_area_acres": parcel_area.round(2),
        "ownership_disputes": ownership_disputes,
        "title_issue": title_issue,
        "compensation_pending": compensation_pending,
        "stakeholder_count": stakeholder_count,
        "environmental_clearance_obtained": environmental_clearance,
        "survey_completion_ratio": survey_completion.round(3),
        "resettlement_required": resettlement_required,
        "delay_risk_label": delayed,
    })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(frame)} synthetic rows to {OUTPUT.relative_to(ROOT)}")
    print("Reminder: synthetic demonstration data; not suitable for real decisions.")


if __name__ == "__main__":
    main()
