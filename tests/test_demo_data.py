from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generate_demo_data import main as generate_demo_data  # noqa: E402


def test_demo_generator_creates_expected_schema(tmp_path, monkeypatch):
    import generate_demo_data as generator_module
    monkeypatch.setattr(generator_module, "OUTPUT", tmp_path / "demo.csv")
    generator_module.main(n_rows=80, seed=7)
    frame = pd.read_csv(tmp_path / "demo.csv")
    assert len(frame) == 80
    assert "delay_risk_label" in frame.columns
    assert set(frame["delay_risk_label"].unique()).issubset({0, 1})
