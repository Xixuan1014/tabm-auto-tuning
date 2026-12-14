"""AUC / KS demo that needs neither a GPU nor business data.

Run: python examples/quickstart.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from tabm_utils import batch_group_auc_ks, cal_auc, cal_ks


def make_demo_frame(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Build a synthetic scoring table with role / flagy / tabm_prob."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    true_prob = 1 / (1 + np.exp(-(0.9 * signal - 0.2)))
    flagy = rng.binomial(1, true_prob)
    score = np.clip(true_prob + rng.normal(0, 0.05, size=n), 0.001, 0.999)
    role = np.where(np.arange(n) % 4 == 0, "test", "train")
    return pd.DataFrame({"role": role, "flagy": flagy, "tabm_prob": score})


def main() -> None:
    df = make_demo_frame()
    print(f"rows={len(df)}, bad rate={df['flagy'].mean():.4f}")
    print(f"overall AUC={cal_auc(df['flagy'], df['tabm_prob'])}, "
          f"KS={cal_ks(df['flagy'], df['tabm_prob'])}")

    metrics = batch_group_auc_ks(df, "role", "flagy", ["tabm_prob"])
    print("\nAUC / KS by role (train / test / MEAN / ALL):")
    print(metrics.round(4).to_string())


if __name__ == "__main__":
    main()
