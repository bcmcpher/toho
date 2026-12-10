"""Unit tests for Longitudinal BW-OT (crossed & nested designs, strict OOS subject isolation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from toho import TohoHarmonizer
from toho.diagnostics import _mean_site_eta2


def test_longitudinal_crossed_oos_isolation_and_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n_subjects = 40
    n_sites = 3
    n_features = 5
    fcols = [f"f_{j}" for j in range(n_features)]

    subj_traits = rng.normal(0.0, 2.0, size=(n_subjects, n_features))
    site_shifts = np.array(
        [
            [-2.0, 1.5, -1.0, 0.8, 1.2],
            [0.2, -1.2, 1.4, -0.9, -0.5],
            [1.8, -0.3, -0.4, 0.1, -0.7],
        ],
        dtype=np.float64,
    )
    site_scales = np.array([0.8, 1.3, 1.1], dtype=np.float64)

    rows = []
    for i in range(n_subjects):
        for s_idx in range(n_sites):
            noise = rng.normal(0.0, 0.25, size=n_features)
            x = subj_traits[i] + site_shifts[s_idx] + site_scales[s_idx] * noise
            row = {fcols[j]: float(x[j]) for j in range(n_features)}
            row["subject_id"] = f"sub_{i:02d}"
            row["site_id"] = f"Site_{s_idx}"
            row["age"] = 30.0 + float(i) * 0.5
            rows.append(row)

    df = pd.DataFrame(rows)
    # Hold out last 10 subjects completely unseen during training
    train_df = df[df["subject_id"] < "sub_30"].reset_index(drop=True)
    test_df = df[df["subject_id"] >= "sub_30"].reset_index(drop=True)

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age"],
        subject_col="subject_id",
        quantile_pre="auto",
    ).fit(train_df)

    tr_h = harm.transform(train_df)
    te_h = harm.transform(test_df)
    assert isinstance(tr_h, pd.DataFrame) and isinstance(te_h, pd.DataFrame)

    # Site variance should drop sharply on held-out unseen subjects
    raw_eta2 = _mean_site_eta2(test_df[fcols].to_numpy(), test_df["site_id"].to_numpy())
    harm_eta2 = _mean_site_eta2(te_h[fcols].to_numpy(), te_h["site_id"].to_numpy())
    assert harm_eta2 < raw_eta2 * 0.15

    # Strict OOS subject isolation: renaming unseen subjects must yield identical output (u = 0)
    test_renamed = test_df.copy()
    test_renamed["subject_id"] = "brand_new_" + test_renamed["subject_id"]
    te_h_renamed = harm.transform(test_renamed)
    assert isinstance(te_h_renamed, pd.DataFrame)
    assert np.allclose(te_h[fcols].to_numpy(), te_h_renamed[fcols].to_numpy(), atol=1e-12)

    # Exact inverse on both train and test
    te_rec = harm.inverse_transform(te_h)
    assert isinstance(te_rec, pd.DataFrame)
    assert np.allclose(te_rec[fcols].to_numpy(), test_df[fcols].to_numpy(), atol=1e-9)

    # Pickle-free longitudinal serialization round-trip
    p = tmp_path / "long_model.toho"
    harm.save(p)
    reloaded = TohoHarmonizer.load(p)
    tr_re = reloaded.transform(train_df)
    assert isinstance(tr_re, pd.DataFrame)
    assert np.allclose(tr_re[fcols].to_numpy(), tr_h[fcols].to_numpy(), atol=1e-12)


def test_longitudinal_nested_preserves_within_subject_slopes() -> None:
    rng = np.random.default_rng(99)
    n_subjects = 60
    visits_per_subj = 3
    fcols = ["vol_0", "vol_1", "vol_2"]
    true_slopes = np.array([-0.4, -0.25, 0.15])

    rows = []
    for i in range(n_subjects):
        site = f"Site_{i % 3}"
        site_offset = (i % 3 - 1) * 1.5
        subj_int = rng.normal(0.0, 1.0, size=3)
        subj_slope_var = rng.normal(0.0, 0.08, size=3)
        for v in range(visits_per_subj):
            t = float(v)
            vals = subj_int + (true_slopes + subj_slope_var) * t + site_offset + rng.normal(0.0, 0.05, size=3)
            rows.append(
                {
                    "subject_id": f"S{i:03d}",
                    "site_id": site,
                    "time": t,
                    "vol_0": vals[0],
                    "vol_1": vals[1],
                    "vol_2": vals[2],
                }
            )
    df = pd.DataFrame(rows)
    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["time"],
        subject_col="subject_id",
        quantile_pre=False,
    )
    out = harm.fit_transform(df)
    assert isinstance(out, pd.DataFrame)

    # Check mean within-subject slope for vol_0 is closely preserved
    raw_slopes = []
    harm_slopes = []
    for _, grp in df.groupby("subject_id"):
        raw_slopes.append((grp["vol_0"].iloc[-1] - grp["vol_0"].iloc[0]) / 2.0)
    for _, grp in out.groupby("subject_id"):
        harm_slopes.append((grp["vol_0"].iloc[-1] - grp["vol_0"].iloc[0]) / 2.0)

    assert abs(float(np.mean(harm_slopes)) - float(np.mean(raw_slopes))) < 0.05
    assert float(np.corrcoef(raw_slopes, harm_slopes)[0, 1]) > 0.95
