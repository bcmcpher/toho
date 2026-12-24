"""Extended real-data tabular benchmarks for Options 1–3:
  1. ON-Harmony traveling subjects (dMRI TBSS FA [bounded (0,1)], dMRI TBSS MD [>0],
     T1_GM+FIRST structural morphometry, rfMRI_d25 functional connectivity, vendor->scanner hierarchy,
     and leave-scanners-out zero-shot evaluation).
  2. ABIDE-I Multi-Metric Combined (254 heterogeneous-unit FreeSurfer features: thickness + area +
     volume + aseg across 20 sites, p=254 > every site's n_train!).
  3. OASIS-2 Longitudinal SynthSeg (all 105 multi-visit scans) + Pooled Multi-Site Longitudinal
     SynthSeg (IXI 3 sites + OASIS-2 all visits + MR-ART = 354 scans, GroupKFold by subject).

Usage:
    .venv/bin/python -m benchmarks.triage_extended_real --out benchmarks/triage_extended_real.json
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from benchmarks.triage_toho import (
    DATA_ROOT,
    _check_run_paths,
    _eval_real_cv,
    _fit_eval_toho,
    _load_abide_freesurfer,
    _load_ixi_synthseg,
    _load_mrart_synthseg,
    _load_oasis2_synthseg,
    _oos_logreg_auc,
    _oos_ridge_r2,
    _site_cov_dispersion,
    _site_eta2,
    _site_rf_auc,
    _write_json,
)
from toho import TohoHarmonizer

# ---------------------------------------------------------------------------
# Traveling-subject & longitudinal metrics
# ---------------------------------------------------------------------------


def _traveling_subject_metrics(
    x: np.ndarray,
    subjects: np.ndarray,
    scanners: np.ndarray,
    *,
    domain_kind: str = "continuous",
) -> dict[str, float]:
    """Compute cross-scanner reproducibility, ICC(1), 1-NN fingerprinting, and site metrics."""
    x_arr = np.asarray(x, dtype=np.float64)
    # Standardize per feature using overall SD so all tracts/ROIs contribute equally
    sd = np.maximum(np.std(x_arr, axis=0), 1e-8)
    z = (x_arr - np.mean(x_arr, axis=0)) / sd

    # Within-subject vs between-subject variance decomposition (one-way random-effects ICC)
    uniq_sub = np.unique(subjects)
    n_tot, n_p = z.shape
    ss_within = np.zeros(n_p, dtype=np.float64)
    ss_between = np.zeros(n_p, dtype=np.float64)
    grand = np.mean(z, axis=0)
    k_sizes: list[int] = []
    for sub in uniq_sub:
        m = subjects == sub
        n_i = int(np.sum(m))
        if n_i >= 2:
            k_sizes.append(n_i)
            mu_i = np.mean(z[m], axis=0)
            ss_within += np.sum((z[m] - mu_i[None, :]) ** 2, axis=0)
            ss_between += float(n_i) * ((mu_i - grand) ** 2)
    n_groups = len(k_sizes)
    df_w = max(sum(k_sizes) - n_groups, 1)
    df_b = max(n_groups - 1, 1)
    ms_w = ss_within / float(df_w)
    ms_b = ss_between / float(df_b)
    n_sum = float(sum(k_sizes))
    k0 = (n_sum - sum(k * k for k in k_sizes) / max(n_sum, 1.0)) / float(df_b)
    var_b = np.maximum((ms_b - ms_w) / max(k0, 1.0), 0.0)
    icc = var_b / np.maximum(var_b + ms_w, 1e-8)
    within_var_frac = float(np.mean(ss_within / np.maximum(ss_within + ss_between, 1e-8)))

    # Cross-scanner 1-NN fingerprinting (cosine similarity in standardized feature space)
    zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    sim = zn @ zn.T
    hits = 0
    total = 0
    for i in range(n_tot):
        cand_mask = scanners != scanners[i]
        if np.any(cand_mask):
            cand = np.where(cand_mask)[0]
            best = cand[int(np.argmax(sim[i, cand]))]
            hits += int(subjects[best] == subjects[i])
            total += 1

    # Domain violation check
    if domain_kind == "bounded":
        dom_viol = float(np.mean((x_arr <= 0.0) | (x_arr >= 1.0)))
    elif domain_kind == "positive":
        dom_viol = float(np.mean(x_arr <= 0.0))
    else:
        dom_viol = 0.0

    return {
        "mean_icc": float(np.mean(icc)),
        "within_subj_var_frac": within_var_frac,
        "fingerprint_1nn": hits / max(1, total),
        "site_eta2": _site_eta2(x_arr, scanners),
        "site_rf_auc": _site_rf_auc(x_arr, scanners, groups=subjects),
        "site_cov_disp": _site_cov_dispersion(x_arr, scanners),
        "domain_viol": dom_viol,
    }


# ---------------------------------------------------------------------------
# Option 1: ON-Harmony Traveling Subjects
# ---------------------------------------------------------------------------


def _load_on_harmony_block(
    block: str,
) -> tuple[pd.DataFrame, list[str], list[str], str]:
    """Load ON-Harmony multi-modal traveling-subject block joined with demographics & QC IQMs."""
    oh = DATA_ROOT / "on_harmony"
    idps = pd.read_csv(oh / "all_idps.csv")
    part = pd.read_csv(oh / "participants.tsv", sep="\t")

    meta_cols = ["session", "cohort", "vendor", "scanner_type", "scanner_typeloc"]
    t1_iqms = [
        c
        for c in idps.columns
        if c.startswith("T1w_") and pd.api.types.is_numeric_dtype(idps[c]) and float(idps[c].std()) > 1e-8
    ]
    dmri_iqms = [
        c
        for c in idps.columns
        if c.startswith("dMRI_qc_") and pd.api.types.is_numeric_dtype(idps[c]) and float(idps[c].std()) > 1e-8
    ]

    if block == "dmri_fa":
        fcols = [c for c in idps.columns if c.startswith("dMRI_TBSS_FA_") and float(idps[c].std()) > 1e-8]
        nuis_cols = dmri_iqms
        domain_kind = "bounded"
    elif block == "dmri_md":
        fcols = [c for c in idps.columns if c.startswith("dMRI_TBSS_MD_") and float(idps[c].std()) > 1e-10]
        nuis_cols = dmri_iqms
        domain_kind = "positive"
    elif block == "t1_morph":
        cand = [c for c in idps.columns if (c.startswith("T1_FIRST_") or c.startswith("T1_GM_"))]
        fcols = [
            c
            for c in cand
            if pd.api.types.is_numeric_dtype(idps[c])
            and float(idps[c].std()) > 1e-6
            and float((idps[c] > 0).mean()) > 0.98
        ]
        nuis_cols = t1_iqms
        domain_kind = "positive"
    elif block == "rfmri_fc":
        # Top 80 highest-variance resting-state FC edges (signed continuous)
        cand = [
            c for c in idps.columns if c.startswith("rfMRI_d25_") and pd.api.types.is_numeric_dtype(idps[c])
        ]
        cand_ok = [c for c in cand if int(idps[c].isna().sum()) == 0 and float(idps[c].std()) > 1e-6]
        cand_ok.sort(key=lambda c: float(idps[c].std()), reverse=True)
        fcols = cand_ok[:80]
        nuis_cols = [
            c
            for c in idps.columns
            if c.startswith("fmri_")
            and pd.api.types.is_numeric_dtype(idps[c])
            and float(idps[c].std()) > 1e-8
        ]
        domain_kind = "continuous"
    else:
        raise ValueError(f"Unknown ON-Harmony block: {block}")

    keep_cols = list(dict.fromkeys([*meta_cols, *fcols, *nuis_cols]))
    df = idps[keep_cols].copy()
    df["participant_id"] = "sub-" + df["session"].astype(str).str.split("_").str[0]
    df = df.merge(part[["participant_id", "sex", "age"]], on="participant_id", how="inner")
    df = df.rename(columns={"scanner_typeloc": "site_id"})
    df["subject_id"] = df["participant_id"].astype(str)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["sex"] = df["sex"].astype(str)
    df = df.dropna(subset=[*fcols, *nuis_cols, "age", "sex", "site_id", "vendor"]).reset_index(drop=True)
    return (df, fcols, nuis_cols, domain_kind)


def run_on_harmony_benchmarks() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for block in ("dmri_fa", "dmri_md", "t1_morph", "rfmri_fc"):
        df, fcols, nuis_cols, dom_kind = _load_on_harmony_block(block)
        if not nuis_cols:
            print(f"WARNING: ON-Harmony block {block} has no nuisance columns; skipping its P3.1 models.")
        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(df, groups=df["subject_id"]))
        x_raw = df[fcols].to_numpy(dtype=np.float64)
        subjs = df["subject_id"].to_numpy()
        sites = df["site_id"].to_numpy()

        configs: list[tuple[str, dict[str, Any]]] = [
            ("bw_ot_auto", {"site_col": "site_id", "feature_cols": fcols, "covar_cols": ["age", "sex"]}),
            (
                "bw_ot_domain",
                {
                    "site_col": "site_id",
                    "feature_cols": fcols,
                    "covar_cols": ["age", "sex"],
                    "domain_mode": "auto",
                },
            ),
            (
                "bw_ot_long",
                {
                    "site_col": "site_id",
                    "feature_cols": fcols,
                    "covar_cols": ["age", "sex"],
                    "subject_col": "subject_id",
                },
            ),
            (
                "p32_hier_vendor",
                {"site_col": ["vendor", "site_id"], "feature_cols": fcols, "covar_cols": ["age", "sex"]},
            ),
        ]
        if nuis_cols:
            configs.append(
                (
                    "p31_iqm_only",
                    {
                        "site_col": None,
                        "feature_cols": fcols,
                        "covar_cols": ["age", "sex"],
                        "subject_col": "subject_id",
                        "nuisance_cols": nuis_cols,
                    },
                )
            )
            configs.append(
                (
                    "p31_hybrid",
                    {
                        "site_col": "site_id",
                        "feature_cols": fcols,
                        "covar_cols": ["age", "sex"],
                        "nuisance_cols": nuis_cols,
                    },
                )
            )

        rows: list[dict[str, Any]] = [
            {
                "model": "raw",
                **_traveling_subject_metrics(x_raw, subjs, sites, domain_kind=dom_kind),
                "fit_ms": 0.0,
                "inv_err": 0.0,
            }
        ]
        for m_name, kw in configs:
            x_oos = np.zeros_like(x_raw)
            fms_list: list[float] = []
            ierr_list: list[float] = []
            for tr, te in splits:
                harm = TohoHarmonizer(**kw)
                xh, fms, ierr = _fit_eval_toho(
                    harm,
                    df.iloc[tr].reset_index(drop=True),
                    df.iloc[te].reset_index(drop=True),
                    fcols,
                )
                x_oos[te] = xh
                fms_list.append(fms)
                ierr_list.append(ierr)
            rows.append(
                {
                    "model": m_name,
                    **_traveling_subject_metrics(x_oos, subjs, sites, domain_kind=dom_kind),
                    "fit_ms": float(np.mean(fms_list)),
                    "inv_err": float(np.max(ierr_list)),
                }
            )

        out[f"on_harmony_{block}"] = {
            "n_rows": len(df),
            "n_subjects": int(df["subject_id"].nunique()),
            "n_scanners": int(df["site_id"].nunique()),
            "n_vendors": int(df["vendor"].nunique()),
            "n_features": len(fcols),
            "n_nuisance": len(nuis_cols),
            "domain_kind": dom_kind,
            "cv_results": rows,
        }

        # Leave-scanners-out zero-shot test on dMRI FA and T1 morphometry
        # Hold out 1 scanner from each of the 3 vendors (Siemens: OXF2PRI, Philips: NOT2ING, GE: OXF4GEP)
        if block in ("dmri_fa", "t1_morph"):
            held_out = {"OXF2PRI", "NOT2ING", "OXF4GEP"}
            tr_df = df.loc[~df["site_id"].isin(held_out)].reset_index(drop=True)
            te_df = df.loc[df["site_id"].isin(held_out)].reset_index(drop=True)
            x_te_raw = te_df[fcols].to_numpy(dtype=np.float64)
            zs_rows: list[dict[str, Any]] = [
                {
                    "model": "raw_unseen_scanners",
                    **_traveling_subject_metrics(
                        x_te_raw,
                        te_df["subject_id"].to_numpy(),
                        te_df["site_id"].to_numpy(),
                        domain_kind=dom_kind,
                    ),
                }
            ]
            zs_cfgs: list[tuple[str, dict[str, Any]]] = [
                (
                    "p32_hier_vendor_zeroshot",
                    {
                        "site_col": ["vendor", "site_id"],
                        "feature_cols": fcols,
                        "covar_cols": ["age", "sex"],
                        "domain_mode": "auto",
                    },
                ),
                (
                    "p31_iqm_zeroshot",
                    {
                        "site_col": None,
                        "feature_cols": fcols,
                        "covar_cols": ["age", "sex"],
                        "nuisance_cols": nuis_cols,
                        "domain_mode": "auto",
                    },
                ),
                (
                    "p31_p32_hier_iqm_zeroshot",
                    {
                        "site_col": ["vendor", "site_id"],
                        "feature_cols": fcols,
                        "covar_cols": ["age", "sex"],
                        "nuisance_cols": nuis_cols,
                        "domain_mode": "auto",
                    },
                ),
                (
                    "p31_iqm_long_zeroshot",
                    {
                        "site_col": None,
                        "feature_cols": fcols,
                        "covar_cols": ["age", "sex"],
                        "subject_col": "subject_id",
                        "nuisance_cols": nuis_cols,
                        "domain_mode": "auto",
                    },
                ),
                (
                    "p31_p32_hier_iqm_long_zeroshot",
                    {
                        "site_col": ["vendor", "site_id"],
                        "feature_cols": fcols,
                        "covar_cols": ["age", "sex"],
                        "subject_col": "subject_id",
                        "nuisance_cols": nuis_cols,
                        "domain_mode": "auto",
                    },
                ),
            ]
            for m_name, kw in zs_cfgs:
                harm = TohoHarmonizer(**kw)
                xh, fms, _ = _fit_eval_toho(harm, tr_df, te_df, fcols)
                zs_rows.append(
                    {
                        "model": m_name,
                        **_traveling_subject_metrics(
                            xh,
                            te_df["subject_id"].to_numpy(),
                            te_df["site_id"].to_numpy(),
                            domain_kind=dom_kind,
                        ),
                        "fit_ms": fms,
                    }
                )
            out[f"on_harmony_{block}_zeroshot_scanners"] = {
                "held_out_scanners": sorted(held_out),
                "n_train_rows": len(tr_df),
                "n_unseen_rows": len(te_df),
                "results": zs_rows,
            }

    return out


# ---------------------------------------------------------------------------
# Option 2: ABIDE-I Multi-Metric Combined (254 heterogeneous-unit ROIs)
# ---------------------------------------------------------------------------


def run_abide_multimetric_benchmark() -> dict[str, Any]:
    df_th, f_th, iqm_cols = _load_abide_freesurfer("thickness")
    df_vol, f_vol, _ = _load_abide_freesurfer("volume")
    df_as, f_as, _ = _load_abide_freesurfer("aseg")

    lh_a = pd.read_csv(DATA_ROOT / "external_cohorts/abide1_freesurfer6/lh.aparc_table_area.tsv", sep="\t")
    rh_a = pd.read_csv(DATA_ROOT / "external_cohorts/abide1_freesurfer6/rh.aparc_table_area.tsv", sep="\t")
    lh_a = lh_a.rename(columns={lh_a.columns[0]: "FILE_ID"})
    rh_a = rh_a.rename(columns={rh_a.columns[0]: "FILE_ID"})
    f_lh_a = [
        c for c in lh_a.columns if c.startswith("lh_") and c.endswith("_area") and "WhiteSurfArea" not in c
    ]
    f_rh_a = [
        c for c in rh_a.columns if c.startswith("rh_") and c.endswith("_area") and "WhiteSurfArea" not in c
    ]
    df_area = lh_a[["FILE_ID", *f_lh_a]].merge(rh_a[["FILE_ID", *f_rh_a]], on="FILE_ID", how="inner")
    f_area = f_lh_a + f_rh_a

    # Combine all 4 morphometric modalities on FILE_ID
    df = (
        df_th.merge(df_vol[["FILE_ID", *f_vol]], on="FILE_ID", how="inner")
        .merge(df_area[["FILE_ID", *f_area]], on="FILE_ID", how="inner")
        .merge(df_as[["FILE_ID", *f_as]], on="FILE_ID", how="inner")
    )
    fcols = list(dict.fromkeys([*f_th, *f_area, *f_vol, *f_as]))
    vc = df["site_id"].value_counts()
    df = df.loc[df["site_id"].isin(vc[vc >= 10].index)].dropna(subset=fcols).reset_index(drop=True)

    configs: list[tuple[str, dict[str, Any]]] = [
        (
            "bw_ot_auto",
            {
                "site_col": "site_id",
                "feature_cols": fcols,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
            },
        ),
        (
            "bw_ot_domain",
            {
                "site_col": "site_id",
                "feature_cols": fcols,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "domain_mode": "auto",
            },
        ),
        (
            "bw_ot_ls",
            {
                "site_col": "site_id",
                "feature_cols": fcols,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "heteroscedastic": True,
            },
        ),
        (
            "p32_hier_vendor",
            {
                "site_col": ["vendor", "site_id"],
                "feature_cols": fcols,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
            },
        ),
        (
            "p31_hybrid",
            {
                "site_col": "site_id",
                "feature_cols": fcols,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "nuisance_cols": iqm_cols,
                "nuisance_spline_cols": iqm_cols[:6],
            },
        ),
    ]
    return {
        "n_rows": len(df),
        "n_features": len(fcols),
        "n_sites": int(df["site_id"].nunique()),
        "max_site_n_train": int(round(df["site_id"].value_counts().max() * 0.8)),
        "feature_scale_ratio": float(df[fcols].std().max() / max(df[fcols].std().min(), 1e-8)),
        "cv_results": _eval_real_cv(
            df, fcols, "site_id", configs, bio_targets={"age": "reg", "sex": "clf", "dx": "clf"}
        ),
    }


# ---------------------------------------------------------------------------
# Option 3: OASIS-2 Longitudinal SynthSeg + Pooled Longitudinal Multi-Site
# ---------------------------------------------------------------------------


def _eval_longitudinal_pooled_synthseg() -> dict[str, Any]:
    df_ixi, f_ixi, q_ixi = _load_ixi_synthseg()
    df_mr, f_mr, _, q_mr = _load_mrart_synthseg()
    df_oa, f_oa, q_oa = _load_oasis2_synthseg()

    common_f = sorted(set(f_ixi) & set(f_mr) & set(f_oa))
    common_q = sorted(set(q_ixi) & set(q_mr) & set(q_oa))

    # Build unified multi-site + longitudinal table (all OASIS-2 visits + IXI + MR-ART standard)
    p_ixi = df_ixi[[*common_f, *common_q, "age", "sex", "site_id"]].copy()
    p_ixi["site_id"] = "IXI_" + p_ixi["site_id"]
    p_ixi["subject_id"] = "IXI_" + df_ixi["IXI_ID"].astype(int).astype(str)
    p_ixi["time_yr"] = 0.0
    p_ixi["dx"] = "CN"

    p_mr = df_mr.loc[df_mr["acq"] == "standard", [*common_f, *common_q, "age", "sex"]].copy()
    p_mr["site_id"] = "MRART"
    p_mr["subject_id"] = "MRART_" + df_mr.loc[df_mr["acq"] == "standard", "participant_id"].astype(str)
    p_mr["time_yr"] = 0.0
    p_mr["dx"] = "CN"

    p_oa = df_oa[[*common_f, *common_q, "age", "sex", "subject_id", "dx"]].copy()
    # Share the control label with the other cohorts; otherwise dx is fully confounded with site.
    p_oa["dx"] = p_oa["dx"].replace({"Nondemented": "CN"})
    p_oa["site_id"] = "OASIS2"
    p_oa["time_yr"] = pd.to_numeric(df_oa["MR Delay"], errors="coerce").fillna(0.0) / 365.25

    df_all = pd.concat([p_ixi, p_mr, p_oa], ignore_index=True)

    # Subject-grouped 5-fold CV so all visits of a test subject are held out together
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df_all, groups=df_all["subject_id"]))

    x_raw = df_all[common_f].to_numpy(dtype=np.float64)
    is_oa = (df_all["site_id"] == "OASIS2").to_numpy()
    oa_subjs = df_all.loc[is_oa, "subject_id"].to_numpy()
    oa_times = df_all.loc[is_oa, "time_yr"].to_numpy(dtype=np.float64)
    oa_dx = df_oa["dx"].to_numpy()  # original OASIS-2 groups, in the same row order
    all_subjs = df_all["subject_id"].to_numpy()

    def _subject_slopes(x_mat: np.ndarray) -> np.ndarray:
        sd = np.maximum(np.std(x_mat, axis=0), 1e-6)
        z = x_mat / sd
        slps = []
        for s_id in np.unique(oa_subjs):
            m = oa_subjs == s_id
            if np.sum(m) >= 2:
                t = oa_times[m] - np.mean(oa_times[m])
                denom = float(np.sum(t**2))
                if denom > 1e-6:
                    slps.append((t @ (z[m] - np.mean(z[m], axis=0))) / denom)
        return np.asarray(slps, dtype=np.float64)

    raw_oa_slopes = _subject_slopes(x_raw[is_oa])

    def _score_pool(
        label: str, x_mat: np.ndarray, fit_ms: float = 0.0, inv_err: float = 0.0
    ) -> dict[str, Any]:
        oa_slps = _subject_slopes(x_mat[is_oa])
        slp_corr = (
            float(np.corrcoef(oa_slps.ravel(), raw_oa_slopes.ravel())[0, 1])
            if len(oa_slps) > 0
            else float("nan")
        )
        return {
            "model": label,
            "site_eta2": _site_eta2(x_mat, df_all["site_id"].to_numpy()),
            "site_rf_auc": _site_rf_auc(x_mat, df_all["site_id"].to_numpy(), groups=all_subjs),
            "site_cov_disp": _site_cov_dispersion(x_mat, df_all["site_id"].to_numpy()),
            "neg_viol": float(np.mean(x_mat < 0.0)),
            "age_R2": _oos_ridge_r2(x_mat, df_all["age"].to_numpy(), groups=all_subjs),
            "sex_AUC": _oos_logreg_auc(x_mat, df_all["sex"].to_numpy(), groups=all_subjs),
            "oasis_dx_AUC": _oos_logreg_auc(x_mat[is_oa], oa_dx, groups=oa_subjs),
            "oasis_slope_pres": slp_corr,
            "fit_ms": fit_ms,
            "inv_err": inv_err,
        }

    rows = [_score_pool("raw", x_raw)]
    configs: list[tuple[str, dict[str, Any]]] = [
        (
            "bw_ot_auto",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
            },
        ),
        (
            "bw_ot_domain",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "domain_mode": "auto",
            },
        ),
        (
            "bw_ot_long_int",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "subject_col": "subject_id",
            },
        ),
        (
            "bw_ot_long_slope",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "subject_col": "subject_id",
                "random_slope_col": "time_yr",
            },
        ),
        (
            "bw_ot_long_domain",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "subject_col": "subject_id",
                "random_slope_col": "time_yr",
                "domain_mode": "auto",
            },
        ),
    ]
    for m_name, kw in configs:
        x_oos = np.zeros_like(x_raw)
        fms_list: list[float] = []
        ierr_list: list[float] = []
        for tr, te in splits:
            harm = TohoHarmonizer(**kw)
            xh, fms, ierr = _fit_eval_toho(
                harm,
                df_all.iloc[tr].reset_index(drop=True),
                df_all.iloc[te].reset_index(drop=True),
                common_f,
            )
            x_oos[te] = xh
            fms_list.append(fms)
            ierr_list.append(ierr)
        rows.append(_score_pool(m_name, x_oos, float(np.mean(fms_list)), float(np.max(ierr_list))))

    return {
        "n_rows": len(df_all),
        "n_subjects": int(df_all["subject_id"].nunique()),
        "n_oasis2_rows": int(np.sum(is_oa)),
        "n_oasis2_subjects": int(len(np.unique(oa_subjs))),
        "n_features": len(common_f),
        "site_counts": df_all["site_id"].value_counts().to_dict(),
        "cv_results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_path = _check_run_paths(args.out, needs_data=True)

    results: dict[str, Any] = {}
    t0 = time.perf_counter()
    results.update(run_on_harmony_benchmarks())
    _write_json(out_path, results)
    results["abide1_multimetric_254"] = run_abide_multimetric_benchmark()
    _write_json(out_path, results)
    results["pooled_longitudinal_oasis2_synthseg"] = _eval_longitudinal_pooled_synthseg()
    _write_json(out_path, results)
    elapsed = time.perf_counter() - t0

    print(f"\n=== EXTENDED REAL-DATA BENCHMARKS (Options 1–3, {elapsed:.1f}s) ===")
    for name, block in results.items():
        print(f"\n--- {name} ---")
        meta = {k: v for k, v in block.items() if k not in ("cv_results", "results")}
        print("meta:", meta)
        tbl = block.get("cv_results", block.get("results", []))
        print(pd.DataFrame(tbl).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if out_path is not None:
        print(f"\nSaved extended real benchmark JSON to {out_path}")


if __name__ == "__main__":
    main()
