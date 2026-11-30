#!/usr/bin/env python3
"""Train and calibrate the Round 4+ Multi-Family Vulnerability Forecasting Ensemble.

Pipeline summary:
1. Build package-level longitudinal engineered features across all historical snapshots
   using ``features.build_feature_matrix`` (plus any non-overlapping initial-cohort
   packages so every distinct training package contributes without biasing 2026 rows).
2. Weight observations by inverse package frequency (``1 / snapshot_count``) times a
   ``1.5x`` recency multiplier on the latest snapshot.
3. Run leakage-free 5-fold ``GroupKFold`` cross-validation grouped by ``package_name``
   over two complementary feature views (Curated 67 core signals + full 160-feature view)
   and four distinct model families:
      - LightGBM Tweedie (p=1.30 and p=1.45)
      - CatBoost Tweedie (p=1.30)
      - XGBoost Tweedie (p=1.30)
      - HistGradientBoosting Poisson
4. Calibrate constrained simplex blend weights per severity minimizing MSE + MAE
   (balancing global RSE and single-round Euclidean error), evaluate OOF scores, and
   refit the ensemble on 100% of training data into ``models/pcom_champion_ensemble.joblib``.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from features import TARGET_COLS, build_feature_matrix

DEFAULT_D2_PATH = Path("/Users/predator/Desktop/PCOM-main/training_dataset.csv")
DEFAULT_D1_PATH = Path("/Users/predator/Desktop/PCOM-main/dataset_initial.csv")
LOCAL_ENGINEERED_CACHE = Path("scratch/engineered_v2.csv")
MODEL_OUT_PATH = Path("models/pcom_champion_ensemble.joblib")

CORE_67_COLS: list[str] = [
    "ghsa_low_lifetime",
    "ghsa_moderate_lifetime",
    "ghsa_high_lifetime",
    "ghsa_critical_lifetime",
    "ghsa_low_12m",
    "ghsa_moderate_12m",
    "ghsa_high_12m",
    "ghsa_critical_12m",
    "ghsa_low_3m",
    "ghsa_moderate_3m",
    "ghsa_high_3m",
    "ghsa_critical_3m",
    "ghsa_low_exp_decay",
    "ghsa_moderate_exp_decay",
    "ghsa_high_exp_decay",
    "ghsa_critical_exp_decay",
    "ghsa_low_fast_decay",
    "ghsa_moderate_fast_decay",
    "ghsa_high_fast_decay",
    "ghsa_critical_fast_decay",
    "ghsa_total_lifetime",
    "ghsa_total_12m",
    "ghsa_total_6m",
    "ghsa_total_3m",
    "ghsa_total_m0",
    "ghsa_total_exp_decay",
    "ghsa_total_fast_decay",
    "ghsa_total_slow_decay",
    "ghsa_3m_to_12m_ratio",
    "ghsa_12m_to_lifetime_ratio",
    "months_since_last_ghsa",
    "is_dormant_90d",
    "active_ghsa_months_12m",
    "ghsa_lifetime_rate_per_year",
    "ghsa_acceleration_3m",
    "log_package_age_days",
    "days_since_last_release",
    "num_versions_12m",
    "releases_3m",
    "release_burst_ratio",
    "log_stable_releases_12m",
    "log_latest_unpacked_size",
    "log_latest_file_count",
    "latest_dependency_count",
    "mean_dependency_count",
    "latest_total_dep_count",
    "mean_total_dep_count",
    "dep_count_delta",
    "size_pct_change",
    "log_downloads_per_day",
    "download_coverage",
    "log_dl_daily_3m_mean",
    "dl_momentum_3m_vs_12m",
    "dl_trend_slope",
    "has_github_data",
    "issues_opened_3m",
    "issues_opened_12m",
    "issue_close_ratio_12m",
    "issue_close_ratio_3m",
    "prs_opened_3m",
    "prs_opened_12m",
    "pr_merge_ratio_12m",
    "pr_merge_ratio_3m",
    "issues_open_m0",
    "prs_open_m0",
    "ghsa_12m_x_log_dl",
    "ghsa_exp_decay_x_log_dl",
]

MODEL_KEYS: list[str] = [
    "lgb_t13_core",
    "lgb_t145_core",
    "cat_t13_core",
    "xgb_t13_core",
    "hgb_p_core",
    "lgb_t13_all",
    "cat_t13_all",
]

MODEL_SUBSET: dict[str, str] = {
    "lgb_t13_core": "core",
    "lgb_t145_core": "core",
    "cat_t13_core": "core",
    "xgb_t13_core": "core",
    "hgb_p_core": "core",
    "lgb_t13_all": "all",
    "cat_t13_all": "all",
}

ZERO_HISTORY_MULTIPLIERS: list[float] = [0.0, 0.25, 0.25, 0.0, 0.0]


def _extract_package_name(df: pd.DataFrame) -> pd.Series:
    if "package_name" in df.columns:
        return df["package_name"].astype(str)
    if "purl" in df.columns:
        return (
            df["purl"]
            .astype(str)
            .apply(lambda p: p.replace("%40", "@").split("pkg:npm/")[-1].rsplit("@", 1)[0])
        )
    raise ValueError("Input dataset must contain 'package_name' or 'purl'.")


def load_engineered_dataset(
    d2_path: Path,
    d1_path: Path | None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Load or build the multi-snapshot engineered training dataset."""
    if use_cache and LOCAL_ENGINEERED_CACHE.exists():
        print(f"Loading cached engineered multi-snapshot features from {LOCAL_ENGINEERED_CACHE}...")
        d2_eng = pd.read_csv(LOCAL_ENGINEERED_CACHE)
    else:
        print(f"Engineering longitudinal features from {d2_path}...")
        d2_raw = pd.read_csv(d2_path, low_memory=False)
        X2, y2, m2 = build_feature_matrix(d2_raw)
        d2_eng = pd.concat([m2, X2, y2], axis=1)

    d2_eng["snapshot_cutoff"] = d2_eng["snapshot_cutoff"].astype(str)
    eval_df = d2_eng[d2_eng["snapshot_cutoff"] == "2026-07-01"].reset_index(drop=True)
    existing_2026 = set(eval_df["package_name"])

    if d1_path is not None and d1_path.exists():
        d1_raw = pd.read_csv(d1_path, low_memory=False)
        d1_raw["package_name"] = _extract_package_name(d1_raw)
        if "snapshot_cutoff" not in d1_raw.columns:
            d1_raw["snapshot_cutoff"] = "2026-07-01"
        for col in TARGET_COLS:
            d1_raw[col] = pd.to_numeric(d1_raw.get(col, 0.0), errors="coerce").fillna(0.0)
        X1, y1, m1 = build_feature_matrix(d1_raw)
        d1_eng = pd.concat([m1, X1, y1], axis=1)
        extra_d1 = d1_eng[~d1_eng["package_name"].isin(existing_2026)].copy()
        print(f"Appending {len(extra_d1)} non-overlapping packages from {d1_path.name}.")
        full_df = pd.concat([d2_eng, extra_d1], ignore_index=True)
    else:
        full_df = d2_eng.copy()

    all_cols = [
        c
        for c in d2_eng.columns
        if c not in ("package_name", "snapshot_cutoff", *TARGET_COLS)
    ]
    core_cols = [c for c in CORE_67_COLS if c in all_cols]
    if len(core_cols) != len(CORE_67_COLS):
        missing = sorted(set(CORE_67_COLS) - set(core_cols))
        raise RuntimeError(f"Missing expected CORE_67 columns: {missing}")

    return full_df, eval_df, core_cols, all_cols


def compute_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Inverse snapshot-count weighting with 1.5x recency boost on 2026-07-01."""
    pkg_counts = df["package_name"].value_counts()
    inv_freq = (1.0 / df["package_name"].map(pkg_counts)).to_numpy(dtype=float)
    recency = np.where(df["snapshot_cutoff"].astype(str) == "2026-07-01", 1.5, 1.0)
    return inv_freq * recency


def build_estimators(target_col: str, n_jobs: int = 4) -> dict[str, object]:
    """Build the 7-estimator multi-family pool for one target severity."""
    is_sparse = target_col in (
        "target_ghsa_low_count_90d",
        "target_ghsa_critical_count_90d",
    )
    leaves = 5 if is_sparse else 7
    min_child = 20 if is_sparse else 14
    reg = 8.0 if is_sparse else 5.0
    cat_depth = 3 if is_sparse else 4
    xgb_min_child = 10 if is_sparse else 6
    hgb_depth = 2 if is_sparse else 3

    return {
        "lgb_t13_core": lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.30,
            n_estimators=320,
            learning_rate=0.025,
            num_leaves=leaves,
            max_depth=3,
            min_child_samples=min_child,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_lambda=reg,
            reg_alpha=0.5,
            random_state=42,
            verbose=-1,
            n_jobs=n_jobs,
        ),
        "lgb_t145_core": lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.45,
            n_estimators=300,
            learning_rate=0.025,
            num_leaves=leaves,
            max_depth=3,
            min_child_samples=min_child,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_lambda=reg,
            reg_alpha=0.5,
            random_state=101,
            verbose=-1,
            n_jobs=n_jobs,
        ),
        "cat_t13_core": CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.3",
            iterations=350,
            depth=cat_depth,
            learning_rate=0.03,
            l2_leaf_reg=reg,
            random_seed=42,
            thread_count=n_jobs,
            verbose=0,
        ),
        "xgb_t13_core": xgb.XGBRegressor(
            objective="reg:tweedie",
            tweedie_variance_power=1.30,
            n_estimators=320,
            max_depth=3,
            learning_rate=0.025,
            subsample=0.80,
            colsample_bytree=0.75,
            min_child_weight=xgb_min_child,
            reg_lambda=reg,
            reg_alpha=0.5,
            random_state=42,
            n_jobs=n_jobs,
        ),
        "hgb_p_core": HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=200,
            learning_rate=0.03,
            max_depth=hgb_depth,
            min_samples_leaf=min_child,
            l2_regularization=reg,
            random_state=42,
        ),
        "lgb_t13_all": lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.30,
            n_estimators=320,
            learning_rate=0.025,
            num_leaves=leaves,
            max_depth=3,
            min_child_samples=min_child,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_lambda=reg,
            reg_alpha=0.5,
            random_state=7,
            verbose=-1,
            n_jobs=n_jobs,
        ),
        "cat_t13_all": CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.3",
            iterations=350,
            depth=cat_depth,
            learning_rate=0.03,
            l2_leaf_reg=reg,
            random_seed=7,
            thread_count=n_jobs,
            verbose=0,
        ),
    }


def optimize_simplex_weights(
    pred_matrix: np.ndarray,
    y_true: np.ndarray,
    mae_alpha: float = 0.25,
    l2_prior: float = 0.004,
) -> np.ndarray:
    """Solve regularized simplex weights minimizing MSE + mae_alpha * MAE."""
    n_models = pred_matrix.shape[1]
    w0 = np.full(n_models, 1.0 / n_models, dtype=float)

    def objective(w: np.ndarray) -> float:
        pred = pred_matrix @ w
        mse = float(np.mean((pred - y_true) ** 2))
        mae = float(np.mean(np.abs(pred - y_true)))
        reg = float(np.sum((w - w0) ** 2))
        return mse + mae_alpha * mae + l2_prior * reg

    res = minimize(
        objective,
        w0,
        bounds=[(0.04, 0.40)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, None)
    return w / np.sum(w)


def compute_oof_metrics(
    preds: np.ndarray,
    y_eval: np.ndarray,
    eval_df: pd.DataFrame,
) -> dict[str, float]:
    eucs = np.linalg.norm(preds - y_eval, axis=1)
    denom = float(np.sum((y_eval - y_eval.mean(axis=0)) ** 2))
    rse = float(np.sum((preds - y_eval) ** 2) / denom) if denom > 0 else 0.0

    pos_mask = y_eval.sum(axis=1) > 0
    dorm_mask = (
        (eval_df["ghsa_total_lifetime"] > 0)
        & (eval_df["ghsa_total_3m"] == 0)
        & (~pos_mask)
    )
    clean_mask = (eval_df["ghsa_total_lifetime"] == 0) & (~pos_mask)

    return {
        "mean_euclidean": float(np.mean(eucs)),
        "rse": rse,
        "pos_euclidean": float(np.mean(eucs[pos_mask])) if np.any(pos_mask) else 0.0,
        "dormant_zero_euclidean": float(np.mean(eucs[dorm_mask])) if np.any(dorm_mask) else 0.0,
        "clean_zero_euclidean": float(np.mean(eucs[clean_mask])) if np.any(clean_mask) else 0.0,
    }


def run_training(
    d2_path: Path,
    d1_path: Path | None,
    out_path: Path,
    use_cache: bool = True,
    n_jobs: int = 4,
) -> dict:
    t0 = time.perf_counter()
    full_df, eval_df, core_cols, all_cols = load_engineered_dataset(d2_path, d1_path, use_cache=use_cache)

    y_eval = eval_df[TARGET_COLS].to_numpy(dtype=float)
    print(f"Dataset summary: {len(full_df)} total snapshot rows | {len(eval_df)} packages in 2026 cohort")
    print(f"Feature views: CORE={len(core_cols)} cols | ALL={len(all_cols)} cols")

    gkf = GroupKFold(n_splits=5)
    oof_preds: dict[str, np.ndarray] = {k: np.zeros((len(eval_df), len(TARGET_COLS))) for k in MODEL_KEYS}

    print("\nRunning 5-fold GroupKFold OOF cross-validation...")
    for fold_idx, (_, va_idx) in enumerate(gkf.split(eval_df, groups=eval_df["package_name"]), start=1):
        val_pkgs = set(eval_df.iloc[va_idx]["package_name"])
        tr_df = full_df[~full_df["package_name"].isin(val_pkgs)].reset_index(drop=True)
        va_df = eval_df.iloc[va_idx].reset_index(drop=True)
        sw = compute_sample_weights(tr_df)

        X_tr_all = tr_df[all_cols].apply(pd.to_numeric, errors="coerce")
        X_va_all = va_df[all_cols].apply(pd.to_numeric, errors="coerce")
        X_tr_core = X_tr_all[core_cols]
        X_va_core = X_va_all[core_cols]

        for j, target_col in enumerate(TARGET_COLS):
            y_tr = tr_df[target_col].to_numpy(dtype=float)
            if target_col == "target_ghsa_unknown_count_90d" or float(np.sum(y_tr)) <= 0.0:
                continue
            estimators = build_estimators(target_col, n_jobs=n_jobs)
            for key in MODEL_KEYS:
                X_tr_use = X_tr_core if MODEL_SUBSET[key] == "core" else X_tr_all
                X_va_use = X_va_core if MODEL_SUBSET[key] == "core" else X_va_all
                est = estimators[key]
                est.fit(X_tr_use, y_tr, sample_weight=sw)
                oof_preds[key][va_idx, j] = np.clip(est.predict(X_va_use), 0.0, None)
        print(f"  Fold {fold_idx}/5 complete ({len(tr_df)} train rows -> {len(va_df)} val packages)")

    # Optimize constrained simplex weights on OOF predictions
    blend_weights: dict[str, dict[str, float]] = {}
    oof_blend = np.zeros_like(y_eval)
    print("\nOptimized OOF simplex blend weights:")
    for j, target_col in enumerate(TARGET_COLS):
        if target_col == "target_ghsa_unknown_count_90d" or float(np.sum(y_eval[:, j])) <= 0.0:
            blend_weights[target_col] = {k: 1.0 / len(MODEL_KEYS) for k in MODEL_KEYS}
            continue
        M = np.column_stack([oof_preds[k][:, j] for k in MODEL_KEYS])
        w = optimize_simplex_weights(M, y_eval[:, j], mae_alpha=0.25, l2_prior=0.004)
        oof_blend[:, j] = M @ w
        blend_weights[target_col] = {k: float(wi) for k, wi in zip(MODEL_KEYS, w)}
        w_str = ", ".join(f"{k}={wi:.3f}" for k, wi in blend_weights[target_col].items())
        print(f"  {target_col}: {w_str}")

    raw_metrics = compute_oof_metrics(oof_blend, y_eval, eval_df)
    zmask = (eval_df["ghsa_total_lifetime"] == 0).to_numpy()
    cal_blend = oof_blend.copy()
    for j, mult in enumerate(ZERO_HISTORY_MULTIPLIERS):
        cal_blend[zmask, j] *= mult
    cal_metrics = compute_oof_metrics(cal_blend, y_eval, eval_df)

    print("\n5-Fold GroupKFold OOF Benchmark:")
    print(
        f"  Uncalibrated : MeanEuc={raw_metrics['mean_euclidean']:.4f} | RSE={raw_metrics['rse']:.4f} "
        f"| Pos={raw_metrics['pos_euclidean']:.4f} | Dorm0={raw_metrics['dormant_zero_euclidean']:.4f} "
        f"| Clean0={raw_metrics['clean_zero_euclidean']:.4f}"
    )
    print(
        f"  Calibrated   : MeanEuc={cal_metrics['mean_euclidean']:.4f} | RSE={cal_metrics['rse']:.4f} "
        f"| Pos={cal_metrics['pos_euclidean']:.4f} | Dorm0={cal_metrics['dormant_zero_euclidean']:.4f} "
        f"| Clean0={cal_metrics['clean_zero_euclidean']:.4f}"
    )

    # Full 100% refit on all snapshots + non-overlapping D1 rows
    print("\nRefitting final ensemble on 100% of available snapshot data...")
    sw_all = compute_sample_weights(full_df)
    X_full_all = full_df[all_cols].apply(pd.to_numeric, errors="coerce")
    X_full_core = X_full_all[core_cols]

    final_models: dict[str, dict[str, object | None]] = {}
    for target_col in TARGET_COLS:
        y_full = full_df[target_col].to_numpy(dtype=float)
        if target_col == "target_ghsa_unknown_count_90d" or float(np.sum(y_full)) <= 0.0:
            final_models[target_col] = {k: None for k in MODEL_KEYS}
            continue
        estimators = build_estimators(target_col, n_jobs=n_jobs)
        fitted_for_target: dict[str, object | None] = {}
        for key in MODEL_KEYS:
            X_use = X_full_core if MODEL_SUBSET[key] == "core" else X_full_all
            est = estimators[key]
            est.fit(X_use, y_full, sample_weight=sw_all)
            # Pin 1 thread for sklearn/xgb/lgbm single-row inference (CatBoost disallows set_params post-fit)
            if hasattr(est, "get_params") and hasattr(est, "set_params"):
                try:
                    params = est.get_params()
                    if "n_jobs" in params:
                        est.set_params(n_jobs=1)
                except Exception:
                    pass
            fitted_for_target[key] = est
        final_models[target_col] = fitted_for_target

    bundle = {
        "model_version": 2,
        "target_cols": TARGET_COLS,
        "core_columns": core_cols,
        "all_columns": all_cols,
        "model_keys": MODEL_KEYS,
        "model_feature_subset": MODEL_SUBSET,
        "models": final_models,
        "weights": blend_weights,
        "zero_history_multipliers": ZERO_HISTORY_MULTIPLIERS,
        "metadata": {
            "oof_metrics_uncalibrated": raw_metrics,
            "oof_metrics_calibrated": cal_metrics,
            "total_train_rows": int(len(full_df)),
            "eval_cohort_packages": int(len(eval_df)),
            "trained_at_utc": pd.Timestamp.utcnow().isoformat(),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path, compress=3)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"\nSaved v2 ensemble bundle to {out_path} ({size_kb:.1f} KB) in {time.perf_counter() - t0:.1f}s")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PCOM-01 Multi-Family Ensemble (v2)")
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2_PATH, help="Path to multi-snapshot training_dataset.csv")
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1_PATH, help="Optional path to dataset_initial.csv")
    parser.add_argument("--out", type=Path, default=MODEL_OUT_PATH, help="Output joblib bundle path")
    parser.add_argument("--no-cache", action="store_true", help="Recompute engineered features directly from --d2 CSV")
    parser.add_argument("--n-jobs", type=int, default=4, help="Worker threads during training")
    args = parser.parse_args()

    d1 = args.d1 if args.d1.exists() else None
    run_training(args.d2, d1, args.out, use_cache=not args.no_cache, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
