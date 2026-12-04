"""Inference module for the PCOM-01 Regime-Conditioned Multi-Family Ensemble (v2/v3)."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd

from features import TARGET_COLS, transform_package_df

MODEL_PATH = Path(__file__).parent / "models" / "pcom_champion_ensemble.joblib"


def _normalize_col_name(col: str) -> str:
    return str(col).strip().replace("\ufeff", "").lower()


def _infer_cutoff_date(df: pd.DataFrame, cutoff_date: str | None) -> str:
    if cutoff_date and str(cutoff_date).strip():
        return str(cutoff_date).strip()
    for col in df.columns:
        if _normalize_col_name(col) == "snapshot_cutoff":
            vals = df[col].dropna().astype(str).str.strip()
            vals = vals[vals != ""]
            if len(vals) > 0:
                return str(vals.iloc[0])
    return "2026-07-01"


def _package_has_zero_ghsa(df: pd.DataFrame, feat_dict: dict) -> bool:
    """Confirm across both engineered aggregates and raw version rows that GHSA lifetime == 0."""
    try:
        if float(feat_dict.get("ghsa_total_lifetime", 0.0) or 0.0) > 0.0:
            return False
    except (TypeError, ValueError):
        return False

    norm_map = {_normalize_col_name(c): c for c in df.columns}
    for sev in ("low", "moderate", "high", "critical", "unknown"):
        col = norm_map.get(f"ghsa_{sev}_count")
        if col is not None:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            if float(vals.max()) > 0.0:
                return False
    return True


def _pin_single_thread(est: object) -> None:
    """Minimize thread-pool spin-up latency during single-package live inference."""
    if est is None or not hasattr(est, "get_params") or not hasattr(est, "set_params"):
        return
    try:
        params = est.get_params()
        if "n_jobs" in params and params["n_jobs"] != 1:
            est.set_params(n_jobs=1)
    except Exception:
        pass


class ChampionForecaster:
    """Thread-safe wrapper around the calibrated multi-family ensemble bundle."""

    def __init__(self, model_path: Path | str = MODEL_PATH):
        self.model_path = Path(model_path)
        self.bundle: dict | None = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {self.model_path}. Run `train.py` first."
            )
        self.bundle = joblib.load(self.model_path)
        if self.bundle.get("model_version", 1) >= 2:
            for target_models in self.bundle.get("models", {}).values():
                if isinstance(target_models, dict):
                    for est in target_models.values():
                        _pin_single_thread(est)

    def _prepare_glm_vector(self, feat_df: pd.DataFrame) -> np.ndarray:
        assert self.bundle is not None
        glm_cols: list[str] = self.bundle["glm_columns"]
        scaler: dict[str, list[float]] = self.bundle["glm_scaler"]
        med = np.asarray(scaler["medians"], dtype=float)
        mu = np.asarray(scaler["means"], dtype=float)
        sd = np.asarray(scaler["stds"], dtype=float)
        arr = feat_df.reindex(columns=glm_cols).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, med)
        return (arr - mu) / sd

    def _predict_v2_or_v3(self, df: pd.DataFrame, cutoff_str: str) -> np.ndarray:
        assert self.bundle is not None
        version = int(self.bundle.get("model_version", 2))
        feat_dict = transform_package_df(df, cutoff_date=cutoff_str)
        feat_df = pd.DataFrame([feat_dict])

        all_cols: list[str] = self.bundle["all_columns"]
        core_cols: list[str] = self.bundle["core_columns"]
        model_keys: list[str] = self.bundle["model_keys"]
        model_subset: dict[str, str] = self.bundle["model_feature_subset"]
        models_by_target: dict[str, dict[str, object | None]] = self.bundle["models"]
        zero_mults: list[float] = self.bundle.get(
            "zero_history_multipliers", [0.0, 0.25, 0.25, 0.0, 0.0]
        )

        is_active = float(feat_dict.get("ghsa_total_3m", 0.0) or 0.0) > 0.0
        if version >= 3:
            weights_by_target: dict[str, dict[str, float]] = (
                self.bundle["weights_active"] if is_active else self.bundle["weights_dormant"]
            )
            tree_keys: list[str] = self.bundle["tree_keys"]
            glm_caps: dict[str, float] = self.bundle.get("glm_caps", {})
            trust_mult = float(self.bundle.get("glm_trust_multiplier", 1.8))
            trust_bias = float(self.bundle.get("glm_trust_bias", 0.05))
            Z_glm = self._prepare_glm_vector(feat_df) if is_active else None
        else:
            weights_by_target = self.bundle["weights"]
            tree_keys = model_keys
            glm_caps = {}
            trust_mult, trust_bias, Z_glm = 1.8, 0.05, None

        X_all = (
            feat_df.reindex(columns=all_cols)
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        X_core = X_all[core_cols]

        preds = np.zeros(len(TARGET_COLS), dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for j, target_col in enumerate(TARGET_COLS):
                target_models = models_by_target.get(target_col, {})
                target_weights = weights_by_target.get(target_col, {})

                tree_vals: dict[str, float] = {}
                for key in tree_keys:
                    est = target_models.get(key)
                    if est is None:
                        continue
                    X_in = X_core if model_subset.get(key, "core") == "core" else X_all
                    raw_val = float(est.predict(X_in)[0])
                    if np.isfinite(raw_val):
                        tree_vals[key] = max(0.0, raw_val)

                weighted_sum = 0.0
                weight_total = 0.0
                for key in tree_keys:
                    w = float(target_weights.get(key, 0.0))
                    if w > 0.0 and key in tree_vals:
                        weighted_sum += w * tree_vals[key]
                        weight_total += w

                if version >= 3 and Z_glm is not None and "glm_tb" in target_models:
                    w_glm = float(target_weights.get("glm_tb", 0.0))
                    gm = target_models.get("glm_tb")
                    cap = float(glm_caps.get(target_col, 0.0))
                    if w_glm > 0.0 and gm is not None and cap > 0.0 and tree_vals:
                        raw_glm = max(0.0, float(gm.predict(Z_glm)[0]))
                        if np.isfinite(raw_glm):
                            soft_glm = cap * np.tanh(raw_glm / cap)
                            tree_mean = float(np.mean(list(tree_vals.values())))
                            glm_tb_val = min(soft_glm, trust_mult * tree_mean + trust_bias)
                            weighted_sum += w_glm * glm_tb_val
                            weight_total += w_glm

                preds[j] = weighted_sum / weight_total if weight_total > 0.0 else 0.0

        if _package_has_zero_ghsa(df, feat_dict):
            for j, mult in enumerate(zero_mults):
                preds[j] *= float(mult)

        preds = np.nan_to_num(preds, nan=0.0, posinf=100.0, neginf=0.0)
        return np.clip(preds, 0.0, None)

    def predict(
        self, df: pd.DataFrame, cutoff_date: str | None = "2026-07-01"
    ) -> Tuple[pd.DataFrame, float]:
        """Predict 90-day vulnerability counts per severity for one npm package."""
        if self.bundle is None:
            self.load()
        assert self.bundle is not None

        t0 = time.perf_counter()
        if df is None or len(df) == 0:
            zero_df = pd.DataFrame([{col: 0.0 for col in TARGET_COLS}], columns=TARGET_COLS)
            return zero_df, (time.perf_counter() - t0) * 1000.0

        cutoff_str = _infer_cutoff_date(df, cutoff_date)
        if self.bundle.get("model_version", 1) < 2:
            raise RuntimeError(
                "Legacy v1 bundle detected; re-run `train.py` to generate the v3 bundle."
            )

        preds = self._predict_v2_or_v3(df, cutoff_str)
        row = {col: float(val) for col, val in zip(TARGET_COLS, preds)}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return pd.DataFrame([row], columns=TARGET_COLS), elapsed_ms
