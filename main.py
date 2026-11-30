import io
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import uvicorn
from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel

from champion_model import ChampionForecaster, TARGET_COLS

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

app = FastAPI(title="PCOM-01 Vulnerability Forecasting API")


class _NormalizePathMiddleware:
    """Collapses duplicate/trailing slashes (e.g. //predict -> /predict) before routing."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and "path" in scope:
            norm = re.sub(r"/+", "/", scope["path"])
            if norm != "/" and norm.endswith("/"):
                norm = norm[:-1]
            scope["path"] = norm
        await self.asgi_app(scope, receive, send)


app.add_middleware(_NormalizePathMiddleware)

# Pre-load champion ensemble into memory at startup
print("[STARTUP] Pre-loading Champion Poisson Ensemble into memory...", flush=True)
_t_load = time.time()
try:
    forecaster = ChampionForecaster(model_path=BASE_DIR / "models" / "pcom_champion_ensemble.joblib")
    print(f"[STARTUP] Successfully loaded champion ensemble in {time.time() - _t_load:.2f}s. Service ready for Round 3!", flush=True)
except Exception as e:
    print(f"[STARTUP ERROR] Failed to pre-load champion ensemble: {e}", flush=True)
    traceback.print_exc()
    forecaster = None


class EvaluationBody(BaseModel):
    testdata_download_endpoint: str
    prediction_upload_endpoint: str


def _infer_cutoff_date(df: pd.DataFrame) -> str:
    """
    Infers the snapshot cutoff date.
    Per competition contract, the outcome window is 2026-07-01 to 2026-09-30 (Q3 2026),
    so the default cutoff is strictly '2026-07-01'.
    If 'snapshot_cutoff' is explicitly provided in the input CSV, it is respected.
    """
    if "snapshot_cutoff" in df.columns:
        vals = df["snapshot_cutoff"].dropna()
        if len(vals) > 0:
            return str(vals.iloc[0]).strip()
    return "2026-07-01"


def run_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes in-memory inference using the Champion Poisson Ensemble
    on package time-series data and produces a single-row prediction DataFrame
    with exact columns: target_ghsa_low_count_90d, ..., target_ghsa_unknown_count_90d.
    Values are guaranteed to be finite, non-negative float64 (>= 0.0).
    """
    if df is None or len(df) == 0:
        return pd.DataFrame([{col: 0.0 for col in TARGET_COLS}], columns=TARGET_COLS)

    cutoff_str = _infer_cutoff_date(df)
    try:
        if forecaster is not None:
            pred_df, _ = forecaster.predict(df, cutoff_date=cutoff_str)
            preds = pred_df[TARGET_COLS].iloc[0].values
        else:
            preds = np.zeros(len(TARGET_COLS), dtype=float)
    except Exception as exc:
        print(f"[ERROR] Inference exception in run_model: {exc}", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        preds = np.zeros(len(TARGET_COLS), dtype=float)

    # Validate output length and replace any non-finite / negative values
    if len(preds) < len(TARGET_COLS):
        padded = np.zeros(len(TARGET_COLS), dtype=float)
        padded[: len(preds)] = preds
        preds = padded
    else:
        preds = preds[: len(TARGET_COLS)]

    preds = np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
    preds = np.clip(preds, 0.0, None)

    row = {col: round(float(val), 6) for col, val in zip(TARGET_COLS, preds)}
    return pd.DataFrame([row], columns=TARGET_COLS)


def start_prediction(download_url: str, upload_url: str):
    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    print(f"\n[{ts_str}] [ROUND 3] New prediction request received from Compy", flush=True)
    print(f"[{ts_str}] Download URL: {download_url}", flush=True)
    print(f"[{ts_str}] Upload URL:   {upload_url}", flush=True)

    input_data = None
    prediction_data = None
    raw_saved_path = None

    try:
        # 1. Download test CSV from Compy (with transient retry and UTF-8 BOM decoding)
        res = None
        last_err = None
        retry_delays = (0.5, 1.0, 2.0, 3.0, 0.0)
        for attempt, delay in enumerate(retry_delays, start=1):
            try:
                res = requests.get(download_url, timeout=30)
                res.raise_for_status()
                break
            except Exception as dl_err:
                last_err = dl_err
                print(f"[{ts_str}] Download attempt {attempt}/{len(retry_delays)} failed: {dl_err}", flush=True)
                if delay > 0:
                    time.sleep(delay)
        if res is None:
            raise last_err or RuntimeError("Download failed")

        raw_csv_text = res.content.decode("utf-8-sig", errors="replace")

        # 2. Capture raw input CSV to disk (safe try/except block)
        capture_dir = BASE_DIR / "captured_inputs" / "round_3"
        try:
            capture_dir.mkdir(parents=True, exist_ok=True)
            raw_saved_path = capture_dir / f"round3_input_{ts_str}.csv"
            with open(raw_saved_path, "w", encoding="utf-8") as f:
                f.write(raw_csv_text)
            print(f"[{ts_str}] Captured raw input CSV to: {raw_saved_path}", flush=True)
        except Exception as save_err:
            print(f"[{ts_str}] Warning: Could not save input capture to disk: {save_err}", flush=True)

        # 3. Parse input CSV (comma-separated default, auto-delimiter fallback if 1 col)
        input_data = pd.read_csv(io.StringIO(raw_csv_text), sep=",", decimal=".")
        if input_data.shape[1] == 1:
            input_data = pd.read_csv(io.StringIO(raw_csv_text), sep=None, engine="python")
        cutoff_str = _infer_cutoff_date(input_data)
        print(f"[{ts_str}] Input data shape: {input_data.shape} | Inferred cutoff: {cutoff_str}", flush=True)

        # 4. Run model inference
        t0 = time.time()
        prediction_data = run_model(input_data)
        elapsed_ms = (time.time() - t0) * 1000.0

        assert len(prediction_data) == 1, "Prediction DataFrame must contain exactly 1 row"
        pred_dict = prediction_data.iloc[0].to_dict()
        print(f"[{ts_str}] Predicted targets ({elapsed_ms:.1f}ms): {pred_dict}", flush=True)

        # 5. Capture prediction output to disk
        try:
            pred_saved_path = capture_dir / f"round3_pred_{ts_str}.csv"
            prediction_data.to_csv(pred_saved_path, index=False, float_format="%.6f")
        except Exception:
            pass

        # 6. Upload 1-row CSV to Compy (plain decimal floats, retry on transient error)
        output_buffer = io.StringIO()
        prediction_data.to_csv(
            output_buffer,
            sep=",",
            decimal=".",
            header=True,
            index=False,
            float_format="%.6f",
        )
        csv_payload = output_buffer.getvalue()

        upload_res = None
        last_up_err = None
        for attempt, delay in enumerate(retry_delays, start=1):
            try:
                files = {"predictions": ("prediction.csv", csv_payload, "text/csv")}
                upload_res = requests.post(upload_url, files=files, timeout=30)
                upload_res.raise_for_status()
                break
            except Exception as up_err:
                last_up_err = up_err
                print(f"[{ts_str}] Upload attempt {attempt}/{len(retry_delays)} failed: {up_err}", flush=True)
                if delay > 0:
                    time.sleep(delay)
        if upload_res is None:
            raise last_up_err or RuntimeError("Upload failed")

        print(f"[{ts_str}] [SUCCESS] Compy Upload Result: {upload_res.status_code} - {upload_res.text}", flush=True)

    except Exception as e:
        print(f"[{ts_str}] [ERROR] Prediction workflow failed: {e}", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()

        # Fail-safe upload fallback: Attempt to upload 1-row 0.0s so Compy does not drop our turn
        try:
            fallback_df = pd.DataFrame([{col: 0.0 for col in TARGET_COLS}], columns=TARGET_COLS)
            buf = io.StringIO()
            fallback_df.to_csv(buf, sep=",", decimal=".", header=True, index=False, float_format="%.6f")
            files = {"predictions": ("prediction.csv", buf.getvalue(), "text/csv")}
            fb_res = requests.post(upload_url, files=files, timeout=15)
            print(f"[{ts_str}] Fallback zero-prediction uploaded: {fb_res.status_code}", flush=True)
        except Exception as fb_err:
            print(f"[{ts_str}] Fallback upload also failed: {fb_err}", flush=True)


@app.post("/predict", status_code=200)
async def prediction(payload: EvaluationBody, background_tasks: BackgroundTasks):
    background_tasks.add_task(
        start_prediction,
        payload.testdata_download_endpoint,
        payload.prediction_upload_endpoint,
    )
    return {"status": "prediction started"}


@app.get("/health", status_code=200)
async def health():
    return {"health": "up"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
