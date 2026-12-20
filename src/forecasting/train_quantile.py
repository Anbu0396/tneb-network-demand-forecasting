from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_PATH = Path("data/processed/dt_cleaned_demand.csv")
REPORT_DIR = Path("outputs/reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "energy_kwh"
QUANTILES = [0.1, 0.5, 0.9]
TEST_DAYS = 7


def pinball_loss(y_true, y_pred, q):
    diff = y_true - y_pred
    return np.mean(np.maximum(q * diff, (q - 1) * diff))


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["MeterReading_TimeStamp"])

    # Keep matched DTs with valid positive/zero daily energy deltas
    df = df[
        df["DTR Code"].notna()
        & df[TARGET].notna()
        & (~df["is_reset_or_negative"])
        & (df["delta_minutes"].between(1380, 1500))  # ~1 day (23h-25h)
    ].copy()

    # Optional: trim extreme corrupted spikes (> 99.9th percentile)
    cap = df[TARGET].quantile(0.999)
    df = df[df["MeterReading_TimeStamp"] >= "2026-07-01"].copy()

    df = df.sort_values(["DTR Code", "MeterReading_TimeStamp"]).reset_index(drop=True)

    # Calendar features
    ts = df["MeterReading_TimeStamp"]
    df["day_of_week"] = ts.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["day_of_month"] = ts.dt.day
    df["month"] = ts.dt.month

    # Lag & rolling features per DT
    g = df.groupby("DTR Code")[TARGET]
    df["lag_1"] = g.shift(1)
    df["lag_2"] = g.shift(2)
    df["lag_7"] = g.shift(7)
    df["roll_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    df["roll_std_7"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=3).std())

    # Categorical identifiers
    cat_cols = ["DTR Code", "Feeder Code"]
    for c in cat_cols:
        df[c] = df[c].astype(str).astype("category")

    feature_cols = [
        "DTR Code", "Feeder Code",
        "day_of_week", "is_weekend", "day_of_month", "month",
        "lag_1", "lag_2", "lag_7", "roll_mean_7", "roll_std_7",
    ]

    model_df = df.dropna(subset=["lag_1", "lag_7", "roll_mean_7"]).copy()

    # Chronological split: last TEST_DAYS days as test set
    max_date = model_df["MeterReading_TimeStamp"].max()
    cutoff_date = max_date - pd.Timedelta(days=TEST_DAYS)

    train_df = model_df[model_df["MeterReading_TimeStamp"] <= cutoff_date].copy()
    test_df = model_df[model_df["MeterReading_TimeStamp"] > cutoff_date].copy()

    print(f"Modeling rows : {len(model_df)} (DTs: {model_df['DTR Code'].nunique()})")
    print(f"Train period  : {train_df['MeterReading_TimeStamp'].min().date()} -> {train_df['MeterReading_TimeStamp'].max().date()} ({len(train_df)} rows)")
    print(f"Test period   : {test_df['MeterReading_TimeStamp'].min().date()} -> {test_df['MeterReading_TimeStamp'].max().date()} ({len(test_df)} rows)")

    X_train, y_train = train_df[feature_cols], train_df[TARGET]
    X_test, y_test = test_df[feature_cols], test_df[TARGET]

    preds = {}
    for q in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train, categorical_feature=cat_cols)
        preds[q] = np.clip(model.predict(X_test), 0, None)

    out = test_df[["MeterReading_TimeStamp", "Feeder Code", "DTR Code", TARGET]].copy()
    out["p10_kwh"] = preds[0.1]
    out["p50_kwh"] = preds[0.5]
    out["p90_kwh"] = preds[0.9]

    # Enforce non-crossing quantiles (p10 <= p50 <= p90)
    q_mat = np.sort(out[["p10_kwh", "p50_kwh", "p90_kwh"]].values, axis=1)
    out[["p10_kwh", "p50_kwh", "p90_kwh"]] = q_mat

    mae = mean_absolute_error(y_test, out["p50_kwh"])
    rmse = root_mean_squared_error(y_test, out["p50_kwh"])
    pb10 = pinball_loss(y_test, out["p10_kwh"], 0.1)
    pb50 = pinball_loss(y_test, out["p50_kwh"], 0.5)
    pb90 = pinball_loss(y_test, out["p90_kwh"], 0.9)
    picp = ((y_test >= out["p10_kwh"]) & (y_test <= out["p90_kwh"])).mean() * 100

    print("\n--- DT Baseline Evaluation (Daily energy_kwh) ---")
    print(f"P50 MAE       : {mae:.2f} kWh")
    print(f"P50 RMSE      : {rmse:.2f} kWh")
    print(f"Pinball P10   : {pb10:.2f}")
    print(f"Pinball P50   : {pb50:.2f}")
    print(f"Pinball P90   : {pb90:.2f}")
    print(f"Mean Pinball  : {np.mean([pb10, pb50, pb90]):.2f}")
    print(f"PICP (P10-P90): {picp:.2f}%  (target ~80%)")

    out_path = REPORT_DIR / "dt_baseline_forecasts.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved baseline forecasts to: {out_path}")


if __name__ == "__main__":
    main()