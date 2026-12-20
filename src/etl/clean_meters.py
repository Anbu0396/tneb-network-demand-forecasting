from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MASTER_FILE = RAW_DIR / "N1.Network Master- Feeder & DT (1)(3).xlsx"
DLP_CSV = RAW_DIR / "DT_DLP_2026_07_F.csv"
DLP_XLSX = RAW_DIR / "DT_DLP_2026_07_F.xlsx"


def load_dlp() -> pd.DataFrame:
    if DLP_CSV.exists():
        print(f"Loading {DLP_CSV.name} ...")
        return pd.read_csv(DLP_CSV, low_memory=False)
    if DLP_XLSX.exists():
        print(f"Loading {DLP_XLSX.name} ...")
        return pd.read_excel(DLP_XLSX)
    raise FileNotFoundError(
        f"Could not find DT_DLP_2026_07_F.csv or .xlsx in {RAW_DIR.resolve()}"
    )


def main():
    # 1. Load raw datasets
    feeder_df = pd.read_excel(MASTER_FILE, sheet_name="Feeder Master")
    dt_df = pd.read_excel(MASTER_FILE, sheet_name="DT Master")
    dlp_df = load_dlp()

    print("\n--- Raw Shapes ---")
    print(f"Feeder Master : {feeder_df.shape}")
    print(f"DT Master     : {dt_df.shape}")
    print(f"DT_DLP        : {dlp_df.shape}")

    # 2. Clean join keys
    for df, col in [(feeder_df, "Feeder Code"), (dt_df, "Feeder Code")]:
        df[col] = df[col].astype(str).str.strip()

    dt_df["MSN"] = dt_df["MSN"].astype(str).str.strip()
    dlp_df["MeterSerialNo"] = dlp_df["MeterSerialNo"].astype(str).str.strip()

    # Check duplicate Feeder Codes before joining
    dup_feeders = feeder_df[feeder_df.duplicated(subset=["Feeder Code"], keep=False)]
    print(f"\nDuplicate Feeder Code rows in Feeder Master: {len(dup_feeders)}")
    if not dup_feeders.empty:
        print(dup_feeders[["SubStation Code", "Feeder Code", "Feeder Name", "MSN"]].head(10))
        feeder_dedup = feeder_df.drop_duplicates(subset=["Feeder Code"], keep="first")
    else:
        feeder_dedup = feeder_df

    # 3. Parse timestamps and deduplicate DT_DLP
    dlp_df["MeterReading_TimeStamp"] = pd.to_datetime(
        dlp_df["MeterReading_TimeStamp"], errors="coerce"
    )
    if "EntryTimeStamp" in dlp_df.columns:
        dlp_df["EntryTimeStamp"] = pd.to_datetime(
            dlp_df["EntryTimeStamp"], errors="coerce"
        )
        dlp_df = dlp_df.sort_values(
            ["MeterSerialNo", "MeterReading_TimeStamp", "EntryTimeStamp"]
        )
    else:
        dlp_df = dlp_df.sort_values(["MeterSerialNo", "MeterReading_TimeStamp"])

    bad_ts = dlp_df["MeterReading_TimeStamp"].isna().sum()
    bad_wh = dlp_df["ActivePowerImport_Wh"].isna().sum()
    print(f"Rows with missing timestamp: {bad_ts}")
    print(f"Rows with missing ActivePowerImport_Wh: {bad_wh}")

    dlp_df = dlp_df.dropna(subset=["MeterReading_TimeStamp", "ActivePowerImport_Wh"]).copy()

    dup_ts = dlp_df.duplicated(subset=["MeterSerialNo", "MeterReading_TimeStamp"]).sum()
    print(f"Duplicate (MeterSerialNo, MeterReading_TimeStamp) rows removed: {dup_ts}")
    dlp_df = dlp_df.drop_duplicates(
        subset=["MeterSerialNo", "MeterReading_TimeStamp"], keep="last"
    ).reset_index(drop=True)

    # 4. Join DT_DLP -> DT Master -> Feeder Master (keep DT MF and Feeder MF separate)
    dt_cols = [c for c in ["MSN", "DTR Code", "DTR Name", "Feeder Code", "SubStation Code", "MF"] if c in dt_df.columns]
    feeder_cols = [c for c in ["Feeder Code", "Feeder Name", "SubStation Name", "Voltage Level", "MF"] if c in feeder_dedup.columns]

    merged = dlp_df.merge(
        dt_df[dt_cols],
        left_on="MeterSerialNo",
        right_on="MSN",
        how="left",
    ).merge(
        feeder_dedup[feeder_cols],
        on="Feeder Code",
        how="left",
        suffixes=("_dt", "_feeder"),
    )

    unmatched_dt = merged["DTR Code"].isna().sum() if "DTR Code" in merged.columns else -1
    unmatched_feeder = merged["Feeder Name"].isna().sum() if "Feeder Name" in merged.columns else -1
    print(f"\nUnmatched DLP rows (no DT match)     : {unmatched_dt}")
    print(f"Unmatched DLP rows (no Feeder match) : {unmatched_feeder}")

    # 5. Compute interval durations & cumulative Wh deltas per meter
    merged = merged.sort_values(["MeterSerialNo", "MeterReading_TimeStamp"]).reset_index(drop=True)
    mf_col = "MF_dt" if "MF_dt" in merged.columns else "MF"
    if mf_col in merged.columns:
        merged["dt_mf"] = pd.to_numeric(merged[mf_col], errors="coerce").fillna(1.0)
    else:
        merged["dt_mf"] = 1.0

    merged["cum_wh_raw"] = pd.to_numeric(merged["ActivePowerImport_Wh"], errors="coerce")
    merged["cum_wh_scaled"] = merged["cum_wh_raw"] * merged["dt_mf"]

    g = merged.groupby("MeterSerialNo", group_keys=False)
    merged["prev_ts"] = g["MeterReading_TimeStamp"].shift(1)
    merged["delta_minutes"] = (
        merged["MeterReading_TimeStamp"] - merged["prev_ts"]
    ).dt.total_seconds() / 60.0

    # Summary of actual time cadence
    cadence = (
        merged.dropna(subset=["delta_minutes"])
        .groupby("MeterSerialNo")["delta_minutes"]
        .agg(count="count", median_min="median", min_min="min", max_min="max")
    )
    print("\n--- Cadence Check (median_min value counts, top 5) ---")
    print(cadence["median_min"].value_counts().head(5))

    med_per_row = merged.groupby("MeterSerialNo")["delta_minutes"].transform("median")
    merged["is_gap"] = merged["delta_minutes"].notna() & (merged["delta_minutes"] > 1.5 * med_per_row)

    merged["raw_diff_wh"] = g["cum_wh_scaled"].diff()
    merged["is_reset_or_negative"] = merged["raw_diff_wh"].notna() & (merged["raw_diff_wh"] < 0)

    merged["delta_wh"] = np.where(
        merged["raw_diff_wh"].isna() | (merged["raw_diff_wh"] < 0),
        np.nan,
        merged["raw_diff_wh"],
    )
    merged["energy_kwh"] = merged["delta_wh"]
    elapsed_hours = merged["delta_minutes"] / 60.0
    merged["demand_kw"] = np.where(
        elapsed_hours > 0, merged["energy_kwh"] / elapsed_hours, np.nan
    )

    print(f"\nIrregular/missing time gaps flagged  : {int(merged['is_gap'].sum())}")
    print(f"Negative / meter resets flagged      : {int(merged['is_reset_or_negative'].sum())}")
    print(f"Unique meters in cleaned file        : {merged['MeterSerialNo'].nunique()}")
    print(f"Date range                           : {merged['MeterReading_TimeStamp'].min()} -> {merged['MeterReading_TimeStamp'].max()}")

    # 6. Save cleaned output
    out_path = PROCESSED_DIR / "dt_cleaned_demand.csv"
    merged.to_csv(out_path, index=False)
    print(f"\nSaved cleaned dataset to: {out_path}")


if __name__ == "__main__":
    main()