import argparse
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from ucsd_helpers import (
    CLINICAL_V1, CLINICAL_V3,
    load_and_repair_clinical_excel,
    extract_and_encode_clinical_features,
    get_or_extract_features,
    print_cohort_statistics,
    run_cross_validation_fibrosis_subgroup,
)


def get_patient_pfs_from_excel(case_id, df_excel, max_scan_days=1000):
    """Extract PFS relative to scan date."""
    id_col = df_excel.columns[0]
    row = df_excel[df_excel[id_col].astype(str).str.strip() == case_id]
    if row.empty:
        return None, "case_not_in_excel"
    row = row.iloc[0]

    surgery_col = [c for c in df_excel.columns if c.strip().lower() == "surgery"]
    if surgery_col and str(row.get(surgery_col[0], "")).strip().lower() != "yes":
        return None, f"no_surgery ({row.get(surgery_col[0], 'Unknown')})"

    surg_col = [c for c in df_excel.columns if "initial surgery" in c.lower()]
    if not surg_col:
        return None, "missing_surgery_date"

    surg_days = pd.to_numeric(row.get(surg_col[0]), errors="coerce")
    if pd.isna(surg_days):
        return None, "missing_surgery_date"

    days_surg_to_scan = -float(surg_days)
    if not 7 <= days_surg_to_scan <= max_scan_days:
        return None, f"scan_outside_{max_scan_days}_days ({days_surg_to_scan:.0f} days)"

    pfs = pd.to_numeric(row.get("Progression Free survival"), errors="coerce")
    followup_col = [c for c in df_excel.columns if "last follow-up" in c.lower()]
    followup = pd.to_numeric(row.get(followup_col[0]), errors="coerce") if followup_col else np.nan

    if pd.notna(pfs) and pfs > 0:
        duration_days = pfs - days_surg_to_scan
        if duration_days <= 0:
            return None, f"event_before_or_on_scan ({duration_days:.0f} days)"
        event = True
    elif pd.notna(followup) and followup > 0:
        duration_days, event = followup, False
    else:
        return None, "missing_survival_dates"

    return {
        "duration": float(duration_days) / 7,
        "duration_days": float(duration_days),
        "event": event,
    }, "eligible"


def calculate_volume_c_index(df, volume_col, name):
    """Harrell's C-index: higher volume represents higher risk."""
    required = ["duration", "event", volume_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[{name}] Missing columns: {missing}")
        return np.nan

    data = df[required].copy()
    for col in ["duration", volume_col]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data[data["duration"] > 0]

    if len(data) < 2 or data[volume_col].nunique() < 2:
        print(f"[{name}] Insufficient cases or volume variability.")
        return np.nan

    c_index = concordance_index(
        event_times=data["duration"],
        predicted_scores=-data[volume_col],
        event_observed=data["event"].astype(bool),
    )

    print(f"\n{name}")
    print(f"  Volume column: {volume_col}")
    print(f"  Patients:      {len(data)}")
    print(f"  Events:        {int(data['event'].sum())}")
    print(f"  Censored:      {int((~data['event'].astype(bool)).sum())}")
    print(f"  C-index:       {c_index:.4f}")
    return c_index


def run_volume_c_index_analysis(df, feature_types, rad_dfs):
    """Calculate volume C-index only for requested segmentation masks."""
    results = {}
    print("\n" + "=" * 55 + "\nVOLUME-BASED SURVIVAL C-INDEX\n" + "=" * 55)

    if "fibrosis" in feature_types:
        results["fibrosis"] = calculate_volume_c_index(
            df, "fibrosis_shape_VoxelVolume", "Scar / Fibrosis Volume"
        )

    if "brats" in feature_types:
        brats_cols = [c for c in rad_dfs["brats"].columns if "volume" in c.lower()]
        if brats_cols:
            # Prefer a voxel-volume measurement when available.
            voxel_cols = [c for c in brats_cols if "voxelvolume" in c.lower()]
            volume_col = voxel_cols[0] if voxel_cols else brats_cols[0]
            results["brats"] = calculate_volume_c_index(
                df, volume_col, "BRATS Volume"
            )
        else:
            print("[BRATS] No volume column found.")
            results["brats"] = np.nan

    print("\nC-INDEX SUMMARY")
    for name, value in results.items():
        print(f"  {name.capitalize():<15}: {value:.4f}" if pd.notna(value)
              else f"  {name.capitalize():<15}: N/A")
    print("=" * 55)
    return results


def main():
    parser = argparse.ArgumentParser(description="PFS Survival Analysis on UCSD Cohort.")
    parser.add_argument("--feature_types", nargs="+", default=["fibrosis"],
                        choices=["fibrosis", "brats", "total_cellular",
                                 "enhancing_cellular", "clinical", "clinical_no_mol"])
    parser.add_argument("--require_masks", nargs="+", default=None,
                        choices=["fibrosis", "brats", "total_cellular", "enhancing_cellular"])
    parser.add_argument("--clinical_v1", default=CLINICAL_V1)
    parser.add_argument("--clinical_v3", default=CLINICAL_V3)
    parser.add_argument("--recompute_features", action="store_true")
    parser.add_argument("--max_features", type=int, default=6)
    parser.add_argument("--n_repeats", type=int, default=20)
    parser.add_argument("--min_pfs_weeks", type=float, default=1.0)
    args = parser.parse_args()

    clinical_flags = {"clinical", "clinical_no_mol"}
    use_clinical = bool(clinical_flags.intersection(args.feature_types))
    exclude_molecular = "clinical_no_mol" in args.feature_types and "clinical" not in args.feature_types

    # Clinical data
    df_excel = load_and_repair_clinical_excel(args.clinical_v1, args.clinical_v3)
    df_clin_features = extract_and_encode_clinical_features(df_excel)

    if exclude_molecular:
        df_clin_features = df_clin_features[
            [c for c in df_clin_features.columns if not c.startswith(("clin_mgmt_", "clin_idh_"))]
        ]

    # Load fibrosis features as the candidate cohort
    fib_df = get_or_extract_features("fibrosis", recompute=args.recompute_features)
    candidate_case_ids = fib_df["case_id"].tolist()

    # Load requested and explicitly required masks
    extra_required = set(args.require_masks or [])
    radiomics_types = (set(args.feature_types) | extra_required) - clinical_flags - {"fibrosis"}
    rad_dfs = {"fibrosis": fib_df}
    for rtype in radiomics_types:
        rad_dfs[rtype] = get_or_extract_features(rtype, recompute=args.recompute_features)

    # Build survival cohort
    records_all = []
    requested_radiomics = set(args.feature_types) - clinical_flags
    required_masks = set(args.require_masks) if args.require_masks else (requested_radiomics or {"fibrosis"})

    for case_id in candidate_case_ids:
        pfs_info, status = get_patient_pfs_from_excel(case_id, df_excel)
        if status != "eligible" or pfs_info["duration"] < args.min_pfs_weeks:
            continue

        record = {"case_id": case_id, "patient": case_id, **pfs_info}

        # Attach requested radiomics features
        for rtype in requested_radiomics:
            r_match = rad_dfs[rtype][rad_dfs[rtype]["case_id"] == case_id]
            if not r_match.empty:
                record.update(r_match.iloc[0].to_dict())

        fib_match = fib_df[fib_df["case_id"] == case_id]
        record["has_fibrosis"] = (
            fib_match.iloc[0].get("has_fibrosis", 1.0) if not fib_match.empty else 0.0
        )

        # Check that all required masks are valid
        has_all_masks = True
        for rtype in required_masks:
            r_match = rad_dfs[rtype][rad_dfs[rtype]["case_id"] == case_id]
            if r_match.empty or r_match.iloc[0].get("has_fibrosis", 0.0) == 0.0:
                has_all_masks = False
                break
        record["has_all_requested_masks"] = float(has_all_masks)

        if use_clinical:
            clin_match = df_clin_features[df_clin_features["ID"] == case_id]
            if not clin_match.empty:
                record.update(clin_match.iloc[0].drop("ID").to_dict())

        records_all.append(record)

    df_all = pd.DataFrame(records_all)
    if df_all.empty:
        raise RuntimeError("No eligible patients found. Check clinical data and filters.")

    # Cohort summary
    print("\n" + "=" * 55 + "\nCOHORT CASE COUNT SUMMARY\n" + "=" * 55)
    print(f"Total eligible cases:             {len(df_all)}")
    print(f"Fibrosis <= 1 voxel:              {(df_all['has_fibrosis'] == 0).sum()}")
    print(f"Fibrosis > 1 voxel:               {(df_all['has_fibrosis'] == 1).sum()}")
    print("=" * 55)

    # Filter patients with all requested masks
    df_fib_only = df_all[df_all["has_all_requested_masks"] == 1.0].reset_index(drop=True)

    # Volume-based C-index (only requested masks)
    volume_c_index_results = run_volume_c_index_analysis(
        df_fib_only, args.feature_types, rad_dfs
    )

    # Clinical feature reporting
    if use_clinical:
        clin_cols = [c for c in df_clin_features.columns if c != "ID" and c in df_fib_only.columns]
        active_cols = [c for c in clin_cols if df_fib_only[c].nunique(dropna=True) > 1]
        print(f"\nActive Clinical Features ({len(active_cols)}):")
        for col in active_cols:
            print(f" - {col}")

    # List study cases
    fibrosis_cases = df_fib_only["case_id"].tolist()
    print(f"\nTotal cases in subgroup with all required masks: {len(fibrosis_cases)}")
    print("\n".join(fibrosis_cases))

    # Cohort statistics
    req_label = f" [masks: {'+'.join(sorted(args.require_masks))}]" if args.require_masks else ""
    df_cohort_report = pd.merge(df_fib_only, df_excel, left_on="patient", right_on="ID", how="left")
    print_cohort_statistics(
        df_cohort_report,
        cohort_name=f"Fibrosis Subgroup PFS Cohort ({'+'.join(args.feature_types)}{req_label})",
    )

    # Cross-validation
    cv_feature_types = ["clinical" if t == "clinical_no_mol" else t for t in args.feature_types]
    cv_feature_types = list(dict.fromkeys(cv_feature_types))

    run_cross_validation_fibrosis_subgroup(
        df_fib_only,
        feature_types=cv_feature_types,
        max_features=args.max_features,
        n_splits=5,
        n_repeats=args.n_repeats,
    )


if __name__ == "__main__":
    main()