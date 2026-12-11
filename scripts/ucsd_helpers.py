import os
import warnings
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm
import radiomics
from radiomics import featureextractor

from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sksurv.linear_model import CoxnetSurvivalAnalysis

from sksurv.metrics import (
    concordance_index_censored,
    cumulative_dynamic_auc,
    integrated_brier_score,
)

warnings.filterwarnings("ignore")

# Quiet PyRadiomics logging output
radiomics.logger.setLevel(radiomics.logging.ERROR)

# =========================================================================
# CONFIGURATION & CONSTANTS
# =========================================================================

UCSD_DIR = "/mnt/nas6/data/UCSD_GBM"
CLINICAL_V1 = os.path.join(UCSD_DIR, "UCSD_PTGBM-clinical-information_v1_2025-25-03.xlsx")
CLINICAL_V3 = os.path.join(UCSD_DIR, "UCSD_PTGBM-clinical-information_v3_2026-12-Mar.xlsx")
SHARED_FEATURES_CSV = os.path.join(UCSD_DIR, "ucsd_radiomics_features.csv")

REPO_ROOT = "/home/vincent/repos/BrainFM4Challenges"
IMAGES_TS_DIR = os.path.join(REPO_ROOT, "nnUNet_raw/Dataset011_Fibrosis_UCSD/imagesTs")
PRED_DIR = "/mnt/nas6/data/BrainFM4Challenges_nnUNet_predictions/Dataset011_Fibrosis_UCSD/ensemble_pretrained_50ep/ensemble_output"

CHANNEL_MAP = {
    "t1": "0000",
    "t1c": "0001",
    "t2": "0002",
    "flair": "0003",
}

# =========================================================================
# CLINICAL DATA REPAIR & PARSING HELPERS
# =========================================================================

def load_and_repair_clinical_excel(v1_path=CLINICAL_V1, v3_path=CLINICAL_V3):
    """
    Loads v3 clinical data and overwrites OS and PFS columns using original v1 values
    matched by row ID, resolving column misalignments in published v3.
    """
    df_v1 = pd.read_excel(v1_path, sheet_name="Cinical info")
    df_v3 = pd.read_excel(v3_path, sheet_name="Cinical info")

    v1_os_map = df_v1.set_index("ID")["Overall survival"].to_dict()
    v1_pfs_map = df_v1.set_index("ID")["Progression Free survival"].to_dict()

    df_repaired = df_v3.copy()
    df_repaired["Overall survival"] = df_repaired["ID"].map(v1_os_map)
    df_repaired["Progression Free survival"] = df_repaired["ID"].map(v1_pfs_map)

    return df_repaired


def parse_ucsd_case_id(filename):
    """Extracts the exact Excel ID from a prediction filename."""
    basename = os.path.basename(filename).replace(".nii.gz", "").replace(".npz", "")
    if basename.startswith("UCSD_UCSD_PTGBM_"):
        case_num_str = basename.replace("UCSD_UCSD_PTGBM_", "")
        return f"UCSD-PTGBM-{case_num_str}"
    elif basename.startswith("UCSD_UCSD-PTGBM-"):
        return basename.replace("UCSD_UCSD-PTGBM-", "UCSD-PTGBM-")

    clean_str = basename.replace("UCSD_", "", 1)
    if "PTGBM_" in clean_str:
        clean_str = clean_str.replace("PTGBM_", "PTGBM-")
    if not clean_str.startswith("UCSD-"):
        clean_str = f"UCSD-{clean_str}"
    return clean_str


def extract_and_encode_clinical_features(df_excel):
    """
    Extracts and one-hot encodes baseline clinical predictors from df_excel:
    Age, Sex, MGMT status, IDH status, and Extent of Resection.
    """
    df_encoded = pd.DataFrame()
    df_encoded["ID"] = df_excel["ID"].astype(str).str.strip()

    # Continuous Age
    df_encoded["clin_age"] = pd.to_numeric(df_excel["Patient's Age"], errors="coerce")

    # Categorical variables
    sex_col = [c for c in df_excel.columns if "sex" in c.lower()][0]
    mgmt_col = [c for c in df_excel.columns if c.strip() == "MGMT"][0]
    idh_col = [c for c in df_excel.columns if c.strip() == "IDH"][0]
    extent_col = [c for c in df_excel.columns if "extend" in c.lower() or "extent" in c.lower()][0]

    cat_df = pd.DataFrame({
        "sex": df_excel[sex_col].fillna("Unknown").astype(str).str.strip(),
        "mgmt": df_excel[mgmt_col].fillna("Unknown").astype(str).str.strip(),
        "idh": df_excel[idh_col].fillna("Unknown").astype(str).str.strip(),
        "extent": df_excel[extent_col].fillna("Unknown").astype(str).str.strip(),
    })

    dummies = pd.get_dummies(cat_df, prefix=["clin_sex", "clin_mgmt", "clin_idh", "clin_extent"], dtype=float)
    
    df_final = pd.concat([df_encoded, dummies], axis=1)
    return df_final


def select_features_by_type(df_all, feature_type="both"):
    """
    Selects feature columns based on feature_type: 'radiomics', 'clinical', or 'both'.
    """
    exclude_metadata = {
        "duration", "event", "patient", "case_id", "pred_filename", "has_fibrosis", "nnunet_prob_score", "duration_days"
    }
    
    all_numeric_cols = [
        c for c in df_all.select_dtypes(include=[np.number]).columns 
        if c not in exclude_metadata
    ]

    clinical_cols = [c for c in all_numeric_cols if c.startswith("clin_")]
    radiomics_cols = [c for c in all_numeric_cols if not c.startswith("clin_")]

    if feature_type == "clinical":
        selected_cols = clinical_cols
    elif feature_type == "radiomics":
        selected_cols = radiomics_cols
    else:  # both
        selected_cols = clinical_cols + radiomics_cols

    return selected_cols, clinical_cols, radiomics_cols


# =========================================================================
# PYRADIOMICS EXTRACTOR INITIALIZATION
# =========================================================================

def get_pyradiomics_extractors():
    settings = {
        'binWidth': 25,
        'interpolator': sitk.sitkBSpline,
        'verbose': False,
        'geometryTolerance': 1e-3,  # Fixes floating-point grid mismatches
        'correctMask': True,        # Auto-corrects minor spatial boundary discrepancies
    }
    # 1. 3D Shape Extractor
    shape_extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    shape_extractor.disableAllImageTypes()
    shape_extractor.enableImageTypeByName('Original')
    shape_extractor.disableAllFeatures()
    shape_extractor.enableFeatureClassByName('shape')

    # 2. First Order + GLCM Extractor
    intensity_extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    intensity_extractor.disableAllImageTypes()
    intensity_extractor.enableImageTypeByName('Original')
    intensity_extractor.disableAllFeatures()
    intensity_extractor.enableFeatureClassByName('firstorder')
    intensity_extractor.enableFeatureClassByName('glcm')

    return shape_extractor, intensity_extractor


def extract_features_from_case(pred_filename, mask_type="fibrosis", extractors=None):
    """
    Extracts radiomics features (Shape, First-Order, GLCM) and sequence intensity ratios
    for a given patient case and specified mask type.
    
    Treats single-voxel and empty masks identically (has_fibrosis = 0.0)
    because PyRadiomics cannot extract features from 1-voxel regions.
    """
    if extractors is None:
        shape_extractor, intensity_extractor = get_pyradiomics_extractors()
    else:
        shape_extractor, intensity_extractor = extractors

    basename = os.path.basename(pred_filename).replace(".nii.gz", "").replace(".npz", "")
    img_basename = basename.replace("UCSD_UCSD_", "UCSD_")
    case_id = parse_ucsd_case_id(pred_filename)

    raw_case_dir = os.path.join(UCSD_DIR, "UCSD-PTGBM", case_id)

    # 1. Resolve NIfTI file path based on mask_type
    if mask_type == "fibrosis":
        pred_mask_path = os.path.join(PRED_DIR, f"{basename}.nii.gz")
    elif mask_type in ["brats", "brats_tc"]:
        pred_mask_path = os.path.join(raw_case_dir, f"{case_id}_BraTS_tumor_seg.nii.gz")
    elif mask_type == "total_cellular":
        pred_mask_path = os.path.join(raw_case_dir, f"{case_id}_total_cellular_tumor_seg.nii.gz")
    elif mask_type == "enhancing_cellular":
        pred_mask_path = os.path.join(raw_case_dir, f"{case_id}_enhancing_cellular_tumor_seg.nii.gz")
    else:
        pred_mask_path = os.path.join(PRED_DIR, f"{basename}.nii.gz")

    prob_path = os.path.join(PRED_DIR, f"{basename}.npz")

    t1_path = os.path.join(IMAGES_TS_DIR, f"{img_basename}_{CHANNEL_MAP['t1']}.nii.gz")
    t1c_path = os.path.join(IMAGES_TS_DIR, f"{img_basename}_{CHANNEL_MAP['t1c']}.nii.gz")
    t2_path = os.path.join(IMAGES_TS_DIR, f"{img_basename}_{CHANNEL_MAP['t2']}.nii.gz")
    flair_path = os.path.join(IMAGES_TS_DIR, f"{img_basename}_{CHANNEL_MAP['flair']}.nii.gz")

    required_paths = [pred_mask_path, t1_path, t1c_path, t2_path, flair_path]
    if not all(os.path.exists(p) for p in required_paths):
        return None, "missing_files"

    # 2. Read SITK mask and define target VOI array
    mask_sitk = sitk.ReadImage(pred_mask_path)
    mask_arr = sitk.GetArrayFromImage(mask_sitk)

    if mask_type in ["brats", "brats_tc"]:
        binary_mask_arr = ((mask_arr == 1) | (mask_arr == 3)).astype(np.uint8)
    else:
        binary_mask_arr = (mask_arr > 0).astype(np.uint8)

    features = {}
    prefix = f"{mask_type}_"
    voxel_count = int(np.sum(binary_mask_arr))

    # 3. Handle Empty OR Single-Voxel Mask Cases (PyRadiomics requires > 1 voxel)
    if voxel_count <= 1:
        features["has_fibrosis"] = 0.0
        features["has_mask"] = 0.0
        if os.path.exists(prob_path):
            try:
                prob_data = np.load(prob_path)["probabilities"]
                features["nnunet_prob_score"] = float(np.max(prob_data[1]))
            except Exception:
                features["nnunet_prob_score"] = 0.0
        else:
            flair = sitk.ReadImage(flair_path)
            flair_arr = sitk.GetArrayFromImage(flair)
            features["nnunet_prob_score"] = float(np.percentile(flair_arr, 99))

        return features, "empty_mask"

    features["has_fibrosis"] = 1.0
    features["has_mask"] = 1.0
    features["nnunet_prob_score"] = 1.0

    # 4. Construct SimpleITK Image object for binary VOI with original metadata
    bin_mask_sitk = sitk.GetImageFromArray(binary_mask_arr)
    bin_mask_sitk.CopyInformation(mask_sitk)

    # 5. Read SITK sequence volumes
    flair_sitk = sitk.ReadImage(flair_path)
    seq_sitk_objs = {
        "t1": sitk.ReadImage(t1_path),
        "t1c": sitk.ReadImage(t1c_path),
        "t2": sitk.ReadImage(t2_path),
        "flair": flair_sitk,
    }

    # 6. Extract 3D Shape Features (ONCE using FLAIR reference volume)
    try:
        shape_res = shape_extractor.execute(flair_sitk, bin_mask_sitk, label=1)
        for key, val in shape_res.items():
            if key.startswith("original_shape_"):
                clean_key = prefix + key.replace("original_", "")
                features[clean_key] = float(val) if isinstance(val, (np.ndarray, np.number, float, int)) else float(val[()])
    except Exception as e:
        print(f"[Warning] PyRadiomics Shape Error ({case_id}, {mask_type}): {e}")

    # 7. Extract First-Order + GLCM Features across all 4 MRI sequences
    for seq_name, seq_obj in seq_sitk_objs.items():
        try:
            res = intensity_extractor.execute(seq_obj, bin_mask_sitk, label=1)
            for key, val in res.items():
                if key.startswith("original_"):
                    clean_key = f"{prefix}{seq_name}_" + key.replace("original_", "")
                    features[clean_key] = float(val) if isinstance(val, (np.ndarray, np.number, float, int)) else float(val[()])
        except Exception as e:
            print(f"[Warning] PyRadiomics Intensity Error ({case_id}, {mask_type}, {seq_name}): {e}")

    # 8. Compute Multi-Sequence Relative Intensity Ratios
    t1_arr = sitk.GetArrayFromImage(seq_sitk_objs["t1"])
    t1c_arr = sitk.GetArrayFromImage(seq_sitk_objs["t1c"])
    t2_arr = sitk.GetArrayFromImage(seq_sitk_objs["t2"])
    flair_arr = sitk.GetArrayFromImage(flair_sitk)
    mask_bool = binary_mask_arr > 0

    t1_mean = np.mean(t1_arr[mask_bool])
    t1c_mean = np.mean(t1c_arr[mask_bool])
    t2_mean = np.mean(t2_arr[mask_bool])
    flair_mean = np.mean(flair_arr[mask_bool])
    bg_flair_p95 = np.percentile(flair_arr, 95)

    features[f"{prefix}ratio_flair_contrast"] = float(flair_mean / (bg_flair_p95 + 1e-5))
    features[f"{prefix}ratio_t1c_t1_mean"] = float(t1c_mean / (t1_mean + 1e-5))
    features[f"{prefix}ratio_t1c_flair_mean"] = float(t1c_mean / (flair_mean + 1e-5))
    features[f"{prefix}ratio_t2_flair_mean"] = float(t2_mean / (flair_mean + 1e-5))

    return features, "success"


def get_or_extract_features(mask_type="fibrosis", cache_dir=UCSD_DIR, recompute=False):
    cache_path = os.path.join(cache_dir, f"ucsd_pyradiomics_features_{mask_type}.csv")

    if not recompute and os.path.exists(cache_path):
        print(f"Loading cached radiomics features ({mask_type}) from: {cache_path}")
        return pd.read_csv(cache_path)

    print(f"Extracting PyRadiomics features for mask '{mask_type}'...")
    pred_files = [f for f in os.listdir(PRED_DIR) if f.endswith(".nii.gz")]

    extractors = get_pyradiomics_extractors()
    extracted_records = []

    for pred_f in tqdm(sorted(pred_files), desc=f"PyRadiomics ({mask_type})", unit="case"):
        case_id = parse_ucsd_case_id(pred_f)
        feats, feat_status = extract_features_from_case(pred_f, mask_type=mask_type, extractors=extractors)

        if feat_status in ["success", "empty_mask"]:
            feats["case_id"] = case_id
            feats["pred_filename"] = pred_f
            extracted_records.append(feats)

    df_features = pd.DataFrame(extracted_records)
    df_features.to_csv(cache_path, index=False)
    print(f"Features saved to cache: {cache_path}")
    return df_features


# =========================================================================
# FEATURE SELECTION HELPERS
# =========================================================================

def filter_feature_columns_by_types(df_all, feature_types):
    """
    Selects columns from df_all based on a list of feature types 
    (e.g., ['fibrosis', 'brats', 'clinical']).
    """
    exclude_metadata = {
        "duration", "event", "patient", "case_id", "pred_filename", "has_fibrosis", "nnunet_prob_score", "duration_days"
    }
    
    numeric_cols = [
        c for c in df_all.select_dtypes(include=[np.number]).columns 
        if c not in exclude_metadata
    ]

    selected_cols = []
    for ftype in feature_types:
        ftype_lower = ftype.lower().strip()
        if ftype_lower == "clinical":
            cols = [c for c in numeric_cols if c.startswith("clin_")]
        else:
            prefix = f"{ftype_lower}_"
            cols = [c for c in numeric_cols if c.startswith(prefix)]
        selected_cols.extend(cols)

    return list(dict.fromkeys(selected_cols))


# =========================================================================
# MODELING & EVALUATION HELPERS
# =========================================================================

def prune_and_screen_features(X_train_df, y_train, max_features=4, max_corr=0.85):
    corr_matrix = X_train_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > max_corr)]
    pruned_df = X_train_df.drop(columns=to_drop)

    scores = {}
    for col in pruned_df.columns:
        x_col = pruned_df[col].values
        try:
            c_idx = concordance_index_censored(
                y_train["Status"], y_train["Survival_in_weeks"], x_col
            )[0]
            scores[col] = max(c_idx, 1.0 - c_idx)
        except Exception:
            scores[col] = 0.5

    sorted_features = sorted(scores, key=scores.get, reverse=True)
    return sorted_features[:max_features]


def print_cohort_statistics(df_report, cohort_name="Fibrosis Subgroup Cohort"):
    """
    Prints comprehensive demographic, clinical, molecular, surgical, and time-to-event summary statistics.
    """
    print("\n==================================================")
    print(f"       DATASET STATISTICAL SUMMARY ({cohort_name})")
    print("==================================================")
    print(f"Total Evaluated Cases / Scans: {len(df_report)}")

    # 1. Demographics: Age
    if "clin_age" in df_report.columns or "Patient's Age" in df_report.columns:
        age_col = "clin_age" if "clin_age" in df_report.columns else "Patient's Age"
        age_vals = pd.to_numeric(df_report[age_col], errors="coerce").dropna()
        if not age_vals.empty:
            print("\n--- Demographics: Age (Years) ---")
            print(f"  - Mean ± SD:     {age_vals.mean():.1f} ± {age_vals.std():.1f}")
            print(f"  - Median [IQR]:   {age_vals.median():.1f} [{age_vals.quantile(0.25):.1f} - {age_vals.quantile(0.75):.1f}]")
            print(f"  - Range:          {age_vals.min():.1f} - {age_vals.max():.1f}")

    # 2. Demographics: Sex
    sex_col = [c for c in df_report.columns if "sex" in c.lower() and not c.startswith("clin_")]
    if sex_col:
        sex_series = df_report[sex_col[0]].fillna("Unknown").astype(str).str.strip()
        print("\n--- Demographics: Sex at Birth ---")
        for val, count in sex_series.value_counts(dropna=False).items():
            pct = (count / len(df_report)) * 100
            print(f"  - {val}: {count} ({pct:.1f}%)")

    # 3. Demographics: Race
    race_col = [c for c in df_report.columns if c.strip().lower() == "race"]
    if race_col:
        print("\n--- Demographics: Race ---")
        for val, count in df_report[race_col[0]].fillna("Unknown").astype(str).str.strip().value_counts().items():
            pct = (count / len(df_report)) * 100
            print(f"  - {val}: {count} ({pct:.1f}%)")

    # 4. Molecular Status: MGMT
    mgmt_col = [c for c in df_report.columns if c.strip() == "MGMT"]
    if mgmt_col:
        print("\n--- Molecular Status: MGMT ---")
        for val, count in df_report[mgmt_col[0]].fillna("Unknown").astype(str).str.strip().value_counts().items():
            pct = (count / len(df_report)) * 100
            print(f"  - {val}: {count} ({pct:.1f}%)")

    # 5. Molecular Status: IDH
    idh_col = [c for c in df_report.columns if c.strip() == "IDH"]
    if idh_col:
        print("\n--- Molecular Status: IDH ---")
        for val, count in df_report[idh_col[0]].fillna("Unknown").astype(str).str.strip().value_counts().items():
            pct = (count / len(df_report)) * 100
            print(f"  - {val}: {count} ({pct:.1f}%)")

    # 6. Surgical Status: Extent of Resection (GTR / STR)
    extent_col = [c for c in df_report.columns if ("extend" in c.lower() or "extent" in c.lower()) and not c.startswith("clin_")]
    if extent_col:
        print("\n--- Surgical Status: Extent of Resection ---")
        for val, count in df_report[extent_col[0]].fillna("Unknown").astype(str).str.strip().value_counts().items():
            pct = (count / len(df_report)) * 100
            print(f"  - {val}: {count} ({pct:.1f}%)")

    # 7. Surgery to Scan Timing
    surg_scan_col = [c for c in df_report.columns if "days from acquisition to date of initial surgery" in c.lower()]
    if surg_scan_col:
        days_vals = pd.to_numeric(df_report[surg_scan_col[0]], errors="coerce").dropna()
        if not days_vals.empty:
            print("\n--- Days from Surgery to Image Acquisition ---")
            print(f"  - Mean ± SD:     {days_vals.mean():.1f} ± {days_vals.std():.1f}")
            print(f"  - Median [IQR]:   {days_vals.median():.1f} [{days_vals.quantile(0.25):.1f} - {days_vals.quantile(0.75):.1f}]")
            print(f"  - Range:          {days_vals.min():.1f} - {days_vals.max():.1f} days")

    # 8. Clinical Outcomes & Event Summary
    if "event" in df_report.columns and "duration" in df_report.columns:
        n_events = int(df_report["event"].sum())
        n_censored = len(df_report) - n_events
        print("\n--- Clinical Outcomes & Events ---")
        print(f"  - Observed Events:  {n_events} ({(n_events / len(df_report)) * 100:.1f}%)")
        print(f"  - Censored Cases:   {n_censored} ({(n_censored / len(df_report)) * 100:.1f}%)")

        dur_all_w = df_report["duration"]
        dur_all_d = dur_all_w * 7.0

        dur_evt_w = df_report[df_report["event"] == True]["duration"]
        dur_evt_d = dur_evt_w * 7.0

        dur_sens_w = df_report[df_report["event"] == False]["duration"]
        dur_sens_d = dur_sens_w * 7.0

        print("\n--- Follow-up & Event Time Statistics ---")
        print("  Overall Follow-up Time:")
        print(f"    - Median [IQR]:   {dur_all_w.median():.1f} weeks [{dur_all_w.quantile(0.25):.1f} - {dur_all_w.quantile(0.75):.1f}] ({dur_all_d.median():.0f} days)")
        print(f"    - Mean ± SD:     {dur_all_w.mean():.1f} ± {dur_all_w.std():.1f} weeks ({dur_all_d.mean():.0f} ± {dur_all_d.std():.0f} days)")
        print(f"    - Range:          {dur_all_w.min():.1f} - {dur_all_w.max():.1f} weeks ({dur_all_d.min():.0f} - {dur_all_d.max():.0f} days)")

        if not dur_evt_w.empty:
            print("  Time-to-Event (Uncensored / Events):")
            print(f"    - Median [IQR]:   {dur_evt_w.median():.1f} weeks [{dur_evt_w.quantile(0.25):.1f} - {dur_evt_w.quantile(0.75):.1f}] ({dur_evt_d.median():.0f} days)")
            print(f"    - Mean ± SD:     {dur_evt_w.mean():.1f} ± {dur_evt_w.std():.1f} weeks ({dur_evt_d.mean():.0f} ± {dur_evt_d.std():.0f} days)")
            print(f"    - Range:          {dur_evt_w.min():.1f} - {dur_evt_w.max():.1f} weeks ({dur_evt_d.min():.0f} - {dur_evt_d.max():.0f} days)")

        if not dur_sens_w.empty:
            print("  Censoring / Loss to Follow-up Time:")
            print(f"    - Median [IQR]:   {dur_sens_w.median():.1f} weeks [{dur_sens_w.quantile(0.25):.1f} - {dur_sens_w.quantile(0.75):.1f}] ({dur_sens_d.median():.0f} days)")
            print(f"    - Mean ± SD:     {dur_sens_w.mean():.1f} ± {dur_sens_w.std():.1f} weeks ({dur_sens_d.mean():.0f} ± {dur_sens_d.std():.0f} days)")
            print(f"    - Range:          {dur_sens_w.min():.1f} - {dur_sens_w.max():.1f} weeks ({dur_sens_d.min():.0f} - {dur_sens_d.max():.0f} days)")

    print("==================================================\n")

def compute_and_print_feature_importance(feature_names, coef_matrix, top_n=10):
    """
    Computes and prints mean coefficient, hazard ratio, and selection frequency 
    across cross-validation iterations for survival models.
    """
    if len(coef_matrix) == 0 or len(feature_names) == 0:
        return

    coef_df = pd.DataFrame(coef_matrix, columns=feature_names)
    
    summary = pd.DataFrame({
        "Mean_Coef": coef_df.mean(axis=0),
        "Std_Coef": coef_df.std(axis=0),
        "Selection_Freq (%)": (coef_df != 0.0).mean(axis=0) * 100.0,
    })

    summary["Hazard_Ratio"] = np.exp(summary["Mean_Coef"])
    summary["Abs_Importance"] = summary["Mean_Coef"].abs()

    summary = summary.sort_values(by="Abs_Importance", ascending=False)

    print("\n==================================================")
    print("      TOP FEATURE IMPORTANCE & HAZARD RATIOS      ")
    print("==================================================")
    print(f"{'Feature Name':<32} | {'Mean Coef':<10} | {'Hazard Ratio':<12} | {'Selection Freq':<12}")
    print("-" * 75)

    for feat_name, row in summary.head(top_n).iterrows():
        print(
            f"{feat_name:<32} | {row['Mean_Coef']:>10.4f} | "
            f"{row['Hazard_Ratio']:>12.4f} | {row['Selection_Freq (%)']:>11.1f}%"
        )
    print("==================================================\n")
    return summary


def run_cross_validation_fibrosis_subgroup(df_fib, feature_types=None, max_features=4, n_splits=5, n_repeats=20):
    """
    Executes repeated K-fold cross-validation strictly on the FIBROSIS SUBGROUP
    and reports C-Index, Time-Dependent AUC (tdAUC), and Integrated Brier Score (IBS).
    """
    if feature_types is None:
        feature_types = ["fibrosis"]

    active_candidate_cols = filter_feature_columns_by_types(df_fib, feature_types)

    df_fib[active_candidate_cols] = df_fib[active_candidate_cols].replace([np.inf, -np.inf], np.nan)
    df_fib[active_candidate_cols] = df_fib[active_candidate_cols].fillna(df_fib[active_candidate_cols].median()).fillna(0.0)

    # Filter features with variance > 1e-5
    variances = df_fib[active_candidate_cols].var(numeric_only=True)
    active_feature_cols = variances[variances > 1e-5].index.tolist()

    print("\n==================================================")
    print("      INPUT FEATURE MATRIX DIMENSIONS & COUNTS    ")
    print("==================================================")
    print(f"Selected Feature Types:             {feature_types}")
    print(f"Total Available Candidate Features: {len(active_candidate_cols)}")
    print(f"Total Active Features (Var > 1e-5): {len(active_feature_cols)}")
    print(f"Fibrosis Subgroup Shape:            ({len(df_fib)}, {len(active_feature_cols)})")
    print(f"Max Selected Features Per Fold:     {max_features}")
    print("==================================================\n")

    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)

    cidx_list, auc_list, ibs_list = [], [], []
    coef_records = []

    for iteration, (train_idx, val_idx) in enumerate(rkf.split(df_fib), 1):
        df_train = df_fib.iloc[train_idx]
        df_val = df_fib.iloc[val_idx]

        X_train_df = df_train[active_feature_cols]
        y_train = np.array(
            list(zip(df_train["event"].values, df_train["duration"].values)),
            dtype=[("Status", "?"), ("Survival_in_weeks", "<f8")],
        )

        selected_features = prune_and_screen_features(X_train_df, y_train, max_features=max_features)
        mean_vals, std_vals = X_train_df[selected_features].mean(), X_train_df[selected_features].std() + 1e-5
        X_train_scaled = ((X_train_df[selected_features] - mean_vals) / std_vals).fillna(0.0).values

        grid_search = GridSearchCV(
            estimator=CoxnetSurvivalAnalysis(l1_ratio=1.0, max_iter=1000, fit_baseline_model=True),
            param_grid={"alphas": [[a] for a in np.logspace(-3, 0, 10)]},
            cv=KFold(n_splits=3, shuffle=True, random_state=42),
            error_score=0.5,
        )

        try:
            grid_search.fit(X_train_scaled, y_train)
            estimator = grid_search.best_estimator_
        except Exception:
            estimator = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[0.1], max_iter=1000, fit_baseline_model=True)
            estimator.fit(X_train_scaled, y_train)

        fold_coefs = dict(zip(selected_features, estimator.coef_.ravel()))
        coef_records.append(fold_coefs)

        # Scale validation set
        X_val_scaled = ((df_val[selected_features] - mean_vals) / std_vals).fillna(0.0).values
        risk_val = estimator.predict(X_val_scaled)
        surv_funcs_val = estimator.predict_survival_function(X_val_scaled)

        y_val_struct = np.array(
            list(zip(df_val["event"].values, df_val["duration"].values)),
            dtype=[("Status", "?"), ("Survival_in_weeks", "<f8")],
        )

        # Bounded evaluation grid
        train_event_times = y_train["Survival_in_weeks"][y_train["Status"]]
        max_train_event_time = np.max(train_event_times) if len(train_event_times) > 0 else np.max(y_train["Survival_in_weeks"])
        
        all_val_times = df_val["duration"].values
        min_time_grid = np.percentile(all_val_times, 10) + 0.1
        max_time_grid = min(np.percentile(all_val_times, 85), max_train_event_time - 0.5)

        if max_time_grid <= min_time_grid:
            min_time_grid = np.min(all_val_times) + 0.1
            max_time_grid = max_train_event_time - 0.5

        time_grid = np.linspace(min_time_grid, max_time_grid, 10)

        # Metrics computation
        try:
            c_idx = concordance_index_censored(y_val_struct["Status"], y_val_struct["Survival_in_weeks"], risk_val)[0]
        except Exception:
            c_idx = np.nan

        try:
            auc_vals, _ = cumulative_dynamic_auc(y_train, y_val_struct, risk_val, time_grid)
            mean_auc = float(np.mean(auc_vals))
        except Exception:
            mean_auc = np.nan

        try:
            surv_preds_matrix = np.row_stack([[fn(t) for t in time_grid] for fn in surv_funcs_val])
            ibs_val = float(integrated_brier_score(y_train, y_val_struct, surv_preds_matrix, time_grid))
        except Exception:
            ibs_val = np.nan

        cidx_list.append(c_idx)
        auc_list.append(mean_auc)
        ibs_list.append(ibs_val)

    # --- Print Evaluation Results ---
    c_str = f"{np.nanmean(cidx_list):.4f} (±{np.nanstd(cidx_list):.3f})"
    a_str = f"{np.nanmean(auc_list):.4f} (±{np.nanstd(auc_list):.3f})" if not np.all(np.isnan(auc_list)) else "N/A"
    b_str = f"{np.nanmean(ibs_list):.4f} (±{np.nanstd(ibs_list):.3f})" if not np.all(np.isnan(ibs_list)) else "N/A"

    print("\n=========================================================================================================")
    print(f"      SUMMARY EVALUATION RESULTS - FIBROSIS SUBGROUP ONLY ({'+'.join(feature_types).upper()})")
    print("=========================================================================================================")
    print(f"{'Evaluation Subgroup':<35} | {'Cases (N)':<10} | {'Mean C-Index':<16} | {'tdAUC':<16} | {'IBS':<16}")
    print("-" * 105)
    print(f"{'FIBROSIS SUBGROUP ONLY':<35} | {len(df_fib):<10} | {c_str:<16} | {a_str:<16} | {b_str:<16}")
    print("=========================================================================================================\n")

    df_coefs = pd.DataFrame(coef_records).fillna(0.0)
    compute_and_print_feature_importance(df_coefs.columns, df_coefs.values, top_n=max_features)