import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

from utils import (
    format_case_id,
    normalize_intensity,
    resample_to_isotropic,
)
from task_configs import task4_config

# =========================================================================
# CONFIG
# =========================================================================

UCSD_DIR = "/mnt/nas6/data/UCSD_GBM"
CLINICAL_XLSX = os.path.join(
    UCSD_DIR, "UCSD_PTGBM-clinical-information_v3_repaired.xlsx"
)

UCSD_PATHS = [
    os.path.join(UCSD_DIR, "UCSD-PTGBM"),
    os.path.join(UCSD_DIR, "UCSD-PTGBM-BraTS-2024-test-set"),
]

MODALITIES = {
    "t1": "{case}_T1pre.nii.gz",
    "t1c": "{case}_T1post.nii.gz",
    "t2": "{case}_T2.nii.gz",
    "flair": "{case}_FLAIR.nii.gz",
}


# =========================================================================
# MODALITY CONFIGURATION
# =========================================================================

def get_requested_modalities():
    configured = task4_config["modalities"]
    if isinstance(configured, str):
        configured = (configured,)

    requested = [mod.strip().lower() for mod in configured]

    invalid = set(requested) - set(MODALITIES)
    if invalid:
        raise ValueError(
            f"Unknown Task 11 modalities: {sorted(invalid)}. "
            f"Available modalities: {sorted(MODALITIES)}"
        )

    if not requested:
        raise ValueError("task4_config['modalities'] must contain at least one modality.")

    return list(dict.fromkeys(requested))


# =========================================================================
# HELPERS
# =========================================================================

def resolve_case_directory(case_id):
    """
    Finds the actual directory on disk for a given case_id, handling
    differences like leading zero padding in suffixes (_01 vs _1).
    """
    possible_names = [case_id]
    if "_" in case_id:
        base, suffix = case_id.rsplit("_", 1)
        if suffix.isdigit():
            possible_names.append(f"{base}_{int(suffix)}")      # e.g., _01 -> _1
            possible_names.append(f"{base}_{int(suffix):02d}")  # e.g., _1  -> _01

    for root in UCSD_PATHS:
        for name in possible_names:
            case_dir = os.path.join(root, name)
            if os.path.isdir(case_dir):
                return case_dir, name
    return None, case_id


def find_modalities(case, requested, allow_missing=False):
    case_dir, matched_folder_name = resolve_case_directory(case)
    if not case_dir:
        return None

    found = {}
    for mod in requested:
        file_template = MODALITIES[mod]
        path = os.path.join(case_dir, file_template.format(case=matched_folder_name))

        if os.path.exists(path):
            found[mod] = path
        elif not allow_missing:
            break

    if found and (allow_missing or len(found) == len(requested)):
        return found

    return None


def get_scan_suffix_number(case_id):
    """Extracts numerical suffix from ID like 'UCSD-PTGBM-0004_02' -> 2."""
    match = re.search(r"_(\d+)$", str(case_id).strip())
    return int(match.group(1)) if match else 0


def load_ucsd_cases_from_excel(xlsx_path, requested, allow_missing=False):
    """
    Parses clinical excel sheet 'Cinical info', filters for post-surgery cases, 
    and selects the first scan with all requested modalities available per patient.
    """
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"Clinical Excel file not found: {xlsx_path}")

    # 1. Read explicitly from 'Cinical info' (misspelled sheet in Excel)
    xls = pd.ExcelFile(xlsx_path)
    target_sheet = "Cinical info" if "Cinical info" in xls.sheet_names else 0
    df = pd.read_excel(xlsx_path, sheet_name=target_sheet)

    # Clean whitespace from column names
    df.columns = [str(c).strip() for c in df.columns]
    id_col = df.columns[0]
    
    # Drop rows without valid IDs
    df = df.dropna(subset=[id_col]).copy()
    total_raw_cases = len(df)

    # 2. Filter for Surgery == Yes
    surgery_col = [c for c in df.columns if c.lower() == "surgery"]
    if surgery_col:
        s_col = surgery_col[0]
        df = df[df[s_col].astype(str).str.strip().str.lower() == "yes"].copy()
    else:
        print("Warning: 'Surgery' column not found. Proceeding without surgery filtering.")

    # 3. Add Base Patient ID and Scan Suffix for ordering
    df["case_id"] = df[id_col].astype(str).str.strip()
    df["patient_base_id"] = df["case_id"].apply(lambda x: x.rsplit("_", 1)[0] if "_" in x else x)
    df["scan_suffix"] = df["case_id"].apply(get_scan_suffix_number)

    # Sort so earlier scans (_01 before _02) are prioritized
    df = df.sort_values(by=["patient_base_id", "scan_suffix"])

    selected_case_ids = []
    
    # 4. Pick first post-surgery scan with complete modalities on disk
    for patient_id, group in df.groupby("patient_base_id"):
        for _, row in group.iterrows():
            cid = row["case_id"]
            mods = find_modalities(cid, requested, allow_missing=allow_missing)
            if mods is not None:
                selected_case_ids.append(cid)
                break  # Stop at first valid scan for this patient

    print(f"Loaded {total_raw_cases} records from sheet '{target_sheet}'.")
    print(f"Post-surgery filter: {len(df)} records remaining.")
    print(f"Selected {len(selected_case_ids)} unique patient scan(s) with full modality coverage on disk.")

    return selected_case_ids


def process_ucsd_case(
    case_id,
    images_dir,
    labels_dir,
    requested,
    allow_missing=False,
):
    mods = find_modalities(case_id, requested, allow_missing)

    if not mods:
        tqdm.write(f"[SKIPPED] {case_id} -> Missing required modality sequences.")
        return False

    if case_id.startswith("UCSD"):
        out_case_id = format_case_id(case_id)
    else:
        out_case_id = format_case_id(f"UCSD_{case_id}")
    # ---------------------------------------------------------------------
    # Process Images
    # ---------------------------------------------------------------------
    ref_iso_img = None
    for mod_idx, mod in enumerate(requested):
        if mod not in mods:
            continue

        img = sitk.DICOMOrient(sitk.ReadImage(mods[mod]), "RAS")
        img = resample_to_isotropic(img, target_spacing=(1.0, 1.0, 1.0), is_label=False)
        img = normalize_intensity(img, lower_p=0.5, upper_p=99.5)

        if ref_iso_img is None:
            ref_iso_img = img

        out_img_path = os.path.join(images_dir, f"{out_case_id}_{mod_idx:04d}.nii.gz")
        sitk.WriteImage(img, out_img_path)

    # ---------------------------------------------------------------------
    # Dummy Label for nnUNet compliance
    # ---------------------------------------------------------------------
    if labels_dir is not None and ref_iso_img is not None:
        mask = sitk.Image(ref_iso_img.GetSize(), sitk.sitkUInt8)
        mask.CopyInformation(ref_iso_img)
        out_label_path = os.path.join(labels_dir, f"{out_case_id}.nii.gz")
        sitk.WriteImage(mask, out_label_path)

    return True


# =========================================================================
# MAIN
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Prepare UCSD dataset for nnUNet Task 11 inference (4 structural sequences)."
    )

    parser.add_argument(
        "--output_dir",
        default="./nnUNet_raw/Dataset011_Fibrosis_UCSD",
        help="Output directory for nnUNet Task 11 dataset format.",
    )
    parser.add_argument(
        "--clinical_xlsx",
        default=CLINICAL_XLSX,
        help="Path to the UCSD clinical Excel file.",
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
        help="Process subjects using only available requested modalities.",
    )

    args = parser.parse_args()

    requested = get_requested_modalities()

    print(f"Task: {task4_config.get('task_name', 'Task11_Fibrosis_UCSD')}")
    print(f"Requested modalities: {requested}")
    print(f"Allow missing:        {args.allow_missing}")

    base_out = Path(args.output_dir)
    images_ts = base_out / "imagesTs"
    labels_ts = base_out / "labelsTs"

    for p in [images_ts, labels_ts]:
        p.mkdir(parents=True, exist_ok=True)

    print(f"\nReading clinical cases from: {args.clinical_xlsx}")
    case_ids = load_ucsd_cases_from_excel(
        args.clinical_xlsx, 
        requested=requested, 
        allow_missing=args.allow_missing
    )

    print("\nProcessing UCSD Test Cases...")
    n_processed = sum(
        process_ucsd_case(
            case_id,
            images_ts,
            labels_ts,
            requested,
            allow_missing=args.allow_missing,
        )
        for case_id in tqdm(case_ids)
    )

    channel_names = {str(i): mod.upper() for i, mod in enumerate(requested)}

    dataset_json = {
        "channel_names": channel_names,
        "labels": {
            "background": 0,
            "fibrosis": 1,
        },
        "numTraining": 0,
        "numTest": n_processed,
        "file_ending": ".nii.gz",
        "name": task4_config.get("task_name", "Task11_Fibrosis_UCSD"),
        "description": "Task 11 UCSD Fibrosis dataset prepared for inference (4 structural sequences).",
    }

    with open(base_out / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)

    print("\nConversion Complete!")
    print(f"Target Output Path: {base_out}")
    print(f"UCSD Cases Processed: {n_processed}/{len(case_ids)}")


if __name__ == "__main__":
    main()