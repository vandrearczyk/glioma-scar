import argparse
import glob
import json
import os
import re
from pathlib import Path

import SimpleITK as sitk
from tqdm import tqdm

from utils import (
    format_case_id,
    normalize_intensity,
    resample_to_isotropic,
)
from task_configs import task5_config

# =========================================================================
# CONFIG
# =========================================================================

UPENN_FIBROSIS_ROOT = "/mnt/nas6/data/UPENN_fibrosis"
STRUCTURAL_ROOT = "/mnt/nas6/data/UPENN_GBM/NIfTI-files/images_structural"

UCSD_PATHS = [
    "/mnt/nas6/data/UCSD_GBM/UCSD-PTGBM",
    "/mnt/nas6/data/UCSD_GBM/UCSD-PTGBM-BraTS-2024-test-set",
]

MODALITIES = {
    "t1": ("{case}_T1.nii.gz", "{case}_T1pre.nii.gz"),
    "t1c": ("{case}_T1GD.nii.gz", "{case}_T1post.nii.gz"),
    "t2": ("{case}_T2.nii.gz", "{case}_T2.nii.gz"),
    "flair": ("{case}_FLAIR.nii.gz", "{case}_FLAIR.nii.gz"),
}


# =========================================================================
# MODALITY CONFIGURATION
# =========================================================================

def get_requested_modalities():
    configured = task5_config["modalities"]
    if isinstance(configured, str):
        configured = (configured,)

    requested = [mod.strip().lower() for mod in configured]

    invalid = set(requested) - set(MODALITIES)
    if invalid:
        raise ValueError(
            f"Unknown Task 5 modalities: {sorted(invalid)}. "
            f"Available modalities: {sorted(MODALITIES)}"
        )

    if not requested:
        raise ValueError("task5_config['modalities'] must contain at least one modality.")

    return list(dict.fromkeys(requested))


# =========================================================================
# HELPERS
# =========================================================================

def case_info(folder):
    name = os.path.basename(folder)

    m = re.search(r"UPENN_(\d+)", name)
    if m:
        return "upenn", f"UPENN-GBM-{m.group(1)}_21"

    m = re.search(r"UCSD_(\d+)(?:_(\d+))?", name)
    if m:
        sub = m.group(2) if m.group(2) else "01"
        return "ucsd", f"UCSD-PTGBM-{m.group(1)}_{sub}"

    if name.startswith("UCSD-PTGBM-"):
        return "ucsd", name

    return None, None


def find_modalities(source, case, requested, allow_missing=False):
    roots = [STRUCTURAL_ROOT] if source == "upenn" else UCSD_PATHS

    for root in roots:
        case_dir = os.path.join(root, case)
        if not os.path.isdir(case_dir):
            continue

        found = {}
        for mod in requested:
            upenn_name, ucsd_name = MODALITIES[mod]
            filename = upenn_name if source == "upenn" else ucsd_name
            path = os.path.join(case_dir, filename.format(case=case))

            if os.path.exists(path):
                found[mod] = path
            elif not allow_missing:
                break

        if found and (allow_missing or len(found) == len(requested)):
            return found

    return None


def process_case(
    case_input,
    images_dir,
    labels_dir,
    requested,
    allow_missing=False,
):
    source, case = case_info(case_input)

    seg = glob.glob(os.path.join(case_input, "*.seg.nrrd"))
    if len(seg) == 0:
        seg = glob.glob(os.path.join(case_input, "*.seg.nhdr"))

    if len(seg) == 0:
        raise FileNotFoundError(
            f"No segmentation NRRD or NHDR found for case: {case_input}"
        )

    if len(seg) > 1:
        raise RuntimeError(
            f"Multiple segmentation files found for case: {case_input}\n"
            + "\n".join(f"  - {path}" for path in sorted(seg))
            + "\nExpected exactly one *.seg.nrrd or *.seg.nhdr file."
        )

    if not case:
        return False

    mods = find_modalities(source, case, requested, allow_missing)

    if not mods or not seg:
        return False

    case_id = format_case_id(case)

    # ---------------------------------------------------------------------
    # Process Images
    # ---------------------------------------------------------------------
    for mod_idx, mod in enumerate(requested):
        if mod not in mods:
            continue

        img = sitk.DICOMOrient(sitk.ReadImage(mods[mod]), "RAS")
        img = resample_to_isotropic(img, target_spacing=(1.0, 1.0, 1.0), is_label=False)
        img = normalize_intensity(img, lower_p=0.5, upper_p=99.5)

        out_img_path = os.path.join(images_dir, f"{case_id}_{mod_idx:04d}.nii.gz")
        sitk.WriteImage(img, out_img_path)

    # ---------------------------------------------------------------------
    # Process Segmentation
    # ---------------------------------------------------------------------
    if labels_dir is not None:
        mask = sitk.Cast(sitk.ReadImage(seg[0]) > 0, sitk.sitkUInt8)
        mask = sitk.DICOMOrient(mask, "RAS")
        mask = resample_to_isotropic(mask, target_spacing=(1.0, 1.0, 1.0), is_label=True)

        if source == "upenn":
            # Zero out background based on first loaded modality
            ref_mod = next(iter(mods))
            ref_img = sitk.DICOMOrient(sitk.ReadImage(mods[ref_mod]), "RAS")
            ref_img = resample_to_isotropic(ref_img, target_spacing=(1.0, 1.0, 1.0), is_label=False)
            brain_mask = sitk.Cast(ref_img != 0, sitk.sitkUInt8)
            mask = sitk.And(mask, brain_mask)

        out_label_path = os.path.join(labels_dir, f"{case_id}.nii.gz")
        sitk.WriteImage(mask, out_label_path)

    return True


# =========================================================================
# MAIN
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Prepare Fibrosis Task 5 data in nnUNet format.")

    parser.add_argument(
        "--output_dir",
        default="./nnUNet_raw/Dataset005_Fibrosis",
        help="Output directory for nnUNet dataset format.",
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
        help="Process subjects using only available requested modalities.",
    )

    args = parser.parse_args()

    requested = get_requested_modalities()

    print(f"Task: {task5_config.get('task_name', 'Task5_Fibrosis')}")
    print(f"Requested modalities: {requested}")
    print(f"Allow missing:        {args.allow_missing}")

    base_out = Path(args.output_dir)
    images_tr = base_out / "imagesTr"
    labels_tr = base_out / "labelsTr"
    images_ts = base_out / "imagesTs"
    labels_ts = base_out / "labelsTs"

    for p in [images_tr, labels_tr, images_ts, labels_ts]:
        p.mkdir(parents=True, exist_ok=True)

    all_annotated = [
        c for c in glob.glob(os.path.join(UPENN_FIBROSIS_ROOT, "*"))
        if re.search(r"(UPENN|UCSD)_[\d_]+[ _]fibrosis[ _]seg$", os.path.basename(c))
    ]

    train_cases = [c for c in all_annotated if case_info(os.path.basename(c))[0] == "upenn"]
    test_cases = [c for c in all_annotated if case_info(os.path.basename(c))[0] == "ucsd"]

    print(f"\nProcessing Training Cases (UPENN with GT)... [{len(train_cases)} found]")
    n_train = sum(
        process_case(c, images_tr, labels_tr, requested, allow_missing=args.allow_missing)
        for c in tqdm(train_cases)
    )

    print(f"\nProcessing Testing Cases (UCSD with GT)... [{len(test_cases)} found]")
    n_test = sum(
        process_case(c, images_ts, labels_ts, requested, allow_missing=args.allow_missing)
        for c in tqdm(test_cases)
    )

    channel_names = {str(i): mod.upper() for i, mod in enumerate(requested)}

    dataset_json = {
        "channel_names": channel_names,
        "labels": {
            "background": 0,
            "fibrosis": 1,
        },
        "numTraining": n_train,
        "numTest": n_test, 
        "file_ending": ".nii.gz",
        "name": task5_config.get("task_name", "Task5_Fibrosis"),
        "description": "Task 5 Fibrosis dataset (UPENN train, UCSD with GT test)",
    }

    with open(base_out / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)

    print("\n Conversion Complete!")
    print(f"Target Output Path: {base_out}")
    print(f"Train Cases (UPENN): {n_train}/{len(train_cases)}")
    print(f"Test Cases (UCSD GT): {n_test}/{len(test_cases)}")


if __name__ == "__main__":
    main()