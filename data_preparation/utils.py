# data_preparation/utils.py

import numpy as np
import SimpleITK as sitk


def resample_to_isotropic(
    img: sitk.Image,
    target_spacing=(1.0, 1.0, 1.0),
    is_label: bool = False,
    pad_value: float = 0.0,
) -> sitk.Image:
    """Resamples a SimpleITK image to uniform isotropic resolution (default: 1.0 x 1.0 x 1.0 mm)."""
    original_spacing = img.GetSpacing()
    original_size = img.GetSize()

    # Calculate target spatial size based on original physical bounds
    new_size = [
        int(round(original_size[i] * original_spacing[i] / target_spacing[i]))
        for i in range(3)
    ]

    resample_filter = sitk.ResampleImageFilter()
    resample_filter.SetOutputSpacing(target_spacing)
    resample_filter.SetSize(new_size)
    resample_filter.SetOutputDirection(img.GetDirection())
    resample_filter.SetOutputOrigin(img.GetOrigin())
    resample_filter.SetDefaultPixelValue(pad_value)

    if is_label:
        resample_filter.SetInterpolator(sitk.sitkNearestNeighbor)
        resample_filter.SetOutputPixelType(img.GetPixelID())
    else:
        resample_filter.SetInterpolator(sitk.sitkLinear)
        resample_filter.SetOutputPixelType(sitk.sitkFloat32)

    return resample_filter.Execute(img)

def resample_to_reference(image, reference_image, is_label=False):
    """
    Resamples `image` to match the exact spatial domain (size, spacing, 
    origin, direction) of `reference_image`.
    """
    resample = sitk.ResampleImageFilter()
    resample.SetReferenceImage(reference_image)
    resample.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resample.SetTransform(sitk.Transform())
    return resample.Execute(image)

def normalize_intensity(
    img: sitk.Image, lower_p: float = 0.5, upper_p: float = 99.5
) -> sitk.Image:
    """Clips extreme intensity outliers on non-zero foreground voxels

    to homogenize intensity distributions.
    """
    arr = sitk.GetArrayFromImage(img)
    mask = arr > 0

    if np.any(mask):
        p_low = np.percentile(arr[mask], lower_p)
        p_high = np.percentile(arr[mask], upper_p)
        arr[mask] = np.clip(arr[mask], p_low, p_high)

    out_img = sitk.GetImageFromArray(arr)
    out_img.CopyInformation(img)
    return out_img


def format_case_id(case_str: str) -> str:
    """Format case strings into safe nnU-Net identifiers."""
    return case_str.replace("-", "_")