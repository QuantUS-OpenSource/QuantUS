"""Guided ROI and Automatic ROI segmentation types (correlation-length windows -> quick power check -> ROI with
a live band check) and the Measured from the Data config type. Lightweight names here; the widgets are in views/."""

GUIDED_ROI = "Guided ROI"
AUTOMATIC_ROI = "Automatic ROI"   # the Guided ROI screen that places the ROI itself (auto_roi.largest_roi_per_frame)
# analysis config type: multitaper spectra over a Guided ROI -> band, windows (views/spectral_estimation_page.py)
MEASURED_FROM_DATA = "Measured from the Data"


def guided_roi_supported(image_data) -> bool:
    """Needs 2D (optionally multi-frame) RF data and reference phantom frames: a 2D phantom frame,
    or the loader's list of phantom frames (what get_phantom_frames() can return)."""
    rf = getattr(image_data, "rf_data", None)
    ref = getattr(image_data, "phantom_rf_data", None)
    if getattr(image_data, "spatial_dims", 2) != 2 or rf is None or getattr(rf, "ndim", 0) not in (2, 3):
        return False
    if getattr(image_data, "phantom_rf_frames", None) is not None:
        return True
    return ref is not None and getattr(ref, "ndim", 0) == 2
