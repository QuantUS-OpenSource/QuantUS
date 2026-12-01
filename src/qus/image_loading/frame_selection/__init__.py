"""Cine frame selection step: after a cine is loaded, choose the frames used for the rest of the workflow
(frame_selection_page.py; checks in engines/qus/quantus/image_loading/frame_selection.py)."""


def frame_selection_needed(image_data) -> bool:
    """A 2D cine with more than one frame."""
    rf = getattr(image_data, "rf_data", None)
    return getattr(image_data, "spatial_dims", 2) == 2 and rf is not None and getattr(rf, "ndim", 0) == 3 \
        and rf.shape[0] > 1
