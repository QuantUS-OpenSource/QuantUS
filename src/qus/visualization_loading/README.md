# Visualization Loading Module

GUI step after the analysis: it draws the results and shows them for review. It follows the MVC architecture used
throughout the QuantUS GUI.

## Flow

1. When the analysis finishes, the controller runs the parametric maps (`paramaps`) and every other visualization
   function the run supports (e.g. the normalized spectra plot for spectral methods, H-scan plots), writing them to
   the internal folder `src/Visualization_Results` (cleared at the start of each run).
2. The preview page shows the results:
   - one button per map, grouped by measurement, with plain-English names
     (`engines/qus/quantus/visualizations/paramap/display.py`);
   - the map drawn on the B-mode at its depth / lateral positions (cm), with the ROI outline, a colour bar with a
     fixed range per parameter, and the mean, median, SD, interquartile range and number of independent estimates;
   - the ROI averages of the shown map's measurement;
   - B-mode brightness, contrast and map opacity sliders; scroll to zoom, right-click for the whole image;
   - "Save images to" copies this run's images to a chosen folder.
3. "Export Numerical Data" continues to the export step; Back returns to the analysis step.

## Files

- `visualization_loading_controller.py`: runs the visualizations for the analysis and hands the results to the
  previews.
- `visualization_loading_view_coordinator.py`: shows the preview page (`VisualizationFunctionSelectionWidget` is
  not used by this flow).
- `views/visualization_preview_2d_widget.py`: the preview page.
