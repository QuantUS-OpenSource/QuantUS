"""
ROI Drawing Widget for Segmentation Loading
"""

import os
import pickle
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import scipy.interpolate as interpolate

from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtWidgets import QApplication
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QFileDialog, QSlider, QLabel, QCheckBox, QPushButton

from src.qus.mvc.base_view import BaseViewMixin
from src.qus.seg_loading.ui.roi_drawing_ui import Ui_constructRoi
from engines.qus.quantus.data_objs import UltrasoundRfImage
from engines.qus.quantus.image_loading.utc_loaders.transforms import scanConvert
from engines.qus.quantus.seg_loading.seg_loaders.pkl_roi import rf_roi_keys, rf_spline_from_sc, save_roi_mat


class RoiDrawingWidget(QWidget, BaseViewMixin):
    """
    Widget for drawing ROI (Region of Interest).
    
    This widget allows users to draw ROI on the ultrasound image
    for creating segmentation masks.
    Designed to be used within the main application widget stack.
    
    Features:
    - Freehand drawing with points (prevents overshooting with minimum distance)
    - Rectangle drawing with drag
    - Freehand drawing with continuous drag
    - Visual feedback for distance constraints
    - Keyboard shortcuts for distance adjustment (+/-/= keys)
    """
    
    # Signals for communicating with controller
    seg_file_selected = pyqtSignal(dict)  # seg_type_name
    back_requested = pyqtSignal()
    close_requested = pyqtSignal()
    
    def __init__(self, image_data: UltrasoundRfImage, frame: int = 0, brightness: int = 50,
                 parent: Optional[QWidget] = None):
        QWidget.__init__(self, parent)
        self.__init_base_view__(parent)
        self._ui = Ui_constructRoi()
        self._image_data = image_data
        self._matplotlib_canvas: Optional[FigureCanvas] = None
        self._current_roi_coords: Optional[tuple] = None
        self._current_roi_border: Optional[tuple] = None   # Complete set of all boundary points for the ROI for all formats
        self._drawing = False  # Flag to track if drawing is in progress
        self._frame = frame  # Frame number for multi-frame images
        self._displayed_im: np.ndarray = None  # Placeholder for the image to be displayed
        self._dicom_available = False  # Track if DICOM data is available
        
        # Brightness control variables
        self._brightness_slider: Optional[QSlider] = None
        self._brightness_label: Optional[QLabel] = None
        self._brightness_value_label: Optional[QLabel] = None
        self._brightness_value = brightness  # Brightness value from previous menu
        self._original_displayed_im = None  # Store original image for brightness adjustment
        
        # Drawing mode tracking
        self._current_drawing_mode = None  # 'points', 'rectangle', 'freehand', 'fan', or None

        # Drawing parameters
        self._min_point_distance = 5.0  # Minimum distance between points in pixels

        # Fan (sector) ROI state: raw-space index bounds (beam = lateral/angular index,
        # sample = axial/depth index), i.e. a rectangle in raw (sample, beam) space, which
        # is exactly what a fan-shaped region is in a curvilinear probe's native geometry.
        # Only meaningful when self._image_data.sc_bmode is not None (scan-converted probes).
        self._fan_beam_bounds: Optional[tuple] = None    # (beam_min, beam_max), raw indices
        self._fan_sample_bounds: Optional[tuple] = None  # (sample_min, sample_max), raw indices
        self._fan_sector_mask: Optional[np.ndarray] = None  # True inside the imaged sector

        # DICOM overlay control variables
        self._dicom_overlay_checkbox: Optional[QCheckBox] = None
        self._transparency_slider: Optional[QSlider] = None
        self._transparency_label: Optional[QLabel] = None
        self._transparency_value_label: Optional[QLabel] = None
        self._load_dicom_button: Optional[QPushButton] = None
        self._overlay_enabled = False  # Track if overlay is currently enabled
        self._transparency_value = 50  # Default transparency (0-100)
        self._original_bmode_im = None  # Store original B-mode for overlay blending
        self._parent_controller = None  # Reference to controller for model access

        self._setup_ui()
        self._connect_signals()

    def _calculate_spline(self, xpts, ypts):
        """Calculate spline interpolation between points (smooth curves)."""
        if len(xpts) < 2:
            return xpts, ypts
            
        # Convert to numpy arrays
        xpts = np.array(xpts)
        ypts = np.array(ypts)
        
        # Create parameter t based on cumulative distance for natural parameterization
        distances = np.sqrt(np.diff(xpts)**2 + np.diff(ypts)**2)
        cumulative_dist = np.concatenate(([0], np.cumsum(distances)))
        t_param = cumulative_dist / cumulative_dist[-1]
        
        # Use cubic spline interpolation for smooth curves
        if len(xpts) >= 4:
            # For 4 or more points, use cubic spline interpolation
            t_smooth = np.linspace(0, 1, 200)
            x_spline = interpolate.CubicSpline(t_param, xpts, bc_type='natural')
            y_spline = interpolate.CubicSpline(t_param, ypts, bc_type='natural')
            x_smooth = x_spline(t_smooth)
            y_smooth = y_spline(t_smooth)
        elif len(xpts) == 3:
            # For 3 points, use quadratic spline interpolation for smooth curves
            t_smooth = np.linspace(0, 1, 200)
            x_spline = interpolate.interp1d(t_param, xpts, kind='quadratic', fill_value='extrapolate')
            y_spline = interpolate.interp1d(t_param, ypts, kind='quadratic', fill_value='extrapolate')
            x_smooth = x_spline(t_smooth)
            y_smooth = y_spline(t_smooth)
        else:
            # For 2 points, use linear interpolation as fallback
            t_smooth = np.linspace(0, 1, 200)
            x_smooth = np.interp(t_smooth, t_param, xpts)
            y_smooth = np.interp(t_smooth, t_param, ypts)
            
        x_smooth = np.clip(x_smooth, 0, self._displayed_im.shape[1] - 1)
        y_smooth = np.clip(y_smooth, 0, self._displayed_im.shape[0] - 1)

        return x_smooth, y_smooth

    def _check_point_distance(self, new_x: float, new_y: float) -> bool:
        """
        Check if a new point is far enough from the last point to prevent overshooting.
        
        Args:
            new_x: X coordinate of the new point
            new_y: Y coordinate of the new point
            
        Returns:
            True if the point should be added, False if it's too close
        """
        if len(self._current_roi_coords) == 0:
            return True
            
        last_x, last_y = self._current_roi_coords[-1]
        distance = np.sqrt((new_x - last_x)**2 + (new_y - last_y)**2)
        return distance >= self._min_point_distance

    def set_min_point_distance(self, distance: float) -> None:
        """
        Set the minimum distance required between points when drawing.
        
        Args:
            distance: Minimum distance in pixels (default is 5.0)
        """
        if distance < 0:
            raise ValueError("Minimum distance must be non-negative")
        self._min_point_distance = distance

    def show_loading(self) -> None:
        """Show the loading screen label."""
        super().show_loading()
        if hasattr(self._ui, 'loading_screen_label'):
            self._ui.loading_screen_label.show()

    def hide_loading(self) -> None:
        """Hide the loading screen label."""
        super().hide_loading()
        if hasattr(self._ui, 'loading_screen_label'):
            self._ui.loading_screen_label.hide()

    def get_min_point_distance(self) -> float:
        """
        Get the current minimum distance between points.
        
        Returns:
            Current minimum distance in pixels
        """
        return self._min_point_distance

    def _apply_dicom_overlay(self, bmode_image: np.ndarray) -> np.ndarray:
        """
        Apply DICOM overlay with adjustable transparency to B-mode image.
        
        Args:
            bmode_image: The RF-derived B-mode image to blend with DICOM
            
        Returns:
            Blended image with DICOM overlay applied if enabled, otherwise original B-mode
        """
        if not self._overlay_enabled:
            return bmode_image
        
        dicom_data = self._parent_controller.get_dicom_data()
        self._dicom_available = dicom_data['available']
        
        if not dicom_data or not self._dicom_available:
            return bmode_image
            
        dicom_image = dicom_data.get('image')
        if dicom_image is None:
            return bmode_image
            
        try:
            # Get transparency value (0-100) and convert to alpha (0.0-1.0)
            alpha = self._transparency_value / 100.0
            
            # Ensure both images have the same shape
            dicom_im = dicom_image
            
            if dicom_im.shape != bmode_image.shape:
                # Resize DICOM to match B-mode if needed
                from skimage.transform import resize
                dicom_im = resize(dicom_im, bmode_image.shape, preserve_range=True, anti_aliasing=True)
                dicom_im = dicom_im.astype(np.uint8)
            
            # Normalize both images to 0-255 range if needed
            bmode_norm = bmode_image.astype(np.float32)
            dicom_norm = dicom_im.astype(np.float32)
            
            # Apply direct alpha blending: output = (1-alpha) * Bmode + alpha * DICOM
            # At alpha=0 (transparency=0): output = Bmode (only B-mode visible)
            # At alpha=1 (transparency=100): output = DICOM (only DICOM visible)
            blended = (1.0 - alpha) * bmode_norm + alpha * dicom_norm
            
            # Clip and convert back to uint8
            blended = np.clip(blended, 0, 255).astype(np.uint8)
            
            return blended
            
        except Exception as e:
            print(f"Warning: Failed to apply DICOM overlay: {e}")
            return bmode_image
    
    def _update_overlay_display(self) -> None:
        """
        Update the display when overlay settings change.
        This method handles the real-time overlay updates.
        """
        if self._original_bmode_im is not None:
            # 1. Apply overlay to a copy of the original B-mode image
            blended_im = self._apply_dicom_overlay(self._original_bmode_im.copy())
            
            # 2. Apply brightness adjustment to the blended result
            self._displayed_im = self._apply_brightness_adjustment(blended_im)
            
            # 3. Update the matplotlib display
            self._update_display()

    def _update_drawing_status(self) -> None:
        """Update the drawing status to show current settings."""
        if self._current_drawing_mode == 'points':
            # Update window title to show current distance setting
            current_title = self.windowTitle()
            if "Min Distance:" not in current_title:
                self.setWindowTitle(f"{current_title} - Min Distance: {self._min_point_distance}px")
        else:
            # Reset window title when not in points mode
            base_title = "Select Region of Interest"
            self.setWindowTitle(base_title)

    def adjust_min_point_distance(self, delta: float) -> None:
        """
        Adjust the minimum point distance by the given delta.
        
        Args:
            delta: Amount to add/subtract from current distance
        """
        new_distance = self._min_point_distance + delta
        if new_distance >= 0:
            self._min_point_distance = new_distance
            self._update_drawing_status()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        self._ui.setupUi(self)
        
        # Configure layout for ROI drawing only - use the main layout
        self.setLayout(self._ui.main_layout)
        
        # Configure stretch factors for ROI drawing
        self._ui.full_screen_layout.setStretchFactor(self._ui.side_bar_layout, 1)
        self._ui.full_screen_layout.setStretchFactor(self._ui.draw_roi_layout, 10)
        
        # Ensure the layout fills the entire widget
        self._ui.main_layout.setContentsMargins(0, 0, 0, 0)
        self._ui.main_layout.setSpacing(0)
        self._ui.full_screen_layout.setContentsMargins(0, 0, 0, 0)
        self._ui.full_screen_layout.setSpacing(0)

        # Update labels to reflect inputted image and phantom
        self._ui.image_path_input.setText(self._image_data.scan_name)
        self._ui.phantom_path_input.setText(self._image_data.phantom_name)

        # Organize menu objects
        self._save_seg_menu_objects = [
            'dest_folder_label', 'save_folder_input',
            'choose_save_folder_button', 'clear_save_folder_button',
            'roi_name_label', 'save_name_input',
            'save_roi_button', 'back_from_save_button',
        ]
        self._draw_types_objects = [
            'draw_rect_drag_type_button', 'draw_freehand_drag_type_button', 'draw_pts_type_button',
        ]
        self._draw_freehand_drag_objects = [
            'back_from_drag_button', 'save_drag_button',
        ]
        self._draw_rect_drag_objects = [
            'back_from_drag_button', 'save_drag_button',
        ]
        self._draw_fan_objects = [
            'back_from_drag_button', 'save_drag_button',
            'fan_top_label', 'fan_top_slider', 'fan_top_value_label',
            'fan_bottom_label', 'fan_bottom_slider', 'fan_bottom_value_label',
            'fan_left_label', 'fan_left_slider', 'fan_left_value_label',
            'fan_right_label', 'fan_right_slider', 'fan_right_value_label',
        ]
        self._draw_pts_objects = [
            'undo_last_pt_button', 'clear_roi_button',
            'close_roi_button', 'back_from_pts_button', 'save_pts_button',
        ]
        self._roi_dims_objs = [
            'physical_roi_dims_label', 'physical_roi_height_label', 'physical_roi_height_val',
            'physical_roi_width_label', 'physical_roi_width_val'
        ]
        self._dicom_menu_objects = [
            'dicom_overlay_checkbox', 'transparency_slider',
            'transparency_label', 'transparency_value_label',
            'load_dicom_button'
        ]

        # Setup matplotlib canvas for ROI drawing
        self._setup_matplotlib_canvas()
        
        # Add brightness control
        self._setup_brightness_control()
        
        # Add DICOM overlay control
        self._setup_dicom_overlay_control()
        
        # Display image for ROI drawing
        self._display_image_for_roi()

        # Fan ROI only makes sense for scan-converted (curvilinear/sector) probes: a fan is
        # exactly a rectangle in raw (sample, beam) space, which is only a meaningful distinct
        # shape when the display has been scan-converted away from that raw rectangle. Linear
        # probes already have display space == raw space, so the existing rectangle mode
        # already does the equivalent job for them.
        if self._image_data.sc_bmode is not None:
            self._draw_types_objects.append('draw_fan_type_button')
        else:
            self._ui.draw_fan_type_button.hide()

        self._hide_draw_fan()

        self._ui.loading_screen_label.hide()
        self._hide_save_menu()
        self._show_draw_type_selection()
        self._hide_roi_dims()
        self._show_image_dims()
        
    def _setup_matplotlib_canvas(self) -> None:
        """Setup matplotlib canvas for image display and ROI drawing."""
        # Create matplotlib figure and canvas
        fig, ax = plt.subplots(figsize=(8, 6))
        self._matplotlib_canvas = FigureCanvas(fig)
        self._matplotlib_canvas.figure.set_facecolor((0, 0, 0, 0))
        
        # Add canvas to the image frame widget
        layout = QHBoxLayout(self._ui.im_display_frame)
        layout.addWidget(self._matplotlib_canvas)
        self._ui.im_display_frame.setLayout(layout)

    def _setup_brightness_control(self) -> None:
        """Setup brightness control slider and label."""
        self._brightness_label = self._ui.brightness_label
        self._brightness_slider = self._ui.brightness_slider
        self._brightness_value_label = self._ui.brightness_value_label
        
        # Initialize values
        self._brightness_slider.setValue(self._brightness_value)
        self._brightness_value_label.setText(str(self._brightness_value))

    def _setup_dicom_overlay_control(self) -> None:
        """Setup DICOM overlay control checkbox and transparency slider."""
        # Get references to the UI controls from the .ui file
        self._dicom_overlay_checkbox = self._ui.dicom_overlay_checkbox
        self._transparency_slider = self._ui.transparency_slider
        self._transparency_label = self._ui.transparency_label
        self._transparency_value_label = self._ui.transparency_value_label
        self._load_dicom_button = self._ui.load_dicom_button
        
        if not self._dicom_available:
            # Hide overlay controls if DICOM is not available
            self._dicom_overlay_checkbox.hide()
            self._transparency_slider.hide()
            self._transparency_label.hide()
            self._transparency_value_label.hide()
            # Show Load DICOM button
            self._load_dicom_button.show()
        else:
            # Show overlay controls and set initial values
            self._dicom_overlay_checkbox.show()
            self._dicom_overlay_checkbox.setChecked(False)  # Start with overlay disabled
            self._transparency_slider.show()
            self._transparency_slider.setValue(50)  # Default transparency
            self._transparency_slider.setEnabled(False)  # Disabled until overlay is enabled
            self._transparency_label.show()
            self._transparency_value_label.show()
            self._transparency_value_label.setText("50")
            # Hide Load DICOM button since DICOM is already loaded
            self._load_dicom_button.hide()

    def _connect_signals(self) -> None:
        """Connect UI signals to internal handlers."""
        self._ui.back_button.clicked.connect(self.back_requested.emit)
        self._ui.draw_freehand_drag_type_button.clicked.connect(self._on_draw_freehand_drag)
        self._ui.draw_rect_drag_type_button.clicked.connect(self._on_draw_rect_drag)
        self._ui.draw_pts_type_button.clicked.connect(self._on_draw_pts)
        self._ui.draw_fan_type_button.clicked.connect(self._on_draw_fan)
        self._ui.back_from_drag_button.clicked.connect(self._show_draw_type_selection)
        self._ui.back_from_pts_button.clicked.connect(self._show_draw_type_selection)
        self._ui.save_drag_button.clicked.connect(self._show_save_menu)
        self._ui.save_pts_button.clicked.connect(self._show_save_menu)
        self._ui.choose_save_folder_button.clicked.connect(self._select_dest_folder)
        self._ui.clear_save_folder_button.clicked.connect(self._ui.save_folder_input.clear)
        self._ui.save_roi_button.clicked.connect(self._on_export_roi)
        self._ui.back_from_save_button.clicked.connect(self._show_draw_type_selection)
        
        # Connect brightness slider
        self._brightness_slider.valueChanged.connect(self._on_brightness_changed)

        # Connect fan ROI sliders once (not per mode-entry, same convention as brightness/
        # transparency above) -- they're only visible/interactive in fan mode, so this is safe.
        self._ui.fan_top_slider.valueChanged.connect(self._update_fan)
        self._ui.fan_bottom_slider.valueChanged.connect(self._update_fan)
        self._ui.fan_left_slider.valueChanged.connect(self._update_fan)
        self._ui.fan_right_slider.valueChanged.connect(self._update_fan)

        # Connect DICOM overlay controls
        self._dicom_overlay_checkbox.toggled.connect(self._on_overlay_toggled)
        self._transparency_slider.valueChanged.connect(self._on_transparency_changed)
        self._load_dicom_button.clicked.connect(self._on_load_dicom_clicked)

    def _on_brightness_changed(self, value: int) -> None:
        """Handle brightness slider change."""
        self._brightness_value = value
        if self._brightness_value_label:
            self._brightness_value_label.setText(str(value))
        
        # Refresh the entire image display pipeline
        self._update_overlay_display()

    def _on_overlay_toggled(self, checked: bool) -> None:
        """Handle DICOM overlay checkbox toggle."""
        self._overlay_enabled = checked
        
        # Enable/disable transparency slider based on overlay state
        if self._transparency_slider:
            self._transparency_slider.setEnabled(checked)
        
        # Update display with new overlay state
        self._update_overlay_display()

    def _on_transparency_changed(self, value: int) -> None:
        """Handle transparency slider change."""
        self._transparency_value = value
        if self._transparency_value_label:
            self._transparency_value_label.setText(str(value))
        
        # Update display if overlay is enabled
        if self._overlay_enabled:
            self._update_overlay_display()
    
    def _on_load_dicom_clicked(self) -> None:
        """Handle Load DICOM button click."""
        # Open file dialog to select DICOM file
        dicom_file, _ = QFileDialog.getOpenFileName(
            self,
            "Select DICOM File",
            "",
            "DICOM Files (*.dcm *.dicom *.DICOM);;All Files (*)"
        )
        
        if dicom_file:
            # Show loading text
            self.show_loading()
            QApplication.processEvents()
            
            success = self._parent_controller.load_dicom_file(dicom_file)
            
            # Hide loading text
            self.hide_loading()
            
            if success:
                # Successfully loaded - update UI
                if self._load_dicom_button:
                    self._load_dicom_button.hide()
                if self._dicom_overlay_checkbox:
                    self._dicom_overlay_checkbox.show()
                    self._dicom_overlay_checkbox.setChecked(False)
                if self._transparency_slider:
                    self._transparency_slider.show()
                    self._transparency_slider.setValue(50)
                    self._transparency_slider.setEnabled(False)
                if self._transparency_label:
                    self._transparency_label.show()
                if self._transparency_value_label:
                    self._transparency_value_label.show()
                    self._transparency_value_label.setText("50")
                
                # Update display to refresh overlay visibility state
                self._update_overlay_display()
            else:
                # Failed to load - show error message
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.warning(
                    self,
                    "DICOM Load Error",
                    "Failed to load the selected DICOM file. Please check the file format and try again."
                )

    def _apply_brightness_adjustment(self, image: np.ndarray) -> np.ndarray:
        """
        Apply brightness adjustment to an image using a gamma/power function.
        
        Args:
            image: Input image (0-255 uint8)
            
        Returns:
            Adjusted image (0-255 uint8)
        """
        if image is None:
            return None
            
        # Map brightness slider (0-100) to gamma value
        # 50 is the identity (no change)
        # Higher than 50 increases brightness (lower gamma)
        # Lower than 50 decreases brightness (higher gamma)
        # Range: ~0.1 to ~10.0
        exponent = 10.0 ** ((50 - self._brightness_value) / 50.0) 
        
        # Normalize to 0-1 range for power operation
        normalized_im = image.astype(np.float32) / 255.0
        
        # Apply power function: I_out = I_in^exponent
        adjusted_im = np.power(normalized_im, exponent)
        
        # Scale back to 0-255 range and clip
        adjusted_im = np.clip(adjusted_im * 255.0, 0, 255).astype(np.uint8)
        return adjusted_im

    def _update_display(self) -> None:
        """Update the image display with current brightness."""
        if hasattr(self, '_ax') and self._ax:
            # Clear the axes and replot with consistent dynamic range
            self._ax.clear()
            self._plot_im_on_ax(self._ax)
            
            # Redraw ROI if it exists
            self._redraw_roi()
            
            if self._matplotlib_canvas:
                self._matplotlib_canvas.draw()

    def _redraw_roi(self) -> None:
        """Redraw the current ROI on the axes."""
        if not hasattr(self, '_current_roi_coords') or not self._current_roi_coords:
            return
            
        # Draw points
        if len(self._current_roi_coords) > 0:
            x, y = zip(*self._current_roi_coords)
            self._ax.scatter(x, y, color='red', marker='o', s=0.5, zorder=10)
            
            # Draw ROI based on drawing mode
            if self._current_drawing_mode == 'points':
                # Draw spline for points mode
                if len(self._current_roi_coords) > 1 and hasattr(self, '_current_roi_border') and self._current_roi_border:
                    border_x, border_y = zip(*self._current_roi_border)
                    self._ax.plot(border_x, border_y, color='cyan', linewidth=0.75)
            elif self._current_drawing_mode == 'rectangle':
                # Draw rectangle
                if len(self._current_roi_coords) == 2:
                    x0, y0 = self._current_roi_coords[0]
                    x1, y1 = self._current_roi_coords[1]
                    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='red')
                    rect.set_edgecolor('cyan')
                    self._ax.add_patch(rect)
            elif self._current_drawing_mode == 'freehand':
                # Draw freehand path
                if len(self._current_roi_coords) > 1 and hasattr(self, '_current_roi_border') and self._current_roi_border:
                    border_x, border_y = zip(*self._current_roi_border)
                    self._ax.plot(border_x, border_y, color='cyan')
            elif self._current_drawing_mode == 'fan':
                # Draw fan (sector) boundary -- same border-polygon convention as freehand
                if hasattr(self, '_current_roi_border') and self._current_roi_border:
                    border_x, border_y = zip(*self._current_roi_border)
                    self._ax.plot(border_x, border_y, color='cyan', linewidth=1.5)

    def _display_image_for_roi(self) -> None:
        """Display image for ROI drawing."""
        if not self._matplotlib_canvas:
            return
        
        try:
            # Get B-mode image data for display
            fig = self._matplotlib_canvas.figure
            fig.clear()
            self._ax = fig.add_subplot(111)
            self._ax.set_position([0, 0, 1, 1])

            im = self._image_data.sc_bmode if self._image_data.sc_bmode is not None else self._image_data.bmode
            if im.ndim == 2:
                self._original_displayed_im = im.copy()
                self._original_bmode_im = im.copy()  # Store original B-mode for overlay
            else:
                if self._frame < 0 or self._frame >= im.shape[0]:
                    raise ValueError(f"Frame {self._frame} is out of bounds for image with {im.shape[0]} frames")
                self._original_displayed_im = im[self._frame].copy()
                self._original_bmode_im = im[self._frame].copy()  # Store original B-mode for overlay

            # Apply DICOM overlay first (if enabled)
            if self._overlay_enabled:
                blended_im = self._apply_dicom_overlay(self._original_bmode_im.copy())
            else:
                blended_im = self._original_bmode_im.copy()

            # Apply brightness adjustment on top
            self._displayed_im = self._apply_brightness_adjustment(blended_im)

            self._plot_im_on_ax(self._ax)
            self._matplotlib_canvas.draw()
            
        except Exception as e:
            self.show_error(f"Error displaying image: {e}")

    def _plot_im_on_ax(self, ax) -> None:
        """Plot the image on the given axes."""
        if self._image_data.sc_bmode is not None:
            width = self._displayed_im.shape[1]*self._image_data.sc_lateral_res
            height = self._displayed_im.shape[0]*self._image_data.sc_axial_res
        else:
            width = self._displayed_im.shape[1]*self._image_data.lateral_res
            height = self._displayed_im.shape[0]*self._image_data.axial_res
        aspect = width/height
        im = ax.imshow(self._displayed_im, cmap="gray", vmin=0, vmax=255)
        extent = im.get_extent()
        ax.set_aspect(abs((extent[1]-extent[0])/(extent[3]-extent[2]))/aspect)
        ax.axis("off")
        


    def _on_export_roi(self) -> None:
        """Handle export ROI button click."""
        if self._current_roi_border == []:
            self.show_error("No ROI drawn to export")
            return
        save_folder = Path(self._ui.save_folder_input.text().strip())
        save_folder.mkdir(parents=True, exist_ok=True)
        dest_path = save_folder / (self._ui.save_name_input.text().strip() + ".pkl")
    
        x_spline, y_spline = zip(*self._current_roi_border)
        
        dict_to_save = {
            "Spline X": x_spline,
            "Spline Y": y_spline,
            "Scan Name": self._image_data.scan_name,
            "Phantom Name": self._image_data.phantom_name,
            "Frame": self._frame,
            # the ROI in RF indices (outline + mask), fixed at save time so it does not move if the scan
            # conversion changes; pkl_roi uses these ahead of Spline X / Y
            **rf_roi_keys(self._image_data, *rf_spline_from_sc(self._image_data, x_spline, y_spline)),
        }

        with open(dest_path, 'wb') as f:
            pickle.dump(dict_to_save, f)
        save_roi_mat(dest_path, dict_to_save)   # <name>.mat for MATLAB (ROI struct, 1-based indices)

        self.seg_file_selected.emit({
            'seg_path': str(dest_path),
            'seg_loader_kwargs': {}
        })


    def _on_draw_pts(self) -> None:
        """Handle freehand points drawing button click."""
        self._show_draw_pts()
        self._current_roi_coords = []; self._current_roi_border = []
        self._drawing = True
        self._current_drawing_mode = 'points'
        self._update_drawing_status()

        def draw_cur_roi():
            self._ax.clear()
            self._plot_im_on_ax(self._ax)
            if len(self._current_roi_coords):
                x, y = zip(*self._current_roi_coords)

                if len(x) > 1:
                    x_interp, y_interp = self._calculate_spline(x, y)
                    self._ax.plot(x_interp, y_interp, color='cyan', linewidth=0.75)
                    self._current_roi_border = list(zip(x_interp, y_interp))
                else:
                    self._current_roi_border = []
                self._ax.scatter(x, y, color='red', marker='o', s=0.5, zorder=10)

            self._matplotlib_canvas.draw()

        def close_roi():
            if self._drawing and len(self._current_roi_coords) > 1:
                self._ax.clear()
                self._plot_im_on_ax(self._ax)
                self._current_roi_coords.append(self._current_roi_coords[0])  # Close the path
                x, y = zip(*self._current_roi_coords)
                x_interp, y_interp = self._calculate_spline(x, y)
                self._current_roi_border = list(zip(x_interp, y_interp))
                self._ax.plot(x_interp, y_interp, color='cyan', linewidth=0.75)
                self._matplotlib_canvas.draw()
                self._drawing = False
        
        def clear_roi():
            self._current_roi_coords = []
            self._drawing = True
            draw_cur_roi()

        def undo_last_pt():
            if self._drawing and len(self._current_roi_coords):
                self._current_roi_coords.pop()
            if self._drawing:
                draw_cur_roi()

        def on_press(event):
            if self._drawing and event.inaxes == self._ax:
                # Check for duplicate points to prevent overshooting
                if not self._check_point_distance(event.xdata, event.ydata):
                    return
                
                self._current_roi_coords.append((event.xdata, event.ydata))
                draw_cur_roi()

        def on_motion(event):
            """Handle mouse motion to show distance feedback."""
            if self._drawing and event.inaxes == self._ax and len(self._current_roi_coords) > 0:
                # Check if mouse is too close to last point
                if not self._check_point_distance(event.xdata, event.ydata):
                    # Change cursor or add visual feedback
                    self._ax.figure.canvas.setCursor(Qt.CursorShape.ForbiddenCursor)
                else:
                    self._ax.figure.canvas.setCursor(Qt.CursorShape.CrossCursor)

        def on_key_press(event):
            """Handle keyboard shortcuts for distance adjustment."""
            if self._drawing and self._current_drawing_mode == 'points':
                if event.key == '+':
                    self.adjust_min_point_distance(1.0)
                elif event.key == '-':
                    self.adjust_min_point_distance(-1.0)
                elif event.key == '=':  # Reset to default
                    self.set_min_point_distance(5.0)

        self._ui.undo_last_pt_button.clicked.connect(undo_last_pt)
        self._ui.clear_roi_button.clicked.connect(clear_roi)
        self._ui.close_roi_button.clicked.connect(close_roi)
        self._cid_press = self._ax.figure.canvas.mpl_connect('button_press_event', on_press)
        self._cid_motion = self._ax.figure.canvas.mpl_connect('motion_notify_event', on_motion)
        self._cid_key = self._ax.figure.canvas.mpl_connect('key_press_event', on_key_press)

    def _on_draw_rect_drag(self) -> None:
        """Handle rectangle drag drawing button click."""
        self._show_draw_rect_drag()
        self._current_roi_coords = []
        self._drawing = False
        self._current_drawing_mode = 'rectangle'

        def on_press(event):
            if event.inaxes == self._ax:
                self._drawing = True
                self._current_roi_coords = [(event.xdata, event.ydata)]
        def on_motion(event):
            if self._drawing and event.inaxes == self._ax:
                if len(self._current_roi_coords) == 2:
                    self._current_roi_coords[1] = (event.xdata, event.ydata)
                else:
                    self._current_roi_coords.append((event.xdata, event.ydata))
                # Draw the rectangle as user drags
                self._ax.clear()
                self._plot_im_on_ax(self._ax)

                if len(self._current_roi_coords) > 1:
                    x0, y0 = self._current_roi_coords[0]
                    x1, y1 = event.xdata, event.ydata
                    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='red')
                    rect.set_edgecolor('cyan')
                    self._ax.add_patch(rect)

                    x0, x1 = sorted([int(x0), int(x1)])
                    y0, y1 = sorted([int(y0), int(y1)])
                    points_plotted_x = (
                        list(range(x0, x1 + 1))
                        + list(np.ones(y1 - y0 + 1).astype(int) * (x1))
                        + list(range(x1, x0 - 1, -1))
                        + list(np.ones(y1 - y0 + 1).astype(int) * x0)
                    )
                    points_plotted_y = (
                        list(np.ones(x1 - x0 + 1).astype(int) * y0)
                        + list(range(y0, y1 + 1))
                        + list(np.ones(x1 - x0 + 1).astype(int) * (y1))
                        + list(range(y1, y0 - 1, -1))
                    )
                    self._current_roi_border = list(zip(points_plotted_x, points_plotted_y))

                self._matplotlib_canvas.draw()

        def on_release(event):
            self._drawing = False
            if len(self._current_roi_coords) == 2:
                x0, y0 = self._current_roi_coords[0]
                x1, y1 = self._current_roi_coords[1]
                self._current_roi_coords = [(x0, y0), (x1, y1)]

                self._ax.clear()
                self._plot_im_on_ax(self._ax)
                rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='red')
                rect.set_edgecolor('cyan')
                self._ax.add_patch(rect)
                self._matplotlib_canvas.draw()

                x0, x1 = sorted([int(x0), int(x1)])
                y0, y1 = sorted([int(y0), int(y1)])
                points_plotted_x = (
                    list(range(x0, x1 + 1))
                    + list(np.ones(y1 - y0 + 1).astype(int) * (x1))
                    + list(range(x1, x0 - 1, -1))
                    + list(np.ones(y1 - y0 + 1).astype(int) * x0)
                )
                points_plotted_y = (
                    list(np.ones(x1 - x0 + 1).astype(int) * y0)
                    + list(range(y0, y1 + 1))
                    + list(np.ones(x1 - x0 + 1).astype(int) * (y1))
                    + list(range(y1, y0 - 1, -1))
                )
                self._current_roi_border = list(zip(points_plotted_x, points_plotted_y))
        
        self._cid_press = self._ax.figure.canvas.mpl_connect('button_press_event', on_press)
        self._cid_motion = self._ax.figure.canvas.mpl_connect('motion_notify_event', on_motion)
        self._cid_release = self._ax.figure.canvas.mpl_connect('button_release_event', on_release)

    def _on_draw_freehand_drag(self) -> None:
        """Handle freehand drag drawing button click."""
        self._show_draw_freehand_drag()
        self._current_roi_coords = []
        self._current_roi_border = []
        self._drawing = False
        self._current_drawing_mode = 'freehand'

        def on_press(event):
            if event.inaxes == self._ax:
                self._drawing = True
                self._current_roi_coords = [(event.xdata, event.ydata)]

        def on_motion(event):
            if self._drawing and event.inaxes == self._ax:
                self._current_roi_coords.append((event.xdata, event.ydata))
                # Draw the path as user draws
                self._ax.clear()
                self._plot_im_on_ax(self._ax)

                # Draw the current path
                if len(self._current_roi_coords) > 1:
                    x, y = zip(*self._current_roi_coords)
                    self._current_roi_border = list(zip(x, y))
                    self._ax.plot(x, y, color='cyan')

                self._matplotlib_canvas.draw()

        def on_release(event):
            self._drawing = False
            self._current_roi_coords.append(self._current_roi_coords[0])  # Close the path
            self._ax.clear()
            self._plot_im_on_ax(self._ax)
            x, y = zip(*self._current_roi_coords)
            self._current_roi_coords = list(zip(x, y))
            plot = self._ax.plot(x, y, color='cyan')
            line = plot[0]
            xdata = line.get_xdata()
            ydata = line.get_ydata()
            self._current_roi_border = list(zip(xdata, ydata))
            self._matplotlib_canvas.draw()

        self._cid_press = self._ax.figure.canvas.mpl_connect('button_press_event', on_press)
        self._cid_motion = self._ax.figure.canvas.mpl_connect('motion_notify_event', on_motion)
        self._cid_release = self._ax.figure.canvas.mpl_connect('button_release_event', on_release)

    def _compute_fan_sector_mask(self) -> np.ndarray:
        """
        Boolean mask over the scan-converted display: True inside the imaged sector.
        """
        xmap = self._image_data.xmap
        ones = np.ones((self._fan_n_samples, self._fan_n_beams), dtype=np.float32)
        sc_ones = scanConvert(ones, self._image_data.width, self._image_data.tilt,
                              self._image_data.start_depth, self._image_data.end_depth,
                              desiredHeight=xmap.shape[0])[0].scArr
        if sc_ones.shape != xmap.shape:
            print(f"[QuantUS] Warning: sector mask shape {sc_ones.shape} != xmap shape {xmap.shape}; "
                  "using approximate mask")
            return (xmap != 0) | (self._image_data.ymap != 0)
        return sc_ones > 0

    def _on_draw_fan(self) -> None:
        """Handle fan (sector) ROI drawing button click.

        A fan is bounded by a depth range (top/bottom sliders) and an angular/beam range
        (left/right sliders) -- an exact rectangle in raw (sample, beam) space. Because of
        that, the mask this produces downstream (via the same xmap/ymap inverse-mapping
        pkl_roi.py already uses for every ROI shape) is always a clean rectangle in raw
        space, unlike an arbitrary polygon drawn on the fan display, which maps to an
        irregular region that rarely aligns with the rectangular analysis windows.

        Sliders set the fan's size (depth span, angular span); clicking on the image
        recenters it on the clicked point without changing its size.
        """
        self._show_draw_fan()
        self._current_drawing_mode = 'fan'
        self._drawing = False

        rf_shape = self._image_data.rf_data.shape
        if self._image_data.rf_data.ndim == 3:
            self._fan_n_samples, self._fan_n_beams = rf_shape[1], rf_shape[2]
        else:
            self._fan_n_samples, self._fan_n_beams = rf_shape[0], rf_shape[1]

        self._fan_sector_mask = self._compute_fan_sector_mask()
        self._update_fan()

        def on_press(event):
            if event.inaxes != self._ax or self._fan_beam_bounds is None or event.xdata is None:
                return
            xmap = self._image_data.xmap
            ymap = self._image_data.ymap
            y_idx = int(np.clip(round(event.ydata), 0, xmap.shape[0] - 1))
            x_idx = int(np.clip(round(event.xdata), 0, xmap.shape[1] - 1))
            if not self._fan_sector_mask[y_idx, x_idx]:
                return
            beam = int(xmap[y_idx, x_idx])
            sample = int(ymap[y_idx, x_idx])

            beam_min, beam_max = self._fan_beam_bounds
            sample_min, sample_max = self._fan_sample_bounds
            beam_span = beam_max - beam_min
            sample_span = sample_max - sample_min

            new_beam_min = int(np.clip(beam - beam_span // 2, 0, max(0, self._fan_n_beams - 1 - beam_span)))
            new_sample_min = int(np.clip(sample - sample_span // 2, 0, max(0, self._fan_n_samples - 1 - sample_span)))
            self._fan_beam_bounds = (new_beam_min, new_beam_min + beam_span)
            self._fan_sample_bounds = (new_sample_min, new_sample_min + sample_span)
            self._draw_fan_from_bounds()

        self._cid_press = self._ax.figure.canvas.mpl_connect('button_press_event', on_press)

    def _update_fan(self) -> None:
        """Recompute the fan ROI's raw-space bounds from the current slider values (resizing
        it) and redraw. Connected to all four fan sliders' valueChanged signals.
        """
        if self._current_drawing_mode != 'fan' or not hasattr(self, '_ax') or self._ax is None:
            return
        if self._image_data.sc_bmode is None:
            return

        n_samples, n_beams = self._fan_n_samples, self._fan_n_beams

        top_frac = self._ui.fan_top_slider.value() / 1000.0
        bottom_frac = self._ui.fan_bottom_slider.value() / 1000.0
        left_frac = self._ui.fan_left_slider.value() / 1000.0
        right_frac = self._ui.fan_right_slider.value() / 1000.0

        sample_min = int(round(min(top_frac, bottom_frac) * (n_samples - 1)))
        sample_max = int(round(max(top_frac, bottom_frac) * (n_samples - 1)))
        beam_min = int(round(min(left_frac, right_frac) * (n_beams - 1)))
        beam_max = int(round(max(left_frac, right_frac) * (n_beams - 1)))

        self._fan_sample_bounds = (sample_min, sample_max)
        self._fan_beam_bounds = (beam_min, beam_max)

        self._ui.fan_top_value_label.setText(f"{sample_min * self._image_data.axial_res:.1f} mm")
        self._ui.fan_bottom_value_label.setText(f"{sample_max * self._image_data.axial_res:.1f} mm")
        self._ui.fan_left_value_label.setText(f"A-line {beam_min}")
        self._ui.fan_right_value_label.setText(f"A-line {beam_max}")

        self._draw_fan_from_bounds()

    def _draw_fan_from_bounds(self) -> None:
        """Build the fan's display-space outline from the current raw-index bounds via the
        image's xmap/ymap (display pixel -> raw beam/sample), and redraw it.

        Reusing xmap/ymap here -- the same arrays pkl_roi.py uses to invert a drawn ROI back
        to raw space -- guarantees the fan drawn on screen matches the raw-space rectangle
        exactly, instead of re-deriving the sector geometry a second, possibly inconsistent,
        way.
        """
        beam_min, beam_max = self._fan_beam_bounds
        sample_min, sample_max = self._fan_sample_bounds

        xmap = self._image_data.xmap
        ymap = self._image_data.ymap
        membership = (self._fan_sector_mask &
                      (xmap >= beam_min) & (xmap <= beam_max) &
                      (ymap >= sample_min) & (ymap <= sample_max)).astype(np.uint8)

        contours, _ = cv2.findContours(membership, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self._current_roi_border = []
            self._current_roi_coords = []
        else:
            largest = max(contours, key=cv2.contourArea)
            points = [(float(p[0][0]), float(p[0][1])) for p in largest]
            if points and points[0] != points[-1]:
                points.append(points[0])  # close the loop
            self._current_roi_border = points
            self._current_roi_coords = points

        self._ax.clear()
        self._plot_im_on_ax(self._ax)
        self._redraw_roi()
        self._matplotlib_canvas.draw()

    def _select_dest_folder(self) -> None:
        """
        Helper method for folder selection dialogs.

        Args:
            path_input: QLineEdit widget to update with selected folder path
        """
        # Check if folder path is manually typed and exists
        if os.path.isdir(self._ui.save_folder_input.text()):
            return

        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Folder"
        )

        if folder:
            self._ui.save_folder_input.setText(folder)

    def _hide_save_menu(self) -> None:
        """Hide the save menu."""
        for obj_name in self._save_seg_menu_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.hide()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")
    
    def _show_save_menu(self) -> None:
        """Show the save menu."""
        self._hide_draw_freehand_drag()
        self._hide_draw_rect_drag()
        self._hide_draw_pts()
        self._hide_draw_fan()
        self._hide_draw_type_selection()
        self._hide_dicom_controls()

        try:
            self._ax.figure.canvas.mpl_disconnect(self._cid_press)
        except Exception:
            pass
        try:
            self._ax.figure.canvas.mpl_disconnect(self._cid_motion)
        except Exception:
            pass
        try:
            self._ax.figure.canvas.mpl_disconnect(self._cid_release)
        except Exception:
            pass
        try:
            self._ax.figure.canvas.mpl_disconnect(self._cid_key)
        except Exception:
            pass
        try:
            self._ax.figure.canvas.mpl_disconnect(self._cid_key)
        except Exception:
            pass


        for obj_name in self._save_seg_menu_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.show()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _hide_draw_type_selection(self) -> None:
        """Hide the draw type selection layout."""
        for obj_name in self._draw_types_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.hide()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _hide_dicom_controls(self) -> None:
        """Hide the DICOM controls."""
        for obj_name in self._dicom_menu_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.hide()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _show_draw_type_selection(self) -> None:
        """Show the draw type selection layout."""
        # Remove the current ROI
        self._current_roi_coords = []
        self._current_drawing_mode = None
        self._update_drawing_status()
        self._ax.clear()
        self._plot_im_on_ax(self._ax)
        try:
            self._ax.figure.canvas.mpl_disconnect(self._cid_press)
        except Exception:
            pass
        try:
            self._ax.figure.canvas.mpl_disconnect(self._cid_motion)
        except Exception:
            pass
        try:
            self._ax.figure.canvas.mpl_disconnect(self._cid_release)
        except Exception:
            pass
        try:
            while True:
                self._ui.undo_last_pt_button.clicked.disconnect()
        except Exception:
            pass
        try:
            while True:
                self._ui.clear_roi_button.clicked.disconnect()
        except Exception:
            pass
        try:
            while True:
                self._ui.close_roi_button.clicked.disconnect()
        except Exception:
            pass
        self._matplotlib_canvas.draw()

        self._hide_save_menu()
        self._hide_draw_freehand_drag()
        self._hide_draw_rect_drag()
        self._hide_draw_pts()
        self._hide_draw_fan()
        self._setup_dicom_overlay_control()

        for obj_name in self._draw_types_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.show()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _hide_draw_freehand_drag(self) -> None:
        """Hide the freehand drag drawing layout."""
        for obj_name in self._draw_freehand_drag_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.hide()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _show_draw_freehand_drag(self) -> None:
        """Show the freehand drag drawing layout."""
        self._hide_draw_type_selection()
        self._hide_draw_pts()
        self._hide_draw_rect_drag()
        self._hide_draw_fan()

        for obj_name in self._draw_freehand_drag_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.show()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _hide_draw_rect_drag(self) -> None:
        """Hide the rectangle drag drawing layout."""
        for obj_name in self._draw_rect_drag_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.hide()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _show_draw_rect_drag(self) -> None:
        """Show the rectangle drag drawing layout."""
        self._hide_draw_type_selection()
        self._hide_draw_freehand_drag()
        self._hide_draw_pts()
        self._hide_draw_fan()

        for obj_name in self._draw_rect_drag_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.show()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")
        
    def _hide_draw_pts(self) -> None:
        """Hide the point selection drawing layout."""
        for obj_name in self._draw_pts_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.hide()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _show_draw_pts(self) -> None:
        """Show the point selection drawing layout."""
        self._hide_draw_type_selection()
        self._hide_draw_freehand_drag()
        self._hide_draw_rect_drag()
        self._hide_draw_fan()

        for obj_name in self._draw_pts_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.show()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _hide_draw_fan(self) -> None:
        """Hide the fan (sector) ROI drawing layout."""
        for obj_name in self._draw_fan_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.hide()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _show_draw_fan(self) -> None:
        """Show the fan (sector) ROI drawing layout."""
        self._hide_draw_type_selection()
        self._hide_draw_freehand_drag()
        self._hide_draw_rect_drag()
        self._hide_draw_pts()

        for obj_name in self._draw_fan_objects:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.show()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _hide_roi_dims(self) -> None:
        """Hide the ROI dimensions display."""
        for obj_name in self._roi_dims_objs:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.hide()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")

    def _show_roi_dims(self, width: float, height: float) -> None:
        """Show the ROI dimensions display."""
        for obj_name in self._roi_dims_objs:
            widget = getattr(self._ui, obj_name, None)
            if widget:
                widget.show()
            else:
                print(f"Warning: Widget '{obj_name}' not found in UI")
        
        # Update the dimension values
        self._ui.physical_roi_height_val.setText(f"{height:.2f} mm")
        self._ui.physical_roi_width_val.setText(f"{width:.2f} mm")

    def _show_image_dims(self) -> None:
        """Set the dimensions of the image for display.
        """
        if self._image_data.sc_bmode is None:
            im = self._image_data.bmode
            axial_res = self._image_data.axial_res          # mm/px
            lateral_res = self._image_data.lateral_res      # mm/px
        else:
            im = self._image_data.sc_bmode
            axial_res = self._image_data.sc_axial_res       # mm/px
            lateral_res = self._image_data.sc_lateral_res   # mm/px
        
        width_px = im.shape[1] if im.ndim == 2 else im.shape[2]
        height_px = im.shape[0] if im.ndim == 2 else im.shape[1]
        width_cm = lateral_res * width_px / 10
        height_cm = axial_res * height_px / 10

        self._ui.physical_width_val.setText(f"{width_cm:.2f} cm")
        self._ui.physical_depth_val.setText(f"{height_cm:.2f} cm")
        self._ui.pixel_width_val.setText(f"{width_px} px")
        self._ui.pixel_depth_val.setText(f"{height_px} px")
