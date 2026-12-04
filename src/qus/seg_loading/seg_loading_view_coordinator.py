"""
Segmentation Loading View Coordinator for MVC architecture

This coordinator manages the workflow between segmentation type selection, file selection,
ROI drawing, and preview widgets, providing a unified interface for the controller.
It manages widgets that are designed to be embedded in the main application widget stack.
"""

from typing import Any, Optional
from PyQt6.QtWidgets import QWidget, QStackedWidget
from PyQt6.QtCore import pyqtSignal

from src.qus.mvc.base_view import BaseViewMixin
from .views.seg_type_selection_widget import SegTypeSelectionWidget
from .views.seg_file_selection_widget import SegFileSelectionWidget
from .views.roi_drawing_widget import RoiDrawingWidget
from .views.voi_drawing_widget import VoiDrawingWidget
from .views.roi_preview_widget import RoiPreviewWidget
from .views.voi_preview_widget import VoiPreviewWidget
from .views.frame_selection_widget import FrameSelectionWidget
from engines.qus.quantus.data_objs import UltrasoundRfImage, BmodeSeg


class SegLoadingViewCoordinator(QStackedWidget):
    """
    Coordinator for segmentation loading widgets.
    
    Manages the workflow between segmentation type selection, file selection,
    ROI drawing, and preview widgets using a QStackedWidget. This allows 
    embedding in the main application widget stack for a seamless navigation experience.
    """
    
    # ============================================================================
    # SIGNALS - Communication with controller
    # ============================================================================
    
    user_action = pyqtSignal(str, object)  # action_name, action_data
    back_requested = pyqtSignal()
    close_requested = pyqtSignal()

    # ============================================================================
    # INITIALIZATION
    # ============================================================================
    
    
    def __init__(self, image_data: UltrasoundRfImage, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._image_data = image_data
        self.controller = None 
        
        # Widget instances
        self._seg_type_widget: Optional[SegTypeSelectionWidget] = None
        self._seg_file_widget: Optional[SegFileSelectionWidget] = None
        self._frame_selection_widget: Optional[FrameSelectionWidget] = None
        self._roi_drawing_widget: Optional[RoiDrawingWidget] = None
        self._voi_drawing_widget: Optional[VoiDrawingWidget] = None
        self._roi_preview_widget: Optional[RoiPreviewWidget] = None
        self._guided_roi_widget = None  # Guided ROI (src.qus.seg_loading.guided_roi)
        self._auto_roi_widget = None   # Automatic ROI (the same screen in automatic mode)
        self._manual_roi_widget = None # Manual Segmentation / Load ROI for 2D images (src.qus.seg_loading.guided_roi)

        # Current state
        self._selected_seg_type: Optional[str] = None
        self._seg_data: Optional[BmodeSeg] = None
        self._frame_brightness: int = 50  # Default brightness value

        # Start with segmentation type selection, on the RF as loaded (the Manual ROI band-pass is set on Accept)
        self._clear_rf_bandpass()
        self.show_seg_type_selection()

    def _clear_rf_bandpass(self) -> None:
        """Undo a Manual ROI RF band-pass, so other segmentation methods start from the RF as loaded."""
        if getattr(self._image_data, "rf_bandpass", None) is not None:
            from engines.qus.quantus.image_loading.rf_bandpass import apply_rf_bandpass
            apply_rf_bandpass(self._image_data, None)

    # ============================================================================
    # CONTROLLER INPUT ROUTING - Route inputs from controller to appropriate widget
    # ============================================================================
    
    def set_seg_loaders(self, loader_names: list) -> None:
        """
        Set available segmentation loaders in the dropdown.
        
        Args:
            loader_names: List of formatted segmentation loader names
        """
        if self._seg_type_widget:
            self._seg_type_widget.set_seg_loaders(loader_names)

    # ============================================================================
    # GENERAL WIDGET OPERATIONS - Loading states, errors, etc.
    # ============================================================================

    def show_loading(self) -> None:
        """Show loading state in the current widget."""
        current_widget: BaseViewMixin = self.currentWidget()
        current_widget.show_loading()

    def hide_loading(self) -> None:
        """Hide loading state in the current widget."""
        current_widget: BaseViewMixin = self.currentWidget()
        current_widget.hide_loading()
    
    def show_error(self, error_message: str) -> None:
        """
        Display error message to user in the current widget.
        
        Args:
            error_message: Error message to display
        """
        current_widget: BaseViewMixin = self.currentWidget()
        current_widget.hide_loading()
        current_widget.show_error(error_message)

    def clear_error(self) -> None:
        """Clear any displayed error message in the current widget."""
        current_widget: BaseViewMixin = self.currentWidget()
        current_widget.clear_error()

    # ============================================================================
    # WIDGET NAVIGATION MANAGEMENT - Control workflow between widgets
    # ============================================================================
    
    def reset_to_seg_type_selection(self) -> None:
        """Reset to the segmentation type selection widget."""
        # Remove other widgets if they exist
        widgets_to_remove = [
            self._seg_file_widget,
            self._frame_selection_widget,
            self._roi_drawing_widget,
            self._voi_drawing_widget,
            self._roi_preview_widget,
            self._guided_roi_widget,
            self._auto_roi_widget,
            self._manual_roi_widget,
        ]

        for widget in widgets_to_remove:
            if widget:
                if hasattr(widget, "shutdown"):
                    widget.shutdown()  # wait for running computations before deleting
                self.removeWidget(widget)
                widget.deleteLater()
        self._guided_roi_widget = None
        self._auto_roi_widget = None
        self._manual_roi_widget = None
        
        # Reset widget references
        self._seg_file_widget = None
        self._frame_selection_widget = None
        self._roi_drawing_widget = None
        self._roi_preview_widget = None
        self._voi_drawing_widget = None
        self._clear_rf_bandpass()

        # Clear state
        self._selected_seg_type = None
        self._seg_data = None
        
        # Return to seg type widget
        if self._seg_type_widget:
            self._seg_type_widget.clear_error()
            self.setCurrentWidget(self._seg_type_widget)
        else:
            raise RuntimeError("Segmentation type widget not initialized")
        
    def show_seg_type_selection(self) -> None:
        """Show the segmentation type selection widget."""
        # Create and setup segmentation type selection widget
        self._seg_type_widget = SegTypeSelectionWidget(self._image_data)
        self._seg_type_widget.setup_ui()
        self._seg_type_widget.connect_signals()

        # Connect signals to handle user actions
        self._seg_type_widget.seg_type_selected.connect(self._on_seg_type_selected)
        self._seg_type_widget.close_requested.connect(self.close_requested.emit)
        self._seg_type_widget.back_requested.connect(self.back_requested.emit)

        # Add to stack and show
        self.addWidget(self._seg_type_widget)
        self.setCurrentWidget(self._seg_type_widget)

    def show_file_selection(self, file_extensions: list) -> None:
        """
        Show the file selection widget after seg type is selected.
        
        Args:
            file_extensions: List of file extensions for the selected segmentation type
        """
        if not self._selected_seg_type:
            self.show_error("No segmentation type selected")
            return
        
        # Create file selection widget
        self._seg_file_widget = SegFileSelectionWidget(
            self._selected_seg_type, 
            self._image_data,
            file_extensions
        )
        
        # Connect signals
        self._seg_file_widget.file_selected.connect(self._on_file_selected)
        self._seg_file_widget.back_requested.connect(self.reset_to_seg_type_selection)
        self._seg_file_widget.close_requested.connect(self.close_requested.emit)
        
        # Add to stack and show
        self.addWidget(self._seg_file_widget)
        self.setCurrentWidget(self._seg_file_widget)
    
    def show_roi_drawing(self, frame=0) -> None:
        """Show the ROI drawing widget for manual ROI creation."""        
        # Create ROI drawing widget with brightness value
        self._roi_drawing_widget = RoiDrawingWidget(self._image_data, frame, self._frame_brightness)
        
        # Pass controller reference for DICOM loading via model
        if hasattr(self, 'controller') and self.controller:
            self._roi_drawing_widget._parent_controller = self.controller
        
        # Connect signals
        self._roi_drawing_widget.seg_file_selected.connect(self._on_file_selected)
        self._roi_drawing_widget.back_requested.connect(self._on_roi_draw_back)
        self._roi_drawing_widget.close_requested.connect(self.close_requested.emit)
        
        # Add to stack and show
        self.addWidget(self._roi_drawing_widget)
        self.setCurrentWidget(self._roi_drawing_widget)
        
    def show_guided_roi(self, auto: bool = False) -> None:
        """Show Guided ROI: correlation-length windows -> first-pass power check ->
        ROI drawn with a live band check (auto=True: Automatic ROI, the same screen placing the ROI
        itself). The accepted ROI is saved as a QuantUS ROI pickle and loaded like a hand-drawn ROI
        (pkl_roi) and confirmed without the preview page."""
        from src.qus.seg_loading.guided_roi.views.window_roi_widget import WindowRoiWidget

        attr = "_auto_roi_widget" if auto else "_guided_roi_widget"
        widget = getattr(self, attr)
        if widget is None:
            widget = WindowRoiWidget(self._image_data, auto=auto)
            widget.roi_accepted.connect(self._on_file_selected)
            widget.back_requested.connect(self.reset_to_seg_type_selection)
            self.addWidget(widget)
            setattr(self, attr, widget)
        self.setCurrentWidget(widget)

    def show_manual_roi(self, load: bool = False) -> None:
        """Manual Segmentation (load=False) or Load ROI (load=True) for 2D images: the B-mode with a frame bar,
        an ROI drawn by points / freehand / rectangle on all frames or per frame (src.qus.seg_loading.guided_roi). The
        accepted ROI is saved as a QuantUS ROI pickle and confirmed without the preview page."""
        from src.qus.seg_loading.guided_roi.views.manual_roi_page import ManualRoiPage

        if self._manual_roi_widget is not None:
            self.removeWidget(self._manual_roi_widget)
            self._manual_roi_widget.deleteLater()
        widget = ManualRoiPage(self._image_data, load=load)
        widget.roi_accepted.connect(self._on_file_selected)
        widget.back_requested.connect(self.reset_to_seg_type_selection)
        widget.close_requested.connect(self.close_requested.emit)
        self._manual_roi_widget = widget
        self.addWidget(widget)
        self.setCurrentWidget(widget)

    def show_voi_drawing(self) -> None:
        """Show the VOI drawing widget for manual VOI creation."""
        # Create VOI drawing widget
        self._voi_drawing_widget = VoiDrawingWidget(self._image_data)
        
        # Connect signals
        self._voi_drawing_widget.seg_file_selected.connect(self._on_file_selected)
        self._voi_drawing_widget.back_requested.connect(self._on_roi_draw_back)
        self._voi_drawing_widget.close_requested.connect(self.close_requested.emit)

        # Add to stack and show
        self.addWidget(self._voi_drawing_widget)
        self.setCurrentWidget(self._voi_drawing_widget)

    def show_frame_selection(self) -> None:
        """Show the frame selection widget for segmentation."""
        if not self._image_data:
            self.show_error("No image data available")
            return
        
        # Create frame selection widget
        self._frame_selection_widget = FrameSelectionWidget(self._image_data)
        
        # Connect signals
        self._frame_selection_widget.frame_selected.connect(self._on_frame_selected)
        self._frame_selection_widget.back_requested.connect(self.reset_to_seg_type_selection)
        self._frame_selection_widget.close_requested.connect(self.close_requested.emit)
    
        # Add to stack and show
        self.addWidget(self._frame_selection_widget)
        self.setCurrentWidget(self._frame_selection_widget)

    def show_segmentation_preview(self, seg_data: BmodeSeg) -> None:
        """Show the segmentation preview widget."""
        # Create preview widget
        self._current_seg_data = seg_data

        # Guided ROI: the ROI is already shown on the B-mode there, so skip the preview and
        # confirm straight away (Back from config returns to the Guided ROI screen)
        if self.currentWidget() is not None and self.currentWidget() in (self._guided_roi_widget,
                                                                          self._auto_roi_widget,
                                                                          self._manual_roi_widget):
            self._on_segmentation_confirmed(seg_data)
            return

        if self._image_data.spatial_dims == 2:
            self._roi_preview_widget = RoiPreviewWidget(
                seg_data,
                self._image_data
            )
        
            # Connect signals
            self._roi_preview_widget.segmentation_confirmed.connect(self._on_segmentation_confirmed)
            self._roi_preview_widget.back_requested.connect(self._on_preview_back)
            self._roi_preview_widget.close_requested.connect(self.close_requested.emit)
            
            # Add to stack and show
            self.addWidget(self._roi_preview_widget)
            self.setCurrentWidget(self._roi_preview_widget)
        elif self._image_data.spatial_dims == 3:
            self._voi_preview_widget = VoiPreviewWidget(
                seg_data,
                self._image_data
            )
            
            # Connect signals
            self._voi_preview_widget.segmentation_confirmed.connect(self._on_segmentation_confirmed)
            self._voi_preview_widget.back_requested.connect(self._on_preview_back)
            self._voi_preview_widget.close_requested.connect(self.close_requested.emit)
            
            # Add to stack and show
            self.addWidget(self._voi_preview_widget)
            self.setCurrentWidget(self._voi_preview_widget)
        else:
            raise ValueError("Unsupported spatial dimensions for preview")

    # ============================================================================
    # USER ACTION HANDLING - Process user interactions and communicate with controller
    # ============================================================================

    def _on_seg_type_selected(self, seg_type_name: str) -> None:
        """
        Handle segmentation type selection from the seg type widget.

        Args:
            seg_type_name: Selected segmentation type name
        """
        self._selected_seg_type = seg_type_name
        self._emit_user_action('seg_type_selected', seg_type_name)

    def _on_file_selected(self, file_data: dict) -> None:
        """
        Handle file selection from the file selection widget.
        
        Args:
            file_data: Dictionary with selected file path and seg type
        """
        self._emit_user_action('load_segmentation', file_data)

    def _on_frame_selected(self, frame: int, brightness: int) -> None:
        """
        Handle frame selection from the frame selection widget.
        
        Args:
            frame: Selected frame index
            brightness: Selected brightness value
        """
        self._frame_brightness = brightness  # Store brightness for ROI drawing
        self._emit_user_action('frame_selected', frame)
    
    def _on_segmentation_confirmed(self, seg_data: BmodeSeg) -> None:
        """
        Handle segmentation confirmation from the preview widget.
        
        Args:
            seg_data: Confirmed segmentation data
        """
        # Only emit the final confirmation after user has explicitly confirmed in preview
        self._emit_user_action('segmentation_confirmed', seg_data)

    def _on_preview_back(self) -> None:
        """Handle back request from preview widget."""
        # Go back to file selection or ROI drawing depending on workflow
        if self._guided_roi_widget:
            self.setCurrentWidget(self._guided_roi_widget)
        elif self._roi_drawing_widget:
            self.setCurrentWidget(self._roi_drawing_widget)
        elif self._voi_drawing_widget:
            self.setCurrentWidget(self._voi_drawing_widget)
        elif self._seg_file_widget:
            self.setCurrentWidget(self._seg_file_widget)
        else:
            raise RuntimeError("No previous widget to return to")
        
    def _on_roi_draw_back(self) -> None:
        """Handle back request from ROI drawing widget."""
        # Go back to frame selection or segmentation type selection
        if self._frame_selection_widget:
            self.setCurrentWidget(self._frame_selection_widget)
        elif self._seg_type_widget:
            self.setCurrentWidget(self._seg_type_widget)
        else:
            raise RuntimeError("No previous widget to return to")
    
    def _emit_user_action(self, action_name: str, action_data: Any) -> None:
        """
        Emit user action signal to controller.
        
        Args:
            action_name: Name of the action
            action_data: Data associated with the action
        """
        self.user_action.emit(action_name, action_data)
