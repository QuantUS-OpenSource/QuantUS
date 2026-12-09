"""
File Selection Widget for Image Loading
"""

import os
from typing import Optional
from PyQt6.QtWidgets import QWidget, QFileDialog, QTableWidgetItem, QHeaderView, QPushButton
from PyQt6.QtCore import Qt, QTimer, pyqtSignal

# Several reference-phantom files are shown in one line edit, separated by this.
PHANTOM_PATH_SEPARATOR = "; "


def split_phantom_paths(text: str) -> list:
    """Phantom line-edit text -> list of paths (one or more, separated by ';')."""
    return [p.strip().strip('"') for p in text.split(";") if p.strip().strip('"')]


from src.qus.mvc.base_view import BaseViewMixin
from src.qus.image_loading.ui.file_selection_ui import Ui_selectImage


class FileSelectionWidget(QWidget, BaseViewMixin):
    """
    Widget for selecting image and phantom files.
    
    This is the second step in the image loading process where users
    select the actual files to load after choosing the scan type.
    Designed to be used within the main application widget stack.
    """
    
    # Signals for communicating with controller
    # {'image_path': str, 'phantom_path': str | list[str], 'scan_loader_kwargs': dict}
    files_selected = pyqtSignal(dict)
    back_requested = pyqtSignal()
    close_requested = pyqtSignal()

    def __init__(self, scan_type_name: str, file_extensions: list = None, loading_options: list = None, default_vals: list = None, 
                 parent: Optional[QWidget] = None):
        QWidget.__init__(self, parent)
        self.__init_base_view__(parent)
        self._ui = Ui_selectImage()
        self._scan_type_name = scan_type_name
        self._file_extensions = file_extensions or []
        self._loading_options = loading_options or []
        self._default_vals = default_vals or []
        self._loading_widgets: list = []

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        self._ui.setupUi(self)
        
        # Configure layout for file selection only
        self.setLayout(self._ui.full_screen_layout)
        
        # Configure stretch factors for file selection
        self._ui.full_screen_layout.setStretchFactor(self._ui.side_bar_layout, 1)
        self._ui.full_screen_layout.setStretchFactor(self._ui.img_selection_layout, 6)
        
        # "Choose Folder" for the phantom: a reference folder (e.g. capture_1..capture_N
        # subfolders) is searched by the scan loader for every capture. Styled like its neighbours.
        self._choose_phantom_folder_button = QPushButton("Choose Folder", self)
        self._choose_phantom_folder_button.setMinimumSize(self._ui.choose_phantom_path_button.minimumSize())
        self._choose_phantom_folder_button.setMaximumSize(self._ui.choose_phantom_path_button.maximumSize())
        self._choose_phantom_folder_button.setStyleSheet(self._ui.choose_phantom_path_button.styleSheet())
        self._ui.choosePhantomButtonsLayout.insertWidget(1, self._choose_phantom_folder_button)

        # "Choose Folder" for the image: an image stack (every image in the folder and its subfolders, one after
        # another, an ROI drawn on each; src/qus/image_loading/image_stack). Styled like its neighbours.
        self._choose_image_folder_button = QPushButton("Choose Folder", self)
        self._choose_image_folder_button.setMinimumSize(self._ui.choose_image_path_button.minimumSize())
        self._choose_image_folder_button.setMaximumSize(self._ui.choose_image_path_button.maximumSize())
        self._choose_image_folder_button.setStyleSheet(self._ui.choose_image_path_button.styleSheet())
        self._choose_image_folder_button.setToolTip(
            "Image stack: choose a folder to draw an ROI on every image in it (and its subfolders), one after "
            "another, all with the reference below. Each ROI is saved next to its image; a log of what is done "
            "is kept in the folder, so you can stop and carry on later.")
        self._ui.chooseImageButtonsLayout.insertWidget(1, self._choose_image_folder_button)

        # Store widgets that should be disabled during loading
        self._loading_widgets = [
            self._ui.choose_image_path_button,
            self._choose_image_folder_button,
            self._ui.choose_phantom_path_button,
            self._choose_phantom_folder_button,
            self._ui.clear_image_path_button,
            self._ui.clear_phantom_path_button,
            self._ui.generate_image_button,
            self._ui.back_button
        ]
        
        # Update labels to reflect selected scan type
        self._ui.select_data_label.setText(f"Select {self._scan_type_name} Files")
        self._ui.image_path_label.setText(f"Input Path to Image file\n ({', '.join(self._file_extensions)}; "
                                          "or a folder: an ROI on every image)")
        self._ui.phantom_path_label.setText(f"Input Path(s) to Phantom file(s) or folder\n "
                                            f"({', '.join(self._file_extensions)}; "
                                            "several files or a folder of captures are averaged)")
        self._ui.phantom_path_input.setToolTip("One or more reference phantom files or folders, separated by ';'. "
                                               "A folder is searched (including subfolders) for every capture. "
                                               "Every frame of every file is averaged into the reference spectrum.")

        if len(self._loading_options):
            self._show_loading_options()
        else:
            self._hide_loading_options()

        self.hide_loading()
        self.clear_error()
        
    def _connect_signals(self) -> None:
        """Connect UI signals to internal handlers."""
        self._ui.choose_image_path_button.clicked.connect(self._on_choose_image_path)
        self._choose_image_folder_button.clicked.connect(self._on_choose_image_folder)
        self._ui.choose_phantom_path_button.clicked.connect(self._on_choose_phantom_path)
        self._choose_phantom_folder_button.clicked.connect(self._on_choose_phantom_folder)
        self._ui.clear_image_path_button.clicked.connect(self._ui.image_path_input.clear)
        self._ui.clear_phantom_path_button.clicked.connect(self._ui.phantom_path_input.clear)
        self._ui.generate_image_button.clicked.connect(self._on_generate_image)
        self._ui.back_button.clicked.connect(self._on_back_clicked)
    
    def _show_loading_options(self) -> None:
        """
        Show additional loading options if available.
        """
        if self._loading_options:
            self._ui.loading_options_table.clear()
            self._ui.loading_options_table.setRowCount(len(self._loading_options))
            self._ui.loading_options_table.setColumnCount(2)
            self._ui.loading_options_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
            self._ui.loading_options_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            self._ui.loading_options_table.setColumnWidth(0, self._ui.loading_options_table.viewport().width() * 3)
            self._ui.loading_options_table.setHorizontalHeaderLabels(["Option", "Value"])
            for row_ix, option in enumerate(self._loading_options):
                item = QTableWidgetItem(option.capitalize())
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable & ~Qt.ItemFlag.ItemIsSelectable)
                self._ui.loading_options_table.setItem(row_ix, 0, item)
                self._ui.loading_options_table.setItem(row_ix, 1, QTableWidgetItem(self._default_vals[row_ix]))

    def _hide_loading_options(self) -> None:
        """
        Hide the loading options table.
        """
        self._ui.loading_options_table.clear()
        self._ui.loading_options_table.setRowCount(0)
        self._ui.loading_options_table.setColumnCount(0)
        self._ui.loading_options_table.setHorizontalHeaderLabels([])
        self._ui.loading_options_table.hide()
        self._ui.loading_options_label.hide()
                
    def _show_loading_message(self) -> None:
        """Show the loading message after delay."""
        # Only show if we're still in loading state
        if self._is_loading:
            self._ui.loading_screen_label.show()

    def _on_choose_image_path(self) -> None:
        """Handle image file selection."""
        self._select_file_helper(self._ui.image_path_input, self._file_extensions)
        
    def _on_choose_phantom_path(self) -> None:
        """Handle phantom file selection (one or more files)."""
        self._select_file_helper(self._ui.phantom_path_input, self._file_extensions, multiple=True)

    def _on_choose_image_folder(self) -> None:
        """Pick an image stack folder: every image in it gets an ROI, one after another."""
        folder = QFileDialog.getExistingDirectory(self, "Choose image stack folder (an ROI on every image)")
        if folder:
            self._ui.image_path_input.setText(folder)

    def _on_choose_phantom_folder(self) -> None:
        """Pick a reference folder; the scan loader finds every capture inside it."""
        folder = QFileDialog.getExistingDirectory(self, "Choose reference phantom folder")
        if folder:
            self._ui.phantom_path_input.setText(folder)

    def _on_generate_image(self) -> None:
        """Handle image generation request."""
        image_path = self._ui.image_path_input.text().strip()
        phantom_paths = split_phantom_paths(self._ui.phantom_path_input.text())

        if not image_path:
            self.show_error("Please select an image file")
            return
        if not phantom_paths:
            self.show_error("Please select a phantom file")
            return
        if not os.path.exists(image_path):
            self.show_error(f"Image file does not exist: {os.path.basename(image_path)}")
            return
        for phantom_path in phantom_paths:
            if not os.path.exists(phantom_path):
                self.show_error(f"Phantom file does not exist: {os.path.basename(phantom_path)}")
                return
        stack = None
        if os.path.isdir(image_path):                 # image stack: every image in the folder
            stack = self._build_stack(image_path, phantom_paths)
            if stack is None:
                return
        elif not image_path.endswith(tuple(self._file_extensions)):
            self.show_error(f"Image file must have one of the following extensions: {', '.join(self._file_extensions)}")
            return
        for phantom_path in phantom_paths:
            if not os.path.isdir(phantom_path) and not phantom_path.endswith(tuple(self._file_extensions)):
                self.show_error(f"Phantom file {os.path.basename(phantom_path)} must have one of the following "
                                f"extensions: {', '.join(self._file_extensions)}")
                return
        if len(set(os.path.normcase(os.path.abspath(p)) for p in phantom_paths)) < len(phantom_paths):
            self.show_error("The same phantom file is selected more than once")
            return

        self.clear_error()
        
        # Collect scan_loader_kwargs from loading options table
        scan_loader_kwargs = {}
        if self._loading_options:
            table = self._ui.loading_options_table
            for option, row in zip(self._loading_options, range(table.rowCount())):
                value_item = table.item(row, 1)
                if value_item is not None and (inputted_text := value_item.text().strip()) != "":
                    inputted_text = inputted_text if inputted_text != "false" else "False"
                    inputted_text = inputted_text if inputted_text != "true" else "True"
                    try:
                        value = eval(inputted_text)
                    except NameError:
                        value = inputted_text
                    except Exception as e:
                        raise RuntimeError(f"Error evaluating loading option '{option}': {e}")
                    
                    scan_loader_kwargs[option] = value
        
        phantom = phantom_paths[0] if len(phantom_paths) == 1 else phantom_paths
        if stack is not None:
            from src.qus.image_loading.image_stack.stack_bar import resolve_reference
            stack.scan_loader_kwargs = dict(scan_loader_kwargs)
            # every image to do without a matching reference first (choose one or skip it), so the spectra of the
            # whole stack can be computed in one go before any ROI is drawn
            for i, e in enumerate(stack.entries):
                if e.status == "pending" and stack.needs_reference(i):
                    if resolve_reference(self, stack, i) == "cancel":
                        return
            self._precompute_stack_spectra(stack)
            start = stack.first_unfinished(stack.index)
            if start is None:
                self.show_error("Every image of the stack is done or skipped.")
                return
            stack.index = start
            # the first image not done yet (carries on a pass); no matching reference: choose one or skip it
            while True:
                answer = resolve_reference(self, stack, stack.index)
                if answer == "ok":
                    break
                if answer == "cancel":
                    return
                nxt = stack.first_unfinished(stack.index + 1)
                if nxt is None:
                    self.show_error("Every image of the stack is done or skipped.")
                    return
                stack.index = nxt
            image_path = str(stack.current.path)
            phantom = stack.reference_for()
        self.files_selected.emit({
            'image_path': image_path,
            'phantom_path': phantom,
            'scan_loader_kwargs': scan_loader_kwargs,
            'image_stack': stack,                       # None for one image
        })
        
    def _precompute_stack_spectra(self, stack) -> None:
        """Power spectra (correlation lengths, window, power check of every frame, vessel guide) of every image to
        do, before any ROI is drawn, with one progress bar. Cancel: the rest are computed when they are reached."""
        from PyQt6.QtCore import QEventLoop
        from PyQt6.QtWidgets import QMessageBox, QProgressDialog
        from src.qus.image_loading.image_stack.spectra_cache import precompute_stack
        from src.qus.seg_loading.guided_roi.views.common import Worker
        import threading

        todo = [i for i, e in enumerate(stack.entries) if e.status == "pending" and e.reference]
        if not todo:
            return
        scan_type = self._scan_type_name.lower().replace(" ", "_")
        bar = QProgressDialog("Computing the power spectra of every image...", "Stop (compute the rest when reached)",
                              0, 1000, self)
        bar.setWindowTitle("Image stack: power spectra")
        bar.setWindowModality(Qt.WindowModality.WindowModal)
        bar.setMinimumDuration(0)
        bar.setMinimumWidth(560)
        bar.setAutoClose(False)
        bar.setAutoReset(False)
        bar.setValue(0)
        cancel = threading.Event()
        bar.canceled.connect(cancel.set)
        result, loop = {}, QEventLoop(self)

        def on_progress(frac: float, text: str) -> None:
            if not cancel.is_set():
                bar.setValue(int(1000 * min(1.0, frac)))
                bar.setLabelText(f"Computing the power spectra of {len(todo)} images ({frac:.0%})\n\n{text}")

        worker = Worker(lambda progress: precompute_stack(stack, scan_type, todo, progress, cancel.is_set), self,
                        with_progress=True)
        worker.progress.connect(on_progress)
        worker.done.connect(lambda r: (result.update(r), loop.quit()))
        worker.failed.connect(lambda e: (result.update(error=str(e)), loop.quit()))
        worker.start()
        loop.exec()
        bar.close()
        failed = result.get("failed") or {}
        if result.get("error") or failed:
            lines = [f"{k}: {v}" for k, v in failed.items()] or [result.get("error", "")]
            QMessageBox.warning(self, "Image stack: power spectra",
                                "The power spectra could not be computed in advance for "
                                f"{len(failed) or 'some'} image(s); they are computed when reached.\n\n"
                                + "\n".join(lines[:10]))

    def _build_stack(self, folder: str, phantom_paths: list):
        """The image stack of folder (None, with the error shown, if there is none). Clarius: a reference per
        image from the reference files / folder(s) (matching rf.yml settings); a summary is shown to confirm."""
        from PyQt6.QtWidgets import QApplication, QMessageBox, QProgressDialog
        from src.qus.image_loading.image_stack import ImageStack

        match = "clarius" in self._scan_type_name.lower()
        progress = QProgressDialog("Reading the image stack...", None, 0, 100, self)
        progress.setWindowTitle("Image stack")
        progress.setMinimumDuration(400)

        def step(text: str, i: int, n: int) -> None:
            progress.setLabelText(f"{text}... ({i + 1} of {n})")
            progress.setValue(int(100 * (i + 1) / max(n, 1)))
            QApplication.processEvents()

        try:
            stack = ImageStack.from_folder(folder, self._file_extensions,
                                           phantom_paths[0] if len(phantom_paths) == 1 else phantom_paths,
                                           match_references=match, progress=step)
        except Exception as e:
            self.show_error(f"Image stack: {e}")
            return None
        finally:
            progress.close()
        if not len(stack):
            self.show_error(f"No image files ({', '.join(self._file_extensions)}) found in "
                            f"{os.path.basename(folder)} or its subfolders")
            return None
        if stack.first_unfinished() is None:
            self.show_error(f"All {len(stack)} images in this folder are already done or skipped "
                            f"(see {stack.log_path.name} there). Open one image to redo it, or remove "
                            "the log to start again.")
            return None
        if stack.library is None:
            return stack

        # what was found: images, references, which images have a matching reference
        c = stack.counts()
        lib = stack.library
        todo = [e for e in stack.entries if e.status == "pending"]
        unmatched = [e for e in todo if not e.reference]
        text = (f"{len(stack)} images in {os.path.basename(folder)} ({c['done']} done, {c['skipped']} skipped, "
                f"{len(todo)} to do).\n"
                f"References: {lib.n_captures} captures in {len(lib.sets)} reference set(s).\n\n"
                f"{len(todo) - len(unmatched)} of the {len(todo)} images to do have a reference with matching "
                f"settings (each gets the matching reference nearest to it in the folders).")
        if unmatched:
            text += (f"\n{len(unmatched)} have none: you will be asked to choose a reference (or skip the image) "
                     "when you reach them.")
        if lib.unreadable:
            text += f"\n{len(lib.unreadable)} reference capture(s) could not be read and are not used."
        box = QMessageBox(QMessageBox.Icon.Question, "Image stack", text,
                          QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, self)
        start = box.button(QMessageBox.StandardButton.Ok)
        start.setText("Start")
        if lib.unreadable:      # the only details worth a list: which reference captures are not used
            box.setDetailedText("Reference captures not read:\n" +
                                "\n".join(f"  {k}: {v}" for k, v in lib.unreadable.items()))
        box.exec()
        if box.clickedButton() is not start:
            return None
        return stack

    def _on_back_clicked(self) -> None:
        """Handle back button click."""
        self.clear_error()
        self.back_requested.emit()
        
    def _select_file_helper(self, path_input, file_exts: list, multiple: bool = False) -> None:
        """
        Helper method for file selection dialogs.

        Args:
            path_input: QLineEdit widget to update with selected path
            file_exts: List of file extensions for filtering
            multiple: allow selecting several files (joined with PHANTOM_PATH_SEPARATOR)
        """
        # Check if file path(s) are manually typed and exist
        typed = split_phantom_paths(path_input.text()) if multiple else [path_input.text()]
        if typed and all(os.path.exists(p) for p in typed):
            return

        # Create filter string
        if file_exts:
            filter_str = " ".join([f"*{ext}" for ext in file_exts])
        else:
            filter_str = "All Files (*)"
            
        if multiple:
            file_names, _ = QFileDialog.getOpenFileNames(
                self,
                "Open File(s) - select several to average",
                filter=filter_str
            )
            if file_names:
                path_input.setText(PHANTOM_PATH_SEPARATOR.join(file_names))
            return

        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Open File",
            filter=filter_str
        )

        if file_name:
            path_input.setText(file_name)

    def show_loading(self) -> None:
        """Show loading state in the UI."""
        super().show_loading()
        # Disable widgets during loading
        for widget in self._loading_widgets:
            if hasattr(widget, 'setEnabled'):
                widget.setEnabled(False)
        
        # Show loading message after a small delay
        self._loading_timer = getattr(self, '_loading_timer', None)
        if self._loading_timer:
            self._loading_timer.stop()
        
        self._loading_timer = QTimer()
        self._loading_timer.singleShot(200, self._show_loading_message)  # 200ms delay

    def hide_loading(self) -> None:
        """Hide loading state in the UI."""
        super().hide_loading()
        
        # Cancel loading timer if it exists
        loading_timer = getattr(self, '_loading_timer', None)
        if loading_timer:
            loading_timer.stop()
        
        # Re-enable widgets after loading
        for widget in self._loading_widgets:
            if hasattr(widget, 'setEnabled'):
                widget.setEnabled(True)
        
        self._ui.loading_screen_label.hide()
        
    def show_error(self, error_message: str) -> None:
        """
        Display error message to user.
        
        Args:
            error_message: Error message to display
        """
        self._ui.select_image_error_msg.setText(error_message)
        self._ui.select_image_error_msg.show()
        
    def clear_error(self) -> None:
        """Clear any displayed error message."""
        self._ui.select_image_error_msg.clear()
        self._ui.select_image_error_msg.hide()
