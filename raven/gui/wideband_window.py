"""Wideband stitched-spectrum analysis window for RAVEN."""

from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from scanning.stepped_scan_worker import SteppedScanWorker


class WidebandWindow(QMainWindow):
    """Display controls and outputs for offline wideband analysis."""

    # Send wideband scan settings to the stepped-frequency worker
    request_scan = pyqtSignal(object)

    def __init__(self):
        """Initialize the wideband analysis window."""
        super().__init__()

        self.setWindowTitle(
            "RAVEN — Wideband Spectrum Analysis"
        )

        self.resize(
            1450,
            920,
        )

        self.setMinimumSize(
            1100,
            760,
        )

        self.output_directory = None
        self.stitched_display_height = 360

        ###============================================
        # Set up the stepped-frequency scan worker
        self.scan_thread = QThread()
        self.scan_worker = SteppedScanWorker()

        self.scan_worker.moveToThread(
            self.scan_thread
        )

        self.request_scan.connect(
            self.scan_worker.run_scan
        )

        self.scan_worker.progress_updated.connect(
            self.handle_scan_progress
        )

        self.scan_worker.scan_finished.connect(
            self.handle_scan_finished
        )

        self.scan_worker.scan_error.connect(
            self.handle_scan_error
        )

        self.scan_thread.start()
        ###============================================

        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)

        main_layout.setContentsMargins(
            10,
            10,
            10,
            10,
        )

        main_layout.setSpacing(
            8
        )

        ###============================================
        # Add the title panel
        title_frame = QFrame()
        title_frame.setObjectName(
            "titleFrame"
        )

        title_layout = QHBoxLayout(
            title_frame
        )

        title_layout.setContentsMargins(
            16,
            10,
            16,
            10,
        )

        title_label = QLabel(
            "RAVEN — Wideband Spectrum Analysis"
        )

        title_label.setObjectName(
            "mainTitle"
        )

        title_layout.addWidget(
            title_label
        )

        title_layout.addStretch()

        main_layout.addWidget(
            title_frame
        )
        ###============================================

        ###============================================
        # Add a splitter so the stitched display does not crush controls
        splitter = QSplitter(
            Qt.Vertical
        )
        ###============================================

        ###============================================
        # Add the scrollable stitched image display
        display_frame = QFrame()
        display_frame.setObjectName(
            "panelFrame"
        )

        display_frame.setMinimumHeight(
            390
        )

        display_layout = QVBoxLayout(
            display_frame
        )

        display_layout.setContentsMargins(
            12,
            12,
            12,
            12,
        )

        display_heading = QLabel(
            "STITCHED SPECTROGRAM"
        )

        display_heading.setObjectName(
            "panelHeading"
        )

        display_layout.addWidget(
            display_heading
        )

        self.image_label = QLabel(
            "The stitched wideband spectrogram will appear here."
        )

        self.image_label.setObjectName(
            "stitchedImage"
        )

        self.image_label.setAlignment(
            Qt.AlignCenter
        )

        self.image_label.setMinimumSize(
            1600,
            self.stitched_display_height,
        )

        self.scroll_area = QScrollArea()

        self.scroll_area.setMinimumHeight(
            350
        )

        self.scroll_area.setWidgetResizable(
            False
        )

        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAsNeeded
        )

        self.scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )

        self.scroll_area.setWidget(
            self.image_label
        )

        display_layout.addWidget(
            self.scroll_area
        )

        splitter.addWidget(
            display_frame
        )
        ###============================================

        ###============================================
        # Add bottom controls and outputs
        bottom_widget = QWidget()
        bottom_layout = QHBoxLayout(
            bottom_widget
        )
        bottom_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )
        bottom_layout.setSpacing(
            8
        )

        bottom_widget.setMinimumHeight(
            330
        )

        controls_frame = QFrame()
        controls_frame.setObjectName(
            "panelFrame"
        )

        controls_frame.setMinimumWidth(
            340
        )

        controls_layout = QVBoxLayout(
            controls_frame
        )

        controls_layout.setContentsMargins(
            14,
            14,
            14,
            14,
        )

        controls_layout.setSpacing(
            6
        )

        controls_heading = QLabel(
            "SCAN CONTROLS"
        )

        controls_heading.setObjectName(
            "panelHeading"
        )

        controls_layout.addWidget(
            controls_heading
        )

        controls_layout.addWidget(
            QLabel("Start Frequency (MHz)")
        )

        self.start_frequency_input = QLineEdit(
            "2400"
        )

        controls_layout.addWidget(
            self.start_frequency_input
        )

        controls_layout.addWidget(
            QLabel("Stop Frequency (MHz)")
        )

        self.stop_frequency_input = QLineEdit(
            "2485"
        )

        controls_layout.addWidget(
            self.stop_frequency_input
        )

        controls_layout.addWidget(
            QLabel("Sample Rate (MS/s)")
        )

        self.sample_rate_input = QLineEdit(
            "100"
        )

        controls_layout.addWidget(
            self.sample_rate_input
        )

        controls_layout.addWidget(
            QLabel("Step Size (MHz)")
        )

        self.step_size_input = QLineEdit(
            "70"
        )

        controls_layout.addWidget(
            self.step_size_input
        )

        controls_layout.addWidget(
            QLabel("Frames Per Capture")
        )

        self.frames_input = QSpinBox()
        self.frames_input.setRange(
            1,
            1000,
        )
        self.frames_input.setValue(
            40
        )

        controls_layout.addWidget(
            self.frames_input
        )

        self.output_folder_button = QPushButton(
            "Choose Output Folder"
        )

        self.start_scan_button = QPushButton(
            "Start Wideband Scan"
        )

        self.stop_scan_button = QPushButton(
            "Stop"
        )

        controls_layout.addWidget(
            self.output_folder_button
        )

        controls_layout.addWidget(
            self.start_scan_button
        )

        controls_layout.addWidget(
            self.stop_scan_button
        )

        controls_layout.addStretch()

        bottom_layout.addWidget(
            controls_frame,
            1,
        )

        outputs_frame = QFrame()
        outputs_frame.setObjectName(
            "panelFrame"
        )

        outputs_layout = QVBoxLayout(
            outputs_frame
        )

        outputs_layout.setContentsMargins(
            14,
            14,
            14,
            14,
        )

        outputs_heading = QLabel(
            "ANALYSIS OUTPUT"
        )

        outputs_heading.setObjectName(
            "panelHeading"
        )

        outputs_layout.addWidget(
            outputs_heading
        )

        self.scan_status_label = QLabel(
            "Scan status: Idle"
        )

        self.coverage_label = QLabel(
            "Frequency coverage: --"
        )

        self.capture_count_label = QLabel(
            "Images captured: 0"
        )

        self.detection_count_label = QLabel(
            "Detections: 0"
        )

        self.current_frequency_label = QLabel(
            "Current centre frequency: --"
        )

        output_labels = [
            self.scan_status_label,
            self.coverage_label,
            self.capture_count_label,
            self.detection_count_label,
            self.current_frequency_label,
        ]

        for label in output_labels:
            label.setObjectName(
                "informationText"
            )

            outputs_layout.addWidget(
                label
            )

        self.results_label = QLabel(
            "Whole-band AI results will appear here."
        )

        self.results_label.setObjectName(
            "resultsArea"
        )

        self.results_label.setWordWrap(
            True
        )

        outputs_layout.addWidget(
            self.results_label,
            1,
        )

        export_layout = QHBoxLayout()

        self.export_json_button = QPushButton(
            "Export JSON"
        )

        self.export_csv_button = QPushButton(
            "Export CSV"
        )

        self.save_image_button = QPushButton(
            "Save Image"
        )

        export_layout.addWidget(
            self.export_json_button
        )

        export_layout.addWidget(
            self.export_csv_button
        )

        export_layout.addWidget(
            self.save_image_button
        )

        outputs_layout.addLayout(
            export_layout
        )

        bottom_layout.addWidget(
            outputs_frame,
            2,
        )

        splitter.addWidget(
            bottom_widget
        )

        splitter.setSizes(
            [
                480,
                360,
            ]
        )

        main_layout.addWidget(
            splitter,
            1,
        )
        ###============================================

        self.output_folder_button.clicked.connect(
            self.choose_output_folder
        )

        self.start_scan_button.clicked.connect(
            self.start_wideband_scan
        )

        self.stop_scan_button.clicked.connect(
            self.stop_wideband_scan
        )

        self.setCentralWidget(
            main_widget
        )

        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #05090d;
            }

            QWidget {
                background-color: #05090d;
                color: white;
                font-size: 14px;
            }

            #titleFrame {
                background-color: #091721;
                border: 1px solid #17445a;
                border-radius: 4px;
            }

            #mainTitle {
                color: #d9edf5;
                font-size: 22px;
                font-weight: bold;
            }

            #panelFrame {
                background-color: #071018;
                border: 1px solid #17445a;
                border-radius: 5px;
            }

            #panelHeading {
                color: #20b7e5;
                font-size: 15px;
                font-weight: bold;
                padding: 3px;
            }

            #stitchedImage {
                background-color: #03070a;
                color: #718896;
                border: 1px solid #112b38;
                padding: 10px;
            }

            #informationText {
                color: #b7c9d3;
                background-color: #09141c;
                border: 1px solid #112b38;
                border-radius: 3px;
                padding: 8px;
            }

            #resultsArea {
                color: #9eb3bf;
                background-color: #050b10;
                border: 1px solid #112b38;
                padding: 10px;
            }

            QLineEdit,
            QSpinBox {
                background-color: #102431;
                border: 1px solid #1fa8d1;
                border-radius: 4px;
                padding: 6px;
                color: white;
                min-height: 24px;
            }

            QPushButton {
                background-color: #0b6f91;
                border: 1px solid #20b7e5;
                border-radius: 4px;
                padding: 8px;
                color: white;
                font-weight: bold;
                min-height: 24px;
            }

            QPushButton:hover {
                background-color: #108cb5;
            }

            QScrollArea {
                background-color: #03070a;
                border: none;
            }

            QSplitter::handle {
                background-color: #0b2633;
            }

            QSplitter::handle:vertical {
                height: 6px;
            }

            QScrollBar:horizontal {
                background-color: #071018;
                height: 14px;
            }

            QScrollBar::handle:horizontal {
                background-color: #0b6f91;
                min-width: 30px;
                border-radius: 4px;
            }

            QScrollBar:vertical {
                background-color: #071018;
                width: 14px;
            }

            QScrollBar::handle:vertical {
                background-color: #0b6f91;
                min-height: 30px;
                border-radius: 4px;
            }
            """
        )


    def choose_output_folder(self):
        """Choose where wideband scan files will be saved."""
        selected_directory = QFileDialog.getExistingDirectory(
            self,
            "Choose Wideband Scan Output Folder",
        )

        if selected_directory:
            self.output_directory = selected_directory

            self.output_folder_button.setText(
                "Output Folder Selected"
            )

            self.scan_status_label.setText(
                "Scan status: Output folder selected"
            )


    def start_wideband_scan(self):
        """Start the stepped-frequency wideband scan."""
        try:
            start_frequency_mhz = float(
                self.start_frequency_input.text()
            )

            stop_frequency_mhz = float(
                self.stop_frequency_input.text()
            )

            sample_rate_msps = float(
                self.sample_rate_input.text()
            )

            step_size_mhz = float(
                self.step_size_input.text()
            )

            frames_per_capture = int(
                self.frames_input.value()
            )

            settle_time_ms = 250

        except ValueError:
            self.scan_status_label.setText(
                "Scan status: Invalid scan settings"
            )
            return

        if stop_frequency_mhz <= start_frequency_mhz:
            self.scan_status_label.setText(
                "Scan status: Stop frequency must be higher than start frequency"
            )
            return

        if sample_rate_msps <= 0:
            self.scan_status_label.setText(
                "Scan status: Sample rate must be positive"
            )
            return

        if step_size_mhz <= 0:
            self.scan_status_label.setText(
                "Scan status: Step size must be positive"
            )
            return

        settings = {
            "start_frequency_mhz":
                start_frequency_mhz,
            "stop_frequency_mhz":
                stop_frequency_mhz,
            "sample_rate_msps":
                sample_rate_msps,
            "step_size_mhz":
                step_size_mhz,
            "settle_time_ms":
                settle_time_ms,
            "frames_per_capture":
                frames_per_capture,
            "output_directory":
                self.output_directory,
        }

        self.scan_status_label.setText(
            "Scan status: Starting"
        )

        self.coverage_label.setText(
            "Frequency coverage: {:.1f}–{:.1f} MHz".format(
                start_frequency_mhz,
                stop_frequency_mhz,
            )
        )

        self.capture_count_label.setText(
            "Images captured: 0"
        )

        self.detection_count_label.setText(
            "Detections: 0"
        )

        self.current_frequency_label.setText(
            "Current centre frequency: --"
        )

        self.results_label.setText(
            "Wideband scan running..."
        )

        self.start_scan_button.setEnabled(
            False
        )

        self.request_scan.emit(
            settings
        )


    def stop_wideband_scan(self):
        """Request the stepped-frequency scan to stop."""
        self.scan_worker.request_stop()

        self.scan_status_label.setText(
            "Scan status: Stop requested"
        )


    def handle_scan_progress(self, progress):
        """Update the wideband window while a scan is running."""
        self.scan_status_label.setText(
            "Scan status: Capturing segment {} of {}".format(
                progress["segment_index"],
                progress["segment_count"],
            )
        )

        self.current_frequency_label.setText(
            "Current centre frequency: {:.1f} MHz".format(
                progress["centre_frequency_mhz"]
            )
        )

        self.capture_count_label.setText(
            "Images captured: {}".format(
                progress["captured_count"]
            )
        )


    def handle_scan_finished(self, result):
        """Display the final wideband scan result."""
        self.start_scan_button.setEnabled(
            True
        )

        if result["status"] == "stopped":
            self.scan_status_label.setText(
                "Scan status: Stopped"
            )

            self.results_label.setText(
                "Scan stopped. Output folder:\n{}".format(
                    result["output_directory"]
                )
            )

            return

        stitched_result = result[
            "stitched_result"
        ]

        stitched_image_path = stitched_result[
            "stitched_image_path"
        ]

        self.display_stitched_image(
            stitched_image_path
        )

        self.scan_status_label.setText(
            "Scan status: Complete"
        )

        self.capture_count_label.setText(
            "Images captured: {}".format(
                result["captured_count"]
            )
        )

        metadata = stitched_result[
            "metadata"
        ]

        self.coverage_label.setText(
            "Frequency coverage: {:.1f}–{:.1f} MHz".format(
                metadata[
                    "stitched_start_frequency_mhz"
                ],
                metadata[
                    "stitched_stop_frequency_mhz"
                ],
            )
        )

        self.current_frequency_label.setText(
            "Current centre frequency: Complete"
        )

        self.results_label.setText(
            "Wideband stitched spectrogram saved.\n\n"
            "Output folder:\n{}\n\n"
            "Image:\n{}\n\n"
            "Array:\n{}".format(
                result["output_directory"],
                stitched_result[
                    "stitched_image_path"
                ],
                stitched_result[
                    "stitched_array_path"
                ],
            )
        )


    def handle_scan_error(self, error):
        """Display a wideband scan error."""
        self.start_scan_button.setEnabled(
            True
        )

        self.scan_status_label.setText(
            "Scan status: Error"
        )

        self.results_label.setText(
            "Wideband scan error:\n{}".format(
                error
            )
        )


    def display_stitched_image(self, image_path):
        """Display a stitched image at a fixed display height."""
        image = QPixmap(
            image_path
        )

        if image.isNull():
            self.scan_status_label.setText(
                "Scan status: Could not load stitched image"
            )
            return

        scaled_image = image.scaledToHeight(
            self.stitched_display_height,
            Qt.SmoothTransformation,
        )

        self.image_label.setPixmap(
            scaled_image
        )

        self.image_label.resize(
            scaled_image.size()
        )


    def closeEvent(self, event):
        """Stop the scan worker thread when closing the wideband window."""
        self.scan_worker.request_stop()

        self.scan_thread.quit()
        self.scan_thread.wait(3000)

        event.accept()