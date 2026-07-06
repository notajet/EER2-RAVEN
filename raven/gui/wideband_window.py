"""Wideband stitched-spectrum analysis window for RAVEN."""

from PyQt5.QtCore import Qt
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
    QVBoxLayout,
    QWidget,
)


class WidebandWindow(QMainWindow):
    """Display controls and outputs for offline wideband analysis."""

    def __init__(self):
        """Initialize the wideband analysis window."""
        super().__init__()

        self.setWindowTitle(
            "RAVEN — Wideband Spectrum Analysis"
        )

        self.resize(
            1400,
            850,
        )

        self.setMinimumSize(
            1000,
            650,
        )

        self.output_directory = None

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
        # Add the scrollable stitched image display
        display_frame = QFrame()
        display_frame.setObjectName(
            "panelFrame"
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
            1800,
            360,
        )

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(
            False
        )

        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAsNeeded
        )

        self.scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarAsNeeded
        )

        self.scroll_area.setWidget(
            self.image_label
        )

        display_layout.addWidget(
            self.scroll_area
        )

        main_layout.addWidget(
            display_frame,
            2,
        )
        ###============================================

        ###============================================
        # Add bottom controls and outputs
        bottom_layout = QHBoxLayout()
        bottom_layout.setSpacing(
            8
        )

        controls_frame = QFrame()
        controls_frame.setObjectName(
            "panelFrame"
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
            "2300"
        )

        controls_layout.addWidget(
            self.start_frequency_input
        )

        controls_layout.addWidget(
            QLabel("Stop Frequency (MHz)")
        )

        self.stop_frequency_input = QLineEdit(
            "2500"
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
            QLabel("Settle Time (ms)")
        )

        self.settle_time_input = QSpinBox()
        self.settle_time_input.setRange(
            0,
            5000,
        )
        self.settle_time_input.setValue(
            250
        )

        controls_layout.addWidget(
            self.settle_time_input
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
            256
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

        main_layout.addLayout(
            bottom_layout,
            1,
        )
        ###============================================

        self.output_folder_button.clicked.connect(
            self.choose_output_folder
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
                padding: 8px;
                color: white;
            }

            QPushButton {
                background-color: #0b6f91;
                border: 1px solid #20b7e5;
                border-radius: 4px;
                padding: 9px;
                color: white;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #108cb5;
            }

            QScrollArea {
                background-color: #03070a;
                border: none;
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


    def display_stitched_image(self, image_path):
        """Display a stitched image at its natural size."""
        image = QPixmap(
            image_path
        )

        if image.isNull():
            self.scan_status_label.setText(
                "Scan status: Could not load stitched image"
            )
            return

        self.image_label.setPixmap(
            image
        )

        self.image_label.resize(
            image.size()
        )