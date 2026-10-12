"""RAVEN RF System GUI Application"""

"Currently about 30% through the development of the RAVEN GUI application. This is a work in progress and is not yet complete."

import sys
import numpy as np
from PyQt5.QtCore import QTimer, pyqtSignal

from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui.spectrum_widget import SpectrumWidget
from radio.receiver import AirReceiver
from inference.spectrogram_buffer import SpectrogramBuffer
from gui.spectrogram_widget import SpectrogramWidget
from gui.diagnostics_panel import DiagnosticsPanel
from gui.inference_panel import InferencePanel
from inference.inference_controller import InferenceController

# Secondary windows
from gui.wideband_window import WidebandWindow
from gui.modulation_window import ModulationWindow


class MainWindow(QMainWindow):
    """Main window for the RAVEN GUI application."""

    def __init__(self):
        """Initialize the main window of the RAVEN GUI application."""
        super().__init__()

        self.setWindowTitle("RAVEN")
        self.resize(1450, 850)
        self.setMinimumSize(1000, 650)

        ###============================================
        # Set up the main application layout
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        title_frame = QFrame()
        title_frame.setObjectName("titleFrame")

        title_layout = QHBoxLayout(title_frame)
        title_layout.setContentsMargins(
            16,
            10,
            16,
            10,
        )

        title = QLabel(
            "RAVEN — Edge-Based Cognitive RF System"
        )

        title.setObjectName(
            "mainTitle"
        )

        title_layout.addWidget(
            title
        )

        device_title = QLabel(
            "Deepwave AIR7201-B"
        )

        device_title.setObjectName(
            "deviceTitle"
        )

        title_layout.addWidget(
            device_title
        )

        title_layout.addStretch()

        layout.addWidget(
            title_frame
        )

        content_layout = QHBoxLayout()
        content_layout.setSpacing(8)
        ###============================================

        ###============================================
        # Add the scan controls to the left side
        controls_frame = QFrame()
        controls_frame.setObjectName(
            "panelFrame"
        )

        controls_frame.setMaximumWidth(
            290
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
            8
        )

        controls_heading = QLabel(
            "SCAN CONTROL"
        )

        controls_heading.setObjectName(
            "panelHeading"
        )

        controls_layout.addWidget(
            controls_heading
        )

        controls_layout.addWidget(
            QLabel(
                "Centre Frequency (MHz)"
            )
        )

        self.frequency_input = QLineEdit()

        self.frequency_input.setText(
            "2442"
        )

        controls_layout.addWidget(
            self.frequency_input
        )

        controls_layout.addWidget(
            QLabel(
                "Sample Rate (MS/s)"
            )
        )

        self.sample_rate_input = QLineEdit()

        self.sample_rate_input.setText(
            "100"
        )

        controls_layout.addWidget(
            self.sample_rate_input
        )

        self.start_button = QPushButton(
            "▶ Start"
        )

        self.stop_button = QPushButton(
            "■ Stop"
        )

        self.stop_button.setObjectName(
            "stopButton"
        )

        controls_layout.addWidget(
            self.start_button
        )

        controls_layout.addWidget(
            self.stop_button
        )

        self.wideband_button = QPushButton(
            "Wideband Analysis"
        )

        controls_layout.addWidget(
            self.wideband_button
        )

        self.modulation_button = QPushButton(
            "Modulation Recognition"
        )

        controls_layout.addWidget(
            self.modulation_button
        )

        self.status_label = QLabel(
            "Status: Idle"
        )

        self.status_label.setObjectName(
            "statusLabel"
        )

        self.status_label.setWordWrap(
            True
        )

        controls_layout.addWidget(
            self.status_label
        )

        controls_layout.addStretch()

        content_layout.addWidget(
            controls_frame
        )
        ###============================================

        ###============================================
        # Add the spectrum widget to the layout
        display_frame = QFrame()

        display_frame.setObjectName(
            "panelFrame"
        )

        display_layout = QVBoxLayout(
            display_frame
        )

        display_layout.setContentsMargins(
            8,
            8,
            8,
            8,
        )

        display_layout.setSpacing(
            4
        )

        self.spectrum_widget = (
            SpectrumWidget()
        )

        display_layout.addWidget(
            self.spectrum_widget,
            1,
        )

        self.spectrogram_widget = (
            SpectrogramWidget()
        )

        display_layout.addWidget(
            self.spectrogram_widget,
            1,
        )

        content_layout.addWidget(
            display_frame,
            1,
        )

        self.receiver = None

        self.spectrogram_buffer = (
            SpectrogramBuffer(
                history_size=256,
                frequency_bins=512,
            )
        )

        self.spectrum_timer = QTimer()

        self.spectrum_timer.timeout.connect(
            self.update_live_spectrum
        )

        self.test_position = 0.0
        ###============================================

        ###============================================
        # Add the AI inference display to the right side
        self.inference_panel = (
            InferencePanel()
        )

        self.inference_panel.setMinimumWidth(
            300
        )

        self.inference_panel.setMaximumWidth(
            390
        )

        content_layout.addWidget(
            self.inference_panel
        )

        layout.addLayout(
            content_layout,
            1,
        )
        ###============================================

        ###============================================
        # Add the device diagnostics panel
        self.diagnostics_panel = (
            DiagnosticsPanel()
        )

        layout.addWidget(
            self.diagnostics_panel
        )

        self.diagnostics_panel.setMinimumHeight(
            95
        )
        ###============================================

        ###============================================
        # Set up the modulation recognition window
        self.modulation_window = (
            ModulationWindow()
        )
        ###============================================

        ###============================================
        # Set up background inference
        self.inference_controller = (
            InferenceController(
                inference_interval_ms=3000
            )
        )

        self.inference_controller.detections_ready.connect(
            self.handle_detections
        )

        # Modulation recognition result
        self.inference_controller.modulation_ready.connect(
            self.handle_modulation_result
        )

        self.inference_controller.status_changed.connect(
            self.handle_inference_status
        )

        self.inference_controller.error_occurred.connect(
            self.handle_inference_error
        )
        ###============================================

        self.start_button.clicked.connect(
            self.start_scan
        )

        self.stop_button.clicked.connect(
            self.stop_scan
        )

        self.wideband_button.clicked.connect(
            self.open_wideband_window
        )

        self.modulation_button.clicked.connect(
            self.open_modulation_window
        )

        self.frequency_input.returnPressed.connect(
            self.apply_settings
        )

        self.sample_rate_input.returnPressed.connect(
            self.apply_settings
        )

        widget = QWidget()

        widget.setLayout(
            layout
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

            #deviceTitle {
                color: #8fa8b5;
                font-size: 14px;
                padding-left: 14px;
            }

            #diagnosticMetricFrame {
                background-color: #09141c;
                border: 1px solid #112b38;
                border-radius: 3px;
            }

            #diagnosticText {
                color: #b7c9d3;
                font-size: 12px;
            }

            #panelFrame {
                background-color: #071018;
                border: 1px solid #17445a;
                border-radius: 5px;
            }

            #diagnosticsFrame {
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

            #statusLabel {
                color: #d9edf5;
                padding-top: 5px;
            }

            #placeholderText {
                color: #718896;
                background-color: #050b10;
                border-top: 1px solid #112b38;
                padding: 9px;
            }

            #informationText {
                color: #b7c9d3;
                background-color: #09141c;
                border: 1px solid #112b38;
                border-radius: 3px;
                padding: 8px;
            }

            QLineEdit {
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

            QLabel {
                color: #d9edf5;
            }

            QPushButton#stopButton {
                background-color: #7a1d1d;
                border: 1px solid #ff6868;
            }

            QPushButton#stopButton:hover {
                background-color: #992626;
            }
            """
        )

        self.setCentralWidget(
            widget
        )


    def update_test_spectrum(self):
        """Generate temporary spectrum data for testing the graph. Remove later when you have have the live spectrum"""

        # Generate a test spectrum with a moving peak
        frequency_data = np.linspace(
            2350,
            2450,
            1000,
        )

        noise = np.random.normal(
            -155,
            3,
            1000,
        )

        moving_frequency = (
            2400
            + 20
            * np.sin(
                self.test_position
            )
        )

        signal_peak = (
            35
            * np.exp(
                -0.5
                * (
                    (
                        frequency_data
                        - moving_frequency
                    )
                    / 1.5
                ) ** 2
            )
        )

        power_data = (
            noise
            + signal_peak
        )

        # Update the spectrum widget with the generated test data
        self.spectrum_widget.update_spectrum(
            frequency_data,
            power_data,
        )

        self.test_position += 0.1


    def update_live_spectrum(self):
        """Read and display one live PSD frame from the receiver."""

        if self.receiver is None:
            return

        frequency_data, power_data = (
            self.receiver.get_spectrum()
        )

        if (
            frequency_data is None
            or power_data is None
        ):
            return

        self.spectrum_widget.update_spectrum(
            frequency_data,
            power_data,
        )

        self.spectrogram_widget.update_spectrogram(
            frequency_data,
            power_data,
        )

        self.spectrogram_buffer.create_frame(
            power_data
        )

        model_input = (
            self.spectrogram_buffer.get_model_input()
        )

        # if model_input is not None:
        #     print(
        #         "AI spectrogram shape:",
        #         model_input.shape,
        #         "Range:",
        #         model_input.min(),
        #         model_input.max(),
        #     )

        ###============================================
        # Store the latest spectrogram image for inference
        model_image = (
            self.spectrogram_buffer.get_model_image()
        )

        # Keep the complete latest I/Q block.
        # The detected RF region will later be isolated
        # from this block for modulation recognition.
        iq_samples = (
            self.receiver.get_iq_samples()
        )

        self.inference_controller.update_input(
            model_image=model_image,

            start_frequency_mhz=float(
                frequency_data.min()
            ),

            stop_frequency_mhz=float(
                frequency_data.max()
            ),

            spectrogram_ready=(
                self.spectrogram_buffer.is_ready()
            ),

            iq_samples=iq_samples,
        )
        ###============================================


    def handle_detections(
        self,
        result,
    ):
        """Show RF detections and classify the strongest detected signal."""

        predictions = result[
            "predictions"
        ]

        self.spectrum_widget.set_detections(
            predictions=predictions,

            start_frequency_mhz=result[
                "start_frequency_mhz"
            ],

            stop_frequency_mhz=result[
                "stop_frequency_mhz"
            ],

            image_width=result[
                "image_width"
            ],

            confidence_threshold=0.50,
        )

        processed_detections = (
            self.inference_panel.update_detections(
                predictions=predictions,

                start_frequency_mhz=result[
                    "start_frequency_mhz"
                ],

                stop_frequency_mhz=result[
                    "stop_frequency_mhz"
                ],

                image_width=result[
                    "image_width"
                ],

                confidence_threshold=0.50,
            )
        )

        visible_detections = len(
            processed_detections
        )

        self.status_label.setText(
            "Status: Receiving | AI detections: {}".format(
                visible_detections
            )
        )

        ###============================================
        # Modulation recognition of detected RF signal

        if (
            visible_detections == 0
            or self.receiver is None
        ):
            return

        # For now, use the highest-confidence RF detection.
        # Later this can be expanded to classify every
        # detected signal separately.
        selected_detection = max(
            processed_detections,
            key=lambda detection: detection[
                "detector_confidence"
            ],
        )

        # Use the I/Q snapshot that belonged to this
        # specific TensorRT inference request.
        detector_iq_samples = result.get(
            "iq_samples"
        )

        isolated_iq_samples = (
            self.receiver.get_signal_iq(
                centre_frequency_mhz=(
                    selected_detection[
                        "centre_frequency_mhz"
                    ]
                ),

                bandwidth_mhz=(
                    selected_detection[
                        "bandwidth_mhz"
                    ]
                ),

                sample_count=1024,

                samples=detector_iq_samples,
            )
        )

        if isolated_iq_samples is None:

            print(
                "Unable to isolate I/Q for detected signal."
            )

            return

        self.inference_controller.classify_signal(
            iq_samples=isolated_iq_samples,

            signal_information=(
                selected_detection
            ),
        )

        ###============================================


    def handle_modulation_result(
        self,
        result,
    ):
        """Display the latest modulation prediction."""

        print(
            "Modulation: {} | Confidence: {:.1f}%".format(
                result["modulation"],
                result["confidence"] * 100.0,
            )
        )

        # Send the latest classification,
        # RF information and isolated I/Q samples
        # to the modulation recognition window.
        self.modulation_window.update_result(
            result
        )


    def handle_inference_status(
        self,
        status,
    ):
        """Update the GUI using the current inference state."""

        self.inference_panel.set_status(
            status
        )

        if status == "analysing":

            self.status_label.setText(
                "Status: Receiving | AI analysing"
            )

        elif status == "error":

            self.status_label.setText(
                "Status: Receiving | AI error"
            )


    def handle_inference_error(
        self,
        error,
    ):
        """Display an inference error."""

        print(
            "Inference error:",
            error,
        )


    def start_scan(self):
        """Start the scanning process and update the status label. Start the AIR7201-B receiver."""

        try:

            centre_frequency = (
                float(
                    self.frequency_input.text()
                )
                * 1e6
            )

            sample_rate = (
                float(
                    self.sample_rate_input.text()
                )
                * 1e6
            )

        except ValueError:

            self.status_label.setText(
                "Status: Invalid settings"
            )

            return

        try:

            self.receiver = AirReceiver(
                centre_frequency=centre_frequency,
                sample_rate=sample_rate,
            )

            self.receiver.start()

            self.spectrum_timer.start(
                100
            )

            # Run AI inference every three seconds
            self.inference_controller.start()

            self.status_label.setText(
                "Status: Receiving"
            )

        except Exception as error:

            self.status_label.setText(
                "Status: Receiver error"
            )

            print(
                "Receiver error:",
                error,
            )


    def stop_scan(self):
        """Stop the scanning process and update the status label. Stop the AIR7201-B receiver."""

        self.spectrum_timer.stop()

        # Stop automatic inference
        self.inference_controller.stop()

        if self.receiver is not None:

            self.receiver.stop()

            self.receiver = None

        self.spectrum_widget.clear_detections()

        self.inference_panel.reset()

        self.status_label.setText(
            "Status: Stopped"
        )


    def apply_settings(self):
        """Apply updated frequency and sample-rate settings."""

        try:

            centre_frequency = (
                float(
                    self.frequency_input.text()
                )
                * 1e6
            )

            sample_rate = (
                float(
                    self.sample_rate_input.text()
                )
                * 1e6
            )

        except ValueError:

            self.status_label.setText(
                "Status: Invalid settings"
            )

            return

        if sample_rate > 100e6:

            self.status_label.setText(
                "Status: Maximum sample rate is 100 MS/s"
            )

            return

        was_running = (
            self.receiver is not None
        )

        if was_running:

            self.stop_scan()
            self.start_scan()

        else:

            self.status_label.setText(
                "Status: Settings updated"
            )


    def open_wideband_window(self):
        """Open the offline wideband analysis window."""

        if not hasattr(
            self,
            "wideband_window"
        ):

            self.wideband_window = (
                WidebandWindow()
            )

        self.wideband_window.show()
        self.wideband_window.raise_()
        self.wideband_window.activateWindow()


    def open_modulation_window(self):
        """Open the live modulation recognition window."""

        self.modulation_window.show()
        self.modulation_window.raise_()
        self.modulation_window.activateWindow()


    def closeEvent(
        self,
        event,
    ):
        """Stop the receiver and inference thread when closing the GUI."""

        self.stop_scan()

        self.inference_controller.shutdown()

        event.accept()


app = QApplication(
    sys.argv
)

window = MainWindow()

window.show()

app.exec()